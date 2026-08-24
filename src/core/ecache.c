/* Expert cache implementation - M3. See ecache.h for the contract.
 *
 * Batch pipeline:
 *   reserve -> sort misses by disk offset -> coalesce contiguous ->
 *   parallel staged reads (fork-join, <=4 in flight) -> scatter -> publish.
 *
 * A coalesced span stages through a temporary buffer because two adjacent
 * experts may land in non-adjacent slots; the win is fewer syscalls and
 * sequential device access, paid for with one memcpy - measured, not assumed.
 *
 * Span workers are fork-join PER BATCH over stack-local job records: no
 * long-lived shared queue state, so nothing can outlive its batch.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <pthread.h>

#include "ecache.h"

#define EC_MAX_COALESCE (16ull << 20)   /* one synthetic read <= 16 MiB */
#define EC_MAX_PARALLEL 4

typedef struct {
    nn_ecache_t *c;
    uint64_t     off;
    size_t       len;
    uint32_t    *dst;            /* entry ids whose data lies in this span */
    size_t       n_dst;
    int          rc;
    char         errbuf[192];
} ec_job_t;

static void *job_main(void *argp) {
    ec_job_t *job = argp;
    unsigned char *staging = malloc(job->len ? job->len : 1);
    if (!staging) {
        job->rc = -1;
        snprintf(job->errbuf, sizeof job->errbuf, "staging oom (%zu)", job->len);
        return NULL;
    }
    job->rc = job->c->io->pread(job->c->io, staging, job->off,
                                job->len, job->errbuf, sizeof job->errbuf);
    if (job->rc == 0) {
        for (size_t i = 0; i < job->n_dst; i++) {
            const uint32_t e = job->dst[i];
            const size_t within = (size_t)(job->c->descs[e].off - job->off);
            memcpy(job->c->arena +
                       (size_t)job->c->entry_slot[e] * job->c->slot_size,
                   staging + within, job->c->descs[e].len);
        }
    }
    free(staging);
    return NULL;
}

int nn_ecache_init(nn_ecache_t *c, nn_io_t *io, const ec_desc_t *descs,
                   size_t n_entries, int n_slots, char *err, size_t errsz) {
    memset(c, 0, sizeof *c);
    if (errsz) err[0] = '\0';
    if (!io || !descs || n_entries == 0 || n_slots < 1 || n_slots > 4096) {
        snprintf(err, errsz, "ecache: bad args");
        return -1;
    }
    c->io = io;
    c->n_entries = n_entries;
    c->descs = calloc(n_entries, sizeof *c->descs);
    c->entry_slot  = calloc(n_entries, sizeof(int));
    c->entry_state = calloc(n_entries, sizeof(ec_state_t));
    c->last_use    = calloc(n_entries, sizeof(uint64_t));
    size_t max_len = 0;
    for (size_t i = 0; i < n_entries; i++) {
        c->descs[i] = descs[i];
        if (descs[i].len > max_len) max_len = descs[i].len;
    }
    if (max_len == 0) { snprintf(err, errsz, "ecache: zero-length experts"); return -1; }
    c->slot_size = max_len;
    c->arena      = calloc((size_t)n_slots, c->slot_size);
    c->slot_entry = calloc((size_t)n_slots, sizeof(int));
    if (!c->descs || !c->entry_slot || !c->entry_state || !c->last_use ||
        !c->arena || !c->slot_entry) {
        snprintf(err, errsz, "ecache: oom");
        return -1;
    }
    for (int s = 0; s < n_slots; s++) c->slot_entry[s] = -1;
    for (size_t i = 0; i < n_entries; i++) { c->entry_slot[i] = -1; c->entry_state[i] = EC_EMPTY; }
    c->n_slots = n_slots;
    pthread_mutex_init(&c->mu, NULL);
    return 0;
}

void nn_ecache_free(nn_ecache_t *c) {
    if (!c) return;
    pthread_mutex_destroy(&c->mu);
    free(c->descs);
    free(c->arena);
    free(c->slot_entry);
    free(c->entry_slot);
    free(c->entry_state);
    free(c->last_use);
    memset(c, 0, sizeof *c);
}

int nn_ecache_prefetch_batch(nn_ecache_t *c, const uint32_t *ids, size_t n,
                             char *err, size_t errsz) {
    int rc_total = 0;
    uint32_t *miss_ids = NULL;
    uint64_t *offs = NULL;
    ec_job_t *jobs = NULL;
    size_t n_jobs = 0;
    size_t n_miss = 0;

    if (errsz) err[0] = '\0';
    if (n == 0) return 0;
    miss_ids = calloc(n, sizeof *miss_ids);
    offs = calloc(n, sizeof *offs);
    if (!miss_ids || !offs) { free(miss_ids); free(offs); snprintf(err, errsz, "oom"); return -1; }

    /* ---- 1. reserve serially ------------------------------------------ */
    pthread_mutex_lock(&c->mu);
    for (size_t i = 0; i < n; i++) {
        const uint32_t id = ids[i];
        if (id >= c->n_entries) {
            snprintf(err, errsz, "ecache: entry %u out of range", id);
            pthread_mutex_unlock(&c->mu);
            free(miss_ids); free(offs);
            return -1;
        }
        switch (c->entry_state[id]) {
        case EC_RESIDENT:
            c->hits++;
            c->hit_bytes += c->descs[id].len;
            c->last_use[id] = ++c->clk;
            break;
        case EC_EMPTY: {
            int slot = -1;
            for (int s = 0; s < c->n_slots && slot < 0; s++)
                if (c->slot_entry[s] == -1) slot = s;
            if (slot < 0) {
                int victim = -1;
                uint64_t best = UINT64_MAX;
                for (int s = 0; s < c->n_slots; s++) {
                    const int e2 = c->slot_entry[s];
                    if (e2 >= 0 && c->entry_state[e2] == EC_RESIDENT &&
                        c->last_use[e2] < best) {
                        best = c->last_use[e2];
                        victim = s;
                    }
                }
                if (victim < 0) {
                    snprintf(err, errsz,
                             "ecache: no RESIDENT victim available (raise capacity)");
                    pthread_mutex_unlock(&c->mu);
                    free(miss_ids); free(offs);
                    return -1;
                }
                {
                    const int old = c->slot_entry[victim];
                    c->entry_state[old] = EC_EMPTY;
                    c->entry_slot[old] = -1;
                    c->evictions++;
                }
                slot = victim;
            }
            c->slot_entry[slot] = (int)id;
            c->entry_slot[id] = slot;
            c->entry_state[id] = EC_INFLIGHT;
            c->misses++;
            miss_ids[n_miss++] = id;
            offs[n_miss - 1] = c->descs[id].off;
            break;
        }
        case EC_INFLIGHT:
            /* duplicate inside one batch: served by this batch's single
             * load - counts as a hit so request-level totals stay exact */
            c->hits++;
            c->hit_bytes += c->descs[id].len;
            break;
        }
    }
    pthread_mutex_unlock(&c->mu);

    if (n_miss == 0) { free(miss_ids); free(offs); return 0; }

    /* ---- 2. sort misses by disk offset (insertion sort; top-k sized) ---- */
    for (size_t i = 1; i < n_miss; i++) {
        const uint32_t idv = miss_ids[i];
        const uint64_t keyv = offs[i];
        size_t j = i;
        while (j > 0 && offs[j - 1] > keyv) {
            offs[j] = offs[j - 1];
            miss_ids[j] = miss_ids[j - 1];
            j--;
        }
        offs[j] = keyv;
        miss_ids[j] = idv;
    }

    /* ---- 3. coalesce back-to-back tensors ------------------------------- */
    jobs = calloc(n_miss, sizeof *jobs);
    if (!jobs) { snprintf(err, errsz, "oom"); rc_total = -1; goto fail_release; }
    {
        size_t i = 0;
        while (i < n_miss) {
            ec_job_t *j = &jobs[n_jobs++];
            memset(j, 0, sizeof *j);
            j->c = c;
            j->off = c->descs[miss_ids[i]].off;
            j->dst = calloc(n_miss, sizeof *j->dst);
            j->dst[j->n_dst++] = miss_ids[i];
            j->len = c->descs[miss_ids[i]].len;
            i++;
            while (i < n_miss &&
                   c->descs[miss_ids[i]].off == j->off + j->len &&
                   j->len + c->descs[miss_ids[i]].len <= EC_MAX_COALESCE) {
                j->dst[j->n_dst++] = miss_ids[i];
                j->len += c->descs[miss_ids[i]].len;
                i++;
            }
        }
    }
    pthread_mutex_lock(&c->mu);
    c->reads_issued += n_jobs;
    c->coalesced_savings += n_miss - n_jobs;
    pthread_mutex_unlock(&c->mu);

    /* ---- 4. parallel loads, fork-join waves ----------------------------- */
    {
        size_t done = 0;
        pthread_t tids[EC_MAX_PARALLEL];
        ec_job_t *running[EC_MAX_PARALLEL];
        while (done < n_jobs && rc_total == 0) {
            int n_running = 0;
            while (done + (size_t)n_running < n_jobs && n_running < EC_MAX_PARALLEL) {
                ec_job_t *job = &jobs[done + (size_t)n_running];
                if (pthread_create(&tids[n_running], NULL, job_main, job) != 0)
                    job_main(job);              /* fall back synchronously */
                else
                    running[n_running++] = job;
            }
            for (int t = 0; t < n_running; t++)
                pthread_join(tids[t], NULL);
            for (int t = 0; t < n_running; t++)
                if (running[t]->rc != 0) {
                    snprintf(err, errsz, "ecache: load failed: %s",
                             running[t]->errbuf[0] ? running[t]->errbuf : "io error");
                    rc_total = -1;
                }
            done += (size_t)n_running;
        }
    }

    if (rc_total != 0) goto fail_release;

    /* ---- 5. publish ------------------------------------------------------ */
    pthread_mutex_lock(&c->mu);
    for (size_t i = 0; i < n_miss; i++) {
        c->entry_state[miss_ids[i]] = EC_RESIDENT;
        c->last_use[miss_ids[i]] = ++c->clk;
        c->bytes_read += c->descs[miss_ids[i]].len;
    }
    pthread_mutex_unlock(&c->mu);

    for (size_t j = 0; j < n_jobs; j++) free(jobs[j].dst);
    free(jobs);
    free(miss_ids);
    free(offs);
    return 0;

fail_release:
    pthread_mutex_lock(&c->mu);
    for (size_t i = 0; i < n_miss; i++) {
        const uint32_t id = miss_ids[i];
        const int s = c->entry_slot[id];
        c->entry_state[id] = EC_EMPTY;
        c->entry_slot[id] = -1;
        if (s >= 0) c->slot_entry[s] = -1;
    }
    pthread_mutex_unlock(&c->mu);
    if (jobs) {
        for (size_t j = 0; j < n_jobs; j++) free(jobs[j].dst);
        free(jobs);
    }
    free(miss_ids);
    free(offs);
    return rc_total;
}

const void *nn_ecache_get(nn_ecache_t *c, uint32_t id, char *err, size_t errsz) {
    void *p;
    if (errsz) err[0] = '\0';
    pthread_mutex_lock(&c->mu);
    if (id >= c->n_entries || c->entry_state[id] != EC_RESIDENT ||
        c->entry_slot[id] < 0) {
        snprintf(err, errsz, "ecache: entry %u not resident "
                 "(call nn_ecache_prefetch_batch first)", id);
        pthread_mutex_unlock(&c->mu);
        return NULL;
    }
    p = c->arena + (size_t)c->entry_slot[id] * c->slot_size;
    pthread_mutex_unlock(&c->mu);
    return p;
}
