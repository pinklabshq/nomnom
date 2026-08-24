#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>

#include "ring.h"

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static size_t ring_page(void) {
    const long pg = sysconf(_SC_PAGESIZE);
    return pg > 0 ? (size_t)pg : 4096;
}

/* ---- prefetch worker ----------------------------------------------------- */

static void *worker_main(void *arg) {
    nn_ring_t *r = arg;
    for (;;) {
        pthread_mutex_lock(&r->mu);
        while (!r->job_pending && !r->shutdown)
            pthread_cond_wait(&r->cv_submit, &r->mu);
        if (r->shutdown && !r->job_pending) {
            pthread_mutex_unlock(&r->mu);
            break;
        }
        pthread_mutex_unlock(&r->mu);

        /* move the bytes OUTSIDE the lock: the point is overlapping */
        {
            const double t0 = now_s();
            int rc;
            char jerr[256] = "";
            /*
             * Design note: the prefetch queue is one deep. The job's bytes
             * land in bufs[1 % n_slots] when n_slots > 1 so the consumer's
             * current slot is never clobbered mid-read. With n_slots == 1
             * prefetch degenerates to synchronous behavior.
             */
            const int dst_slot = r->n_slots > 1 ? 1 : 0;
            rc = r->io->pread(r->io, r->bufs[dst_slot], r->job.off,
                              (size_t)r->job.len, jerr, sizeof jerr);
            pthread_mutex_lock(&r->mu);
            r->io_s += now_s() - t0;
            r->job_err = rc;
            snprintf(r->job_errbuf, sizeof r->job_errbuf, "%s", jerr);
            if (rc == 0) {
                r->slot_off[dst_slot] = r->job.off;
                r->slot_len[dst_slot] = (size_t)r->job.len;
                r->slot_state[dst_slot] = SLOT_READY;
            }
            r->job_pending = 0;
            pthread_cond_broadcast(&r->cv_done);
            pthread_mutex_unlock(&r->mu);
        }
    }
    return NULL;
}

int nn_ring_init(nn_ring_t *r, nn_io_t *io, int n_slots, size_t slot_size,
                 char *err, size_t errsz) {
    const size_t page = ring_page();
    int i, rc;

    if (errsz) err[0] = '\0';
    memset(r, 0, sizeof *r);
    if (!io || n_slots < 1 || n_slots > 64 || slot_size == 0) {
        snprintf(err, errsz, "ring: bad args (slots=%d slot=%zu)", n_slots, slot_size);
        return -1;
    }
    r->io        = io;
    r->n_slots   = n_slots;
    r->slot_size = ((slot_size + page - 1) / page) * page;
    r->last_off  = UINT64_MAX;

    r->bufs       = calloc((size_t)n_slots, sizeof *r->bufs);
    r->slot_off   = calloc((size_t)n_slots, sizeof *r->slot_off);
    r->slot_len   = calloc((size_t)n_slots, sizeof *r->slot_len);
    r->slot_state = calloc((size_t)n_slots, sizeof *r->slot_state);
    if (!r->bufs || !r->slot_off || !r->slot_len || !r->slot_state) {
        snprintf(err, errsz, "ring: oom");
        goto fail;
    }
    for (i = 0; i < n_slots; i++) {
        r->bufs[i] = malloc(r->slot_size);
        if (!r->bufs[i]) { snprintf(err, errsz, "ring: oom slots"); goto fail; }
        r->slot_state[i] = SLOT_EMPTY;
    }

    if (n_slots > 1) {
        pthread_mutex_init(&r->mu, NULL);
        pthread_cond_init(&r->cv_submit, NULL);
        pthread_cond_init(&r->cv_done, NULL);
        r->shutdown = 0;
        rc = pthread_create(&r->worker, NULL, worker_main, r);
        if (rc != 0) {
            snprintf(err, errsz, "ring: pthread_create: %s", strerror(rc));
            goto fail;
        }
    }
    return 0;
fail:
    for (i = 0; i < n_slots; i++) free(r->bufs ? r->bufs[i] : NULL);
    free(r->bufs); free(r->slot_off); free(r->slot_len); free(r->slot_state);
    memset(r, 0, sizeof *r);
    return -1;
}

void nn_ring_free(nn_ring_t *r) {
    int i;
    if (!r || !r->bufs) return;
    if (r->n_slots > 1) {
        pthread_mutex_lock(&r->mu);
        r->shutdown = 1;
        pthread_cond_broadcast(&r->cv_submit);
        pthread_mutex_unlock(&r->mu);
        pthread_join(r->worker, NULL);
        pthread_mutex_destroy(&r->mu);
        pthread_cond_destroy(&r->cv_submit);
        pthread_cond_destroy(&r->cv_done);
    }
    for (i = 0; i < r->n_slots; i++) free(r->bufs[i]);
    free(r->bufs);
    free(r->slot_off);
    free(r->slot_len);
    free(r->slot_state);
    memset(r, 0, sizeof *r);
}

static const void *ring_fetch_sync(nn_ring_t *r, uint64_t off, size_t len,
                                   char *err, size_t errsz) {
    const double t0 = now_s();
    int slot;
    /* find a READY or EMPTY slot to fill synchronously */
    for (slot = 0; slot < r->n_slots; slot++)
        if (r->slot_state[slot] == SLOT_READY &&
            r->slot_off[slot] == off && r->slot_len[slot] == len)
            break;
    if (slot < r->n_slots) {
        r->wait_s += now_s() - t0;
        return r->bufs[slot];                    /* already resident */
    }
    slot = 0;
    if (len > r->slot_size) {
        snprintf(err, errsz, "ring: span %zu exceeds slot %zu", len, r->slot_size);
        return NULL;
    }
    {
        char ioerr[256] = "";
        int rc;
        const double t1 = now_s();
        r->slot_state[slot] = SLOT_INFLIGHT;
        rc = r->io->pread(r->io, r->bufs[slot], off, len, ioerr, sizeof ioerr);
        /* sync path: consumer blocked time == mover time, by definition */
        {
            const double elapsed = now_s() - t1;
            r->wait_s += elapsed;
            r->io_s += elapsed;
        }
        if (rc != 0) {
            snprintf(err, errsz, "ring: sync fetch: %s", ioerr[0] ? ioerr : "io error");
            return NULL;
        }
        r->slot_off[slot] = off;
        r->slot_len[slot] = len;
        r->slot_state[slot] = SLOT_READY;
        return r->bufs[slot];
    }
}

const void *nn_ring_get(nn_ring_t *r, uint64_t off, size_t len,
                        char *err, size_t errsz) {
    if (errsz) err[0] = '\0';
    if (len > r->slot_size) {
        snprintf(err, errsz, "ring: span %zu exceeds slot %zu", len, r->slot_size);
        return NULL;
    }
    if (r->n_slots > 1) {
        /* consume the prefetched job when it matches this exact span */
        pthread_mutex_lock(&r->mu);
        if (r->job_pending && r->job.off == off && r->job.len == len) {
            const double t0 = now_s();
            while (r->job_pending)
                pthread_cond_wait(&r->cv_done, &r->mu);
            r->wait_s += now_s() - t0;
            if (r->job_err != 0) {
                snprintf(err, errsz, "ring: prefetch failed: %s", r->job_errbuf);
                pthread_mutex_unlock(&r->mu);
                return NULL;
            }
            pthread_mutex_unlock(&r->mu);
            return r->bufs[r->n_slots > 1 ? 1 : 0];
        }
        /* is the span already resident in some slot? */
        {
            int slot;
            for (slot = 0; slot < r->n_slots; slot++)
                if (r->slot_state[slot] == SLOT_READY &&
                    r->slot_off[slot] == off && r->slot_len[slot] == len) {
                    pthread_mutex_unlock(&r->mu);
                    return r->bufs[slot];
                }
        }
        /* drop any stale queued job and fetch synchronously */
        if (r->job_pending) {
            const double t0 = now_s();
            while (r->job_pending)
                pthread_cond_wait(&r->cv_done, &r->mu);
            r->wait_s += now_s() - t0;
        }
        pthread_mutex_unlock(&r->mu);
        return ring_fetch_sync(r, off, len, err, errsz);
    }
    return ring_fetch_sync(r, off, len, err, errsz);
}

int nn_ring_prefetch(nn_ring_t *r, uint64_t off, size_t len, char *err, size_t errsz) {
    if (errsz) err[0] = '\0';
    if (r->n_slots <= 1) return 0;               /* nothing to overlap with */
    if (len > r->slot_size) {
        snprintf(err, errsz, "ring: prefetch span %zu exceeds slot %zu", len, r->slot_size);
        return -1;
    }
    pthread_mutex_lock(&r->mu);
    if (r->job_pending) {
        /* wait for previous job before replacing it - keeps queue depth honest */
        const double t0 = now_s();
        while (r->job_pending)
            pthread_cond_wait(&r->cv_done, &r->mu);
        r->wait_s += now_s() - t0;
    }
    r->job.off = off;
    r->job.len = len;
    r->job_pending = 1;
    r->job_err = 0;
    pthread_cond_broadcast(&r->cv_submit);
    pthread_mutex_unlock(&r->mu);
    return 0;
}

/* ---- planner -------------------------------------------------------------- */

int nn_ring_plan(uint64_t budget, uint64_t max_unpinned_run,
                 uint64_t min_slot, int n_slots,
                 size_t *out_slot_size, uint64_t *out_max_pinned_bytes,
                 char *err, size_t errsz) {
    uint64_t slot_size;
    if (errsz) err[0] = '\0';
    if (budget == 0 || max_unpinned_run == 0 || min_slot == 0 ||
        budget <= max_unpinned_run) {
        snprintf(err, errsz,
                 "memory plan REFUSES TO START:\n"
                 "  budget %llu bytes cannot hold even one %llu-byte slot\n"
                 "  options: raise the budget above %llu bytes,\n"
                 "           or pin more of the trunk so unpinned runs shrink\n"
                 "           (see AGENTS.md M2: plans are forecasts; RSS is truth)",
                 (unsigned long long)budget,
                 (unsigned long long)(max_unpinned_run > min_slot ? max_unpinned_run : min_slot),
                 (unsigned long long)(max_unpinned_run + min_slot + 4096));
        return -1;
    }
    /* Slot must hold the biggest unpinned run; whatever budget remains is
     * the ceiling for the pinned prefix. The caller then walks layers into
     * that ceiling greedily. With slot_size fixed by max_unpinned_run this
     * resolves in one step - stated plainly instead of dressed as iteration.
     */
    slot_size = max_unpinned_run > min_slot ? max_unpinned_run : min_slot;
    {
        const uint64_t cap = budget - (uint64_t)n_slots * slot_size;
        *out_slot_size = (size_t)slot_size;
        *out_max_pinned_bytes = cap;
    }
    return 0;
}
