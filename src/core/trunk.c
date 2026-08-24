#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>

#include "nomnom/nomnom.h"
#include "trunk.h"

#define TRUNK_MAGIC "NNOMTRNK"

static uint32_t le32(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}
static uint64_t le64(const unsigned char *p) {
    return (uint64_t)le32(p) | ((uint64_t)le32(p + 4) << 32);
}

int nn_trunk_open(nn_trunk_t *t, const char *path, char *err, size_t errsz) {
    unsigned char hdr[32];
    struct stat sb;
    uint64_t need;
    ssize_t got;
    size_t k;

    if (errsz) err[0] = '\0';
    memset(t, 0, sizeof *t);
    t->fd = open(path, O_RDONLY);
    if (t->fd < 0) {
        snprintf(err, errsz, "trunk: open '%s': %s", path, strerror(errno));
        return -1;
    }
    if (fstat(t->fd, &sb) != 0 || sb.st_size < (off_t)sizeof hdr) {
        snprintf(err, errsz, "trunk: '%s' too small for header", path);
        close(t->fd);
        t->fd = -1;
        return -1;
    }
    t->file_size = (uint64_t)sb.st_size;
    got = pread(t->fd, hdr, sizeof hdr, 0);
    if (got != (ssize_t)sizeof hdr) {
        snprintf(err, errsz, "trunk: short header read");
        close(t->fd);
        t->fd = -1;
        return -1;
    }
    if (memcmp(hdr, TRUNK_MAGIC, 8) != 0) {
        snprintf(err, errsz, "trunk: '%s' bad magic (not NNOMTRNK)", path);
        close(t->fd);
        t->fd = -1;
        return -1;
    }
    {
        const uint32_t version = le32(hdr + 8);
        if (version != 1) {
            snprintf(err, errsz, "trunk: unsupported version %u", version);
            close(t->fd);
            t->fd = -1;
            return -1;
        }
        t->page       = le32(hdr + 12);
        t->n_runs     = le32(hdr + 16);
        t->data_start = le64(hdr + 24);
    }
    if (t->page == 0 || (t->page & (t->page - 1)) != 0) {
        snprintf(err, errsz, "trunk: page %u not a power of two", t->page);
        close(t->fd); t->fd = -1;
        return -1;
    }
    if (t->n_runs == 0 || t->n_runs > (1u << 24)) {
        snprintf(err, errsz, "trunk: implausible run count %u", t->n_runs);
        close(t->fd); t->fd = -1;
        return -1;
    }
    need = 32u + (uint64_t)t->n_runs * 32ull; /* table right after header */
    if (need > t->data_start || t->data_start > t->file_size) {
        snprintf(err, errsz, "trunk: table (%llu bytes) overruns data_start %llu",
                 (unsigned long long)need, (unsigned long long)t->data_start);
        close(t->fd); t->fd = -1;
        return -1;
    }

    t->runs = calloc(t->n_runs, sizeof(nn_run_t));
    if (!t->runs) {
        snprintf(err, errsz, "oom reading run table");
        close(t->fd); t->fd = -1;
        return -1;
    }
    for (k = 0; k < t->n_runs; k++) {
        unsigned char e[32];
        if (pread(t->fd, e, sizeof e, (off_t)(32u + (uint64_t)k * 32)) != (ssize_t)sizeof e) {
            snprintf(err, errsz, "trunk: short run-table read at %zu", k);
            free(t->runs);
            t->runs = NULL;
            close(t->fd); t->fd = -1;
            return -1;
        }
        t->runs[k].layer = (int32_t)le32(e);
        t->runs[k].off   = le64(e + 8);
        t->runs[k].len   = le64(e + 16);
    }
    /* structural validation: sorted, aligned, within file */
    for (k = 0; k < t->n_runs; k++) {
        const nn_run_t *r = &t->runs[k];
        if (k > 0 && r->off <= t->runs[k - 1].off) {
            snprintf(err, errsz, "trunk: run %zu out of order", k);
            goto bad;
        }
        if (r->off % t->page != 0) {
            snprintf(err, errsz, "trunk: run %zu offset not page-aligned", k);
            goto bad;
        }
        if (r->off + r->len > t->file_size) {
            snprintf(err, errsz, "trunk: run %zu beyond EOF", k);
            goto bad;
        }
    }
    return 0;
bad:
    free(t->runs);
    t->runs = NULL;
    close(t->fd);
    t->fd = -1;
    return -1;
}

void nn_trunk_close(nn_trunk_t *t) {
    if (t->fd >= 0) close(t->fd);
    free(t->runs);
    memset(t, 0, sizeof *t);
}

uint64_t nn_trunk_max_unpinned(const nn_trunk_t *t, int32_t max_pinned_layer) {
    uint64_t mx = 0;
    uint32_t k;
    for (k = 0; k < t->n_runs; k++)
        if (t->runs[k].layer >= max_pinned_layer && t->runs[k].len > mx)
            mx = t->runs[k].len;
    return mx;
}

uint64_t nn_trunk_pinned_bytes(const nn_trunk_t *t, int32_t max_pinned_layer) {
    uint64_t total = 0;
    uint32_t k;
    for (k = 0; k < t->n_runs; k++)
        if (t->runs[k].layer < max_pinned_layer)
            total += t->runs[k].len;
    return total;
}
