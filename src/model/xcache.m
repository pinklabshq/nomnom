#include "model/xcache.h"

#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "nomnom/nomnom.h"

#define XC_SEG_BYTES (256ull << 20)
#define XC_READS 8
#define XC_FORMATS 2

static int fail(int rc, char *err, size_t errlen, const char *fmt, ...) __attribute__((format(printf, 4, 5)));
static int fail(int rc, char *err, size_t errlen, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
    return rc;
}

static uint64_t align16(uint64_t x) { return (x + 15) & ~15ull; }

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static void fmt_free(nn_xcache_fmt_t *f) {
    for (int i = 0; f->seg && i < f->nseg; i++) f->seg[i] = nil;
    free(f->seg);
    free(f->slot_seg);
    free(f->slot_off);
    free(f->free_next);
    free(f->lru_prev);
    free(f->lru_next);
    free(f->owner_layer);
    free(f->owner_expert);
    free(f->pinned);
    memset(f, 0, sizeof *f);
    f->free_head = f->lru_head = f->lru_tail = -1;
}

void nn_xcache_free(nn_xcache_t *c, nn_gpu_t *g) {
    if (!c) return;
    if (c->residency && g) nn_gpu_residency_free(g, c->residency);
    c->residency = nil;
    for (int f = 0; f < XC_FORMATS; f++) fmt_free(&c->fmt[f]);
    for (int i = 0; i < HF_MAX_SHARDS; i++)
        if (c->fd[i] >= 0) close(c->fd[i]);
    free(c->slot_of);
    pthread_mutex_destroy(&c->st_lock);
    free(c);
}

static uint64_t bytes_for_slots(uint64_t slots, uint64_t slot_bytes) {
    const uint64_t per = XC_SEG_BYTES / slot_bytes;
    const uint64_t full = slots / per, rem = slots % per;
    return full * XC_SEG_BYTES + (rem ? rem * slot_bytes : 0);
}

static uint64_t normalize_bytes(uint64_t bytes, uint64_t slot_bytes) {
    const uint64_t full = bytes / XC_SEG_BYTES, rem = bytes % XC_SEG_BYTES;
    return full * XC_SEG_BYTES + (rem / slot_bytes) * slot_bytes;
}

static uint64_t slots_in_bytes(uint64_t bytes, uint64_t slot_bytes) {
    const uint64_t full = bytes / XC_SEG_BYTES, rem = bytes % XC_SEG_BYTES;
    return full * (XC_SEG_BYTES / slot_bytes) + rem / slot_bytes;
}

static uint64_t proportional_bytes(uint64_t bytes, uint64_t weight, uint64_t weight_sum) {
    return (uint64_t)(((__uint128_t)bytes * weight) / weight_sum);
}

static int scan_formats(nn_xcache_t *c, uint64_t *weight, uint64_t *min_bytes, char *err, size_t errlen) {
    const nn_weights_t *w = c->w;
    memset(weight, 0, XC_FORMATS * sizeof *weight);
    memset(min_bytes, 0, XC_FORMATS * sizeof *min_bytes);
    for (int l = 0; l < NN_LAYERS; l++) {
        const nn_layer_wt_t *L = &w->layer[l];
        if (L->xresident) continue;
        if (L->xfmt != NN_QFMT_NVFP4 && L->xfmt != NN_QFMT_MXFP8)
            return fail(NN_E_UNSUPPORTED, err, errlen, "layer %d expert format %d has no pool", l, L->xfmt);
        nn_xcache_fmt_t *f = &c->fmt[L->xfmt];
        if (!f->present) {
            uint64_t at = 0, payload = 0;
            for (int p = 0; p < NN_XPARTS; p++) {
                const uint64_t raw = L->xsrc[p].raw;
                if (!raw || raw > UINT32_MAX)
                    return fail(NN_E_UNSUPPORTED, err, errlen, "layer %d expert part %d is empty or too large", l, p);
                f->raw[p] = raw;
                f->part_off[p] = at;
                at += align16(raw);
                payload += raw;
            }
            if (at > XC_SEG_BYTES)
                return fail(NN_E_UNSUPPORTED, err, errlen, "expert slot of %llu bytes exceeds one segment",
                            (unsigned long long)at);
            f->payload = payload;
            f->slot_bytes = at;
            f->present = 1;
        } else {
            for (int p = 0; p < NN_XPARTS; p++)
                if (L->xsrc[p].raw != f->raw[p])
                    return fail(NN_E_UNSUPPORTED, err, errlen, "layers of format %d have different expert part sizes",
                                L->xfmt);
        }
        const uint64_t one = f->payload * (uint64_t)c->E;
        if (weight[L->xfmt] > UINT64_MAX - one)
            return fail(NN_E_UNSUPPORTED, err, errlen, "expert byte count overflows");
        weight[L->xfmt] += one;
    }
    for (int q = 0; q < XC_FORMATS; q++)
        if (c->fmt[q].present) min_bytes[q] = bytes_for_slots((uint64_t)c->E, c->fmt[q].slot_bytes);
    return NN_OK;
}

uint64_t nn_xcache_floor_bytes(const nn_weights_t *w) {
    uint64_t slot[XC_FORMATS] = {0}, total = 0;
    for (int l = 0; l < NN_LAYERS; l++) {
        const nn_layer_wt_t *L = &w->layer[l];
        if (L->xresident || (L->xfmt != NN_QFMT_NVFP4 && L->xfmt != NN_QFMT_MXFP8) || slot[L->xfmt]) continue;
        for (int p = 0; p < NN_XPARTS; p++) slot[L->xfmt] += align16(L->xsrc[p].raw);
    }
    for (int q = 0; q < XC_FORMATS; q++)
        if (slot[q]) total += bytes_for_slots((uint64_t)w->dm.E, slot[q]);
    return total;
}

static int split_budget(
    nn_xcache_t *c, uint64_t bytes, const uint64_t *weight, const uint64_t *min_bytes, char *err, size_t errlen) {
    uint64_t min_sum = 0, weight_sum = 0;
    for (int q = 0; q < XC_FORMATS; q++) {
        if (min_bytes[q] > UINT64_MAX - min_sum)
            return fail(NN_E_UNSUPPORTED, err, errlen, "expert pool size overflows");
        min_sum += min_bytes[q];
        weight_sum += weight[q];
    }
    if (!weight_sum) return NN_OK;
    if (bytes < min_sum)
        return fail(NN_E_UNSUPPORTED, err, errlen,
                    "expert pool of %llu bytes cannot hold %d slots of each format (%llu needed)",
                    (unsigned long long)bytes, c->E, (unsigned long long)min_sum);
    uint64_t share[XC_FORMATS] = {0};
    const int q0 = c->fmt[0].present ? 0 : 1;
    if (!c->fmt[1 - q0].present) {
        share[q0] = bytes;
    } else {
        const int q1 = 1 - q0;
        for (int q = 0; q < XC_FORMATS; q++) share[q] = proportional_bytes(bytes, weight[q], weight_sum);
        const int low0 = share[q0] < min_bytes[q0], low1 = share[q1] < min_bytes[q1];
        if (low0 && low1) {
            const uint64_t extra = bytes - min_sum;
            for (int q = 0; q < XC_FORMATS; q++)
                share[q] = min_bytes[q] + proportional_bytes(extra, weight[q], weight_sum);
        } else if (low0) {
            share[q0] = min_bytes[q0];
            share[q1] = bytes - min_bytes[q0];
        } else if (low1) {
            share[q1] = min_bytes[q1];
            share[q0] = bytes - min_bytes[q1];
        }
    }
    for (int q = 0; q < XC_FORMATS; q++) {
        nn_xcache_fmt_t *f = &c->fmt[q];
        if (!f->present) continue;
        share[q] = normalize_bytes(share[q], f->slot_bytes);
        uint64_t slots = slots_in_bytes(share[q], f->slot_bytes);
        if (slots < (uint64_t)c->E)
            return fail(NN_E_UNSUPPORTED, err, errlen, "expert pool format %d lost its minimum to rounding", q);
        if (slots > INT16_MAX)
            return fail(NN_E_UNSUPPORTED, err, errlen, "expert pool format %d exceeds %d slots", q, INT16_MAX);
        f->slots = (int)slots;
    }
    return NN_OK;
}

static int fmt_alloc(nn_xcache_fmt_t *f,
                     nn_gpu_t *g,
                     NSMutableArray<id<MTLBuffer>> *all,
                     uint64_t *pool_bytes,
                     char *err,
                     size_t errlen) {
    const uint64_t slot = f->slot_bytes;
    const int per = (int)(XC_SEG_BYTES / slot);
    const int full = f->slots / per, rem = f->slots % per;
    f->nseg = full + (rem != 0);
    f->seg = (__strong id<MTLBuffer> *)calloc((size_t)f->nseg, sizeof(id<MTLBuffer>));
    f->slot_seg = calloc((size_t)f->slots, sizeof *f->slot_seg);
    f->slot_off = calloc((size_t)f->slots, sizeof *f->slot_off);
    f->free_next = calloc((size_t)f->slots, sizeof *f->free_next);
    f->lru_prev = calloc((size_t)f->slots, sizeof *f->lru_prev);
    f->lru_next = calloc((size_t)f->slots, sizeof *f->lru_next);
    f->owner_layer = calloc((size_t)f->slots, sizeof *f->owner_layer);
    f->owner_expert = calloc((size_t)f->slots, sizeof *f->owner_expert);
    f->pinned = calloc((size_t)f->slots, sizeof *f->pinned);
    if (!f->seg || !f->slot_seg || !f->slot_off || !f->free_next || !f->lru_prev || !f->lru_next || !f->owner_layer ||
        !f->owner_expert || !f->pinned)
        return fail(NN_E_IO, err, errlen, "out of memory");
    f->free_head = 0;
    f->lru_head = f->lru_tail = -1;
    int at = 0;
    for (int i = 0; i < f->nseg; i++) {
        const int ns = i < full ? per : rem;
        const uint64_t len = i < full ? XC_SEG_BYTES : (uint64_t)ns * slot;
        f->seg[i] = nn_gpu_alloc(g, (size_t)len, 0);
        if (!f->seg[i])
            return fail(NN_E_GPU, err, errlen, "expert pool segment allocation of %llu bytes failed",
                        (unsigned long long)len);
        [all addObject:f->seg[i]];
        *pool_bytes += len;
        for (int j = 0; j < ns; j++, at++) {
            f->slot_seg[at] = i;
            f->slot_off[at] = (uint64_t)j * slot;
        }
    }
    for (int i = 0; i < f->slots; i++) {
        f->free_next[i] = i + 1 < f->slots ? i + 1 : -1;
        f->lru_prev[i] = f->lru_next[i] = -1;
        f->owner_layer[i] = f->owner_expert[i] = -1;
    }
    return NN_OK;
}

static int open_shards(nn_xcache_t *c, char *err, size_t errlen) {
    const hf_model_t *hf = c->w->hf;
    for (int i = 0; i < hf->n_shards; i++) {
        const char *path = hf->shards[i].path;
        if (!path) return fail(NN_E_IO, err, errlen, "shard %d has no file path", i);
        const int fd = open(path, O_RDONLY);
        if (fd < 0) return fail(NN_E_IO, err, errlen, "%s: %s", path, strerror(errno));
        if (fcntl(fd, F_NOCACHE, 1) != 0) {
            const int e = errno;
            close(fd);
            return fail(NN_E_IO, err, errlen, "%s: F_NOCACHE: %s", path, strerror(e));
        }
        c->fd[i] = fd;
    }
    return NN_OK;
}

int nn_xcache_new(nn_xcache_t **out, nn_weights_t *w, nn_gpu_t *g, uint64_t bytes, char *err, size_t errlen) {
    *out = NULL;
    if (!w || !g || !w->xtab) return fail(NN_E_ARG, err, errlen, "xcache needs loaded weights and a GPU");
    nn_xcache_t *c = calloc(1, sizeof *c);
    if (!c) return fail(NN_E_IO, err, errlen, "out of memory");
    c->w = w;
    pthread_mutex_init(&c->st_lock, NULL);
    c->E = (int)w->dm.E;
    for (int i = 0; i < HF_MAX_SHARDS; i++) c->fd[i] = -1;
    for (int q = 0; q < XC_FORMATS; q++) c->fmt[q].free_head = c->fmt[q].lru_head = c->fmt[q].lru_tail = -1;
    int rc = NN_OK;
    uint64_t weight[XC_FORMATS], min_bytes[XC_FORMATS];
    if ((rc = scan_formats(c, weight, min_bytes, err, errlen)) != NN_OK ||
        (rc = split_budget(c, bytes, weight, min_bytes, err, errlen)) != NN_OK)
        goto done;
    c->slot_of = malloc((size_t)NN_LAYERS * (size_t)c->E * sizeof *c->slot_of);
    if (!c->slot_of) {
        rc = fail(NN_E_IO, err, errlen, "out of memory");
        goto done;
    }
    for (int i = 0; i < NN_LAYERS * c->E; i++) c->slot_of[i] = -1;
    if ((rc = open_shards(c, err, errlen)) != NN_OK) goto done;
    {
        NSMutableArray<id<MTLBuffer>> *all = [NSMutableArray new];
        uint64_t pool_bytes = 0;
        for (int q = 0; rc == NN_OK && q < XC_FORMATS; q++)
            if (c->fmt[q].present) rc = fmt_alloc(&c->fmt[q], g, all, &pool_bytes, err, errlen);
        if (rc == NN_OK && all.count) {
            c->residency = nn_gpu_residency_new(g, all, err, errlen);
            if (!c->residency) rc = NN_E_GPU;
        }
        pthread_mutex_lock(&c->st_lock);
        c->st.pool_bytes = pool_bytes;
        pthread_mutex_unlock(&c->st_lock);
    }
    pthread_mutex_lock(&c->st_lock);
    for (int q = 0; q < XC_FORMATS; q++) c->st.slots[q] = c->fmt[q].slots;
    pthread_mutex_unlock(&c->st_lock);

done:
    if (rc != NN_OK) nn_xcache_free(c, g);
    else *out = c;
    return rc;
}

static void lru_remove(nn_xcache_fmt_t *f, int s) {
    const int p = f->lru_prev[s], n = f->lru_next[s];
    if (p >= 0) f->lru_next[p] = n;
    else f->lru_head = n;
    if (n >= 0) f->lru_prev[n] = p;
    else f->lru_tail = p;
    f->lru_prev[s] = f->lru_next[s] = -1;
}

static void lru_front(nn_xcache_fmt_t *f, int s) {
    f->lru_prev[s] = -1;
    f->lru_next[s] = f->lru_head;
    if (f->lru_head >= 0) f->lru_prev[f->lru_head] = s;
    else f->lru_tail = s;
    f->lru_head = s;
}

static void lru_touch(nn_xcache_fmt_t *f, int s) {
    if (f->lru_head == s) return;
    lru_remove(f, s);
    lru_front(f, s);
}

static int slot_take(nn_xcache_t *c, nn_xcache_fmt_t *f) {
    int s = -1;
    if (f->free_head >= 0) {
        s = f->free_head;
        f->free_head = f->free_next[s];
        f->free_next[s] = -1;
    } else {
        for (s = f->lru_tail; s >= 0 && f->pinned[s]; s = f->lru_prev[s]) {}
        if (s < 0) return -1;
        const int ol = f->owner_layer[s], oe = f->owner_expert[s];
        if (ol >= 0) c->slot_of[ol * c->E + oe] = -1;
        lru_remove(f, s);
    }
    f->owner_layer[s] = f->owner_expert[s] = -1;
    return s;
}

static void slot_release(nn_xcache_fmt_t *f, int s) {
    f->owner_layer[s] = f->owner_expert[s] = -1;
    f->pinned[s] = 0;
    f->free_next[s] = f->free_head;
    f->free_head = s;
}

typedef struct {
    int fd, layer, expert, part;
    uint64_t off, len, got;
    int error;
    uint8_t *dst;
} xc_read_t;

static void read_one(xc_read_t *r) {
    while (r->got < r->len) {
        const ssize_t n = pread(r->fd, r->dst + r->got, (size_t)(r->len - r->got), (off_t)(r->off + r->got));
        if (n > 0) {
            r->got += (uint64_t)n;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            r->error = n < 0 ? errno : EIO;
            return;
        }
    }
}

int nn_xcache_grant(nn_xcache_t *c, int layer, const int32_t *ids, int n, char *err, size_t errlen) {
    if (!c || layer < 0 || layer >= NN_LAYERS || n < 0 || n > c->E || (n && !ids))
        return fail(NN_E_ARG, err, errlen, "bad expert grant");
    nn_weights_t *w = c->w;
    nn_xcache_fmt_t *f = &c->fmt[w->layer[layer].xfmt];
    uint8_t want[NN_ROUTER_MAX_E] = {0}, was_hit[NN_ROUTER_MAX_E] = {0};
    int32_t uid[NN_ROUTER_MAX_E], uslot[NN_ROUTER_MAX_E], miss[NN_ROUTER_MAX_E];
    int nuniq = 0, nhit = 0, nmiss = 0;
    for (int i = 0; i < n; i++) {
        const int32_t e = ids[i];
        if (e < 0 || e >= c->E) return fail(NN_E_ARG, err, errlen, "expert id %d is outside [0, %d)", e, c->E);
        if (want[e]) continue;
        want[e] = 1;
        int s = c->slot_of[layer * c->E + e];
        if (s >= 0 && (s >= f->slots || f->owner_layer[s] != layer || f->owner_expert[s] != e)) {
            c->slot_of[layer * c->E + e] = -1;
            s = -1;
        }
        uid[nuniq] = e;
        uslot[nuniq] = s;
        was_hit[nuniq] = s >= 0;
        nhit += s >= 0;
        nuniq++;
    }
    for (int u = 0; u < nuniq; u++)
        if (was_hit[u]) f->pinned[uslot[u]] = 1;

    int rc = NN_OK;
    xc_read_t *reads = NULL;
    for (int u = 0; u < nuniq; u++)
        if (uslot[u] < 0) {
            const int s = slot_take(c, f);
            if (s < 0) {
                rc = fail(NN_E_UNSUPPORTED, err, errlen, "expert pool has no unpinned slot of format %d",
                          w->layer[layer].xfmt);
                goto fail_alloc;
            }
            f->pinned[s] = 1;
            uslot[u] = s;
            miss[nmiss++] = u;
        }

    if (nmiss) {
        reads = calloc((size_t)nmiss * NN_XPARTS, sizeof *reads);
        if (!reads) {
            rc = fail(NN_E_IO, err, errlen, "out of memory");
            goto fail_alloc;
        }
        int nr = 0;
        for (int mi = 0; mi < nmiss; mi++) {
            const int u = miss[mi], e = uid[u], s = uslot[u];
            uint8_t *base = (uint8_t *)f->seg[f->slot_seg[s]].contents + f->slot_off[s];
            for (int p = 0; p < NN_XPARTS; p++) {
                const nn_xsrc_t *src = &w->layer[layer].xsrc[p];
                const uint64_t off = src->off + (uint64_t)e * src->raw;
                if (src->shard < 0 || src->shard >= w->hf->n_shards || c->fd[src->shard] < 0 || off > INT64_MAX) {
                    rc = fail(NN_E_FORMAT, err, errlen, "layer %d expert %d part %d lies outside its shard", layer, e,
                              p);
                    goto fail_reads;
                }
                reads[nr++] = (xc_read_t){
                    .fd = c->fd[src->shard],
                    .layer = layer,
                    .expert = e,
                    .part = p,
                    .off = off,
                    .len = src->raw,
                    .dst = base + f->part_off[p],
                };
            }
        }
        const double t0 = now_s();
        dispatch_semaphore_t sem = dispatch_semaphore_create(XC_READS);
        dispatch_apply((size_t)nr, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            read_one(&reads[i]);
            dispatch_semaphore_signal(sem);
        });
        const double read_s = now_s() - t0;
        static const char *const part_name[NN_XPARTS] = {"w13", "w13_scale", "w2", "w2_scale"};
        for (int i = 0; i < nr; i++)
            if (reads[i].error || reads[i].got != reads[i].len) {
                rc = fail(NN_E_IO, err, errlen, "layer %d expert %d %s: read %llu of %llu bytes%s%s", reads[i].layer,
                          reads[i].expert, part_name[reads[i].part], (unsigned long long)reads[i].got,
                          (unsigned long long)reads[i].len, reads[i].error ? ": " : "",
                          reads[i].error ? strerror(reads[i].error) : "");
                goto fail_reads;
            }
        pthread_mutex_lock(&c->st_lock);
        c->st.read_s += read_s;
        c->st.bytes_read += (uint64_t)nmiss * f->payload;
        pthread_mutex_unlock(&c->st_lock);
    }

    for (int mi = 0; mi < nmiss; mi++) {
        const int u = miss[mi], e = uid[u], s = uslot[u];
        f->owner_layer[s] = (int16_t)layer;
        f->owner_expert[s] = (int16_t)e;
        c->slot_of[layer * c->E + e] = (int16_t)s;
    }
    uint64_t *tab = (uint64_t *)w->xtab.contents + (uint64_t)layer * NN_XPARTS * (uint64_t)c->E;
    for (int u = 0; u < nuniq; u++) {
        const int e = uid[u], s = uslot[u];
        const uint64_t base = f->seg[f->slot_seg[s]].gpuAddress + f->slot_off[s];
        for (int p = 0; p < NN_XPARTS; p++) tab[p * c->E + e] = base + f->part_off[p];
        if (was_hit[u]) lru_touch(f, s);
        else lru_front(f, s);
        f->pinned[s] = 0;
    }
    pthread_mutex_lock(&c->st_lock);
    c->st.grants++;
    c->st.hits += (uint64_t)nhit;
    c->st.misses += (uint64_t)nmiss;
    pthread_mutex_unlock(&c->st_lock);
    free(reads);
    return NN_OK;

fail_reads:
    free(reads);
fail_alloc:
    for (int mi = 0; mi < nmiss; mi++) slot_release(f, uslot[miss[mi]]);
    for (int u = 0; u < nuniq; u++)
        if (was_hit[u]) f->pinned[uslot[u]] = 0;
    return rc;
}

void nn_xcache_stats(nn_xcache_t *c, nn_xcache_stats_t *out) {
    if (!c || !out) return;
    pthread_mutex_lock(&c->st_lock);
    *out = c->st;
    pthread_mutex_unlock(&c->st_lock);
}
