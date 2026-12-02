#include "model/xhop.h"

#include <dispatch/dispatch.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "gpu/device.h"
#include "model/exec.h"
#include "nomnom/nomnom.h"

struct nn_xhop {
    nn_xcache_t *xc;
    nn_weights_t *w;
    id<MTLSharedEvent> ev;
    MTLSharedEventListener *listener;
    id<MTLBuffer> embed_stage;
    int32_t *embed_seq;
    size_t embed_row;
    _Atomic uint64_t n;
    _Atomic uint64_t service_ns;
    pthread_mutex_t lock;
    int err;
    char msg[512];
};

static void note(nn_xhop_t *h, int rc, const char *msg) {
    pthread_mutex_lock(&h->lock);
    if (!h->err) {
        h->err = rc;
        snprintf(h->msg, sizeof h->msg, "%s", msg ? msg : "expert cache service failed");
    }
    pthread_mutex_unlock(&h->lock);
}

int nn_xhop_new(nn_xhop_t **out, nn_xcache_t *xc, nn_gpu_t *g, char *err, size_t errlen) {
    *out = NULL;
    if (!xc || !g) {
        snprintf(err, errlen, "xcache hop service needs a pool and a GPU");
        return NN_E_ARG;
    }
    nn_xhop_t *h = calloc(1, sizeof *h);
    if (!h) {
        snprintf(err, errlen, "out of memory");
        return NN_E_IO;
    }
    h->xc = xc;
    h->w = xc->w;
    h->embed_row = (size_t)h->w->dm.D * 2;
    h->embed_stage = nn_gpu_alloc(g, (size_t)nn_xhop_embed_stage_bytes(&h->w->dm), 0);
    h->embed_seq = malloc((size_t)NN_CHUNK_MAX * sizeof *h->embed_seq);
    if (h->embed_seq)
        for (int i = 0; i < NN_CHUNK_MAX; i++) h->embed_seq[i] = i;
    pthread_mutex_init(&h->lock, NULL);
    h->ev = [g->dev newSharedEvent];
    dispatch_queue_t q = dispatch_queue_create("nomnom.xcache", DISPATCH_QUEUE_SERIAL);
    h->listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:q];
    if (!h->ev || !h->listener || !h->embed_stage || !h->embed_seq) {
        snprintf(err, errlen, "expert cache event or embedding stage creation failed");
        nn_xhop_free(h);
        return NN_E_GPU;
    }
    *out = h;
    return NN_OK;
}

void nn_xhop_free(nn_xhop_t *h) {
    if (!h) return;
    const uint64_t n = atomic_load(&h->n);
    if (h->ev && h->ev.signaledValue < 2 * n) h->ev.signaledValue = 2 * n;
    if (h->listener) dispatch_sync(h->listener.dispatchQueue, ^{});
    h->listener = nil;
    h->ev = nil;
    h->embed_stage = nil;
    free(h->embed_seq);
    pthread_mutex_destroy(&h->lock);
    free(h);
}

id<MTLComputeCommandEncoder> nn_xhop_encode(nn_xhop_t *h,
                                            id<MTLCommandBuffer> cb,
                                            id<MTLComputeCommandEncoder> e,
                                            int layer,
                                            const int32_t *ids,
                                            int rows,
                                            int cols) {
    [e endEncoding];
    const uint64_t n = atomic_fetch_add(&h->n, 1) + 1;
    const uint64_t signal = 2 * n - 1, wait = signal + 1;
    [cb encodeSignalEvent:h->ev value:signal];
    [cb encodeWaitForEvent:h->ev value:wait];
    nn_xcache_t *xc = h->xc;
    const int E = xc->E;
    [h->ev
        notifyListener:h->listener
               atValue:signal
                 block:^(id<MTLSharedEvent> ev, uint64_t value) {
                     (void)value;
                     /* after a failure the GPU may never have written these ids */
                     if (nn_xhop_error(h, NULL, 0)) {
                         if (ev.signaledValue < wait) ev.signaledValue = wait;
                         return;
                     }
                     struct timespec ts0;
                     clock_gettime(CLOCK_MONOTONIC, &ts0);
                     uint8_t seen[NN_ROUTER_MAX_E] = {0};
                     int32_t uniq[NN_ROUTER_MAX_E];
                     int nu = 0, bad = 0, bad_id = 0;
                     for (int r = 0; r < rows; r++)
                         for (int j = 0; j < cols; j++) {
                             const int32_t x = ids[(size_t)r * (size_t)cols + (size_t)j];
                             if (x < 0 || x >= E) {
                                 bad = 1;
                                 bad_id = x;
                                 continue;
                             }
                             if (!seen[x]) {
                                 seen[x] = 1;
                                 uniq[nu++] = x;
                             }
                         }
                     char msg[512];
                     if (bad) {
                         snprintf(msg, sizeof msg, "layer %d routed to expert %d, outside [0, %d)", layer, bad_id, E);
                         note(h, NN_E_IO, msg);
                     } else {
                         const int rc = nn_xcache_grant(xc, layer, uniq, nu, msg, sizeof msg);
                         if (rc != NN_OK) note(h, NN_E_IO, msg);
                     }
                     struct timespec ts1;
                     clock_gettime(CLOCK_MONOTONIC, &ts1);
                     const uint64_t ns = (uint64_t)(ts1.tv_sec - ts0.tv_sec) * 1000000000ull +
                                         (uint64_t)(ts1.tv_nsec - ts0.tv_nsec);
                     atomic_fetch_add(&h->service_ns, ns);
                     if (ev.signaledValue < wait) ev.signaledValue = wait;
                 }];
    return [cb computeCommandEncoder];
}

uint64_t nn_xhop_embed_stage_bytes(const nn_dims_t *dm) {
    return (uint64_t)(2 * NN_CHUNK_MAX + NN_XHOP_EMBED_SMALL) * (uint64_t)dm->D * 2;
}

size_t nn_xhop_embed_large_off(const nn_xhop_t *h, int slot) {
    return (size_t)(slot & 1) * (size_t)NN_CHUNK_MAX * h->embed_row;
}

size_t nn_xhop_embed_decode_off(const nn_xhop_t *h, int64_t pos) {
    return 2 * (size_t)NN_CHUNK_MAX * h->embed_row + (size_t)(pos % NN_XHOP_EMBED_SMALL) * h->embed_row;
}

nn_wt_t nn_xhop_embed_wt(const nn_xhop_t *h, size_t off, int rows) {
    return (nn_wt_t){.buf = h->embed_stage,
                     .sbuf = h->embed_stage,
                     .off = off,
                     .soff = off,
                     .fmt = NN_FMT_BF16,
                     .rows = rows,
                     .cols = h->w->dm.D};
}

const int32_t *nn_xhop_embed_seq(const nn_xhop_t *h) { return h->embed_seq; }

void nn_xhop_embed_copy(nn_xhop_t *h, const int32_t *ids, int n, size_t off) {
    const nn_embed_src_t es = h->w->embed_src;
    const uint8_t *src = h->w->hf->shards[es.shard].map + es.off;
    uint8_t *dst = (uint8_t *)h->embed_stage.contents + off;
    for (int i = 0; i < n; i++)
        memcpy(dst + (size_t)i * h->embed_row, src + (uint64_t)ids[i] * h->embed_row, h->embed_row);
}

id<MTLComputeCommandEncoder> nn_xhop_embed_encode(nn_xhop_t *h,
                                                  id<MTLCommandBuffer> cb,
                                                  id<MTLComputeCommandEncoder> e,
                                                  const int32_t *picked,
                                                  int32_t known,
                                                  size_t off) {
    [e endEncoding];
    const uint64_t n = atomic_fetch_add(&h->n, 1) + 1;
    const uint64_t signal = 2 * n - 1, wait = signal + 1;
    [cb encodeSignalEvent:h->ev value:signal];
    [cb encodeWaitForEvent:h->ev value:wait];
    const nn_embed_src_t es = h->w->embed_src;
    const uint8_t *src = h->w->hf->shards[es.shard].map + es.off;
    uint8_t *dst = (uint8_t *)h->embed_stage.contents + off;
    const size_t row = h->embed_row;
    const int64_t rows = h->w->dm.V;
    [h->ev notifyListener:h->listener
                  atValue:signal
                    block:^(id<MTLSharedEvent> ev, uint64_t value) {
                        (void)value;
                        if (nn_xhop_error(h, NULL, 0)) {
                            if (ev.signaledValue < wait) ev.signaledValue = wait;
                            return;
                        }
                        struct timespec ts0;
                        clock_gettime(CLOCK_MONOTONIC, &ts0);
                        const int32_t x = picked ? *picked : known;
                        if (x < 0 || x >= rows) {
                            char msg[512];
                            snprintf(msg, sizeof msg, "embedding row %d is outside [0, %lld)", x, (long long)rows);
                            note(h, NN_E_GPU, msg);
                        } else {
                            memcpy(dst, src + (uint64_t)x * row, row);
                        }
                        struct timespec ts1;
                        clock_gettime(CLOCK_MONOTONIC, &ts1);
                        const uint64_t ns = (uint64_t)(ts1.tv_sec - ts0.tv_sec) * 1000000000ull +
                                            (uint64_t)(ts1.tv_nsec - ts0.tv_nsec);
                        atomic_fetch_add(&h->service_ns, ns);
                        if (ev.signaledValue < wait) ev.signaledValue = wait;
                    }];
    return [cb computeCommandEncoder];
}

uint64_t nn_xhop_service_ns(const nn_xhop_t *h) { return h ? atomic_load(&h->service_ns) : 0; }

int nn_xhop_error(nn_xhop_t *h, char *err, size_t errlen) {
    if (!h) return NN_OK;
    pthread_mutex_lock(&h->lock);
    const int rc = h->err;
    if (rc && err) snprintf(err, errlen, "%s", h->msg);
    pthread_mutex_unlock(&h->lock);
    return rc;
}

void nn_xhop_gpu_failed(nn_xhop_t *h, const char *why) {
    if (!h) return;
    note(h, NN_E_GPU, why && *why ? why : "GPU command buffer failed");
    const uint64_t last = 2 * atomic_load(&h->n);
    if (h->ev.signaledValue < last) h->ev.signaledValue = last;
    /* the released hops' blocks must not outlive the buffers their caller may now free */
    dispatch_sync(h->listener.dispatchQueue, ^{});
}
