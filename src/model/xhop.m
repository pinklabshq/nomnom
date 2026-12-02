#include "model/xhop.h"

#include <dispatch/dispatch.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "gpu/device.h"
#include "nomnom/nomnom.h"

struct nn_xhop {
    nn_xcache_t *xc;
    id<MTLSharedEvent> ev;
    MTLSharedEventListener *listener;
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
    pthread_mutex_init(&h->lock, NULL);
    h->ev = [g->dev newSharedEvent];
    dispatch_queue_t q = dispatch_queue_create("nomnom.xcache", DISPATCH_QUEUE_SERIAL);
    h->listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:q];
    if (!h->ev || !h->listener) {
        snprintf(err, errlen, "expert cache event creation failed");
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
