#include "model/xhop.h"

#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "gpu/device.h"
#include "nomnom/nomnom.h"

typedef enum {
    XHOP_EXPERT = 1,
    XHOP_EMBED,
} xhop_kind_t;

typedef struct {
    uint64_t n;
    int kind;
    int layer, rows, cols;
    const int32_t *ids;
    const int32_t *picked;
    int32_t known;
    size_t off;
} xhop_req_t;

struct nn_xhop {
    nn_xcache_t *xc;
    nn_weights_t *w;
    id<MTLSharedEvent> ev;
    id<MTLBuffer> embed_stage;
    id<MTLBuffer> embed_ids;
    int32_t *embed_seq;
    size_t embed_row;
    int chunk_max;
    pthread_t thread;
    int thread_started, stop;
    uint64_t next;
    _Atomic uint64_t enqueued, served;
    _Atomic uint64_t service_ns;
    xhop_req_t ring[NN_XHOP_RING];
    pthread_mutex_t lock;
    pthread_cond_t cond;
    int err;
    char msg[512];
};

static void note_locked(nn_xhop_t *h, int rc, const char *msg) {
    if (!h->err) {
        h->err = rc;
        snprintf(h->msg, sizeof h->msg, "%s", msg ? msg : "expert cache service failed");
    }
}

static void note(nn_xhop_t *h, int rc, const char *msg) {
    pthread_mutex_lock(&h->lock);
    note_locked(h, rc, msg);
    pthread_mutex_unlock(&h->lock);
}

/* the service thread and the failure paths both raise the event; the lock keeps it from going back */
static void raise_event(nn_xhop_t *h, uint64_t v) {
    pthread_mutex_lock(&h->lock);
    if (h->ev && h->ev.signaledValue < v) h->ev.signaledValue = v;
    pthread_mutex_unlock(&h->lock);
}

static void release_through(nn_xhop_t *h, uint64_t n) { raise_event(h, 2 * n); }

static uint64_t append(nn_xhop_t *h, const xhop_req_t *r, int *overflow) {
    pthread_mutex_lock(&h->lock);
    const uint64_t n = h->next++;
    const uint64_t served = atomic_load_explicit(&h->served, memory_order_acquire);
    *overflow = n - served > NN_XHOP_RING;
    if (!*overflow) {
        xhop_req_t *dst = &h->ring[(n - 1) % NN_XHOP_RING];
        *dst = *r;
        dst->n = n;
    } else note_locked(h, NN_E_UNSUPPORTED, "expert cache hop ring overflow");
    atomic_store_explicit(&h->enqueued, n, memory_order_release);
    pthread_cond_signal(&h->cond);
    pthread_mutex_unlock(&h->lock);
    return n;
}

static void hop_pause(void) {
#if defined(__aarch64__) || defined(__arm64__)
    __asm__ volatile("yield" ::: "memory");
#else
    sched_yield();
#endif
}

static void serve_expert(nn_xhop_t *h, const xhop_req_t *r) {
    nn_xcache_t *xc = h->xc;
    const int E = xc->E;
    uint8_t seen[NN_ROUTER_MAX_E] = {0};
    int32_t uniq[NN_ROUTER_MAX_E];
    int nu = 0, bad = 0, bad_id = 0;
    for (int row = 0; row < r->rows; row++)
        for (int j = 0; j < r->cols; j++) {
            const int32_t x = r->ids[(size_t)row * (size_t)r->cols + (size_t)j];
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
        snprintf(msg, sizeof msg, "layer %d routed to expert %d, outside [0, %d)", r->layer, bad_id, E);
        note(h, NN_E_IO, msg);
    } else {
        const int rc = nn_xcache_grant(xc, r->layer, uniq, nu, msg, sizeof msg);
        if (rc != NN_OK) note(h, NN_E_IO, msg);
    }
}

static void serve_embed(nn_xhop_t *h, const xhop_req_t *r) {
    const nn_embed_src_t es = h->w->embed_src;
    const uint8_t *src = h->w->hf->shards[es.shard].map + es.off;
    uint8_t *dst = (uint8_t *)h->embed_stage.contents + r->off;
    const int32_t x = r->picked ? *r->picked : r->known;
    const int64_t rows = h->w->dm.V;
    if (x < 0 || x >= rows) {
        char msg[512];
        snprintf(msg, sizeof msg, "embedding row %d is outside [0, %lld)", x, (long long)rows);
        note(h, NN_E_GPU, msg);
    } else {
        memcpy(dst, src + (uint64_t)x * h->embed_row, h->embed_row);
    }
}

static void serve(nn_xhop_t *h, const xhop_req_t *r) {
    struct timespec ts0;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    if (r->kind == XHOP_EXPERT) serve_expert(h, r);
    else serve_embed(h, r);
    struct timespec ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    const uint64_t ns = (uint64_t)(ts1.tv_sec - ts0.tv_sec) * 1000000000ull + (uint64_t)(ts1.tv_nsec - ts0.tv_nsec);
    atomic_fetch_add(&h->service_ns, ns);
}

static void *xhop_main(void *arg) {
    nn_xhop_t *h = arg;
    for (uint64_t next = 1;; next++) {
        pthread_mutex_lock(&h->lock);
        while (!h->stop && atomic_load_explicit(&h->enqueued, memory_order_acquire) < next)
            pthread_cond_wait(&h->cond, &h->lock);
        const int stop = h->stop;
        pthread_mutex_unlock(&h->lock);
        if (atomic_load_explicit(&h->enqueued, memory_order_acquire) < next) {
            if (stop) break;
            continue;
        }

        const uint64_t signal = 2 * next - 1, wait = signal + 1;
        while (h->ev.signaledValue < signal) hop_pause();
        if (!nn_xhop_error(h, NULL, 0)) {
            const xhop_req_t r = h->ring[(next - 1) % NN_XHOP_RING];
            if (r.n == next) serve(h, &r);
            else note(h, NN_E_IO, "expert cache hop ring entry was overwritten before service");
        }
        /* the request copy is done with its ring slot here; publishing it before the wait release keeps a full
         * ring from overflowing on the store's race with the encoder */
        atomic_store_explicit(&h->served, next, memory_order_release);
        raise_event(h, wait);
    }
    return NULL;
}

int nn_xhop_new(nn_xhop_t **out, nn_xcache_t *xc, nn_gpu_t *g, int chunk_max, char *err, size_t errlen) {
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
    h->next = 1;
    h->chunk_max = chunk_max;
    /* a compact open quantizes the embedding, which then stays resident: there is no row to copy, and
     * the ids buffer holds each large slot's token ids instead of the stage's row sequence */
    h->embed_row = h->w->embed_src.row;
    pthread_mutex_init(&h->lock, NULL);
    pthread_cond_init(&h->cond, NULL);
    if (h->embed_row) h->embed_stage = nn_gpu_alloc(g, (size_t)nn_xhop_embed_stage_bytes(&h->w->dm, chunk_max), 0);
    h->embed_ids = nn_gpu_alloc(g, (size_t)(h->embed_row ? 1 : 2) * (size_t)chunk_max * sizeof(int32_t), 0);
    h->embed_seq = malloc((size_t)chunk_max * sizeof *h->embed_seq);
    if (h->embed_seq)
        for (int i = 0; i < chunk_max; i++) h->embed_seq[i] = i;
    if (h->embed_row && h->embed_ids && h->embed_seq)
        memcpy(h->embed_ids.contents, h->embed_seq, (size_t)chunk_max * sizeof(int32_t));
    h->ev = [g->dev newSharedEvent];
    if (!h->ev || (h->embed_row && !h->embed_stage) || !h->embed_ids || !h->embed_seq) {
        snprintf(err, errlen, "expert cache event or embedding stage creation failed");
        nn_xhop_free(h);
        return NN_E_GPU;
    }
    if (pthread_create(&h->thread, NULL, xhop_main, h) != 0) {
        snprintf(err, errlen, "expert cache service thread creation failed");
        nn_xhop_free(h);
        return NN_E_IO;
    }
    h->thread_started = 1;
    *out = h;
    return NN_OK;
}

void nn_xhop_free(nn_xhop_t *h) {
    if (!h) return;
    const uint64_t enqueued = atomic_load_explicit(&h->enqueued, memory_order_acquire);
    const uint64_t served = atomic_load_explicit(&h->served, memory_order_acquire);
    pthread_mutex_lock(&h->lock);
    h->stop = 1;
    if (served < enqueued) note_locked(h, NN_E_GPU, "expert cache service closed with hops outstanding");
    pthread_cond_broadcast(&h->cond);
    pthread_mutex_unlock(&h->lock);
    release_through(h, enqueued);
    if (h->thread_started) pthread_join(h->thread, NULL);
    h->ev = nil;
    h->embed_stage = nil;
    h->embed_ids = nil;
    free(h->embed_seq);
    pthread_cond_destroy(&h->cond);
    pthread_mutex_destroy(&h->lock);
    free(h);
}

static id<MTLComputeCommandEncoder>
encode_hop(nn_xhop_t *h, id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> e, const xhop_req_t *r) {
    [e endEncoding];
    int overflow = 0;
    const uint64_t n = append(h, r, &overflow);
    const uint64_t signal = 2 * n - 1, wait = signal + 1;
    [cb encodeSignalEvent:h->ev value:signal];
    [cb encodeWaitForEvent:h->ev value:wait];
    if (overflow) release_through(h, n);
    return [cb computeCommandEncoder];
}

id<MTLComputeCommandEncoder> nn_xhop_encode(nn_xhop_t *h,
                                            id<MTLCommandBuffer> cb,
                                            id<MTLComputeCommandEncoder> e,
                                            int layer,
                                            const int32_t *ids,
                                            int rows,
                                            int cols) {
    const xhop_req_t r = {.kind = XHOP_EXPERT, .layer = layer, .rows = rows, .cols = cols, .ids = ids};
    return encode_hop(h, cb, e, &r);
}

uint64_t nn_xhop_embed_stage_bytes(const nn_dims_t *dm, int chunk_max) {
    return (uint64_t)(2 * chunk_max + NN_XHOP_EMBED_SMALL) * (uint64_t)dm->D * 2;
}

size_t nn_xhop_embed_large_off(const nn_xhop_t *h, int slot) {
    return (size_t)(slot & 1) * (size_t)h->chunk_max * h->embed_row;
}

size_t nn_xhop_embed_decode_off(const nn_xhop_t *h, int64_t pos) {
    return 2 * (size_t)h->chunk_max * h->embed_row + (size_t)(pos % NN_XHOP_EMBED_SMALL) * h->embed_row;
}

nn_wt_t nn_xhop_embed_wt(const nn_xhop_t *h, size_t off, int rows) {
    return (nn_wt_t){.buf = h->embed_stage,
                     .sbuf = h->embed_stage,
                     .off = off,
                     .soff = off,
                     .fmt = NN_FMT_BF16,
                     .rows = rows,
                     .cols = h->w->dm.D,
                     .factor = 1.0f};
}

const int32_t *nn_xhop_embed_seq(const nn_xhop_t *h) { return h->embed_seq; }

id<MTLBuffer> nn_xhop_embed_ids(const nn_xhop_t *h) { return h->embed_ids; }

size_t nn_xhop_embed_ids_copy(nn_xhop_t *h, int slot, const int32_t *ids, int n) {
    const size_t off = (size_t)(slot & 1) * (size_t)h->chunk_max * sizeof(int32_t);
    memcpy((uint8_t *)h->embed_ids.contents + off, ids, (size_t)n * sizeof *ids);
    return off;
}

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
    const xhop_req_t r = {.kind = XHOP_EMBED, .picked = picked, .known = known, .off = off};
    return encode_hop(h, cb, e, &r);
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
    const uint64_t target = atomic_load_explicit(&h->enqueued, memory_order_acquire);
    release_through(h, target);
    while (atomic_load_explicit(&h->served, memory_order_acquire) < target) sched_yield();
}
