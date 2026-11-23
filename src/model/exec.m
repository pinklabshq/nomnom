#include "model/exec.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpu/device.h"
#include "model/ctx.h"
#include "model/graph.h"
#include "model/weights.h"

/* command buffers in flight during a prompt before the oldest is waited on */
#define NN_INFLIGHT 8

struct nn_exec_model {
    nn_gpu_t *gpu;
    nn_weights_t *w;
    nn_pipes_t pipes;
    nn_exec_info_t info;
    int64_t ctx;
};

struct nn_exec_ctx {
    nn_exec_model_t *m;
    nn_ctx_bufs_t b;
    int failed;
    int lslot; /* logits slot of the last token run */
    id<MTLCommandBuffer> fly[2]; /* greedy steps in flight, oldest first */
    int nfly, undoable;          /* undoable: the newest step in flight has its conv states in snap */
    id<MTLBuffer> snap;
};

int nn_exec_model_open(nn_exec_model_t **out, const char *path, int64_t ctx, int n_slots, size_t max_chunk, char *err,
                       size_t errlen) {
    *out = NULL;
    nn_exec_model_t *m = calloc(1, sizeof *m);
    if (!m) {
        snprintf(err, errlen, "out of memory");
        return NN_E_IO;
    }
    m->ctx = ctx;
    int rc = nn_gpu_init(&m->gpu, err, errlen) == 0 ? NN_OK : NN_E_GPU;
    if (rc == NN_OK) rc = nn_weights_open(&m->w, m->gpu, path, max_chunk, err, errlen);
    if (rc == NN_OK) rc = nn_pipes_init(&m->pipes, m->gpu, err, errlen);
    if (rc == NN_OK) {
        const nn_dims_t *dm = &m->w->dm;
        const uint64_t need = (uint64_t)m->w->bytes + (uint64_t)n_slots * nn_ctx_bytes(dm, ctx);
        const uint64_t have = m->gpu->dev.recommendedMaxWorkingSetSize;
        if (need > have) {
            snprintf(err, errlen,
                     "model (%.2f GB) plus %d context(s) of %lld positions need %.2f GB, over the GPU's %.2f GB "
                     "working set",
                     (double)m->w->bytes / 1e9, n_slots, (long long)ctx, (double)need / 1e9, (double)have / 1e9);
            rc = NN_E_UNSUPPORTED;
        }
        m->info =
            (nn_exec_info_t){.vocab = dm->Vu, .n_embed = dm->V, .eos = dm->eos, .weights_bytes = (int64_t)m->w->bytes};
    }
    if (rc != NN_OK) {
        nn_exec_model_close(m);
        return rc;
    }
    *out = m;
    return NN_OK;
}

void nn_exec_model_close(nn_exec_model_t *m) {
    if (!m) return;
    nn_pipes_free(&m->pipes);
    nn_weights_free(m->w, m->gpu);
    nn_gpu_free(m->gpu);
    free(m);
}

const nn_exec_info_t *nn_exec_model_info(const nn_exec_model_t *m) { return &m->info; }

const void *nn_exec_model_tok_blob(const nn_exec_model_t *m, size_t *len) {
    const nnq_file_t *f = m->w->f;
    *len = (size_t)f->tok_nbytes;
    return f->tok_nbytes ? f->map + f->tok_offset : NULL;
}

int nn_exec_ctx_new(nn_exec_ctx_t **out, nn_exec_model_t *m, char *err, size_t errlen) {
    *out = NULL;
    nn_exec_ctx_t *c = calloc(1, sizeof *c);
    if (!c) {
        snprintf(err, errlen, "out of memory");
        return NN_E_IO;
    }
    c->m = m;
    const int rc = nn_ctx_bufs_init(&c->b, m->gpu, &m->w->dm, m->ctx, err, errlen);
    if (rc != NN_OK) {
        free(c);
        return rc;
    }
    *out = c;
    return NN_OK;
}

static void drain(nn_exec_ctx_t *c) {
    for (int i = 0; i < c->nfly; i++) {
        [c->fly[i] waitUntilCompleted];
        if (c->fly[i].status != MTLCommandBufferStatusCompleted) c->failed = 1;
        c->fly[i] = nil;
    }
    c->nfly = 0;
}

void nn_exec_ctx_free(nn_exec_ctx_t *c) {
    if (!c) return;
    drain(c);
    nn_ctx_bufs_free(&c->b);
    c->snap = nil;
    free(c);
}

void nn_exec_ctx_reset(nn_exec_ctx_t *c) {
    drain(c);
    nn_ctx_bufs_reset(&c->b);
    c->failed = 0;
}

int64_t nn_exec_ctx_pos(const nn_exec_ctx_t *c) { return c->b.pos; }
int64_t nn_exec_ctx_capacity(const nn_exec_ctx_t *c) { return c->b.ctx; }
int64_t nn_exec_ctx_kv_bytes(const nn_exec_ctx_t *c) { return (int64_t)(c->b.kv_bytes + c->b.conv_bytes); }

static int check_cb(nn_exec_ctx_t *c, id<MTLCommandBuffer> cb, char *err, size_t errlen) {
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted) return NN_OK;
    if (!c->failed)
        snprintf(err, errlen, "GPU command buffer failed: %s",
                 cb.error ? cb.error.localizedDescription.UTF8String : "unknown error");
    c->failed = 1;
    return NN_E_GPU;
}

int nn_exec_run(nn_exec_ctx_t *c, const int32_t *ids, size_t n, float *rows, char *err, size_t errlen) {
    const nn_exec_model_t *m = c->m;
    drain(c);
    if (c->failed) {
        snprintf(err, errlen, "an earlier GPU failure left this context invalid; reset it");
        return NN_E_GPU;
    }
    if ((int64_t)n > c->b.ctx - c->b.pos) {
        snprintf(err, errlen, "%zu tokens at position %lld exceed the %lld-position context", n, (long long)c->b.pos,
                 (long long)c->b.ctx);
        return NN_E_CTX;
    }
    for (size_t i = 0; i < n; i++)
        if (ids[i] < 0 || ids[i] >= m->info.n_embed) {
            snprintf(err, errlen, "token id %d at index %zu is outside [0, %lld)", ids[i], i,
                     (long long)m->info.n_embed);
            return NN_E_ARG;
        }
    id<MTLCommandBuffer> fly[NN_INFLIGHT] = {nil};
    int rc = NN_OK;
    for (size_t i = 0; i < n && rc == NN_OK; i++) {
        @autoreleasepool {
            /* every buffer the graph binds is owned by the model or the context and outlives the wait */
            id<MTLCommandBuffer> cb = [m->gpu->queue commandBufferWithUnretainedReferences];
            c->lslot = (int)(c->b.pos % 2);
            nn_graph_encode(cb, &m->pipes, m->w, &c->b, ids[i], rows || i + 1 == n ? NN_GRAPH_LOGITS : 0);
            [cb commit];
            if (rows) {
                if ((rc = check_cb(c, cb, err, errlen)) == NN_OK)
                    memcpy(rows + i * (size_t)m->info.vocab, nn_exec_logits(c), (size_t)m->info.vocab * 4);
                continue;
            }
            const size_t slot = i % NN_INFLIGHT;
            if (fly[slot]) rc = check_cb(c, fly[slot], err, errlen);
            fly[slot] = cb;
        }
    }
    for (size_t k = 0; k < NN_INFLIGHT; k++) {
        if (!fly[k]) continue;
        const int r = check_cb(c, fly[k], err, errlen);
        if (rc == NN_OK) rc = r;
        fly[k] = nil;
    }
    return rc;
}

const float *nn_exec_logits(const nn_exec_ctx_t *c) {
    return (const float *)((const uint8_t *)c->b.arena.contents + c->b.ar.logits) + (size_t)c->lslot * c->m->info.vocab;
}

int nn_exec_greedy_submit(nn_exec_ctx_t *c, int32_t tok, char *err, size_t errlen) {
    const nn_exec_model_t *m = c->m;
    if (c->failed) {
        snprintf(err, errlen, "an earlier GPU failure left this context invalid; reset it");
        return NN_E_GPU;
    }
    if (c->b.pos >= c->b.ctx) {
        snprintf(err, errlen, "position %lld is past the %lld-position context", (long long)c->b.pos,
                 (long long)c->b.ctx);
        return NN_E_CTX;
    }
    if (tok >= m->info.n_embed || c->nfly == 2) {
        snprintf(err, errlen, c->nfly == 2 ? "two greedy steps are already in flight"
                                           : "token id %d is outside [0, %lld)",
                 tok, (long long)m->info.n_embed);
        return NN_E_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [m->gpu->queue commandBufferWithUnretainedReferences];
        /* a step submitted behind another may run a token the caller rejects: keep what it overwrites */
        c->undoable = c->nfly > 0;
        if (c->undoable) {
            if (!c->snap) c->snap = nn_gpu_alloc(m->gpu, c->b.conv_bytes, 0);
            if (!c->snap) {
                snprintf(err, errlen, "conv state snapshot (%zu bytes) could not be allocated", c->b.conv_bytes);
                return NN_E_GPU;
            }
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:c->b.conv sourceOffset:0 toBuffer:c->snap destinationOffset:0 size:c->b.conv_bytes];
            [bl endEncoding];
        }
        nn_graph_encode(cb, &m->pipes, m->w, &c->b, tok, NN_GRAPH_LOGITS | NN_GRAPH_PICK);
        [cb commit];
        c->fly[c->nfly++] = cb;
    }
    return NN_OK;
}

int nn_exec_greedy_wait(nn_exec_ctx_t *c, int32_t *next, char *err, size_t errlen) {
    if (!c->nfly) {
        snprintf(err, errlen, "no greedy step in flight");
        return NN_E_ARG;
    }
    id<MTLCommandBuffer> cb = c->fly[0];
    c->fly[0] = c->fly[1];
    c->fly[1] = nil;
    c->nfly--;
    const int rc = check_cb(c, cb, err, errlen);
    if (rc != NN_OK) return rc;
    /* the waited step ran at the position before the ones still in flight */
    c->lslot = (int)((c->b.pos - 1 - c->nfly) % 2);
    *next = ((const int32_t *)((const uint8_t *)c->b.arena.contents + c->b.ar.ids))[c->lslot];
    return NN_OK;
}

int nn_exec_greedy_cancel(nn_exec_ctx_t *c, char *err, size_t errlen) {
    if (c->nfly != 1 || !c->undoable) {
        snprintf(err, errlen, "no undoable greedy step in flight");
        return NN_E_ARG;
    }
    const int rc = check_cb(c, c->fly[0], err, errlen);
    c->fly[0] = nil;
    c->nfly = 0;
    if (rc != NN_OK) return rc;
    memcpy(c->b.conv.contents, c->snap.contents, c->b.conv_bytes);
    c->b.pos--;
    return NN_OK;
}

int nn_exec_ctx_trace(nn_exec_ctx_t *c, int on) { return nn_ctx_bufs_trace(&c->b, c->m->gpu, &c->m->w->dm, on); }

const float *nn_exec_trace_h(const nn_exec_ctx_t *c) { return c->b.trace_h ? c->b.trace_h.contents : NULL; }

const void *nn_exec_trace_route(const nn_exec_ctx_t *c) { return c->b.trace_route ? c->b.trace_route.contents : NULL; }
