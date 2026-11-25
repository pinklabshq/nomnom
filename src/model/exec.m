#include "model/exec.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpu/device.h"
#include "model/ctx.h"
#include "model/exp.h"
#include "model/graph.h"
#include "model/prefill.h"
#include "model/rows.h"
#include "model/weights.h"

/* command buffers in flight during a prompt before the oldest is waited on */
#define NN_INFLIGHT 8

struct nn_exec_model {
    nn_gpu_t *gpu;
    nn_weights_t *w;
    nn_pipes_t pipes;
    nn_exec_info_t info;
    nn_exp_t exp;
    int64_t ctx;
    int live;                              /* contexts not yet freed */
    nn_rows_pipes_t rows[NN_ROWS_MAX + 1]; /* built on a step's first use of R rows */
    id<MTLBuffer> rows_buf;                /* multi-row step scratch for NN_ROWS_MAX rows */
    id<MTLBuffer> rb;                      /* rollback capture of the latest consecutive step */
    struct nn_exec_ctx *rb_ctx;
    id<MTLBuffer> pf;   /* prefill scratch for chunks of pf_T tokens, sized for a request of pf_req */
    id<MTLBuffer> head; /* logits of NN_PF_HEAD_ROWS prompt rows */
    int pf_req, pf_T;
};

struct nn_exec_ctx {
    nn_exec_model_t *m;
    nn_ctx_bufs_t b;
    int failed;
    int lslot;                   /* logits slot of the last token run */
    id<MTLCommandBuffer> fly[2]; /* greedy steps in flight, oldest first */
    int nfly, undoable;          /* undoable: the newest step in flight has its conv states in snap */
    id<MTLBuffer> snap;
    int rb_valid, rb_R, rb_row0, rb_k, rb_lslot;
    int64_t rb_pos;
};

/* bytes the weights and n contexts hold on the GPU, with the rollback capture reserved before its
 * first use and the multi-row scratch once there are two contexts */
static uint64_t resident_bytes(const nn_exec_model_t *m, int n) {
    const nn_dims_t *dm = &m->w->dm;
    return (uint64_t)m->w->bytes + (uint64_t)n * nn_ctx_bytes(dm, m->ctx) + nn_rollback_layout(dm).total +
           (n > 1 ? nn_rows_layout(dm, NN_ROWS_MAX).total : 0);
}

int nn_exec_model_open(
    nn_exec_model_t **out, const char *path, int64_t ctx, size_t max_chunk, char *err, size_t errlen) {
    *out = NULL;
    nn_exec_model_t *m = calloc(1, sizeof *m);
    if (!m) {
        snprintf(err, errlen, "out of memory");
        return NN_E_IO;
    }
    m->ctx = ctx;
    if (nn_exp_load(&m->exp, err, errlen) != 0) {
        free(m);
        return NN_E_ARG;
    }
    int rc = nn_gpu_init(&m->gpu, err, errlen) == 0 ? NN_OK : NN_E_GPU;
    if (rc == NN_OK) rc = nn_weights_open(&m->w, m->gpu, path, max_chunk, err, errlen);
    if (rc == NN_OK && m->exp.unembed_proxy) {
        if (!m->w->has_unembed_proxy) {
            snprintf(err, errlen, "NOMNOM_EXP_UNEMBED_PROXY needs tensor unembed.proxy_u2h in the model file");
            rc = NN_E_FORMAT;
        } else if (m->w->unembed.fmt != NNQ_NVFP4) {
            snprintf(err, errlen, "NOMNOM_EXP_UNEMBED_PROXY needs an NVFP4 unembedding");
            rc = NN_E_UNSUPPORTED;
        }
    }
    if (rc == NN_OK && m->exp.kv_fp8) m->w->dm.kv_esize = 1;
    if (rc == NN_OK) rc = nn_pipes_init(&m->pipes, m->gpu, &m->w->dm, &m->exp, err, errlen);
    if (rc == NN_OK) {
        const nn_dims_t *dm = &m->w->dm;
        const uint64_t need = resident_bytes(m, 1);
        const uint64_t have = m->gpu->dev.recommendedMaxWorkingSetSize;
        if (need > have) {
            snprintf(
                err, errlen,
                "model (%.2f GB) plus a context of %lld positions need %.2f GB, over the GPU's %.2f GB working set",
                (double)m->w->bytes / 1e9, (long long)ctx, (double)need / 1e9, (double)have / 1e9);
            rc = NN_E_UNSUPPORTED;
        }
        m->info = (nn_exec_info_t){
            .vocab = dm->Vu, .n_embed = dm->V, .eos = dm->eos, .hidden = dm->D, .weights_bytes = (int64_t)m->w->bytes};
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
    for (int r = 0; r <= NN_ROWS_MAX; r++) m->rows[r] = (nn_rows_pipes_t){0};
    m->rows_buf = nil;
    m->rb = nil;
    m->pf = nil;
    m->head = nil;
    nn_pipes_free(&m->pipes);
    nn_weights_free(m->w, m->gpu);
    nn_gpu_free(m->gpu);
    free(m);
}

const nn_exec_info_t *nn_exec_model_info(const nn_exec_model_t *m) { return &m->info; }

const nn_exp_t *nn_exec_model_exp(const nn_exec_model_t *m) { return &m->exp; }

const void *nn_exec_model_tok_blob(const nn_exec_model_t *m, size_t *len) {
    const nnq_file_t *f = m->w->f;
    *len = (size_t)f->tok_nbytes;
    return f->tok_nbytes ? f->map + f->tok_offset : NULL;
}

/* a context beyond the first must also leave room for a full prefill chunk's scratch */
static int ctx_room(const nn_exec_model_t *m, char *err, size_t errlen) {
    if (!m->live) return NN_OK;
    const uint64_t have = m->gpu->dev.recommendedMaxWorkingSetSize;
    const uint64_t scratch = nn_pf_layout(&m->w->dm, NN_CHUNK_MAX).total + (m->head ? m->head.length : 0);
    if (resident_bytes(m, m->live + 1) + scratch <= have) return NN_OK;
    int fit = m->live;
    while (fit > 1 && resident_bytes(m, fit) + scratch > have) fit--;
    snprintf(err, errlen,
             "%d contexts of %lld positions (%.3f GB each) do not fit: with the model (%.2f GB) and the prefill "
             "and multi-row scratch they exceed the GPU's %.2f GB working set; %d fit",
             m->live + 1, (long long)m->ctx, (double)nn_ctx_bytes(&m->w->dm, m->ctx) / 1e9, (double)m->w->bytes / 1e9,
             (double)have / 1e9, fit);
    return NN_E_UNSUPPORTED;
}

int nn_exec_ctx_new(nn_exec_ctx_t **out, nn_exec_model_t *m, char *err, size_t errlen) {
    *out = NULL;
    const int room = ctx_room(m, err, errlen);
    if (room != NN_OK) return room;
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
    m->live++;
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

static void rb_forget(nn_exec_ctx_t *c) {
    c->rb_valid = 0;
    if (c->m->rb_ctx == c) c->m->rb_ctx = NULL;
}

void nn_exec_ctx_free(nn_exec_ctx_t *c) {
    if (!c) return;
    drain(c);
    rb_forget(c);
    nn_ctx_bufs_free(&c->b);
    c->snap = nil;
    c->m->live--;
    free(c);
}

void nn_exec_ctx_reset(nn_exec_ctx_t *c) {
    drain(c);
    rb_forget(c);
    nn_ctx_bufs_reset(&c->b);
    c->failed = 0;
}

int64_t nn_exec_ctx_pos(const nn_exec_ctx_t *c) { return c->b.pos; }
int64_t nn_exec_ctx_capacity(const nn_exec_ctx_t *c) { return c->b.ctx; }
int64_t nn_exec_ctx_rollback_max(const nn_exec_ctx_t *c) { return nn_kv_rows(c->m->w->dm.W, c->b.ctx); }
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

int nn_exec_ctx_copy(nn_exec_ctx_t *dst, nn_exec_ctx_t *src, char *err, size_t errlen) {
    drain(src);
    drain(dst);
    rb_forget(dst);
    if (src->failed) {
        snprintf(err, errlen, "an earlier GPU failure left the source context invalid; reset it");
        return NN_E_GPU;
    }
    int rc;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dst->m->gpu->queue commandBufferWithUnretainedReferences];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        const size_t v = (size_t)src->m->info.vocab * 4;
        [bl copyFromBuffer:src->b.kv sourceOffset:0 toBuffer:dst->b.kv destinationOffset:0 size:src->b.kv_bytes];
        [bl copyFromBuffer:src->b.conv sourceOffset:0 toBuffer:dst->b.conv destinationOffset:0 size:src->b.conv_bytes];
        [bl copyFromBuffer:src->b.arena
                 sourceOffset:src->b.ar.logits
                     toBuffer:dst->b.arena
            destinationOffset:dst->b.ar.logits
                         size:2 * v];
        [bl endEncoding];
        [cb commit];
        dst->failed = 0;
        rc = check_cb(dst, cb, err, errlen);
    }
    dst->b.pos = src->b.pos;
    dst->lslot = src->lslot;
    return rc;
}

/* waits for any greedy step in flight, then checks that n ids fit and are in range */
static int run_check(nn_exec_ctx_t *c, const int32_t *ids, size_t n, char *err, size_t errlen) {
    const nn_exec_model_t *m = c->m;
    drain(c);
    rb_forget(c);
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
    return NN_OK;
}

int nn_exec_run(nn_exec_ctx_t *c, const int32_t *ids, size_t n, float *rows, char *err, size_t errlen) {
    const nn_exec_model_t *m = c->m;
    int rc = run_check(c, ids, n, err, errlen);
    if (rc != NN_OK) return rc;
    id<MTLCommandBuffer> fly[NN_INFLIGHT] = {nil};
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

/* The scratch, shared by the model's contexts, for the largest chunk of at most want tokens that
 * fits the recommended working set beside the weights and contexts; pf_T 1 (no scratch) when none
 * does. */
static int pf_scratch(nn_exec_model_t *m, int want, char *err, size_t errlen) {
    if (m->pf_req == want) return NN_OK;
    const uint64_t base = resident_bytes(m, m->live) + (m->head ? m->head.length : 0);
    const uint64_t have = m->gpu->dev.recommendedMaxWorkingSetSize;
    int T = want;
    while (T > 1 && base + nn_pf_layout(&m->w->dm, T).total > have) T /= 2;
    m->pf = nil;
    m->pf_req = m->pf_T = 0;
    if (T > 1) {
        const size_t bytes = nn_pf_layout(&m->w->dm, T).total;
        if (!(m->pf = nn_gpu_alloc(m->gpu, bytes, 1))) {
            snprintf(err, errlen, "prefill scratch for %d tokens (%zu bytes) could not be allocated", T, bytes);
            return NN_E_GPU;
        }
    }
    m->pf_req = want;
    m->pf_T = T;
    return NN_OK;
}

static int pf_head(nn_exec_model_t *m, char *err, size_t errlen) {
    if (m->head) return NN_OK;
    const size_t bytes = (size_t)NN_PF_HEAD_ROWS * (size_t)m->info.vocab * 4;
    const uint64_t need = resident_bytes(m, m->live) + m->pf.length + bytes;
    const uint64_t have = m->gpu->dev.recommendedMaxWorkingSetSize;
    if (need > have) {
        snprintf(err, errlen,
                 "prompt logits rows (%.2f GB with the model and prefill scratch) exceed the %.2f GB working set",
                 (double)need / 1e9, (double)have / 1e9);
        return NN_E_UNSUPPORTED;
    }
    if (!(m->head = nn_gpu_alloc(m->gpu, bytes, 0))) {
        snprintf(err, errlen, "prompt logits buffer (%zu bytes) could not be allocated", bytes);
        return NN_E_GPU;
    }
    return NN_OK;
}

int nn_exec_prefill(nn_exec_ctx_t *c, const int32_t *ids, size_t n, int chunk, float *rows, char *err, size_t errlen) {
    nn_exec_model_t *m = c->m;
    if (chunk < 1 || chunk > NN_CHUNK_MAX) {
        snprintf(err, errlen, "prefill chunk %d is outside [1, %d]", chunk, NN_CHUNK_MAX);
        return NN_E_ARG;
    }
    if (chunk == 1 || n <= 1) return nn_exec_run(c, ids, n, rows, err, errlen);
    int rc = run_check(c, ids, n, err, errlen);
    if (rc == NN_OK) rc = pf_scratch(m, chunk, err, errlen);
    if (rc != NN_OK) return rc;
    if (m->pf_T == 1) return nn_exec_run(c, ids, n, rows, err, errlen);
    if (rows && (rc = pf_head(m, err, errlen)) != NN_OK) return rc;
    const size_t V = (size_t)m->info.vocab;
    /* two chunks in flight: the CPU encodes the next while the GPU runs the previous */
    id<MTLCommandBuffer> fly[2] = {nil};
    for (size_t i = 0, k = 0; i < n && rc == NN_OK; k++) {
        const int T = n - i < (size_t)m->pf_T ? (int)(n - i) : m->pf_T;
        @autoreleasepool {
            /* every buffer the encoder binds is owned by the model or the context and outlives the wait */
            id<MTLCommandBuffer> cb = [m->gpu->queue commandBufferWithUnretainedReferences];
            nn_pf_encode(cb, &m->pipes, m->w, &c->b, m->pf, ids + i, T,
                         rows                 ? NN_PF_ROWS
                         : i + (size_t)T == n ? NN_PF_LOGITS
                                              : 0);
            [cb commit];
            if (fly[k % 2]) rc = check_cb(c, fly[k % 2], err, errlen);
            fly[k % 2] = cb;
            for (int r0 = 0; rows && rc == NN_OK && r0 < T; r0 += NN_PF_HEAD_ROWS) {
                const int nr = T - r0 < NN_PF_HEAD_ROWS ? T - r0 : NN_PF_HEAD_ROWS;
                id<MTLCommandBuffer> hb = [m->gpu->queue commandBufferWithUnretainedReferences];
                nn_pf_encode_rows(hb, &m->pipes, m->w, m->pf, T, r0, nr, m->head);
                [hb commit];
                if ((rc = check_cb(c, hb, err, errlen)) == NN_OK)
                    memcpy(rows + (i + (size_t)r0) * V, m->head.contents, (size_t)nr * V * 4);
            }
        }
        i += (size_t)T;
    }
    for (int k = 0; k < 2; k++) {
        if (!fly[k]) continue;
        const int r = check_cb(c, fly[k], err, errlen);
        if (rc == NN_OK) rc = r;
        fly[k] = nil;
    }
    c->lslot = (int)((c->b.pos - 1) % 2);
    if (rc == NN_OK && rows)
        memcpy((uint8_t *)c->b.arena.contents + c->b.ar.logits + (size_t)c->lslot * V * 4, rows + (n - 1) * V, V * 4);
    return rc;
}

const float *nn_exec_logits(const nn_exec_ctx_t *c) {
    return (const float *)((const uint8_t *)c->b.arena.contents + c->b.ar.logits) + (size_t)c->lslot * c->m->info.vocab;
}

int nn_exec_greedy_submit(nn_exec_ctx_t *c, int32_t tok, char *err, size_t errlen) {
    const nn_exec_model_t *m = c->m;
    rb_forget(c);
    if (c->failed) {
        snprintf(err, errlen, "an earlier GPU failure left this context invalid; reset it");
        return NN_E_GPU;
    }
    if (c->b.pos >= c->b.ctx) {
        snprintf(err, errlen, "position %lld is past the %lld-position context", (long long)c->b.pos,
                 (long long)c->b.ctx);
        return NN_E_CTX;
    }
    if (c->nfly == 2) {
        snprintf(err, errlen, "two greedy steps are already in flight");
        return NN_E_ARG;
    }
    if (tok >= m->info.n_embed) {
        snprintf(err, errlen, "token id %d is outside [0, %lld)", tok, (long long)m->info.n_embed);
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
        const int proxy = m->exp.unembed_proxy != 0;
        nn_graph_encode(cb, &m->pipes, m->w, &c->b, tok, proxy ? NN_GRAPH_PICK : NN_GRAPH_LOGITS | NN_GRAPH_PICK);
        [cb commit];
        c->fly[c->nfly++] = cb;
    }
    return NN_OK;
}

int nn_exec_greedy_fill_logits(nn_exec_ctx_t *c, char *err, size_t errlen) {
    if (!c->m->exp.unembed_proxy) return NN_OK;
    if (c->failed) {
        snprintf(err, errlen, "an earlier GPU failure left this context invalid; reset it");
        return NN_E_GPU;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [c->m->gpu->queue commandBufferWithUnretainedReferences];
        nn_graph_encode_unembed(cb, &c->m->pipes, c->m->w, &c->b, c->lslot);
        [cb commit];
        return check_cb(c, cb, err, errlen);
    }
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

/* rows[] grouped by context, each context of m with room for its rows and valid ids; drains greedy
 * steps in flight */
static int
rows_check(nn_exec_model_t *m, const nn_exec_row_t *rows, int n, nn_ctx_bufs_t **bufs, char *err, size_t errlen) {
    if (n < 1 || n > NN_ROWS_MAX) {
        snprintf(err, errlen, "%d rows is outside [1, %d]", n, NN_ROWS_MAX);
        return NN_E_ARG;
    }
    for (int i = 0; i < n; i++) {
        nn_exec_ctx_t *c = rows[i].c;
        if (!c || c->m != m) {
            snprintf(err, errlen, "row %d has no context of this model", i);
            return NN_E_ARG;
        }
        if (i && rows[i - 1].c == c) continue;
        for (int j = 0; j < i; j++)
            if (rows[j].c == c) {
                snprintf(err, errlen, "row %d: a context's rows must be consecutive", i);
                return NN_E_ARG;
            }
        int k = 1;
        while (i + k < n && rows[i + k].c == c) k++;
        int32_t ids[NN_ROWS_MAX];
        for (int j = 0; j < k; j++) ids[j] = rows[i + j].tok;
        const int rc = run_check(c, ids, (size_t)k, err, errlen);
        if (rc != NN_OK) return rc;
    }
    for (int i = 0; i < n; i++) bufs[i] = &rows[i].c->b;
    return NN_OK;
}

static int step_rows(nn_exec_model_t *m,
                     const nn_exec_row_t *rows,
                     int n,
                     float *logits,
                     int32_t *pick,
                     int capture,
                     char *err,
                     size_t errlen) {
    nn_ctx_bufs_t *bufs[NN_ROWS_MAX];
    int rc = rows_check(m, rows, n, bufs, err, errlen);
    if (rc != NN_OK) return rc;
    if (n == 1 && !pick) return nn_exec_run(rows[0].c, &rows[0].tok, 1, logits, err, errlen);
    if (n == 1) {
        nn_exec_ctx_t *c = rows[0].c;
        if ((rc = nn_exec_greedy_submit(c, rows[0].tok, err, errlen)) == NN_OK)
            rc = nn_exec_greedy_wait(c, pick, err, errlen);
        if (rc == NN_OK && logits && m->exp.unembed_proxy) rc = nn_exec_greedy_fill_logits(c, err, errlen);
        if (rc == NN_OK && logits) memcpy(logits, nn_exec_logits(c), (size_t)m->info.vocab * 4);
        return rc;
    }
    if (nn_exp_rows_unsupported(&m->exp)) {
        snprintf(err, errlen, "multi-row steps do not apply the NOMNOM_EXP_TOPK* or KV_FP8 knobs");
        return NN_E_UNSUPPORTED;
    }
    const char *why = nn_rows_unsupported(m->w);
    if (why) {
        snprintf(err, errlen, "multi-row step: %s", why);
        return NN_E_UNSUPPORTED;
    }
    if (!m->rows[n].proj && (rc = nn_rows_pipes_init(&m->rows[n], m->gpu, m->w, n, err, errlen)) != NN_OK) return rc;
    if (!m->rows_buf) {
        const size_t bytes = nn_rows_layout(&m->w->dm, NN_ROWS_MAX).total;
        if (!(m->rows_buf = nn_gpu_alloc(m->gpu, bytes, 0))) {
            snprintf(err, errlen, "multi-row scratch (%zu bytes) could not be allocated", bytes);
            return NN_E_GPU;
        }
    }
    int rb_row0 = -1, rb_k = 0;
    nn_exec_ctx_t *rb_c = NULL;
    for (int i = 0; i < n; i++) {
        if (i && rows[i - 1].c == rows[i].c) continue;
        int k = 1;
        while (i + k < n && rows[i + k].c == rows[i].c) k++;
        if (capture && k > 1 && rb_row0 < 0) {
            rb_row0 = i;
            rb_k = k;
            rb_c = rows[i].c;
        }
    }
    int64_t rb_pos = 0;
    int rb_lslot = 0;
    if (rb_c) {
        if (!m->rb) {
            const size_t bytes = nn_rollback_layout(&m->w->dm).total;
            if (!(m->rb = nn_gpu_alloc(m->gpu, bytes, 0))) {
                snprintf(err, errlen, "rollback capture (%zu bytes) could not be allocated", bytes);
                return NN_E_GPU;
            }
        }
        rb_pos = rb_c->b.pos;
        rb_lslot = rb_c->lslot;
    }
    if (m->rb_ctx) rb_forget(m->rb_ctx);
    int32_t ids[NN_ROWS_MAX];
    for (int i = 0; i < n; i++) ids[i] = rows[i].tok;
    @autoreleasepool {
        /* every buffer the step binds is owned by the model or a context and outlives the wait */
        id<MTLCommandBuffer> cb = [m->gpu->queue commandBufferWithUnretainedReferences];
        if (rb_c) {
            const nn_rollback_layout_t rl = nn_rollback_layout(&m->w->dm);
            const size_t v = (size_t)m->info.vocab * 4;
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:rb_c->b.conv
                     sourceOffset:0
                         toBuffer:m->rb
                destinationOffset:rl.state
                             size:rb_c->b.conv_bytes];
            [bl copyFromBuffer:rb_c->b.arena
                     sourceOffset:rb_c->b.ar.logits + (size_t)rb_lslot * v
                         toBuffer:m->rb
                destinationOffset:rl.logits
                             size:v];
            [bl endEncoding];
        }
        nn_rows_encode(cb, &m->pipes, &m->rows[n], m->w, bufs, ids, n, pick != NULL, m->rows_buf, rb_c ? m->rb : nil,
                       rb_row0, rb_k);
        [cb commit];
        [cb waitUntilCompleted];
        for (int i = 0; i < n; i++) {
            nn_exec_ctx_t *c = rows[i].c;
            c->lslot = (int)((c->b.pos - 1) % 2);
            if (rc == NN_OK) rc = check_cb(c, cb, err, errlen);
            else c->failed = 1;
        }
    }
    if (rc == NN_OK && rb_c) {
        rb_c->rb_valid = 1;
        rb_c->rb_R = n;
        rb_c->rb_row0 = rb_row0;
        rb_c->rb_k = rb_k;
        rb_c->rb_pos = rb_pos;
        rb_c->rb_lslot = rb_lslot;
        m->rb_ctx = rb_c;
    }
    const nn_rows_layout_t L = nn_rows_layout(&m->w->dm, n);
    if (rc == NN_OK && logits)
        memcpy(logits, (const uint8_t *)m->rows_buf.contents + L.logits, (size_t)n * (size_t)m->info.vocab * 4);
    if (rc == NN_OK && pick) memcpy(pick, (const uint8_t *)m->rows_buf.contents + L.pick, (size_t)n * 4);
    return rc;
}

int nn_exec_step_rows(
    nn_exec_model_t *m, const nn_exec_row_t *rows, int n, float *logits, int32_t *pick, char *err, size_t errlen) {
    return step_rows(m, rows, n, logits, pick, 0, err, errlen);
}

int nn_exec_step_rows_capture(
    nn_exec_model_t *m, const nn_exec_row_t *rows, int n, float *logits, int32_t *pick, char *err, size_t errlen) {
    return step_rows(m, rows, n, logits, pick, 1, err, errlen);
}

int nn_exec_model_rows_ok(nn_exec_model_t *m) {
    return m && !nn_exp_rows_unsupported(&m->exp) && !nn_rows_unsupported(m->w);
}

static float rb_bf16(uint16_t x) {
    const uint32_t u = (uint32_t)x << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

int nn_exec_ctx_rollback(nn_exec_ctx_t *c, int64_t pos, char *err, size_t errlen) {
    nn_exec_model_t *m = c->m;
    drain(c);
    if (c->failed) {
        snprintf(err, errlen, "an earlier GPU failure left this context invalid; reset it");
        return NN_E_GPU;
    }
    if (!c->rb_valid || m->rb_ctx != c) {
        snprintf(err, errlen, "no consecutive multi-row step to roll back");
        return NN_E_ARG;
    }
    const int64_t p0 = c->rb_pos, end = p0 + c->rb_k;
    if (pos < p0 || pos > end) {
        snprintf(err, errlen, "position %lld is outside the step's [%lld, %lld]", (long long)pos, (long long)p0,
                 (long long)end);
        return NN_E_ARG;
    }
    if (pos > c->b.pos) {
        snprintf(err, errlen, "position %lld is ahead of the context's %lld", (long long)pos, (long long)c->b.pos);
        return NN_E_ARG;
    }
    if (pos == c->b.pos) return NN_OK;
    if ((int64_t)c->rb_k > nn_kv_rows(m->w->dm.W, c->b.ctx)) {
        snprintf(err, errlen, "a run longer than the local KV ring cannot roll back");
        return NN_E_UNSUPPORTED;
    }
    const int j = (int)(pos - p0);
    int rc = NN_OK;
    if (j < c->rb_k) {
        nn_row rows[NN_ROWS_MAX] = {0};
        for (int i = 0; i < c->rb_k; i++) {
            const int r = c->rb_row0 + i;
            rows[r] = (nn_row){c->b.kv.gpuAddress, c->b.conv.gpuAddress, (int32_t)(p0 + i), c->rb_row0, {0}};
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [m->gpu->queue commandBufferWithUnretainedReferences];
            nn_rows_restore_encode(cb, &m->rows[c->rb_R], m->w, &c->b, rows, c->rb_R, c->rb_row0 + j, c->rb_k - j,
                                   m->rb);
            [cb commit];
            rc = check_cb(c, cb, err, errlen);
        }
        if (rc != NN_OK) return rc;
    }

    const uint8_t *cap = m->rb.contents;
    const nn_rollback_layout_t rl = nn_rollback_layout(&m->w->dm);
    uint8_t *conv = c->b.conv.contents;
    for (int v = 0; v < NN_VISITS; v++)
        for (int s = 0; s < 4; s++) {
            const size_t C = s < 2 ? (size_t)(m->w->dm.G * m->w->dm.d) : (size_t)m->w->dm.D;
            const uint16_t *in = (const uint16_t *)(cap + nn_rollback_conv_off(&m->w->dm, v, s));
            const float *pre = (const float *)(cap + rl.state + c->b.conv_off[v][s]);
            float *out = (float *)(conv + c->b.conv_off[v][s]);
            for (size_t ch = 0; ch < C; ch++) {
                float m3, m2, m1;
                if (j >= 3) {
                    const size_t base = (size_t)c->rb_row0 + (size_t)j;
                    m3 = rb_bf16(in[(base - 3) * C + ch]);
                    m2 = rb_bf16(in[(base - 2) * C + ch]);
                    m1 = rb_bf16(in[(base - 1) * C + ch]);
                } else {
                    m3 = pre[ch];
                    m2 = pre[C + ch];
                    m1 = pre[2 * C + ch];
                    for (int i = 0; i < j; i++) {
                        const float x = rb_bf16(in[((size_t)c->rb_row0 + (size_t)i) * C + ch]);
                        m3 = m2;
                        m2 = m1;
                        m1 = x;
                    }
                }
                out[ch] = m3;
                out[C + ch] = m2;
                out[2 * C + ch] = m1;
            }
        }

    const size_t V = (size_t)m->info.vocab;
    int slot = c->rb_lslot;
    const float *lg = (const float *)(cap + rl.logits);
    if (j) {
        const nn_rows_layout_t L = nn_rows_layout(&m->w->dm, c->rb_R);
        slot = (int)((pos - 1) % 2);
        lg = (const float *)((const uint8_t *)m->rows_buf.contents + L.logits + (size_t)(c->rb_row0 + j - 1) * V * 4);
    }
    memcpy((uint8_t *)c->b.arena.contents + c->b.ar.logits + (size_t)slot * V * 4, lg, V * 4);
    c->lslot = slot;
    c->b.pos = pos;
    return NN_OK;
}

const struct nn_ctx_bufs *nn_exec_ctx_bufs(const nn_exec_ctx_t *c) { return &c->b; }

const void *nn_exec_model_rb(const nn_exec_model_t *m, size_t *len) {
    if (!m->rb) return NULL;
    *len = m->rb.length;
    return m->rb.contents;
}

int nn_exec_ctx_trace(nn_exec_ctx_t *c, int on) { return nn_ctx_bufs_trace(&c->b, c->m->gpu, &c->m->w->dm, on); }

const float *nn_exec_trace_h(const nn_exec_ctx_t *c) { return c->b.trace_h ? c->b.trace_h.contents : NULL; }

const void *nn_exec_trace_route(const nn_exec_ctx_t *c) { return c->b.trace_route ? c->b.trace_route.contents : NULL; }

const float *nn_exec_trace_y(const nn_exec_ctx_t *c) {
    return (const float *)((const char *)c->b.arena.contents + c->b.ar.yf);
}

const float *nn_exec_trace_ph(const nn_exec_ctx_t *c) { return c->b.trace_ph ? c->b.trace_ph.contents : NULL; }

const int32_t *nn_exec_trace_pr(const nn_exec_ctx_t *c) { return c->b.trace_pr ? c->b.trace_pr.contents : NULL; }
