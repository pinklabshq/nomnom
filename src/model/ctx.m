#include "model/ctx.h"

#include <stdio.h>
#include <string.h>

#include "gpu/abi.h"
#include "gpu/kv_layout.h"
#include "nomnom/nomnom.h"

static size_t take(size_t *top, size_t n) {
    const size_t at = *top;
    *top = (at + n + 255) / 256 * 256;
    return at;
}

static nn_arena_t arena_layout(const nn_dims_t *m, int64_t ctx) {
    const size_t D = (size_t)m->D, Dq = (size_t)(m->H * m->d), Dkv = (size_t)(m->G * m->d), H = (size_t)m->H;
    nn_arena_t a = {0};
    size_t top = 0;
    a.S = take(&top, NN_ATTN_RES_MAX_SRC * D * 4);
    a.emb = take(&top, D * 4);
    a.xa = take(&top, 3 * D * 4);
    a.xg = take(&top, 3 * D * 4);
    a.u = take(&top, 3 * D * 4);
    a.qg = take(&top, (2 * Dq + H * (size_t)m->R + H) * 4);
    a.k0 = take(&top, Dkv * 4);
    a.v0 = take(&top, Dkv * 4);
    a.dk = take(&top, (size_t)m->G * 4 * 4);
    a.dv = take(&top, (size_t)m->G * 4 * 4);
    a.q = take(&top, Dq * 4);
    a.lrel = take(&top, H * (size_t)m->X * 4);
    a.o = take(&top, Dq * 4);
    a.x2 = take(&top, D * 4);
    a.x2g = take(&top, D * 4);
    a.y = take(&top, D * 4);
    a.act = take(&top, (size_t)(m->k * m->I) * 4);
    a.msgs = take(&top, 4 * NN_LOOP_LAYERS * D * 4);
    a.z = take(&top, 4 * (size_t)m->rank * 4);
    a.yf = take(&top, D * 4);
    a.logits = take(&top, 2 * (size_t)m->Vu * 4);
    a.ids = take(&top, 2 * sizeof(int32_t));
    a.att_logits = take(&top, nn_attn_logits_bytes((int32_t)H, ctx)); /* a query attends at most ctx keys */
    a.att_stats = take(&top, nn_attn_stats_bytes((int32_t)H));
    a.att_part = take(&top, nn_attn_part_bytes((int32_t)H, (int32_t)m->d));
    a.route = take(&top, sizeof(nn_route));
    a.total = top;
    return a;
}

static size_t kv_layout(const nn_dims_t *m, int64_t ctx, uint64_t *off) {
    size_t top = 0;
    for (int v = 0; v < NN_VISITS; v++) {
        const size_t at = take(&top, nn_kv_visit_bytes((int32_t)m->G, (int32_t)m->d, nn_visit_kv_rows(m, v, ctx)));
        if (off) off[v] = at;
    }
    return top;
}

static size_t conv_layout(const nn_dims_t *m, uint64_t off[][4]) {
    size_t top = 0;
    const size_t C[4] = {(size_t)(m->G * m->d), (size_t)(m->G * m->d), (size_t)m->D, (size_t)m->D};
    for (int v = 0; v < NN_VISITS; v++)
        for (int s = 0; s < 4; s++) {
            const size_t at = take(&top, 3 * C[s] * 4);
            if (off) off[v][s] = at;
        }
    return top;
}

size_t nn_ctx_bytes(const nn_dims_t *dm, int64_t ctx) {
    return arena_layout(dm, ctx).total + kv_layout(dm, ctx, NULL) + conv_layout(dm, NULL);
}

int nn_ctx_bufs_init(nn_ctx_bufs_t *c, nn_gpu_t *g, const nn_dims_t *dm, int64_t ctx, char *err, size_t errlen) {
    c->ctx = ctx;
    c->pos = 0;
    c->ar = arena_layout(dm, ctx);
    c->kv_bytes = kv_layout(dm, ctx, c->kv_off);
    c->conv_bytes = conv_layout(dm, c->conv_off);
    c->arena = nn_gpu_alloc(g, c->ar.total, 0);
    c->kv = nn_gpu_alloc(g, c->kv_bytes, 1);
    c->conv = nn_gpu_alloc(g, c->conv_bytes, 0);
    if (!c->arena || !c->kv || !c->conv) {
        snprintf(err, errlen, "context buffers (%zu + %zu + %zu bytes) could not be allocated", c->ar.total,
                 c->kv_bytes, c->conv_bytes);
        nn_ctx_bufs_free(c);
        return NN_E_GPU;
    }
    return NN_OK;
}

void nn_ctx_bufs_free(nn_ctx_bufs_t *c) {
    c->arena = nil;
    c->kv = nil;
    c->conv = nil;
    c->trace_h = nil;
    c->trace_route = nil;
    c->trace_ph = nil;
    c->trace_pr = nil;
}

void nn_ctx_bufs_reset(nn_ctx_bufs_t *c) {
    /* §3.6: short convs start from zero history at sequence start */
    memset(c->conv.contents, 0, c->conv_bytes);
    c->pos = 0;
}

int nn_ctx_bufs_trace(nn_ctx_bufs_t *c, nn_gpu_t *g, const nn_dims_t *dm, int on) {
    if (on && !c->trace_h) {
        const size_t n = (size_t)NN_VISITS * (size_t)c->ctx;
        c->trace_h = nn_gpu_alloc(g, (size_t)(NN_VISITS * dm->D) * 4, 0);
        c->trace_route = nn_gpu_alloc(g, NN_VISITS * sizeof(nn_route), 0);
        c->trace_ph = nn_gpu_alloc(g, n * (size_t)dm->D * 4, 0);
        c->trace_pr = nn_gpu_alloc(g, n * (size_t)dm->k * 4, 0);
        if (!c->trace_h || !c->trace_route || !c->trace_ph || !c->trace_pr) {
            c->trace_h = c->trace_route = c->trace_ph = c->trace_pr = nil;
            return NN_E_GPU;
        }
    }
    c->trace = on;
    return NN_OK;
}
