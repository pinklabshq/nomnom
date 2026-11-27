/* ctx - per-sequence GPU state: KV cache and conv states for each of the 48 visits (docs/inkling2.md
 * §4.1), the activation arena one token's graph runs in, and the optional per-visit trace. ObjC (ARC). */
#ifndef NN_CTX_H
#define NN_CTX_H

#import <Metal/Metal.h>
#include <stddef.h>
#include <stdint.h>

#include "gpu/device.h"
#include "gpu/kv_layout.h"
#include "model/weights.h"

enum { NN_CONV_K, NN_CONV_V, NN_CONV_ATTN, NN_CONV_MLP };

/* Byte offsets into the arena (shared f32 activations, 256-byte aligned). S holds the block list
 * B followed by the running h as consecutive D-vectors, the source layout of attn_res. logits has two
 * f32 [Vu] slots and ids two int32 slots, slot pos % 2 for the token at pos: a decode step can run
 * while the previous step's logits and picked token are still being read. */
typedef struct {
    size_t S, emb, xa, xg, u, qg, k0, v0, dk, dv, q, lrel, o, x2, x2g, y, act, msgs, z, yf, logits, ids;
    size_t yfsnap, xh, proxy_logits, topk_vals, topk_ids, cand_vals, cand_ids, cand_exact;
    size_t att_logits, att_stats, att_part, att_coop, route, amax;
    size_t coop_done, coop_done_bytes; /* attn_coop's per-head handoff counters, inside att_coop */
    size_t total;
} nn_arena_t;

typedef struct nn_ctx_bufs {
    int64_t ctx; /* positions; global visits keep one KV row per position */
    int64_t pos;
    nn_arena_t ar;
    id<MTLBuffer> arena; /* shared */
    id<MTLBuffer> kv;    /* private: per visit [K | V] halves, gpu/kv_layout.h */
    id<MTLBuffer> conv;  /* shared f32: per visit the k, v, attn, mlp input histories [3][C] */
    uint64_t kv_off[NN_VISITS], conv_off[NN_VISITS][4];
    size_t kv_bytes, conv_bytes;
    int trace;
    id<MTLBuffer> trace_h, trace_route; /* shared: f32 [NN_VISITS][D], nn_route [NN_VISITS] */
    /* shared, batched prefill: h f32 [NN_VISITS][ctx][D] and expert ids int32 [NN_VISITS][ctx][k] by position */
    id<MTLBuffer> trace_ph, trace_pr;
} nn_ctx_bufs_t;

/* KV rows per kv head of visit v (gpu/kv_layout.h nn_kv_rows) */
/* bytes per KV element of visit v: global visits take the dims' kv_esize (1 with NOMNOM_EXP_KV_FP8),
 * local visits, whose rings stay small, keep bf16 */
static inline int32_t nn_visit_kv_esize(const nn_dims_t *m, int v) {
    return nn_layer_global(nn_visit_layer(v)) && m->kv_esize == 1 ? 1 : 2;
}

static inline int64_t nn_visit_kv_rows(const nn_dims_t *m, int v, int64_t ctx) {
    return nn_kv_rows(nn_layer_global(nn_visit_layer(v)) ? 0 : (int32_t)m->W, ctx);
}

/* bytes of the conv-state buffer (independent of ctx) */
size_t nn_conv_bytes(const nn_dims_t *dm);
/* bytes a context of ctx positions allocates */
size_t nn_ctx_bytes(const nn_dims_t *dm, int64_t ctx);

/* NN_OK, or NN_E_GPU with err set (the buffers allocated so far are released) */
int nn_ctx_bufs_init(nn_ctx_bufs_t *c, nn_gpu_t *g, const nn_dims_t *dm, int64_t ctx, char *err, size_t errlen);
void nn_ctx_bufs_free(nn_ctx_bufs_t *c);
/* zeroes the conv states and the position; the GPU must be idle on this context */
void nn_ctx_bufs_reset(nn_ctx_bufs_t *c);
int nn_ctx_bufs_trace(nn_ctx_bufs_t *c, nn_gpu_t *g, const nn_dims_t *dm, int on);

#endif /* NN_CTX_H */
