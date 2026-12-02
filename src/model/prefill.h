/* prefill - encodes a chunk of T consecutive prompt tokens through the 48 visits with the batched
 * kernels (docs/inkling2.md §3.6): visit v runs for every token of the chunk before visit v + 1.
 * Afterwards the KV caches, conv states and position are those T decode steps would leave. ObjC (ARC). */
#ifndef NN_PREFILL_H
#define NN_PREFILL_H

#import <Metal/Metal.h>
#include <stddef.h>
#include <stdint.h>

#include "model/ctx.h"
#include "model/graph.h"
#include "model/weights.h"

/* prompt rows whose logits one head pass computes (f32 [rows, Vu] in the head buffer) */
#define NN_PF_HEAD_ROWS 64

/* Byte offsets into the prefill scratch for a chunk of T tokens. Activations are token-major f32
 * [T, n]; the block list S holds NN_ATTN_RES_MAX_SRC [T, D] slots (B ++ [h], as attn_res_T reads
 * them). Everything lives within one chunk: no scratch state crosses chunks. lb, lrel_T's bias
 * table, shares umsg's bytes: the message gates of a visit run before its attention or after it.
 * lgs, attn_prefill's stored logits, shares act and dout's: the experts run after attention. */
typedef struct {
    size_t S, sprev, msgs, xa, xg, u, qg, k0, v0, dk, dv, q, r, lb, kc, vc, o;
    size_t umsg, z, zr, rids, rw, hdr, off, list, tiles, act, dout, lgs;
    size_t kpart, kcnt; /* split-K GEMM partials and tile counters (gpu/abi.h gemm_*) */
    size_t total;
} nn_pf_layout_t;

nn_pf_layout_t nn_pf_layout(const nn_dims_t *m, int T);

enum { NN_PF_LOGITS = 1, NN_PF_ROWS = 2 };

/* Encodes ids[0..T) at positions c->pos.. and advances c->pos by T. NN_PF_LOGITS runs T7-T8 for the
 * last token into logits slot (c->pos + T - 1) % 2 of the arena; NN_PF_ROWS leaves the final-norm
 * output of every token for nn_pf_encode_rows. With c->trace, h after each visit and each visit's
 * expert ids of every token go to c->trace_ph and c->trace_pr. With xhop, embed_slot selects one of the
 * two large embedding-staging slots and one expert-cache hop follows every visit's grouping pass. */
void nn_pf_encode(id<MTLCommandBuffer> cb,
                  const nn_pipes_t *p,
                  const nn_weights_t *w,
                  nn_ctx_bufs_t *c,
                  id<MTLBuffer> scratch,
                  const int32_t *ids,
                  int T,
                  int embed_slot,
                  int flags,
                  nn_xhop_t *xhop);

/* logits f32 [n, Vu] into out for rows r0 .. r0 + n - 1 of the chunk of T tokens nn_pf_encode ran
 * with NN_PF_ROWS; n <= NN_PF_HEAD_ROWS */
void nn_pf_encode_rows(id<MTLCommandBuffer> cb,
                       const nn_pipes_t *p,
                       const nn_weights_t *w,
                       id<MTLBuffer> scratch,
                       int T,
                       int r0,
                       int n,
                       id<MTLBuffer> out);

#endif /* NN_PREFILL_H */
