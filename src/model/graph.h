/* graph - encodes one token of the Inkling-2-Mini forward pass (docs/inkling2.md §3.1-§3.5) into a
 * command buffer. ObjC (ARC). */
#ifndef NN_GRAPH_H
#define NN_GRAPH_H

#import <Metal/Metal.h>
#include <stddef.h>
#include <stdint.h>

#include "gpu/abi.h"
#include "gpu/device.h"
#include "model/ctx.h"
#include "model/exp.h"
#include "model/weights.h"

/* the batched prefill kernels (model/prefill.h) */
typedef struct {
    id<MTLComputePipelineState> gemm[3][2][2]; /* [bf16, nvfp4, mxfp8][round][softcap] */
    id<MTLComputePipelineState> w13[2], w2[2]; /* NN_QFMT_* */
    id<MTLComputePipelineState> route, group, sum, qr, lrel, sconv, attn_res, msg_norm;
    id<MTLComputePipelineState> kv[2], commit[2]; /* [local, global visit] */
    id<MTLComputePipelineState> attn[2];          /* attn_prefill, [NN_FC_APF_STORE] (local visits) */
    id<MTLComputePipelineState> msg_out[2];       /* bf16, NVFP4 controllers */
    id<MTLComputePipelineState> embed[2];         /* NN_EMBED_* */
} nn_pf_pipes_t;

typedef struct {
    id<MTLComputePipelineState> gemv[3][2];  /* [bf16, nvfp4, mxfp8][softcap], all bf16-rounding */
    id<MTLComputePipelineState> seg[2][2];   /* gemv_seg_[bf16, nvfp4][sconv epilogue] */
    id<MTLComputePipelineState> embed[2][2]; /* [NN_EMBED_*][row from the ids slot] */
    id<MTLComputePipelineState> rmsw, attn_res, attn_res_norm, msg_down, msg_out, msg_down_q, msg_out_q, qr, kv, qk, pv,
        out, attn_fused[2], attn_coop[2], router, argmax;
    int attn_coop_slices;
    id<MTLComputePipelineState> upx, uproxy, utopk, utopk_merge, urerank;
    int unembed_proxy;                         /* NOMNOM_EXP_UNEMBED_PROXY K, 0 off */
    id<MTLComputePipelineState> w13[2], w2[2]; /* NN_QFMT_*; w2 with the MLP conv epilogue */
    nn_router_args route;                      /* E, D, k, route_scale and the pruning knobs */
    int route_prune;                           /* router and experts built with NN_FC_ROUTE_PRUNE */
    nn_pf_pipes_t pf;
} nn_pipes_t;

/* NN_OK, or NN_E_GPU naming the kernel that failed to build. x (may be NULL) are the experimental
 * knobs: the TOPK* ones build the router and experts with NN_FC_ROUTE_PRUNE. */
int nn_pipes_init(nn_pipes_t *p, nn_gpu_t *g, const nn_dims_t *dm, const nn_exp_t *x, char *err, size_t errlen);
void nn_pipes_free(nn_pipes_t *p);

enum { NN_GRAPH_LOGITS = 1, NN_GRAPH_PICK = 2 };

/* Encodes one token at position c->pos and advances it. The token is id, or with id < 0 the one the
 * step at c->pos - 1 picked. NN_GRAPH_LOGITS runs the final AttnRes, norm and unembedding (T7, T8),
 * writing f32 [Vu] to logits slot c->pos % 2; NN_GRAPH_PICK also writes their argmax (the greedy next
 * token) to ids slot c->pos % 2. One serial compute encoder (with blits in between when c->trace)
 * covers the whole token. Every visit is the chain AttnRes + norm, the q/k/v projections in one
 * launch, attention, wo + the attention conv, AttnRes + norm, router, w13, w2 + the MLP conv; loop
 * passes 2 and 3 add the message gates. */
void nn_graph_encode(
    id<MTLCommandBuffer> cb, const nn_pipes_t *p, const nn_weights_t *w, nn_ctx_bufs_t *c, int32_t id, int flags);

/* Only the unembedding of an already computed final normed state: yfsnap slot `slot` into logits
 * slot `slot`, with factor, bf16 rounding and softcap. Used when a greedy proxy step's full logits
 * are requested after the fact. */
void nn_graph_encode_unembed(
    id<MTLCommandBuffer> cb, const nn_pipes_t *p, const nn_weights_t *w, nn_ctx_bufs_t *c, int slot);

#endif /* NN_GRAPH_H */
