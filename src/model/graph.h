/* graph - encodes one token of the Inkling-2-Mini forward pass (docs/inkling2.md §3.1-§3.5) into a
 * command buffer. ObjC (ARC). */
#ifndef NN_GRAPH_H
#define NN_GRAPH_H

#import <Metal/Metal.h>
#include <stddef.h>
#include <stdint.h>

#include "gpu/device.h"
#include "model/ctx.h"
#include "model/weights.h"

typedef struct {
    id<MTLComputePipelineState> gemv[3][2]; /* [bf16, nvfp4, mxfp8][softcap], all bf16-rounding */
    id<MTLComputePipelineState> embed[2];   /* NN_EMBED_* */
    id<MTLComputePipelineState> rmsw, attn_res, msg_down, msg_out, msg_down_q, msg_out_q, qr, kv, qk, pv, out, sconv,
        router;
    id<MTLComputePipelineState> w13[2], w2[2]; /* NN_QFMT_* */
} nn_pipes_t;

/* NN_OK, or NN_E_GPU naming the kernel that failed to build */
int nn_pipes_init(nn_pipes_t *p, nn_gpu_t *g, char *err, size_t errlen);
void nn_pipes_free(nn_pipes_t *p);

/* Encodes token `id` at position c->pos and advances it. The final AttnRes, norm and unembedding
 * (T7, T8) run only with want_logits, writing f32 [Vu] at c->ar.logits. One serial compute
 * encoder (with blits in between when c->trace) covers the whole token. */
void nn_graph_encode(id<MTLCommandBuffer> cb, const nn_pipes_t *p, const nn_weights_t *w, nn_ctx_bufs_t *c, int32_t id,
                     int want_logits);

#endif /* NN_GRAPH_H */
