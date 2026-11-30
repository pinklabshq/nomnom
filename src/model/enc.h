/* enc - helpers the decode graph, the batched prefill and the context layout share. ObjC (ARC). */
#ifndef NN_ENC_H
#define NN_ENC_H

#import <Metal/Metal.h>
#include <stddef.h>
#include <stdint.h>

#include "gpu/abi.h"
#include "model/graph.h"
#include "model/prof.h"

/* offset of an n-byte block at *top, which advances to the next 256-byte boundary past it */
static inline size_t nn_take(size_t *top, size_t n) {
    const size_t at = *top;
    *top = (at + n + 255) / 256 * 256;
    return at;
}

static inline NSUInteger nn_cdiv(int64_t a, int64_t b) { return (NSUInteger)((a + b - 1) / b); }

static inline void nn_set_buf(id<MTLComputeCommandEncoder> e, id<MTLBuffer> b, NSUInteger off, NSUInteger i) {
    [e setBuffer:b offset:off atIndex:i];
}

static inline void nn_set_bytes(id<MTLComputeCommandEncoder> e, const void *p, NSUInteger n, NSUInteger i) {
    [e setBytes:p length:n atIndex:i];
}

static inline void nn_dispatch(id<MTLComputeCommandEncoder> e,
                               id<MTLComputePipelineState> ps,
                               NSUInteger gx,
                               NSUInteger gy,
                               NSUInteger gz,
                               NSUInteger tg) {
    [e setComputePipelineState:ps];
    [e dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
#ifdef NN_PROFILE
    nn_prof_dispatch(ps);
#endif
}

/* y = bf16(W x) of one token, softcapped by softcap when cap; x and y are f32 at xo and yo in b */
static inline void nn_gemv(id<MTLComputeCommandEncoder> e,
                           const nn_pipes_t *p,
                           const nn_wt_t *t,
                           id<MTLBuffer> b,
                           size_t xo,
                           size_t yo,
                           float softcap,
                           int cap) {
    const int bf = t->fmt == NN_FMT_BF16;
    nn_set_buf(e, b, xo, bf ? NN_GEMV_BUF_X : NN_GEMVQ_BUF_X);
    nn_set_buf(e, b, yo, bf ? NN_GEMV_BUF_Y : NN_GEMVQ_BUF_Y);
    nn_set_buf(e, t->buf, t->off, bf ? NN_GEMV_BUF_W : NN_GEMVQ_BUF_W);
    if (bf) {
        const nn_gemv_args a = {(int32_t)t->rows, (int32_t)t->cols, 0, softcap};
        nn_set_bytes(e, &a, sizeof a, NN_GEMV_BUF_ARGS);
        nn_dispatch(e, p->gemv[0][cap], nn_cdiv(t->rows, NN_GEMV_ROWS_PER_TG), 1, 1, NN_GEMV_TG);
        return;
    }
    const nn_gemvq_args a = {(int32_t)t->rows, (int32_t)t->cols, 0, softcap, t->factor};
    nn_set_buf(e, t->sbuf, t->soff, NN_GEMVQ_BUF_S);
    nn_set_bytes(e, &a, sizeof a, NN_GEMVQ_BUF_ARGS);
    nn_dispatch(e, p->gemv[t->fmt == NN_FMT_NVFP4 ? 1 : 2][cap], nn_cdiv(t->rows, NN_GEMVQ_ROWS_PER_TG), 1, 1,
                NN_GEMVQ_TG);
}

#endif /* NN_ENC_H */
