/* kernels — per-class, per-backend kernel tables (Phase F0 freeze).
 *
 * Kernels are picked ONCE at load (plan §1.2): the runtime walks the
 * artifact's tensor classes and fills this table per (class, backend);
 * the forward calls through function pointers. Zero getenv in the
 * forward (C9 lesson); one banner prints the effective configuration.
 *
 * CPU kernels are the bit-exact authority and the Linux path; Apple
 * fast kernels live behind stubs that refuse loudly on other platforms.
 * Every new kernel lands with a fixture that kills a plausible bug
 * (AGENTS.md §8.2).
 */
#ifndef NN_ENGINE_KERNELS_H
#define NN_ENGINE_KERNELS_H

#include "tensor.h"
#include "ops.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    NN_BE_CPU = 0,
    NN_BE_ACCEL,      /* Accelerate/vDSP (macOS)                       */
    NN_BE_METAL,      /* GPU executor shaders                          */
    NN_BE_COUNT
} nn_be_t;

/* Opaque engine context handed to every kernel: arena, pool, KV cache,
 * positions, device handles. Defined in engine.c (F2). */
typedef struct nn_ctx nn_ctx_t;

/* y[out] = W*x[in] (+ bias, + resid) for weight w's class. Exact
 * accumulation order is the kernel's contract; fused epilogues apply
 * in the order bias then resid. Returns 0 or -1 (loud refusal, e.g.
 * dims violating the class geometry — never a silent stale write,
 * A4 lesson). */
typedef int (*nn_gemv_fn)(nn_ctx_t *cx, const nn_tensor_t *w,
                          const void *x, void *y,
                          const void *bias, const void *resid);

/* y[T,out] = X[T,in]*W^T (prefill GEMM); T picked at encode time. */
typedef int (*nn_gemm_fn)(nn_ctx_t *cx, const nn_tensor_t *w,
                          const void *x, void *y, int T,
                          const void *bias, const void *resid);

typedef int (*nn_rms_fn)(nn_ctx_t *cx, const nn_tensor_t *gamma,
                         const void *x, void *y, float eps, int n);
typedef int (*nn_rope_fn)(nn_ctx_t *cx, void *q, void *k, int pos,
                          int n_heads, int head_dim, double theta);
typedef int (*nn_attn_dec_fn)(nn_ctx_t *cx, const void *q, int layer,
                              int pos, void *out); /* split-key + reduce */
typedef int (*nn_attn_pf_fn)(nn_ctx_t *cx, const void *q, int layer,
                             int T, int start_pos, void *out);
typedef int (*nn_act_fn)(nn_ctx_t *cx, const void *g, const void *u,
                         void *hb, int n);       /* silu*mul / relu*mul */
typedef int (*nn_argmax_fn)(nn_ctx_t *cx, const float *logits, int n,
                            int32_t *didx);

typedef struct {
    nn_gemv_fn    gemv;     /* class GEMV (decode)                      */
    nn_gemv_fn    gemv3;    /* fused q|k|v                              */
    nn_gemv_fn    gate;     /* fused w1|w3+act                          */
    nn_gemm_fn    gemm;     /* prefill                                  */
    nn_rms_fn     rms;
    nn_rope_fn    rope;
    nn_attn_dec_fn attn_dec;
    nn_attn_pf_fn attn_pf;
    nn_act_fn     act;
    nn_argmax_fn  argmax;
} nn_kernels_t;

/* Kernel table for (class, backend). NULL entries mean "not yet
 * implemented for this class" — F2/C1/C2 fill them in. The engine
 * refuses to start with a NULL entry on a class the artifact uses. */
const nn_kernels_t *nn_kernels_get(nn_cls_t cls, nn_be_t be);

/* Register (link-time, called from each backend's init). Returns 0. */
int  nn_kernels_register(nn_cls_t cls, nn_be_t be, const nn_kernels_t *k);

#ifdef __cplusplus
}
#endif
#endif /* NN_ENGINE_KERNELS_H */
