/* Backend abstraction for heterogeneous execution on Apple Silicon.
 *
 * A backend is a v-table of compute operations. The runtime maintains a
 * registry and a selected backend. Operations can be NULL; the dispatcher
 * falls back to the CPU-exact backend.
 */
#ifndef NN_BACKEND_H
#define NN_BACKEND_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque thread-pool handles reused from the existing code. */
struct nn_tp;
struct nn_pw;

#define NN_GEMM_HANDLE_BYTES 64

typedef struct nn_backend_t {
    const char *name;

    /* Returns non-zero if this backend can run on the current machine. */
    int (*available)(void);

    /* y[out] = W[out][in] * x[in]. W is row-major bf16 bit patterns. */
    int (*matmul_bf16)(float *y, const float *x, const uint16_t *W,
                       int in, int out);

    /* y[out] = Wf[out][in] * x[in]. Wf is row-major f32 (pre-widened). */
    int (*matmul_f32)(float *y, const float *x, const float *Wf,
                      int in, int out);

    /* Y[T][out] = X[T][in] * Wf[out][in]^T. X is row-major [T][in]. */
    int (*matmul_f32_T)(float *Y, const float *X, const float *Wf,
                        int in, int out, int T);

    /* Optional: Y[T][out] = X[T][in] * W[out][in]^T with W as row-major
     * bf16 bit patterns (the natural weight layout - no widened copy).
     * NULL, or -1 for a declined shape -> the caller keeps its own path. */
    int (*matmul_bf16_T)(float *Y, const float *X, const uint16_t *W,
                         int in, int out, int T);

    /* Optional ASYNC strided form of matmul_bf16_T (heterogeneous splits):
     * begin encodes+commits Y[T][0..out) with row stride ldy and returns at
     * once; end waits (and copies back when Y was not zero-copy). handle is
     * an opaque NN_GEMM_HANDLE_BYTES-byte caller-owned buffer. Between begin
     * and end the caller must not touch X, W, or the written Y columns. */
    int (*gemm_bf16_T_begin)(float *Y, int ldy, const float *X,
                             const uint16_t *W, int in, int out, int T,
                             void *handle);
    int (*gemm_bf16_T_end)(void *handle);

    /* Optional: rmsnorm(out, x, w, n, eps). NULL -> use reference. */
    int (*rmsnorm)(float *out, const float *x, const float *w,
                   int n, float eps);

    /* Optional: softmax(s, n). NULL -> use reference. */
    int (*softmax)(float *s, int n);

    /* Optional: rope(v, pos, hd, n_heads, theta). NULL -> use reference. */
    int (*rope)(float *v, int pos, int hd, int n_heads, float theta);

    /* Optional: Q8_0 row-by-row GEMV. NULL -> use reference. */
    int (*q8_gemv)(float *y, const float *x, const int8_t *wq,
                   const float *ws, int in, int out, void *pool);
} nn_backend_t;

/* Register and select backends. */
int  nn_backend_register(const nn_backend_t *b);
const nn_backend_t *nn_backend_get(const char *name);
const nn_backend_t *nn_backend_current(void);
int  nn_backend_select(const char *name);

/* Dispatch to the selected backend, falling back to the CPU backend.
 * Returns 0 on success, -1 if no backend could run the operation. */
int nn_backend_matmul_bf16(float *y, const float *x, const uint16_t *W,
                           int in, int out);
int nn_backend_matmul_f32(float *y, const float *x, const float *Wf,
                          int in, int out);
int nn_backend_matmul_f32_T(float *Y, const float *X, const float *Wf,
                            int in, int out, int T);
/* bf16-weight GEMM: NO CPU fallback - returns -1 when the selected backend
 * has no such kernel or declines the shape; callers keep their own path. */
int nn_backend_matmul_bf16_T(float *Y, const float *X, const uint16_t *W,
                             int in, int out, int T);
int nn_backend_gemm_bf16_T_begin(float *Y, int ldy, const float *X,
                                 const uint16_t *W, int in, int out, int T,
                                 void *handle);
int nn_backend_gemm_bf16_T_end(void *handle);
int nn_backend_rmsnorm(float *out, const float *x, const float *w,
                       int n, float eps);
int nn_backend_softmax(float *s, int n);
int nn_backend_rope(float *v, int pos, int hd, int n_heads, float theta);

/* Convenience: name of the currently selected backend. */
const char *nn_backend_name(void);

#ifdef __cplusplus
}
#endif

#endif /* NN_BACKEND_H */
