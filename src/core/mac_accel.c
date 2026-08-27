/* macOS Accelerate-backed fast matmul. See mac_accel.h. */
#include "mac_accel.h"

#if defined(__APPLE__)
#include <stdlib.h>
#define ACCELERATE_NEW_LAPACK 1       /* ILP64 CBLAS interface */
#define ACCELERATE_LAPACK_ILP64 1
#include "Accelerate/Accelerate.h"

/* cached widened weight buffer, grown on demand */
static float  *g_wf = NULL;
static size_t  g_wfcap = 0;

static float b2f(uint16_t h) {
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)h << 16;   /* bf16 -> f32 is an exact left shift */
    return v.f;
}

int nn_matmul_bf16_mac(float *y, const float *x, const uint16_t *W,
                       int in, int out) {
    const size_t need = (size_t)in * (size_t)out;
    if (need > (1u << 28)) return -1;      /* sanity cap */
    if (need > g_wfcap) {
        float *nf = realloc(g_wf, need * sizeof(float));
        if (!nf) return -1;
        g_wf = nf;
        g_wfcap = need;
    }
    for (size_t i = 0; i < need; i++) g_wf[i] = b2f(W[i]);
    /* y = W x with W [out x in] row-major, x a column vector of length in,
     * so it is a gemm with M=out, N=1, K=in. sgemm (not sgemv) is the
     * maintained entry point and is threaded + AMX-backed by Accelerate. */
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                out, 1, in, 1.0f, g_wf, in, x, 1, 0.0f, y, 1);
    return 0;
}

/* T1: caller pre-widened Wf (f32 row-major [out x in]) - no widen per call.
 * Same numerics as nn_matmul_bf16_mac (the two paths differ only in when
 * the widen happens; values identical -> within the same tolerance). */
int nn_matmul_bf16_mac_cached(float *y, const float *x, const float *Wf,
                              int in, int out) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                out, 1, in, 1.0f, Wf, in, x, 1, 0.0f, y, 1);
    return 0;
}

/* Y[T x out] = X[T x in] . Wf^T (Wf row-major [out x in], reused as-is):
 * RowMajor sgemm with B transposed. */
int nn_matmul_bf16_mac_cached_T(float *Y, const float *X, const float *Wf,
                                int in, int out, int T) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                T, out, in, 1.0f, X, in, Wf, in, 0.0f, Y, out);
    return 0;
}
#else
/* portable stub: must never be called on non-Apple builds */
int nn_matmul_bf16_mac(float *y, const float *x, const uint16_t *W,
                       int in, int out) { (void)y; (void)x; (void)W; (void)in; (void)out; return -1; }
int nn_matmul_bf16_mac_cached(float *y, const float *x, const float *Wf,
                              int in, int out) { (void)y; (void)x; (void)Wf; (void)in; (void)out; return -1; }
int nn_matmul_bf16_mac_cached_T(float *Y, const float *X, const float *Wf,
                                int in, int out, int T) { (void)Y; (void)X; (void)Wf; (void)in; (void)out; (void)T; return -1; }
#endif
