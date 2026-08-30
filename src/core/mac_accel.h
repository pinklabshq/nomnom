/* macOS Accelerate-backed fast matmul - throughput path.
 *
 * Apple's BLAS uses the AMX coprocessor and threads internally on M-series.
 * We feed it bf16 weights widened to f32 once per call (cached buffer) and
 * let cblas drive the math. NOT bit-identical to the fixed-order CPU kernels
 * and explicitly not required to be - the throughput path trades reproducibility
 * for speed (see project direction).
 */
#ifndef NN_MAC_ACCEL_H
#define NN_MAC_ACCEL_H

#include <stddef.h>
#include <stdint.h>

/* y[out] = W[out x in] . x via Accelerate (available only under __APPLE__).
 * Returns 0 if it ran, -1 if this build lacks the Accelerate path. */
int nn_matmul_bf16_mac(float *y, const float *x, const uint16_t *W,
                       int in, int out);

/* T1: sgemm on a PRE-WIDENED f32 copy of W (the widen is the dominant
 * decode cost - 4-10x per microbench at nomnom's dims). The caller owns Wf
 * (typically widened once at model load, resident mode only); passing NULL
 * routes to nn_matmul_bf16_mac (the fallback keeps working unchanged). */
int nn_matmul_bf16_mac_cached(float *y, const float *x, const float *Wf,
                              int in, int out);
int nn_matmul_bf16_mac_cached_rows(float *y, const float *x,
                                   const float *Wf, int in,
                                   int out_start, int out_n);

/* Gap D: batched - Y[T x out] = X[T x in] . Wf[out x in]^T as ONE GEMM
 * (ColMajor: Y^T = X^T * W^T reusing the same row-major [out x in] Wf). */
int nn_matmul_bf16_mac_cached_T(float *Y, const float *X, const float *Wf,
                                int in, int out, int T);

/* NN_Q8 opt-in: Q8_0 (block-32 int8 + f32 scale) throughput path - a
 * bandwidth lever, tolerance-correct like the Accelerate backend, NOT
 * bit-identity. wq rows are blocks of 32 int8 (row-major over out); ws is
 * one f32 scale per (row, block). tp is an nn_tp_t* (row slices; NULL
 * serializes). */
int nn_quant_q8_0(const uint16_t *Wbf16, int in, int out, int8_t *wq,
                  float *ws);
int nn_gemv_q8_pooled(float *y, const float *x, const int8_t *wq,
                      const float *ws, int in, int out, void *tp);
int nn_gemv_q8_spin(float *y, const float *x, const int8_t *wq,
                    const float *ws, int in, int out, void *pw);
int nn_gemv_fp16_spin(float *y, const float *x, const void *Wh,
                      int in, int out, void *pw);
/* tiled fp16 constants (shared with model.c load-time repack) */
#ifndef NN_F16_TILES
#define NN_F16_TILES 4
#define NN_F16_KB 64
#endif

/* tiled fp16: repack into [row-block][k-block][4x64] contiguous tiles, then
 * a perfectly-sequential per-worker stream (DRAM row-buffer friendly). */
int nn_repack_fp16_tiles(const uint16_t *src, uint16_t *dst, int in, int out);
int nn_gemv_fp16_tiled_spin(float *y, const float *x, const void *Tt,
                            int in, int out, void *pw);
int nn_gemv_fp16_tiled_spin2(float *y1, float *y2, const float *x,
                             const void *T1, const void *T2,
                             int in, int out, void *pw);
int nn_gemv_bf16_tiled_spin2x(float *y0, float *y1, const float *x0,
                              const float *x1, const void *T,
                              int in, int out, void *pw);
#ifndef NN_F16_T_DEFINED
#define NN_F16_T_DEFINED
typedef uint16_t nn_f16_t;

#endif

int nn_repack_q8_tiles(const uint16_t *src, int8_t *tq, float *qs,
                       int in, int out);
int nn_gemv_q8t_spin2x(float *y0, float *y1, const float *x0, const float *x1,
                       const void *Tq, const void *Sq, int in, int out, void *pw);
int nn_gemv_q8t_spin(float *y, const float *x, const void *Tq, const void *Sq,
                     int in, int out, void *pw);
int nn_gemv_q8t_gate_spin(float *y, const float *x,
                          const void *T1, const void *S1,
                          const void *T3, const void *S3,
                          float (*act)(float), int in, int out, void *pw);
int nn_gemv_f16mac_spin(float *y, const nn_f16_t *x, const void *T,
                        int in, int out, void *pw);
int nn_gemv_f16mac_spin2x(float *y0, float *y1, const nn_f16_t *x0,
                          const nn_f16_t *x1, const void *T,
                          int in, int out, void *pw);
int nn_gemm_q8_pooled(float *Y, const float *X, const int8_t *wq,
                      const float *ws, int in, int out, int T, void *tp);

#endif /* NN_MAC_ACCEL_H */
