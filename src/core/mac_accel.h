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

/* P1 prefill flash-attn: generic strided f32 sgemm helpers (Accelerate).
 * Abt: Y[M x N] = A[M x lda] . B[N x ldb]^T (beta=0);
 * NN_acc: Y[M x ldc] += A[M x lda] . B[ldb x N] (beta=1). */
void nn_sgemm_abt_stride(float *Y, const float *A, int lda,
                         const float *B, int ldb, int M, int N, int K);
/* iteration 47: same GEMM with an explicit Y row stride ldc (column-slice
 * output - the CPU half of a heterogeneous GPU+CPU split writes Y[:, ng:]) */
void nn_sgemm_abt_stride_ldc(float *Y, int ldc, const float *A, int lda,
                             const float *B, int ldb, int M, int N, int K);
void nn_sgemm_nn_acc_stride(float *Y, int ldc, const float *A, int lda,
                            const float *B, int ldb, int M, int N, int K);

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
/* W4: int8 GEMM on the resident 4-row q8 tiles via i8mm SMMLA (M4):
 * Y[T x out] = X[T x in] . W[out x in]^T. X is quantized per 32-block
 * once per call (d=amax/127, int8, f32 block scale). Same block math as
 * the q8t gemv, therefore tolerance-class with the SAME re-pin trail.
 * Returns 0 ok, -1 on dims the kernel cannot serve (in%32 or out%4). */
int nn_gemm_q8t_i8mm(float *Y, const float *X, const void *Tq, const void *Sq,
                     int in, int out, int T);
/* W4-real: block_q8_0x4 INTERLEAVED 4x8 tiles (llama's layout) + their
 * i8mm GEMM. The interleave lets SMMLA run at full rate (4 rows x 4 cols x
 * 8 k per 4 instructions); opt-in behind NN_GEMM_I8X8 when measured. */
int nn_repack_q8_tiles_4x8(const uint16_t *src, int8_t *tq, float *qs,
                           int in, int out);
/* P5: sdot-lane 4x4 q8 GEMM + its repack (NN_GEMM_SDOT opt-in; the layout
 * is [vc][row][k4] per (4-tile, 32-block); scales f32 per (row, block)). */
int nn_repack_q8_tiles_sdot(const uint16_t *src, int8_t *tq, float *qs,
                            int in, int out);
int nn_gemm_q8t_sdot4x4(float *Y, const float *X, const void *Tq,
                        const void *Sq, int in, int out, int T);
int nn_gemm_q8t_i8x8(float *Y, const float *X, const void *Tq, const void *Sq,
                     int in, int out, int T);
int nn_gemv_q8t_spin2x(float *y0, float *y1, const float *x0, const float *x1,
                       const void *Tq, const void *Sq, int in, int out, void *pw);
int nn_gemv_q8t_spin(float *y, const float *x, const void *Tq, const void *Sq,
                     int in, int out, void *pw);
int nn_gemv_q8t_gate_spin(float *y, const float *x,
                          const void *T1, const void *S1,
                          const void *T3, const void *S3,
                          float (*act)(float), int in, int out, void *pw);
/* W5a: q|k|v fused INTO ONE spin phase - one x-quant, one barrier, three
 * disjoint outputs (q [out0], k [out1], v [out2]), same per-row kb order
 * as the separate phases => BIT-IDENTICAL outputs (gates must not move). */
int nn_gemv_q8t3_spin(float *y0, float *y1, float *y2, const float *x,
                      const void *Tq, const void *Sq,
                      const void *Tk, const void *Sk,
                      const void *Tv, const void *Sv,
                      int in, int out0, int out1, int out2, void *pw);
int nn_gemv_f16mac_spin(float *y, const nn_f16_t *x, const void *T,
                        int in, int out, void *pw);
/* W1 (k_attn_decode_f16kv): f32-accumulated dot of an f32 q row against an
 * f16 KV row (tolerance-class; used by the NN_KV16 decode attention). */
float nn_dot_f32_f16(const float *q, const uint16_t *k, int hd);
/* C1/W3-lite: f32 x f32 NEON dot (4-wide FMA, tolerance-class) - the
 * prefill attention score kernel; replaces the f64-contract nn_dot4. */
float nn_dot_f32(const float *x, const float *w, int n);
int nn_gemv_f16mac_spin2x(float *y0, float *y1, const nn_f16_t *x0,
                          const nn_f16_t *x1, const void *T,
                          int in, int out, void *pw);

#endif /* NN_MAC_ACCEL_H */
