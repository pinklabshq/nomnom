/* ref_kernels - scalar f64-accumulating references for every GPU kernel.
 *
 * These are the ground truth the Metal kernel tests compare against
 * (metal-kernels spec). All hot loops accumulate in f64 unless the contract
 * rounds (f16 outputs, bf16 inputs). Layouts match the .nnq v2 artifact.
 */
#ifndef NN_REF_KERNELS_H
#define NN_REF_KERNELS_H

#include <stddef.h>
#include <stdint.h>

/* ---- dequant: Q4A_G64 / Q8A_G64 regions -> f32 [N][K] ---- */
/* region A: Q4 nibble words (N*K/8 u32) or Q8 bytes (N*K); region B: N*K/64 u32
 * words, low 16 = binary16 scale, high 16 = binary16 bias */
void nn_ref_dequant_q4(const uint32_t *a, const uint32_t *bword,
                       int64_t N, int64_t K, float *out);
void nn_ref_dequant_q8(const uint8_t *a, const uint32_t *bword,
                       int64_t N, int64_t K, float *out);

/* ---- gemv: y[N] = W[N][K]·x[K] (+bias[N]); f64 accumulation ---- */
/* w_a/w_b: quantized weight regions; x: f32 activations */
void nn_ref_gemv_q4(const uint32_t *w_a, const uint32_t *w_b, int64_t N, int64_t K,
                    const float *x, const float *bias, float *y);
void nn_ref_gemv_q8(const uint8_t *w_a, const uint32_t *w_b, int64_t N, int64_t K,
                    const float *x, const float *bias, float *y);

/* ---- gemm: Y[T][N] = X[T][K]·W[N][K]ᵀ (+bias); X bf16-rounded, f64 acc ---- */
void nn_ref_gemm_q4(const float *x, int64_t T, const uint32_t *w_a, const uint32_t *w_b,
                    int64_t N, int64_t K, const float *bias, float *y);
void nn_ref_gemm_q8(const float *x, int64_t T, const uint8_t *w_a, const uint32_t *w_b,
                    int64_t N, int64_t K, const float *bias, float *y);

/* ---- resid_rms: x[H] += y[H]; xn = rms(x)·γ (f16-rounded output) ---- */
/* flags: gamma_plus_one (Gemma (1+γ)), skip_resid (no x += y) */
void nn_ref_resid_rms(const float *y, float *x, const float *gamma, int64_t H,
                      float eps, int gamma_plus_one, int skip_resid, float *xn);

/* ---- rope: NeoX pairs (i, i+D/2) with a precomputed cos/sin table ---- */
/* table[ctx][D/2]: cos, then sin (f32); applies to one head's D values */
void nn_ref_rope_neox(float *q, float *k, int64_t n_heads, int64_t n_kv_heads,
                      int64_t D, int64_t pos, const float *cos_sin_table);

/* ---- attn_dec: GQA decode attention, f64 with f16 K/V inputs ----
 * q: [heads][D] (already roped); cache: [kv_heads][ctx][D] f16;
 * out: [heads][D] f32. Causal: keys 0..pos inclusive. */
void nn_ref_attn_dec(const float *q, const uint16_t *kcache, const uint16_t *vcache,
                     int64_t n_heads, int64_t n_kv_heads, int64_t D, int64_t pos,
                     float *out);

/* ---- attn_prefill: causal attention for T rows from pos0 ----
 * q: [T][heads][D]; cache: [kv_heads][ctx][D] f16 (keys pos0..pos0+T-1 used);
 * out: [T][heads][D] f32 */
void nn_ref_attn_prefill(const float *q, const uint16_t *kcache, const uint16_t *vcache,
                         int64_t T, int64_t n_heads, int64_t n_kv_heads, int64_t D,
                         int64_t pos0, float *out);

/* ---- activations / reductions ---- */
void nn_ref_silu(const float *x, int64_t n, float *out);
void nn_ref_gelu_tanh(const float *x, int64_t n, float *out);
void nn_ref_softmax(const float *x, int64_t n, float *out);
/* total order: strict >, ties -> smallest index */
int64_t nn_ref_argmax(const float *x, int64_t n);

/* bf16 round (RNE) helper - used by the gemm reference for bf16 inputs */
float nn_ref_bf16_round(float f);

#endif /* NN_REF_KERNELS_H */
