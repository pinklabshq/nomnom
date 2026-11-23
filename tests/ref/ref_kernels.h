/* ref_kernels - scalar f64-accumulating references the Metal kernel tests compare against.
 * Weights are bf16 bit patterns; bf16 rounding points follow docs/inkling2.md §6. */
#ifndef NN_REF_KERNELS_H
#define NN_REF_KERNELS_H

#include <stddef.h>
#include <stdint.h>

/* round-to-nearest-even to bf16; inf passes through, NaN stays a quiet NaN */
uint16_t nn_ref_f32_to_bf16(float x);
float nn_ref_bf16_to_f32(uint16_t b);
float nn_ref_bf16_round(float x);

/* y[i] = W[i] . x, W bf16 [N, K]. yabs (may be NULL) gets sum_k |w x|, the scale of the
 * accumulation error. */
void nn_ref_gemv_bf16(const uint16_t *w, const float *x, int64_t N, int64_t K, float *y, float *yabs);

/* out = bf16_round(gamma * x / sqrt(mean(x^2) + eps)) */
void nn_ref_rmsnorm_w(const float *x, const uint16_t *gamma, int64_t D, float eps, float *out);

/* docs/inkling2.md P6: src [n, D], q [nq, D], out [nq, D] */
void nn_ref_attn_res(const float *src, int n, const float *q, int nq, int64_t D, float eps, float *out);

/* docs/inkling2.md P9 for one gate, in its two stages: down bf16 [R, 2D] -> z [R];
 * f, gn bf16 [D, R] with z -> out [D]. nn_ref_msg_input gives down's input u [2D] =
 * [bf16(rms(x)); bf16(rms(m))]. */
void nn_ref_msg_input(const float *x, const float *m, int64_t D, float eps, float *u);
void nn_ref_msg_gate_down(
    const float *x, const float *m, const uint16_t *down, int64_t D, int64_t R, float eps, float *z);
void nn_ref_msg_gate_out(const float *x,
                         const float *m,
                         const uint16_t *f,
                         const uint16_t *gn,
                         const float *z,
                         int64_t D,
                         int64_t R,
                         float *out);

/* total order: strict >, ties -> smallest index */
int64_t nn_ref_argmax(const float *x, int64_t n);

#endif /* NN_REF_KERNELS_H */
