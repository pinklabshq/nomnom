/* ref_quant - scalar f64-accumulating references for the quantized-weight kernels: the NVFP4 and
 * MXFP8 decoders (docs/inkling2.md §5), router (§3.4 M1-M3), expert stages (M4-M5) and dense GEMV.
 * Dequantization is exact (f64), with f applied per row as the kernels do (§5.2); HF instead rounds
 * each dequantized weight to bf16 at load. */
#ifndef NN_REF_QUANT_H
#define NN_REF_QUANT_H

#include <stdint.h>

/* e2m1 low 4 bits; e4m3fn (0x7F, 0xFF -> NaN); ue8m0 2^(s - 127) (255 -> NaN) */
float nn_ref_e2m1(uint8_t code);
float nn_ref_e4m3(uint8_t b);
float nn_ref_ue8m0(uint8_t s);

/* one [N, K] matrix in the layout of src/gpu/abi.h; f is the NVFP4 factor (ignored for MXFP8) */
typedef struct {
    int fmt; /* NN_QFMT_* */
    int64_t N, K;
    const uint8_t *codes, *scales;
    float f;
} nn_ref_qmat;

double nn_ref_q_weight(const nn_ref_qmat *m, int64_t r, int64_t c);

/* row r . x, times f for NVFP4; abs_sum (may be NULL) gets the sum of the terms' magnitudes */
double nn_ref_q_dot(const nn_ref_qmat *m, int64_t r, const float *x, double *abs_sum);

/* y[i] = m row i . x. yabs (may be NULL) gets sum_c |w x|, the scale of the accumulation error. */
void nn_ref_gemv_q(const nn_ref_qmat *m, const float *x, float *y, float *yabs);

/* M2-M3 from logits z [E] (f64 sigmoid): ids ascending, ties to the lower id */
void nn_ref_route_sel(const float *z, const float *bias, int E, int k, float route_scale, int32_t *ids, float *w);

/* the k-th minus the (k+1)-th biased score of z, f64: below the f32 error of z a different
 * selection is not a kernel bug. INFINITY when E == k. */
double nn_ref_route_gap(const float *z, const float *bias, int E, int k);

/* M1-M3: w bf16 [E, D]; z = f32 W y, then nn_ref_route_sel. z may be NULL. */
void nn_ref_router(const uint16_t *w,
                   const float *bias,
                   const float *y,
                   int E,
                   int64_t D,
                   int k,
                   float route_scale,
                   float *z,
                   int32_t *ids,
                   float *weights);

/* M4: bf16(softcap(g, 4) sigmoid(g) softcap(u, 25)), in f32 like the reference (M:768-771) */
float nn_ref_swiglu_capped(float g, float u);

/* M5: out [D] = bf16(sum_j weights[j] bf16(w2[j] . act[j])), w2[j] [D, I], act [k, I] */
void nn_ref_moe_w2_acc(const nn_ref_qmat *w2, const float *weights, const float *act, int k, float *out);

#endif /* NN_REF_QUANT_H */
