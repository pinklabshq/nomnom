#include "nomnom/nomnom.h"

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>

/* NEON dot4: same lane-mapped double accumulation as the scalar contract.
 * Lane r of acc01/acc23 holds exactly the terms scalar assigns to a0..a3,
 * added in the same iteration order; reduction (a0+a1)+(a2+a3) identical.
 * Deliberately NO vfmaq_f64: FMA rounds once and diverges bits. */
float nn_dot4_neon(const float *x, const float *w, int n) {
    float64x2_t acc01 = vdupq_n_f64(0.0);
    float64x2_t acc23 = vdupq_n_f64(0.0);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t xv = vld1q_f32(x + i);
        const float32x4_t wv = vld1q_f32(w + i);
        const float64x2_t p01 = vmulq_f64(
            vcvt_f64_f32(vget_low_f32(xv)), vcvt_f64_f32(vget_low_f32(wv)));
        const float64x2_t p23 = vmulq_f64(
            vcvt_f64_f32(vget_high_f32(xv)), vcvt_f64_f32(vget_high_f32(wv)));
        acc01 = vaddq_f64(acc01, p01);
        acc23 = vaddq_f64(acc23, p23);
    }
    double a0 = vgetq_lane_f64(acc01, 0);
    double a1 = vgetq_lane_f64(acc01, 1);
    double a2 = vgetq_lane_f64(acc23, 0);
    double a3 = vgetq_lane_f64(acc23, 1);
    for (; i < n; i++)
        a0 += (double)x[i] * (double)w[i];
    return (float)((a0 + a1) + (a2 + a3));
}

/* NEON path. Widening is an exact shift (vshll_n_u16 by 16); each product is
 * computed in f64 exactly like the scalar kernel; accumulation order matches
 * lane-for-lane (lane0->a0 ... lane3->a3).
 * Deliberately NO vfmaq_f64 anywhere: FMA rounds once and would diverge bits
 * from the scalar reference. Same-order add(mul) keeps us bit-identical. */
void nn_matmul_bf16_neon(float *y, const float *x, const uint16_t *W,
                         int in, int out) {
    for (int o = 0; o < out; o++) {
        const uint16_t *row = W + (size_t)o * (size_t)in;
        double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
        int i = 0;
        for (; i + 4 <= in; i += 4) {
            const uint16x4_t h   = vld1_u16(row + i);
            const uint32x4_t b32 = vshll_n_u16(h, 16);
            const float32x4_t wf = vreinterpretq_f32_u32(b32);
            const float32x4_t xf = vld1q_f32(x + i);
            const float64x2_t plo = vmulq_f64(vcvt_f64_f32(vget_low_f32(wf)),
                                              vcvt_f64_f32(vget_low_f32(xf)));
            const float64x2_t phi = vmulq_f64(vcvt_f64_f32(vget_high_f32(wf)),
                                              vcvt_f64_f32(vget_high_f32(xf)));
            a0 += vgetq_lane_f64(plo, 0);
            a1 += vgetq_lane_f64(plo, 1);
            a2 += vgetq_lane_f64(phi, 0);
            a3 += vgetq_lane_f64(phi, 1);
        }
        for (; i < in; i++) {
            union { uint32_t u; float f; } v;
            v.u = (uint32_t)row[i] << 16;
            a0 += (double)v.f * (double)x[i];
        }
        y[o] = (float)((a0 + a1) + (a2 + a3));
    }
}
#else
/* ISO C forbids empty translation units. */
typedef int nn_neon_unused_;
#endif
