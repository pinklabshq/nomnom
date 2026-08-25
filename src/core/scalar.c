#include <math.h>
#include "nomnom/nomnom.h"

/* bf16 -> f32 is an exact left shift by 16: no table, no rounding. */
static float nn_bf16_to_f32(uint16_t h) {
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)h << 16;
    return v.f;
}

void nn_rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    double ss = 0.0;                                   /* double, not float */
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    const float inv = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

/* Four accumulators partitioned by i % 4 pin the summation order so any
 * vector rewrite can reproduce it lane-for-lane. The parentheses in the
 * reduction are part of the contract. */
float nn_dot4_scalar(const float *x, const float *w, int n) {
    double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        a0 += (double)x[i]     * (double)w[i];
        a1 += (double)x[i + 1] * (double)w[i + 1];
        a2 += (double)x[i + 2] * (double)w[i + 2];
        a3 += (double)x[i + 3] * (double)w[i + 3];
    }
    for (; i < n; i++) a0 += (double)x[i] * (double)w[i];
    return (float)((a0 + a1) + (a2 + a3));
}

#if defined(__aarch64__) || defined(_M_ARM64)
float nn_dot4_neon(const float *x, const float *w, int n);
#endif

float nn_dot4(const float *x, const float *w, int n) {
#if defined(__aarch64__) || defined(_M_ARM64)
    return nn_dot4_neon(x, w, n);
#else
    return nn_dot4_scalar(x, w, n);
#endif
}

void nn_matmul_bf16_scalar(float *y, const float *x, const uint16_t *W,
                           int in, int out) {
    for (int o = 0; o < out; o++) {
        const uint16_t *row = W + (size_t)o * (size_t)in;
        double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
        int i = 0;
        for (; i + 3 < in; i += 4) {
            a0 += (double)nn_bf16_to_f32(row[i])     * (double)x[i];
            a1 += (double)nn_bf16_to_f32(row[i + 1]) * (double)x[i + 1];
            a2 += (double)nn_bf16_to_f32(row[i + 2]) * (double)x[i + 2];
            a3 += (double)nn_bf16_to_f32(row[i + 3]) * (double)x[i + 3];
        }
        for (; i < in; i++)
            a0 += (double)nn_bf16_to_f32(row[i]) * (double)x[i];
        y[o] = (float)((a0 + a1) + (a2 + a3));   /* deliberately NOT fused */
    }
}
