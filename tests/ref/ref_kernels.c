#include "ref/ref_kernels.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

uint16_t nn_ref_f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

float nn_ref_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

float nn_ref_bf16_round(float x) { return nn_ref_bf16_to_f32(nn_ref_f32_to_bf16(x)); }

void nn_ref_gemv_bf16(const uint16_t *w, const float *x, int64_t N, int64_t K, float *y, float *yabs) {
    for (int64_t i = 0; i < N; i++) {
        const uint16_t *r = w + i * K;
        double acc = 0, a = 0;
        for (int64_t k = 0; k < K; k++) {
            const double t = (double)nn_ref_bf16_to_f32(r[k]) * (double)x[k];
            acc += t;
            a += fabs(t);
        }
        y[i] = (float)acc;
        if (yabs) yabs[i] = (float)a;
    }
}

static double inv_rms(const float *x, int64_t D, float eps) {
    double ss = 0;
    for (int64_t i = 0; i < D; i++) ss += (double)x[i] * (double)x[i];
    return 1.0 / sqrt(ss / (double)D + (double)eps);
}

void nn_ref_rmsnorm_w(const float *x, const uint16_t *gamma, int64_t D, float eps, float *out) {
    const double inv = inv_rms(x, D, eps);
    for (int64_t i = 0; i < D; i++)
        out[i] = nn_ref_bf16_round((float)((double)nn_ref_bf16_to_f32(gamma[i]) * ((double)x[i] * inv)));
}

void nn_ref_attn_res(const float *src, int n, const float *q, int nq, int64_t D, float eps, float *out) {
    double *s = malloc((size_t)(n * D) * sizeof *s);
    for (int i = 0; i < n; i++) {
        const double inv = inv_rms(src + i * D, D, eps);
        for (int64_t k = 0; k < D; k++) s[i * D + k] = (double)src[i * D + k] * inv;
    }
    for (int j = 0; j < nq; j++) {
        double l[64], mx = -INFINITY, sum = 0;
        for (int i = 0; i < n; i++) {
            double d = 0;
            for (int64_t k = 0; k < D; k++) d += (double)q[j * D + k] * s[i * D + k];
            l[i] = d / sqrt((double)D);
            if (l[i] > mx) mx = l[i];
        }
        for (int i = 0; i < n; i++) sum += (l[i] = exp(l[i] - mx));
        for (int64_t k = 0; k < D; k++) {
            double o = 0;
            for (int i = 0; i < n; i++) o += l[i] / sum * s[i * D + k];
            out[j * D + k] = (float)o;
        }
    }
    free(s);
}

void nn_ref_msg_input(const float *x, const float *m, int64_t D, float eps, float *u) {
    const double ix = inv_rms(x, D, eps), im = inv_rms(m, D, eps);
    for (int64_t k = 0; k < D; k++) {
        u[k] = nn_ref_bf16_round((float)((double)x[k] * ix));
        u[D + k] = nn_ref_bf16_round((float)((double)m[k] * im));
    }
}

void nn_ref_msg_gate_down(
    const float *x, const float *m, const uint16_t *down, int64_t D, int64_t R, float eps, float *z) {
    float *u = malloc((size_t)(2 * D) * sizeof *u);
    nn_ref_msg_input(x, m, D, eps, u);
    for (int64_t r = 0; r < R; r++) {
        double acc = 0;
        for (int64_t k = 0; k < 2 * D; k++) acc += (double)nn_ref_bf16_to_f32(down[r * 2 * D + k]) * (double)u[k];
        z[r] = nn_ref_bf16_round((float)acc);
    }
    free(u);
}

void nn_ref_msg_gate_out(const float *x,
                         const float *m,
                         const uint16_t *f,
                         const uint16_t *gn,
                         const float *z,
                         int64_t D,
                         int64_t R,
                         float *out) {
    for (int64_t i = 0; i < D; i++) {
        double fz = 0, gz = 0;
        for (int64_t r = 0; r < R; r++) {
            fz += (double)nn_ref_bf16_to_f32(f[i * R + r]) * (double)z[r];
            gz += (double)nn_ref_bf16_to_f32(gn[i * R + r]) * (double)z[r];
        }
        out[i] = (float)((1.0 - tanh(fz)) * (double)x[i] + tanh(gz) * (double)m[i]);
    }
}

int64_t nn_ref_argmax(const float *x, int64_t n) {
    int64_t best = 0;
    for (int64_t i = 1; i < n; i++)
        if (x[i] > x[best]) best = i;
    return best;
}
