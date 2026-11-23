#include "ref/ref_quant.h"
#include "gpu/abi.h"
#include "ref/ref_kernels.h"
#include <math.h>
#include <stdlib.h>

float nn_ref_e2m1(uint8_t code) {
    static const float lut[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    const float v = lut[code & 7];
    return code & 8 ? -v : v;
}

float nn_ref_e4m3(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    if ((b & 0x7f) == 0x7f) return NAN;
    const float v = e ? ldexpf(1.0f + (float)m / 8.0f, e - 7) : ldexpf((float)m / 8.0f, -6);
    return b & 0x80 ? -v : v;
}

float nn_ref_ue8m0(uint8_t s) { return s == 255 ? NAN : ldexpf(1.0f, (int)s - 127); }

double nn_ref_q_weight(const nn_ref_qmat *m, int64_t r, int64_t c) {
    if (m->fmt == NN_QFMT_NVFP4) {
        const uint8_t byte = m->codes[r * (m->K / 2) + c / 2];
        const uint8_t code = c & 1 ? byte >> 4 : byte & 15;
        return (double)nn_ref_e2m1(code) * (double)nn_ref_e4m3(m->scales[r * (m->K / 16) + c / 16]);
    }
    return (double)nn_ref_e4m3(m->codes[r * m->K + c]) * (double)nn_ref_ue8m0(m->scales[r * (m->K / 32) + c / 32]);
}

static double row_dot(const nn_ref_qmat *m, int64_t r, const float *x, double *abs_sum) {
    double acc = 0, a = 0;
    for (int64_t c = 0; c < m->K; c++) {
        const double t = nn_ref_q_weight(m, r, c) * (double)x[c];
        acc += t;
        a += fabs(t);
    }
    const double f = m->fmt == NN_QFMT_NVFP4 ? (double)m->f : 1.0;
    if (abs_sum) *abs_sum = a * fabs(f);
    return acc * f;
}

void nn_ref_gemv_q(const nn_ref_qmat *m, const float *x, int round, float softcap, float *y, float *yabs) {
    for (int64_t i = 0; i < m->N; i++) {
        double a;
        float v = (float)row_dot(m, i, x, &a);
        if (round) v = nn_ref_bf16_round(v);
        if (softcap > 0) v = (float)((double)softcap * tanh((double)v / (double)softcap));
        y[i] = v;
        if (yabs) yabs[i] = (float)a;
    }
}

void nn_ref_router(const uint16_t *w,
                   const float *bias,
                   const float *y,
                   int E,
                   int64_t D,
                   int k,
                   float route_scale,
                   float *z,
                   int32_t *ids,
                   float *weights) {
    double s[NN_ROUTER_MAX_E], v[NN_ROUTER_MAX_E];
    for (int e = 0; e < E; e++) {
        double acc = 0;
        for (int64_t c = 0; c < D; c++) acc += (double)nn_ref_bf16_to_f32(w[e * D + c]) * (double)y[c];
        if (z) z[e] = (float)acc;
        s[e] = 1.0 / (1.0 + exp(-acc));
        v[e] = s[e] + (double)bias[e];
    }
    double sum = 0;
    int n = 0;
    for (int e = 0; e < E; e++) {
        int rank = 0;
        for (int j = 0; j < E; j++) rank += v[j] > v[e] || (v[j] == v[e] && j < e);
        if (rank < k) {
            ids[n++] = e;
            sum += s[e];
        }
    }
    for (int j = 0; j < k; j++) weights[j] = (float)((double)route_scale * s[ids[j]] / (sum + 1e-20));
}

float nn_ref_swiglu_capped(float g, float u) {
    const float gc = 4.0f * tanhf(g / 4.0f), uc = 25.0f * tanhf(u / 25.0f);
    const float sig = 1.0f / (1.0f + expf(-g));
    return nn_ref_bf16_round(gc * sig * uc);
}

void nn_ref_moe_w13_act(const nn_ref_qmat *w13, const float *y, float *act) {
    for (int64_t i = 0; i < w13->N / 2; i++) {
        const float g = nn_ref_bf16_round((float)row_dot(w13, 2 * i, y, NULL));
        const float u = nn_ref_bf16_round((float)row_dot(w13, 2 * i + 1, y, NULL));
        act[i] = nn_ref_swiglu_capped(g, u);
    }
}

void nn_ref_moe_w2_acc(const nn_ref_qmat *w2, const float *weights, const float *act, int k, float *out) {
    const int64_t D = w2[0].N, I = w2[0].K;
    for (int64_t r = 0; r < D; r++) {
        double acc = 0;
        for (int j = 0; j < k; j++)
            acc += (double)weights[j] * (double)nn_ref_bf16_round((float)row_dot(&w2[j], r, act + j * I, NULL));
        out[r] = nn_ref_bf16_round((float)acc);
    }
}
