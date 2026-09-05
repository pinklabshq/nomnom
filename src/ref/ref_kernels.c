/* ref_kernels - scalar f64-accumulating references for every GPU kernel. */
#include "ref_kernels.h"
#include <math.h>
#include <string.h>
#include <stdint.h>

float nn_ref_bf16_round(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000u;
    memcpy(&f, &u, 4);
    return f;
}

/* ---- dequant ------------------------------------------------------------- */

static float deq_scale(const uint32_t *bword, int64_t idx) {
    uint16_t h = (uint16_t)(bword[idx] & 0xFFFF);
    float f;
    memcpy(&f, &h, 2);
    return f;
}

static float deq_bias(const uint32_t *bword, int64_t idx) {
    uint16_t h = (uint16_t)(bword[idx] >> 16);
    float f;
    memcpy(&f, &h, 2);
    return f;
}

void nn_ref_dequant_q4(const uint32_t *a, const uint32_t *bword,
                       int64_t N, int64_t K, float *out) {
    for (int64_t n = 0; n < N; n++) {
        const uint32_t *arow = a + n * (K / 8);
        const uint32_t *brow = bword + n * (K / 64);
        for (int64_t k = 0; k < K; k++) {
            const uint32_t word = arow[k >> 3];
            const int q = (int)((word >> (4 * (k & 7))) & 0xF);
            const int64_t g = k / 64;
            out[n * K + k] = deq_scale(brow, g) * (float)q + deq_bias(brow, g);
        }
    }
}

void nn_ref_dequant_q8(const uint8_t *a, const uint32_t *bword,
                       int64_t N, int64_t K, float *out) {
    for (int64_t n = 0; n < N; n++) {
        const uint8_t *arow = a + n * K;
        const uint32_t *brow = bword + n * (K / 64);
        for (int64_t k = 0; k < K; k++) {
            const int64_t g = k / 64;
            out[n * K + k] = deq_scale(brow, g) * (float)arow[k] + deq_bias(brow, g);
        }
    }
}

/* ---- gemv ----------------------------------------------------------------- */

static void ref_gemv_deq(const void *w_a, const uint32_t *w_b, int64_t N, int64_t K,
                         int bits, const float *x, const float *bias, float *y) {
    for (int64_t n = 0; n < N; n++) {
        double acc = 0;
        for (int64_t k = 0; k < K; k++) {
            float w;
            if (bits == 4) {
                const uint32_t word = ((const uint32_t *)w_a)[n * (K / 8) + (k >> 3)];
                const int q = (int)((word >> (4 * (k & 7))) & 0xF);
                w = deq_scale(w_b, k / 64) * (float)q + deq_bias(w_b, k / 64);
            } else {
                w = deq_scale(w_b, k / 64) * (float)((const uint8_t *)w_a)[n * K + k] + deq_bias(w_b, k / 64);
            }
            acc += (double)w * (double)x[k];
        }
        if (bias) acc += (double)bias[n];
        y[n] = (float)acc;
    }
}

void nn_ref_gemv_q4(const uint32_t *w_a, const uint32_t *w_b, int64_t N, int64_t K,
                    const float *x, const float *bias, float *y) {
    ref_gemv_deq(w_a, w_b, N, K, 4, x, bias, y);
}

void nn_ref_gemv_q8(const uint8_t *w_a, const uint32_t *w_b, int64_t N, int64_t K,
                    const float *x, const float *bias, float *y) {
    ref_gemv_deq(w_a, w_b, N, K, 8, x, bias, y);
}

/* ---- gemm ------------------------------------------------------------------ */

void nn_ref_gemm_q4(const float *x, int64_t T, const uint32_t *w_a, const uint32_t *w_b,
                    int64_t N, int64_t K, const float *bias, float *y) {
    for (int64_t t = 0; t < T; t++) {
        for (int64_t n = 0; n < N; n++) {
            double acc = 0;
            for (int64_t k = 0; k < K; k++) {
                const uint32_t word = w_a[n * (K / 8) + (k >> 3)];
                const int q = (int)((word >> (4 * (k & 7))) & 0xF);
                const float w = deq_scale(w_b, k / 64) * (float)q + deq_bias(w_b, k / 64);
                acc += (double)nn_ref_bf16_round(x[t * K + k]) * (double)w;
            }
            if (bias) acc += (double)bias[n];
            y[t * N + n] = (float)acc;
        }
    }
}

void nn_ref_gemm_q8(const float *x, int64_t T, const uint8_t *w_a, const uint32_t *w_b,
                    int64_t N, int64_t K, const float *bias, float *y) {
    for (int64_t t = 0; t < T; t++) {
        for (int64_t n = 0; n < N; n++) {
            double acc = 0;
            for (int64_t k = 0; k < K; k++) {
                const float w = deq_scale(w_b, k / 64) * (float)w_a[n * K + k] + deq_bias(w_b, k / 64);
                acc += (double)nn_ref_bf16_round(x[t * K + k]) * (double)w;
            }
            if (bias) acc += (double)bias[n];
            y[t * N + n] = (float)acc;
        }
    }
}

/* ---- resid_rms --------------------------------------------------------------- */

void nn_ref_resid_rms(const float *y, float *x, const float *gamma, int64_t H,
                      float eps, int gamma_plus_one, int skip_resid, float *xn) {
    if (!skip_resid)
        for (int64_t i = 0; i < H; i++) x[i] += y[i];
    double ss = 0;
    for (int64_t i = 0; i < H; i++) ss += (double)x[i] * (double)x[i];
    const float rms = (float)(1.0 / sqrt((double)ss / (double)H + (double)eps));
    for (int64_t i = 0; i < H; i++) {
        const float g = gamma_plus_one ? gamma[i] + 1.0f : gamma[i];
        xn[i] = (float)((double)x[i] * (double)rms) * g;
    }
}

/* ---- rope (NeoX) ---------------------------------------------------------------- */

void nn_ref_rope_neox(float *q, float *k, int64_t n_heads, int64_t n_kv_heads,
                      int64_t D, int64_t pos, const float *cos_sin_table) {
    for (int64_t h = 0; h < n_heads + n_kv_heads; h++) {
        float *v = h < n_heads ? q + h * D : k + (h - n_heads) * D;
        for (int64_t i = 0; i < D / 2; i++) {
            const float c = cos_sin_table[pos * (D / 2) + i];
            const float sn = cos_sin_table[pos * (D / 2) + D / 2 + i];
            const float a = v[i], b = v[i + D / 2];
            v[i] = a * c - b * sn;
            v[i + D / 2] = a * sn + b * c;
        }
    }
}

/* ---- attn_dec / attn_prefill / activations / reductions */
/* both attention references share this implementation with a row stride */
static void ref_attn_rows(const float *q, int64_t q_row_stride, int64_t T, int64_t pos0,
                          const uint16_t *kcache, const uint16_t *vcache, int64_t n_heads,
                          int64_t n_kv_heads, int64_t D, int64_t cache_ctx, float *out,
                          int64_t out_row_stride) {
    const int64_t G = n_heads / n_kv_heads;
    const float scale = 1.0f / sqrtf((float)D);
    for (int64_t t = 0; t < T; t++) {
        const int64_t pos = pos0 + t;
        for (int64_t h = 0; h < n_heads; h++) {
            const int64_t kvh = h / G;
            const float *qh = q + (t * q_row_stride + h) * D;
            double maxs = -1e300;
            static double scores[8192];
            const int64_t nkeys = pos + 1 < 8192 ? pos + 1 : 8192;
            for (int64_t p = 0; p < nkeys; p++) {
                double dot = 0;
                const uint16_t *kr = kcache + (kvh * cache_ctx + p) * D;
                for (int64_t d = 0; d < D; d++) {
                    float kf; uint16_t kh = kr[d]; memcpy(&kf, &kh, 2);
                    dot += (double)qh[d] * (double)kf;
                }
                scores[p] = dot * (double)scale;
                if (scores[p] > maxs) maxs = scores[p];
            }
            double sum = 0;
            for (int64_t p = 0; p < nkeys; p++) { scores[p] = exp(scores[p] - maxs); sum += scores[p]; }
            float *oh = out + (t * out_row_stride + h) * D;
            for (int64_t d = 0; d < D; d++) {
                double acc = 0;
                const uint16_t *vr = vcache + (kvh * cache_ctx + d) * 0; /* placeholder */
                for (int64_t p = 0; p < nkeys; p++) {
                    float vf; uint16_t vh = vcache[(kvh * cache_ctx + p) * D + d]; memcpy(&vf, &vh, 2);
                    acc += (double)scores[p] * (double)vf;
                }
                oh[d] = (float)(acc / sum);
                (void)vr;
            }
        }
    }
}

void nn_ref_attn_dec(const float *q, const uint16_t *kcache, const uint16_t *vcache,
                     int64_t n_heads, int64_t n_kv_heads, int64_t D, int64_t pos,
                     float *out) {
    ref_attn_rows(q, n_heads, 1, pos, kcache, vcache, n_heads, n_kv_heads, D, 4096, out, n_heads);
}

void nn_ref_attn_prefill(const float *q, const uint16_t *kcache, const uint16_t *vcache,
                         int64_t T, int64_t n_heads, int64_t n_kv_heads, int64_t D,
                         int64_t pos0, float *out) {
    ref_attn_rows(q, n_heads, T, pos0, kcache, vcache, n_heads, n_kv_heads, D, 4096, out, n_heads);
}

void nn_ref_silu(const float *x, int64_t n, float *out) {
    for (int64_t i = 0; i < n; i++)
        out[i] = (float)((double)x[i] / (1.0 + exp(-(double)x[i])));
}

void nn_ref_gelu_tanh(const float *x, int64_t n, float *out) {
    for (int64_t i = 0; i < n; i++) {
        const double v = (double)x[i];
        const double inner = sqrt(2.0 / M_PI) * (v + 0.044715 * v * v * v);
        out[i] = (float)(0.5 * v * (1.0 + tanh(inner)));
    }
}

void nn_ref_softmax(const float *x, int64_t n, float *out) {
    double maxs = -1e300;
    for (int64_t i = 0; i < n; i++) if (x[i] > maxs) maxs = x[i];
    double sum = 0;
    for (int64_t i = 0; i < n; i++) { out[i] = (float)exp((double)x[i] - maxs); sum += (double)out[i]; }
    for (int64_t i = 0; i < n; i++) out[i] = (float)((double)out[i] / sum);
}

int64_t nn_ref_argmax(const float *x, int64_t n) {
    int64_t best = 0;
    for (int64_t i = 1; i < n; i++)
        if (x[i] > x[best]) best = i;    /* strict >: ties keep the smallest index */
    return best;
}