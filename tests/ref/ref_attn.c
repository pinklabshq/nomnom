#include "ref/ref_attn.h"
#include "gpu/kv_layout.h"
#include "ref/ref_kernels.h"

#include <math.h>
#include <stdlib.h>

#define BF(b) nn_ref_bf16_to_f32(b)

float nn_ref_tau(int32_t t, float alpha, float n_floor) {
    return 1.0f + alpha * logf(fmaxf((float)(t + 1) / n_floor, 1.0f));
}

/* P3 over one head of n values, in place: x = bf16(clip(x * scale, theta)) */
static void clip_head(float *x, const uint16_t *scale, int n, float theta) {
    double ss = 0;
    for (int i = 0; i < n; i++) {
        x[i] *= scale ? BF(scale[i]) : 1.0f;
        ss += (double)x[i] * x[i];
    }
    const float f = fminf((float)(theta / (sqrt(ss) + 1e-6)), 1.0f);
    for (int i = 0; i < n; i++) x[i] = nn_ref_bf16_round(x[i] * f);
}

void nn_ref_qr_post(float *q,
                    float *r,
                    const uint16_t *qscale,
                    const uint16_t *rscale,
                    const uint16_t *proj,
                    int H,
                    int d,
                    int R,
                    int X,
                    int32_t t,
                    int log_scale,
                    float theta_qk,
                    float theta_rel,
                    float alpha,
                    float n_floor,
                    float *lrel) {
    const float tau = nn_ref_tau(t, alpha, n_floor);
    for (int h = 0; h < H; h++) {
        clip_head(q + h * d, qscale + h * d, d, theta_qk);
        clip_head(r + h * R, rscale + h * R, R, theta_rel);
        if (log_scale) {
            for (int i = 0; i < d; i++) q[h * d + i] = nn_ref_bf16_round(q[h * d + i] * tau);
            for (int j = 0; j < R; j++) r[h * R + j] = nn_ref_bf16_round(r[h * R + j] * tau);
        }
        for (int x = 0; x < X; x++) {
            double acc = 0;
            for (int j = 0; j < R; j++) acc += (double)r[h * R + j] * BF(proj[j * X + x]);
            lrel[h * X + x] = nn_ref_bf16_round((float)acc);
        }
    }
}

void nn_ref_kv_post(const float *x,
                    const uint16_t *w,
                    const float *delta,
                    float *state,
                    int G,
                    int d,
                    int dynamic,
                    int is_value,
                    float theta,
                    float eps,
                    float *out) {
    const int C = G * d;
    for (int c = 0; c < C; c++) {
        const float xt = x[c], xm3 = state[c], xm2 = state[C + c], xm1 = state[2 * C + c];
        double y;
        if (dynamic) {
            const float *dl = delta + (c / d) * 4;
            const float lag[4] = {xt, xm1, xm2, xm3};
            y = xt;
            for (int l = 0; l < 4; l++) y += (double)(BF(w[l * C + c]) + dl[l]) * lag[l];
            out[c] = nn_ref_bf16_round((float)y / 3.0f);
        } else {
            const float win[4] = {xm3, xm2, xm1, xt};
            y = xt;
            for (int j = 0; j < 4; j++) y += (double)BF(w[c * 4 + j]) * win[j];
            out[c] = nn_ref_bf16_round((float)y / sqrtf(5.0f));
        }
        state[c] = xm2;
        state[C + c] = xm1;
        state[2 * C + c] = xt;
    }
    for (int g = 0; g < G; g++) {
        float *o = out + g * d;
        if (is_value) {
            double ss = 0;
            for (int i = 0; i < d; i++) ss += (double)o[i] * o[i];
            const double inv = 1.0 / sqrt(ss / d + eps);
            for (int i = 0; i < d; i++) o[i] = nn_ref_bf16_round((float)(o[i] * inv));
        } else {
            clip_head(o, NULL, d, theta);
        }
    }
}

/* where the keys of one visit live: positions below t0 in the cache halves (rows per kv head,
 * window as nn_kv_row), the rest in a prefill chunk's own rows (s - t0 of crows) */
typedef struct {
    const uint16_t *cache, *chunk;
    int64_t rows, crows;
    int32_t t0, window;
    int d;
} kv_src;

static const uint16_t *kv_row(const kv_src *k, int g, int32_t s) {
    if (s < k->t0) return k->cache + ((int64_t)g * k->rows + nn_kv_row(s, k->window)) * k->d;
    return k->chunk + ((int64_t)g * k->crows + (s - k->t0)) * k->d;
}

static void attn_logits(const float *q,
                        const kv_src *k,
                        const float *lrel,
                        int H,
                        int G,
                        int X,
                        int32_t t,
                        float scale,
                        float *logits,
                        float *pre) {
    const int d = k->d;
    const int32_t s0 = nn_attn_first_key(t, k->window), n = t - s0 + 1;
    for (int h = 0; h < H; h++) {
        const int g = h / (H / G);
        for (int32_t i = 0; i < n; i++) {
            const uint16_t *kr = kv_row(k, g, s0 + i);
            double acc = 0;
            for (int j = 0; j < d; j++) acc += (double)q[h * d + j] * BF(kr[j]);
            float lg = nn_ref_bf16_round(nn_ref_bf16_round((float)acc) * scale);
            if (pre) pre[(int64_t)h * n + i] = lg;
            const int32_t dist = t - (s0 + i);
            if (dist < X) lg = nn_ref_bf16_round(lg + lrel[h * X + dist]);
            logits[(int64_t)h * n + i] = lg;
        }
    }
}

static void attn_out(
    const float *logits, const kv_src *v, const float *sink, const float *gate, int H, int G, int32_t t, float *out) {
    const int d = v->d;
    const int32_t s0 = nn_attn_first_key(t, v->window), n = t - s0 + 1;
    double *o = malloc((size_t)d * sizeof *o);
    for (int h = 0; h < H; h++) {
        const int g = h / (H / G);
        const float *lg = logits + (int64_t)h * n;
        double mx = sink[h], z;
        for (int32_t i = 0; i < n; i++) mx = fmax(mx, lg[i]);
        z = exp(sink[h] - mx);
        for (int32_t i = 0; i < n; i++) z += exp(lg[i] - mx);
        for (int j = 0; j < d; j++) o[j] = 0;
        for (int32_t i = 0; i < n; i++) {
            const double p = nn_ref_bf16_round((float)(exp(lg[i] - mx) / z));
            const uint16_t *vr = kv_row(v, g, s0 + i);
            for (int j = 0; j < d; j++) o[j] += p * BF(vr[j]);
        }
        for (int j = 0; j < d; j++) {
            const float sg = (float)(1.0 / (1.0 + exp(-(double)gate[h * d + j])));
            out[h * d + j] = nn_ref_bf16_round(nn_ref_bf16_round((float)o[j]) * sg);
        }
    }
    free(o);
}

void nn_ref_attn_logits(const float *q,
                        const uint16_t *kc,
                        const float *lrel,
                        int H,
                        int G,
                        int d,
                        int X,
                        int32_t t,
                        int32_t window,
                        int64_t rows,
                        float scale,
                        float *logits,
                        float *pre) {
    const kv_src k = {kc, NULL, rows, 0, INT32_MAX, window, d};
    attn_logits(q, &k, lrel, H, G, X, t, scale, logits, pre);
}

void nn_ref_attn_out(const float *logits,
                     const uint16_t *vc,
                     const float *sink,
                     const float *gate,
                     int H,
                     int G,
                     int d,
                     int32_t t,
                     int32_t window,
                     int64_t rows,
                     float *out) {
    const kv_src v = {vc, NULL, rows, 0, INT32_MAX, window, d};
    attn_out(logits, &v, sink, gate, H, G, t, out);
}

void nn_ref_attn_query(const float *q,
                       const float *lrel,
                       const float *sink,
                       const float *gate,
                       const uint16_t *kc,
                       const uint16_t *vc,
                       int64_t rows,
                       const uint16_t *kch,
                       const uint16_t *vch,
                       int64_t crows,
                       int H,
                       int G,
                       int d,
                       int X,
                       int32_t t,
                       int32_t t0,
                       int32_t window,
                       float scale,
                       float *out) {
    const kv_src k = {kc, kch, rows, crows, t0, window, d}, v = {vc, vch, rows, crows, t0, window, d};
    const int32_t n = t - nn_attn_first_key(t, window) + 1;
    float *lg = malloc((size_t)H * (size_t)n * sizeof *lg);
    attn_logits(q, &k, lrel, H, G, X, t, scale, lg, NULL);
    attn_out(lg, &v, sink, gate, H, G, t, out);
    free(lg);
}

void nn_ref_sconv_res(
    const float *x, const uint16_t *w, float *state, const float *base, int64_t C, int round, float *out) {
    for (int64_t c = 0; c < C; c++) {
        const float xt = x[c], win[4] = {state[c], state[C + c], state[2 * C + c], xt};
        double y = xt;
        for (int j = 0; j < 4; j++) y += (double)BF(w[c * 4 + j]) * win[j];
        const float a = nn_ref_bf16_round((float)y / sqrtf(5.0f));
        float o = base ? base[c] + a : a;
        out[c] = round ? nn_ref_bf16_round(o) : o;
        state[c] = state[C + c];
        state[C + c] = state[2 * C + c];
        state[2 * C + c] = xt;
    }
}
