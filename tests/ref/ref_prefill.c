#include "ref/ref_prefill.h"

#include <math.h>
#include <stdlib.h>

#include "gpu/kv_layout.h"
#include "ref/ref_kernels.h"

static void scores(const float *z, const float *bias, int E, double *s, double *v) {
    for (int e = 0; e < E; e++) {
        s[e] = 1.0 / (1.0 + exp(-(double)z[e]));
        v[e] = s[e] + (double)bias[e];
    }
}

static int rank_of(const double *v, int E, int e) {
    int r = 0;
    for (int j = 0; j < E; j++) r += v[j] > v[e] || (v[j] == v[e] && j < e);
    return r;
}

void nn_ref_route_sel(const float *z, const float *bias, int E, int k, float route_scale, int32_t *ids, float *w) {
    double s[256], v[256], sum = 0;
    scores(z, bias, E, s, v);
    int n = 0;
    for (int e = 0; e < E; e++)
        if (rank_of(v, E, e) < k) {
            ids[n++] = e;
            sum += s[e];
        }
    for (int j = 0; j < k; j++) w[j] = (float)((double)route_scale * s[ids[j]] / (sum + 1e-20));
}

double nn_ref_route_gap(const float *z, const float *bias, int E, int k) {
    double s[256], v[256], kth = INFINITY, next = -INFINITY;
    scores(z, bias, E, s, v);
    for (int e = 0; e < E; e++) {
        const int r = rank_of(v, E, e);
        if (r == k - 1) kth = v[e];
        if (r == k) next = v[e];
    }
    return E > k ? kth - next : INFINITY;
}

void nn_ref_moe_group(const int32_t *ids, int T, int k, int E, int32_t *off, int32_t *list) {
    int32_t n = 0;
    for (int e = 0; e < E; e++) {
        off[e] = n;
        for (int p = 0; p < T * k; p++)
            if (ids[p] == e) list[n++] = p;
    }
    off[E] = n;
}

static const uint16_t *key_row(const uint16_t *c,
                               int64_t rows,
                               const uint16_t *ch,
                               int64_t crows,
                               int g,
                               int32_t s,
                               int32_t t0,
                               int32_t window,
                               int d) {
    return s < t0 ? c + ((int64_t)g * rows + nn_kv_row(s, window)) * d : ch + ((int64_t)g * crows + (s - t0)) * d;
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
    const int32_t s0 = nn_attn_first_key(t, window), n = t - s0 + 1;
    float *lg = malloc((size_t)n * sizeof *lg);
    double *o = malloc((size_t)d * sizeof *o);
    for (int h = 0; h < H; h++) {
        const int g = h / (H / G);
        double mx = sink[h], z;
        for (int32_t i = 0; i < n; i++) {
            const uint16_t *k = key_row(kc, rows, kch, crows, g, s0 + i, t0, window, d);
            double acc = 0;
            for (int j = 0; j < d; j++) acc += (double)q[h * d + j] * nn_ref_bf16_to_f32(k[j]);
            float l = nn_ref_bf16_round(nn_ref_bf16_round((float)acc) * scale);
            const int32_t dist = t - (s0 + i);
            if (dist < X) l = nn_ref_bf16_round(l + lrel[h * X + dist]);
            lg[i] = l;
            mx = fmax(mx, l);
        }
        z = exp(sink[h] - mx);
        for (int32_t i = 0; i < n; i++) z += exp(lg[i] - mx);
        for (int j = 0; j < d; j++) o[j] = 0;
        for (int32_t i = 0; i < n; i++) {
            const double p = nn_ref_bf16_round((float)(exp(lg[i] - mx) / z));
            const uint16_t *v = key_row(vc, rows, vch, crows, g, s0 + i, t0, window, d);
            for (int j = 0; j < d; j++) o[j] += p * nn_ref_bf16_to_f32(v[j]);
        }
        for (int j = 0; j < d; j++) {
            const float sg = (float)(1.0 / (1.0 + exp(-(double)gate[h * d + j])));
            out[h * d + j] = nn_ref_bf16_round(nn_ref_bf16_round((float)o[j]) * sg);
        }
    }
    free(lg);
    free(o);
}
