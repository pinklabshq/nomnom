#include "quant.h"

#include <math.h>
#include <string.h>

uint8_t nn_e4m3_encode(double x) {
    if (isnan(x)) return 0x7f;
    const uint8_t sign = signbit(x) ? 0x80 : 0;
    const double a = fabs(x);
    if (a >= 448) return sign | 0x7e;
    if (a < 0x1p-6) return sign | (uint8_t)nearbyint(a * 0x1p9); /* 8 lands on 0x08 = 2^-6 */
    int e;
    frexp(a, &e);
    e -= 1; /* a in [2^e, 2^(e+1)) */
    int m = (int)nearbyint(ldexp(a, 3 - e));
    if (m == 16) m = 8, e++;
    return sign | (uint8_t)((e + 7) << 3) | (uint8_t)(m - 8);
}

double nn_e4m3_decode(uint8_t b) {
    static const double p2[16] = {0x1p-9, 0x1p-9, 0x1p-8, 0x1p-7, 0x1p-6, 0x1p-5, 0x1p-4, 0x1p-3,
                                  0x1p-2, 0x1p-1, 0x1p0,  0x1p1,  0x1p2,  0x1p3,  0x1p4,  0x1p5};
    if ((b & 0x7f) == 0x7f) return NAN;
    const int e = (b >> 3) & 15, m = b & 7;
    const double v = (e ? 8 + m : m) * p2[e];
    return b & 0x80 ? -v : v;
}

uint8_t nn_e2m1_encode(double x) {
    const double a = fabs(x);
    /* midpoints of {0, .5, 1, 1.5, 2, 3, 4, 6}; > keeps a tie on the lower (even) code, >= moves it up */
    const int c = (a > 0.25) + (a >= 0.75) + (a > 1.25) + (a >= 1.75) + (a > 2.5) + (a >= 3.5) + (a > 5);
    return (uint8_t)(c | (signbit(x) ? 8 : 0));
}

double nn_e2m1_decode(uint8_t code) {
    static const double lut[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return code & 8 ? -lut[code & 7] : lut[code & 7];
}

uint8_t nn_nvfp4_block(const double *w, float f, uint8_t *codes) {
    double bmax = 0;
    for (int i = 0; i < 16; i++) bmax = fmax(bmax, fabs(w[i]));
    memset(codes, 0, 8);
    if (bmax == 0) return 0;
    static const double target[2] = {6, 4};
    uint8_t best_s = 0, c[8];
    double best = INFINITY;
    for (int k = 0; k < 2; k++) {
        uint8_t s = nn_e4m3_encode(bmax / (target[k] * (double)f));
        if (s == 0) s = 1;
        if (k == 1 && s == best_s) break;
        const double S = nn_e4m3_decode(s) * (double)f;
        double err = 0;
        memset(c, 0, sizeof c);
        for (int i = 0; i < 16; i++) {
            const uint8_t q = nn_e2m1_encode(w[i] / S);
            err += fabs(w[i] - nn_e2m1_decode(q) * S);
            c[i / 2] |= (uint8_t)(i & 1 ? q << 4 : q);
        }
        if (err < best) {
            best = err;
            best_s = s;
            memcpy(codes, c, sizeof c);
        }
    }
    return best_s;
}

uint8_t nn_mxfp8_block(const double *w, uint8_t *vals) {
    double bmax = 0;
    for (int i = 0; i < 32; i++) bmax = fmax(bmax, fabs(w[i]));
    int k = -127;
    if (bmax > 0) {
        frexp(bmax / 448, &k);
        if (k < -127) k = -127;
        while (k < 127 && ldexp(bmax, -k) > 448) k++;
        while (k > -127 && ldexp(bmax, 1 - k) <= 448) k--;
    }
    for (int i = 0; i < 32; i++) vals[i] = nn_e4m3_encode(ldexp(w[i], -k));
    return (uint8_t)(k + 127);
}

static double bf16_at(const uint8_t *p, int64_t i) {
    uint16_t h;
    memcpy(&h, p + 2 * i, 2);
    const uint32_t u = (uint32_t)h << 16;
    float v;
    memcpy(&v, &u, 4);
    return v;
}

static double f32_at(const uint8_t *p, int64_t i) {
    float v;
    memcpy(&v, p + 4 * i, 4);
    return v;
}

void nn_qmat_row(const nn_qmat_t *m, int64_t r, double *out) {
    const nn_qsrc_t *s = m->piece;
    while (r >= s->rows) r -= s->rows, s++;
    const uint8_t *p = s->data;
    const int64_t K = m->K, base = r * K;
    if (s->fmt == NN_QSRC_BF16)
        for (int64_t c = 0; c < K; c++) out[c] = bf16_at(p, base + c);
    else if (s->fmt == NN_QSRC_F32)
        for (int64_t c = 0; c < K; c++) out[c] = f32_at(p, base + c);
    else
        for (int64_t c = 0; c < K; c += 32) {
            const double scale = ldexp(1, (int)s->scales[(base + c) / 32] - 127);
            for (int i = 0; i < 32; i++) out[c + i] = nn_e4m3_decode(p[base + c + i]) * scale;
        }
}

double nn_qmat_amax(const nn_qmat_t *m, int64_t r0, int64_t r1) {
    double row[NN_QROW_MAX], amax = 0;
    for (int64_t r = r0; r < r1; r++) {
        nn_qmat_row(m, r, row);
        for (int64_t c = 0; c < m->K; c++) {
            if (!isfinite(row[c])) return -1;
            amax = fmax(amax, fabs(row[c]));
        }
    }
    return amax;
}

float nn_nvfp4_factor(double amax) {
    if (amax == 0) return 1;
    const float f = (float)(amax / (6.0 * 448.0));
    return f < 0x1p-126f ? 0x1p-126f : f;
}

void nn_nvfp4_rows(const nn_qmat_t *m, float f, int64_t r0, int64_t r1, uint8_t *codes, uint8_t *scales) {
    double row[NN_QROW_MAX];
    const int64_t K = m->K;
    for (int64_t r = r0; r < r1; r++) {
        nn_qmat_row(m, r, row);
        for (int64_t b = 0; b < K / 16; b++)
            scales[r * (K / 16) + b] = nn_nvfp4_block(row + 16 * b, f, codes + r * (K / 2) + 8 * b);
    }
}

void nn_mxfp8_rows(const nn_qmat_t *m, int64_t r0, int64_t r1, uint8_t *vals, uint8_t *scales) {
    double row[NN_QROW_MAX];
    const int64_t K = m->K;
    for (int64_t r = r0; r < r1; r++) {
        nn_qmat_row(m, r, row);
        for (int64_t b = 0; b < K / 32; b++)
            scales[r * (K / 32) + b] = nn_mxfp8_block(row + 32 * b, vals + r * K + 32 * b);
    }
}

/* u2h encodes one 16-element block as levels +-0.5s and +-1.5s, s e4m3. For a fixed scale the
 * nearest level of |w| is 0.5s when |w| < s and 1.5s otherwise, so the squared error is piecewise
 * quadratic with breaks at the sorted magnitudes. The best representable scale is found from the
 * interval optima and those breaks, then quantized to e4m3; the immediate e4m3 neighbours cover a
 * critical value falling between representable scales. */
typedef struct {
    double a[16], ps[17], sumsq;
} u2h_sort_t;

static int u2h_small(const u2h_sort_t *q, double s) {
    int lo = 0, hi = 16;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (q->a[mid] < s) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static double u2h_err(const u2h_sort_t *q, double s) {
    const int m = u2h_small(q, s);
    const double ss = q->ps[m], sl = q->ps[16] - ss;
    return q->sumsq - s * (ss + 3.0 * sl) + s * s * (0.25 * m + 2.25 * (16 - m));
}

static void u2h_scale_candidates(const u2h_sort_t *q, double *out, int *n) {
    for (int i = 0; i < 16; i++)
        if (q->a[i] > 0) out[(*n)++] = q->a[i];
    for (int m = 0; m <= 16; m++) {
        const double ss = q->ps[m], sl = q->ps[16] - ss;
        const double den = 0.25 * m + 2.25 * (16 - m);
        if (!den) continue;
        const double s = (0.5 * ss + 1.5 * sl) / den;
        const double lo = m ? q->a[m - 1] : 0, hi = m < 16 ? q->a[m] : INFINITY;
        if (s > lo && s <= hi) out[(*n)++] = s;
    }
}

static uint8_t nn_u2h_block(const double *w, uint8_t *codes) {
    u2h_sort_t q = {.ps = {0}, .sumsq = 0};
    double amax = 0;
    for (int i = 0; i < 16; i++) {
        q.a[i] = fabs(w[i]);
        amax = fmax(amax, q.a[i]);
        q.sumsq += w[i] * w[i];
    }
    memset(codes, 0, 4);
    if (amax == 0) return 0;
    for (int i = 1; i < 16; i++) {
        const double v = q.a[i];
        int j = i;
        for (; j > 0 && q.a[j - 1] > v; j--) q.a[j] = q.a[j - 1];
        q.a[j] = v;
    }
    for (int i = 0; i < 16; i++) q.ps[i + 1] = q.ps[i] + q.a[i];

    double crit[40];
    int nc = 0;
    u2h_scale_candidates(&q, crit, &nc);
    uint8_t tried[128] = {0};
    uint8_t best_b = 0;
    double best = INFINITY;
    for (int i = 0; i < nc; i++) {
        if (!isfinite(crit[i]) || crit[i] <= 0) continue;
        const int b0 = nn_e4m3_encode(crit[i]);
        for (int d = -1; d <= 1; d++) {
            const int b = b0 + d;
            if (b < 0 || b > 0x7e || tried[b]) continue;
            tried[b] = 1;
            const double s = nn_e4m3_decode((uint8_t)b);
            const double e = u2h_err(&q, s);
            if (e < best - 1e-12 * (q.sumsq + 1e-300) ||
                (fabs(e - best) <= 1e-12 * (q.sumsq + 1e-300) && (!best_b || b < best_b))) {
                best = e;
                best_b = (uint8_t)b;
            }
        }
    }
    const double s = nn_e4m3_decode(best_b);
    for (int i = 0; i < 16; i++) {
        const int high = fabs(w[i]) >= s;
        const uint8_t c = (uint8_t)(signbit(w[i]) ? (high ? 0 : 1) : (high ? 3 : 2));
        const int bit = 2 * (i / 2) + 16 * (i % 2);
        for (int k = 0; k < 2; k++)
            if ((c >> k) & 1) codes[(bit + k) / 8] |= (uint8_t)(1u << ((bit + k) % 8));
    }
    return best_b;
}

void nn_u2h_from_nvfp4_rows(const uint8_t *codes,
                            const uint8_t *scales,
                            float factor,
                            int64_t K,
                            int64_t r0,
                            int64_t r1,
                            uint8_t *ucodes,
                            uint8_t *uscales) {
    for (int64_t r = r0; r < r1; r++) {
        const uint8_t *cp = codes + r * (K / 2), *sp = scales + r * (K / 16);
        uint8_t *up = ucodes + r * (K / 4), *us = uscales + r * (K / 16);
        for (int64_t b = 0; b < K / 16; b++) {
            double w[16];
            for (int i = 0; i < 16; i++) {
                const uint8_t byte = cp[8 * b + i / 2];
                const uint8_t code = i & 1 ? byte >> 4 : byte & 15;
                w[i] = nn_e2m1_decode(code) * nn_e4m3_decode(sp[b]) * (double)factor;
            }
            us[b] = nn_u2h_block(w, up + 4 * b);
        }
    }
}
