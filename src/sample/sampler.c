/* sampler - CPU sampler: penalties → temperature → top-k → top-p → min-p → softmax → draw.
 *
 * Scaled logits are histogrammed into 128 buckets over [max - range, max] so only
 * the boundary region is ever collected and sorted (llama.cpp's bucket sort idea);
 * NEON for max/min, bucketing and exp. Per-element arithmetic is IEEE f32 without
 * FMA so tests/ref/ref_sample.py reproduces every value bit-for-bit.
 */
#include "sample/sampler.h"

#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

#define NBUCKET 128
#define NTAB 8
#define RANGE0 32.0f

typedef struct {
    float s;
    int32_t id;
} cand_t;

struct nn_sampler {
    nn_sampler_params_t p;
    int64_t cap;
    uint64_t rng[4];
    uint8_t *bidx;
    int32_t *cnt;
    cand_t *cand;
    float *e;
    uint32_t hist[NTAB][NBUCKET + 1];
    double bsum[NTAB][NBUCKET + 1];
    uint32_t h[NBUCKET + 1];
    double bs[NBUCKET + 1];
};

/* ---- RNG: xoshiro256** (Blackman/Vigna), splitmix64 seeding ---- */

static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

void nn_rng_seed(uint64_t st[4], uint64_t seed) {
    uint64_t z = seed;
    for (int i = 0; i < 4; i++) {
        z += 0x9e3779b97f4a7c15ull;
        uint64_t x = z;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        st[i] = x ^ (x >> 31);
    }
}

uint64_t nn_rng_next(uint64_t s[4]) {
    uint64_t r = rotl64(s[1] * 5, 7) * 9;
    uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl64(s[3], 45);
    return r;
}

double nn_rng_u01(uint64_t s[4]) { return (double)(nn_rng_next(s) >> 11) * 0x1.0p-53; }

/* ---- exp: Cephes expf polynomial on 4 lanes, ~1 ulp, zero below -87.3 ---- */

static inline float32x4_t nexp4(float32x4_t x) {
    const float32x4_t lo = vdupq_n_f32(-87.3f), hi = vdupq_n_f32(88.0f);
    uint32x4_t zero = vcltq_f32(x, lo);
    x = vminq_f32(vmaxq_f32(x, lo), hi);
    float32x4_t n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(0x1.715476p+0f)));
    float32x4_t r = vsubq_f32(x, vmulq_f32(n, vdupq_n_f32(0x1.63p-1f)));
    r = vsubq_f32(r, vmulq_f32(n, vdupq_n_f32(-0x1.bd0106p-13f)));
    float32x4_t y = vdupq_n_f32(0x1.a0d2cep-13f);
    y = vaddq_f32(vmulq_f32(y, r), vdupq_n_f32(0x1.6e879cp-10f));
    y = vaddq_f32(vmulq_f32(y, r), vdupq_n_f32(0x1.111210p-7f));
    y = vaddq_f32(vmulq_f32(y, r), vdupq_n_f32(0x1.555382p-5f));
    y = vaddq_f32(vmulq_f32(y, r), vdupq_n_f32(0x1.555554p-3f));
    y = vaddq_f32(vmulq_f32(y, r), vdupq_n_f32(0x1p-1f));
    y = vaddq_f32(vaddq_f32(vmulq_f32(y, vmulq_f32(r, r)), r), vdupq_n_f32(1.0f));
    int32x4_t ni = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
    y = vmulq_f32(y, vreinterpretq_f32_s32(vshlq_n_s32(ni, 23)));
    return vbslq_f32(zero, vdupq_n_f32(0.0f), y);
}

static inline float nexp1(float x) { return vgetq_lane_f32(nexp4(vdupq_n_f32(x)), 0); }

static inline float sexp(const nn_sampler_t *s, float x) { return s->p.exact_exp ? expf(x) : nexp1(x); }

/* ---- argmax: strict >, ties → smallest index ---- */

int32_t nn_argmax(const float *x, int64_t n) {
    if (n <= 0) return -1;
    float32x4_t m0 = vdupq_n_f32(-INFINITY), m1 = m0;
    uint32x4_t j0 = vdupq_n_u32(0), j1 = j0;
    uint32x4_t c0 = {0, 1, 2, 3}, c1 = {4, 5, 6, 7};
    const uint32x4_t step = vdupq_n_u32(8);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t v0 = vld1q_f32(x + i), v1 = vld1q_f32(x + i + 4);
        uint32x4_t g0 = vcgtq_f32(v0, m0), g1 = vcgtq_f32(v1, m1);
        m0 = vbslq_f32(g0, v0, m0);
        j0 = vbslq_u32(g0, c0, j0);
        m1 = vbslq_f32(g1, v1, m1);
        j1 = vbslq_u32(g1, c1, j1);
        c0 = vaddq_u32(c0, step);
        c1 = vaddq_u32(c1, step);
    }
    float mv[8];
    uint32_t mj[8];
    vst1q_f32(mv, m0);
    vst1q_f32(mv + 4, m1);
    vst1q_u32(mj, j0);
    vst1q_u32(mj + 4, j1);
    float best = mv[0];
    int64_t bi = mj[0];
    for (int k = 1; k < 8; k++)
        if (mv[k] > best || (mv[k] == best && (int64_t)mj[k] < bi)) {
            best = mv[k];
            bi = mj[k];
        }
    for (; i < n; i++)
        if (x[i] > best) {
            best = x[i];
            bi = i;
        }
    return (int32_t)bi;
}

/* ---- pipeline stages ---- */

static void penalties(nn_sampler_t *s, float *l, int64_t vocab, const int32_t *recent, size_t n_recent) {
    const nn_sampler_params_t *p = &s->p;
    if (p->penalty_last_n <= 0 || n_recent == 0) return;
    size_t win = (size_t)p->penalty_last_n;
    size_t start = n_recent > win ? n_recent - win : 0;
    for (size_t i = start; i < n_recent; i++) {
        int32_t id = recent[i];
        if (id >= 0 && id < vocab) s->cnt[id]++;
    }
    for (size_t i = start; i < n_recent; i++) {
        int32_t id = recent[i];
        if (id < 0 || id >= vocab || s->cnt[id] == 0) continue;
        float v = l[id];
        if (p->rep_penalty != 1.0f) v = v > 0.0f ? v / p->rep_penalty : v * p->rep_penalty;
        float f = p->freq_penalty * (float)s->cnt[id];
        v = v - f;
        v = v - p->presence_penalty;
        l[id] = v;
        s->cnt[id] = 0;
    }
}

/* min ignores -inf (clamped to -1e30) so the bucket range stays finite */
static void maxmin(const float *l, int64_t n, float *mx, float *mn) {
    const float32x4_t fl = vdupq_n_f32(-1e30f);
    float32x4_t a = vdupq_n_f32(-INFINITY), b = a, c = vdupq_n_f32(INFINITY), d = c;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t v = vld1q_f32(l + i), w = vld1q_f32(l + i + 4);
        a = vmaxq_f32(a, v);
        b = vmaxq_f32(b, w);
        c = vminq_f32(c, vmaxq_f32(v, fl));
        d = vminq_f32(d, vmaxq_f32(w, fl));
    }
    float hi = vmaxvq_f32(vmaxq_f32(a, b)), lo = vminvq_f32(vminq_f32(c, d));
    for (; i < n; i++) {
        hi = fmaxf(hi, l[i]);
        lo = fminf(lo, fmaxf(l[i], -1e30f));
    }
    *mx = hi;
    *mn = lo;
}

/* bucket index + 1 in [0, 128]; 0 = below the range */
static inline int32x4_t bucket4(float32x4_t v, float32x4_t vlo, float32x4_t viw) {
    int32x4_t ix = vcvtmq_s32_f32(vmulq_f32(vsubq_f32(v, vlo), viw));
    ix = vminq_s32(vmaxq_s32(ix, vdupq_n_s32(-1)), vdupq_n_s32(NBUCKET - 1));
    return vaddq_s32(ix, vdupq_n_s32(1));
}

static inline int bucket1(float v, float lo, float inv_w) {
    return vgetq_lane_s32(bucket4(vdupq_n_f32(v), vdupq_n_f32(lo), vdupq_n_f32(inv_w)), 0);
}

static void bucket_pass(
    nn_sampler_t *s, float *l, int64_t n, float temp, float lo, float inv_w, float smax, int scale, int need_exp) {
    memset(s->hist, 0, sizeof s->hist);
    if (need_exp) memset(s->bsum, 0, sizeof s->bsum);
    const float32x4_t vt = vdupq_n_f32(temp), vlo = vdupq_n_f32(lo), viw = vdupq_n_f32(inv_w), vsm = vdupq_n_f32(smax);
    uint8_t *bidx = s->bidx;
    const int exact = s->p.exact_exp;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t v0 = vld1q_f32(l + i), v1 = vld1q_f32(l + i + 4);
        if (scale) {
            v0 = vdivq_f32(v0, vt);
            v1 = vdivq_f32(v1, vt);
            vst1q_f32(l + i, v0);
            vst1q_f32(l + i + 4, v1);
        }
        int32x4_t i0 = bucket4(v0, vlo, viw), i1 = bucket4(v1, vlo, viw);
        vst1_u8(bidx + i, vmovn_u16(vcombine_u16(vmovn_s32(i0), vmovn_s32(i1))));
        int q0 = vgetq_lane_s32(i0, 0), q1 = vgetq_lane_s32(i0, 1);
        int q2 = vgetq_lane_s32(i0, 2), q3 = vgetq_lane_s32(i0, 3);
        int q4 = vgetq_lane_s32(i1, 0), q5 = vgetq_lane_s32(i1, 1);
        int q6 = vgetq_lane_s32(i1, 2), q7 = vgetq_lane_s32(i1, 3);
        s->hist[0][q0]++;
        s->hist[1][q1]++;
        s->hist[2][q2]++;
        s->hist[3][q3]++;
        s->hist[4][q4]++;
        s->hist[5][q5]++;
        s->hist[6][q6]++;
        s->hist[7][q7]++;
        if (!need_exp) continue;
        if (exact) {
            float sv[8];
            vst1q_f32(sv, v0);
            vst1q_f32(sv + 4, v1);
            int q[8] = {q0, q1, q2, q3, q4, q5, q6, q7};
            for (int k = 0; k < 8; k++) {
                float d = sv[k] - smax;
                s->bsum[k][q[k]] += expf(d);
            }
        } else {
            float32x4_t e0 = nexp4(vsubq_f32(v0, vsm)), e1 = nexp4(vsubq_f32(v1, vsm));
            float64x2_t a = vcvt_f64_f32(vget_low_f32(e0)), b = vcvt_high_f64_f32(e0);
            float64x2_t c = vcvt_f64_f32(vget_low_f32(e1)), d = vcvt_high_f64_f32(e1);
            s->bsum[0][q0] += vgetq_lane_f64(a, 0);
            s->bsum[1][q1] += vgetq_lane_f64(a, 1);
            s->bsum[2][q2] += vgetq_lane_f64(b, 0);
            s->bsum[3][q3] += vgetq_lane_f64(b, 1);
            s->bsum[4][q4] += vgetq_lane_f64(c, 0);
            s->bsum[5][q5] += vgetq_lane_f64(c, 1);
            s->bsum[6][q6] += vgetq_lane_f64(d, 0);
            s->bsum[7][q7] += vgetq_lane_f64(d, 1);
        }
    }
    for (; i < n; i++) {
        float v = l[i];
        if (scale) {
            v = v / temp;
            l[i] = v;
        }
        int q = bucket1(v, lo, inv_w);
        bidx[i] = (uint8_t)q;
        s->hist[0][q]++;
        if (need_exp) {
            float d = v - smax;
            s->bsum[0][q] += sexp(s, d);
        }
    }
    for (int j = 0; j <= NBUCKET; j++) {
        uint32_t hc = 0;
        double sum = 0;
        for (int k = 0; k < NTAB; k++) {
            hc += s->hist[k][j];
            sum += s->bsum[k][j];
        }
        s->h[j] = hc;
        s->bs[j] = need_exp ? sum : 0.0;
    }
}

static int64_t collect(nn_sampler_t *s, const float *l, int64_t n, int b) {
    const uint8_t *bidx = s->bidx;
    cand_t *c = s->cand;
    int64_t nc = 0, i = 0;
    if (b > 0) {
        const uint8x16_t vb = vdupq_n_u8((uint8_t)b);
        for (; i + 16 <= n; i += 16) {
            if (vmaxvq_u8(vcgeq_u8(vld1q_u8(bidx + i), vb)) == 0) continue;
            for (int k = 0; k < 16; k++)
                if (bidx[i + k] >= b) {
                    c[nc].s = l[i + k];
                    c[nc].id = (int32_t)(i + k);
                    nc++;
                }
        }
        for (; i < n; i++)
            if (bidx[i] >= b) {
                c[nc].s = l[i];
                c[nc].id = (int32_t)i;
                nc++;
            }
    } else {
        for (; i < n; i++) {
            c[nc].s = l[i];
            c[nc].id = (int32_t)i;
            nc++;
        }
    }
    return nc;
}

static inline int before(const cand_t *a, const cand_t *b) { return a->s > b->s || (a->s == b->s && a->id < b->id); }

static int cmp_cand(const void *x, const void *y) {
    const cand_t *a = x, *b = y;
    return before(a, b) ? -1 : before(b, a) ? 1 : 0;
}

/* quickselect: the k first-ranked candidates end up in a[0..k), unordered */
static void select_top(cand_t *a, int64_t n, int64_t k) {
    int64_t lo = 0, hi = n - 1;
    while (lo < hi) {
        int64_t mid = lo + (hi - lo) / 2;
        cand_t pv = a[mid];
        if (before(&a[lo], &pv) == before(&pv, &a[hi])) pv = a[lo];
        else if (before(&a[hi], &a[lo]) == before(&pv, &a[hi])) pv = a[hi];
        int64_t i = lo, j = hi;
        while (i <= j) {
            while (before(&a[i], &pv)) i++;
            while (before(&pv, &a[j])) j--;
            if (i <= j) {
                cand_t t = a[i];
                a[i] = a[j];
                a[j] = t;
                i++;
                j--;
            }
        }
        if (k - 1 <= j) hi = j;
        else if (k - 1 >= i) lo = i;
        else break;
    }
}

/* survivors c[0..n) sorted, e[j] = exp(s_j - smax). z_all normalizes the whole survivor
 * set before top-p/min-p. In superset mode a cutoff or draw that falls outside c[] fails
 * instead of falling back to the last element. */
static int32_t
finish(const nn_sampler_params_t *p, cand_t *c, float *e, int64_t n, double z_all, double u, int superset, int *ok) {
    int64_t j;
    if (p->top_p < 1.0f) {
        double t = (double)p->top_p * z_all, cum = 0;
        for (j = 0; j < n; j++) {
            cum += e[j];
            if (cum >= t) break;
        }
        if (j == n) {
            if (superset) {
                *ok = 0;
                return -1;
            }
        } else n = j + 1;
    }
    if (p->min_p > 0.0f) {
        float thr = p->min_p * e[0];
        int64_t m = 0;
        for (j = 0; j < n; j++)
            if (e[j] >= thr) {
                e[m] = e[j];
                c[m] = c[j];
                m++;
            }
        n = m ? m : 1;
    }
    double z = z_all;
    if (p->top_p < 1.0f || p->min_p > 0.0f) {
        z = 0;
        for (j = 0; j < n; j++) z += e[j];
    }
    double tu = u * z, cum = 0;
    for (j = 0; j < n; j++) {
        cum += e[j];
        if (cum > tu) {
            *ok = 1;
            return c[j].id;
        }
    }
    if (superset) {
        *ok = 0;
        return -1;
    }
    *ok = 1;
    return c[n - 1].id;
}

static int walk(const nn_sampler_t *s, double target) {
    double cum = 0;
    for (int b = NBUCKET; b >= 1; b--) {
        cum += s->bs[b];
        if (cum >= target) return b;
    }
    return 0;
}

/* ---- public ---- */

nn_sampler_t *nn_sampler_new(const nn_sampler_params_t *p, int64_t vocab) {
    if (!p || vocab <= 0) return NULL;
    nn_sampler_t *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->p = *p;
    s->cap = vocab;
    s->bidx = malloc((size_t)vocab);
    s->cnt = calloc((size_t)vocab, sizeof *s->cnt);
    s->cand = malloc((size_t)vocab * sizeof *s->cand);
    s->e = malloc((size_t)vocab * sizeof *s->e);
    if (!s->bidx || !s->cnt || !s->cand || !s->e) {
        nn_sampler_free(s);
        return NULL;
    }
    nn_rng_seed(s->rng, p->seed);
    return s;
}

void nn_sampler_reset(nn_sampler_t *s, uint64_t seed) { nn_rng_seed(s->rng, seed); }

void nn_sampler_free(nn_sampler_t *s) {
    if (!s) return;
    free(s->bidx);
    free(s->cnt);
    free(s->cand);
    free(s->e);
    free(s);
}

int32_t nn_sample(nn_sampler_t *s, float *l, int64_t vocab, const int32_t *recent, size_t n_recent) {
    if (vocab <= 0 || vocab > s->cap) return -1;
    const nn_sampler_params_t *p = &s->p;
    penalties(s, l, vocab, recent, n_recent);
    if (p->temp <= 0.0f) return nn_argmax(l, vocab);

    float lmax, lmin;
    maxmin(l, vocab, &lmax, &lmin);
    if (!isfinite(lmax)) return nn_argmax(l, vocab);
    const float smax = lmax / p->temp, smin = lmin / p->temp;
    const int topk_on = p->top_k > 0 && p->top_k < vocab;
    const double u = nn_rng_u01(s->rng);

    float range = RANGE0;
    float lo = fmaxf(smin, smax - range);
    float span = smax - lo;
    float inv_w = span > 0.0f ? (float)NBUCKET / span : 0.0f;
    bucket_pass(s, l, vocab, p->temp, lo, inv_w, smax, 1, !topk_on);

    cand_t *c = s->cand;
    float *e = s->e;
    int ok;

    if (topk_on) {
        const int64_t k = p->top_k;
        int b;
        for (;;) {
            int64_t acc = 0;
            for (b = NBUCKET; b >= 1; b--) {
                if (acc + s->h[b] >= k) break;
                acc += s->h[b];
            }
            if (b >= 1 || lo <= smin) break;
            range *= 8.0f;
            lo = fmaxf(smin, smax - range);
            span = smax - lo;
            inv_w = span > 0.0f ? (float)NBUCKET / span : 0.0f;
            bucket_pass(s, l, vocab, 1.0f, lo, inv_w, smax, 0, 0);
        }
        if (b < 1) b = 1;
        int64_t nc = collect(s, l, vocab, b);
        if (nc > k) {
            select_top(c, nc, k);
            nc = k;
        }
        qsort(c, (size_t)nc, sizeof *c, cmp_cand);
        double z = 0;
        for (int64_t j = 0; j < nc; j++) {
            float d = c[j].s - smax;
            e[j] = sexp(s, d);
            z += e[j];
        }
        return finish(p, c, e, nc, z, u, 0, &ok);
    }

    double ztot = 0;
    for (int j = 0; j <= NBUCKET; j++) ztot += s->bs[j];
    int b;
    if (p->top_p < 1.0f) b = walk(s, (double)p->top_p * ztot);
    else if (p->min_p > 0.0f) b = bucket1(smax + logf(p->min_p) - 0.01f, lo, inv_w);
    else b = walk(s, u * ztot);
    for (;;) {
        int64_t nc = collect(s, l, vocab, b);
        qsort(c, (size_t)nc, sizeof *c, cmp_cand);
        for (int64_t j = 0; j < nc; j++) {
            float d = c[j].s - smax;
            e[j] = sexp(s, d);
        }
        int32_t id = finish(p, c, e, nc, ztot, u, b > 0, &ok);
        if (ok) return id;
        b--;
    }
}
