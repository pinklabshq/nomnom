#include "model/quant.h"

#include <math.h>
#include <pthread.h>
#include <string.h>
#include <unistd.h>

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
        /* nn_e2m1_encode(w / S) without dividing: a midpoint has at most 3 significant bits and S at most
         * 28, so m * S is exact, and a weight (at most 24 bits) lies on the same side of it as w / S does
         * of m, ties included */
        const double t1 = 0.25 * S, t2 = 0.75 * S, t3 = 1.25 * S, t4 = 1.75 * S, t5 = 2.5 * S, t6 = 3.5 * S, t7 = 5 * S;
        static const double lut[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
        double err = 0;
        memset(c, 0, sizeof c);
        for (int i = 0; i < 16; i++) {
            const double a = fabs(w[i]);
            const int m = (a > t1) + (a >= t2) + (a > t3) + (a >= t4) + (a > t5) + (a >= t6) + (a > t7);
            const uint8_t q = (uint8_t)(m | (signbit(w[i]) ? 8 : 0));
            err += fabs(a - lut[m] * S);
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

/* the e4m3 values and ue8m0 block scales as doubles, exactly as nn_e4m3_decode and ldexp give them */
static double g_e4m3[256], g_ue8m0[256];
static pthread_once_t g_tables = PTHREAD_ONCE_INIT;

static void tables_init(void) {
    for (int i = 0; i < 256; i++) {
        g_e4m3[i] = nn_e4m3_decode((uint8_t)i);
        g_ue8m0[i] = ldexp(1, i - 127);
    }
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
    else {
        pthread_once(&g_tables, tables_init);
        for (int64_t c = 0; c < K; c += 32) {
            const double scale = g_ue8m0[s->scales[(base + c) / 32]];
            for (int i = 0; i < 32; i++) out[c + i] = g_e4m3[p[base + c + i]] * scale;
        }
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

enum { NN_QSLICES = 64 };

typedef struct {
    const nn_qmat_t *m;
    int64_t r0, r1;
    float f;
    uint8_t *codes, *scales;
    double amax;
} qslice_t;

static void *amax_slice(void *arg) {
    qslice_t *s = arg;
    s->amax = nn_qmat_amax(s->m, s->r0, s->r1);
    return NULL;
}

static void *encode_slice(void *arg) {
    qslice_t *s = arg;
    nn_nvfp4_rows(s->m, s->f, s->r0, s->r1, s->codes, s->scales);
    return NULL;
}

/* Runs every slice: the calling thread takes the first and any a worker could not be started for. */
static void run_slices(qslice_t *s, int n, void *(*fn)(void *)) {
    pthread_t th[NN_QSLICES];
    int started = 0;
    for (; started < n - 1; started++)
        if (pthread_create(&th[started], NULL, fn, &s[started + 1]) != 0) break;
    fn(&s[0]);
    for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
    for (int i = started + 1; i < n; i++) fn(&s[i]);
}

int nn_nvfp4_quantize(const nn_qmat_t *m, uint8_t *codes, uint8_t *scales, float *factor) {
    const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int n = ncpu > 1 ? (int)ncpu : 1;
    if (n > NN_QSLICES) n = NN_QSLICES;
    if ((int64_t)n > m->N) n = (int)m->N;
    if (n < 1) n = 1;
    /* Fixed slices, so each row's block values and the amax reduction are the same for any thread count. */
    qslice_t s[NN_QSLICES];
    for (int i = 0; i < n; i++)
        s[i] = (qslice_t){.m = m, .r0 = i * m->N / n, .r1 = (i + 1) * m->N / n, .codes = codes, .scales = scales};
    run_slices(s, n, amax_slice);
    double amax = 0;
    for (int i = 0; i < n; i++) {
        if (s[i].amax < 0) return -1;
        amax = fmax(amax, s[i].amax);
    }
    const float f = nn_nvfp4_factor(amax);
    for (int i = 0; i < n; i++) s[i].f = f;
    run_slices(s, n, encode_slice);
    *factor = f;
    return 0;
}
