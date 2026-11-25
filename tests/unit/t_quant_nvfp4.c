/* t_quant_nvfp4 - the q4 converter's encoders against slow nearest-value searches: e4m3 and e2m1
 * over every bf16 input and both sides of every rounding boundary, NVFP4 4-over-6 blocks (random,
 * all-zero, negative zero, one outlier, scales in the e4m3 subnormal range, exact ties) against an
 * independent candidate search with the error bound below, MXFP8 blocks, and whole matrices from
 * bf16, f32 and MXFP8 sources. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* the converter is not part of libnomnom */
#include "../../apps/nomnom/quant.c"
#include "ref/ref_quant.h"

#include "check.h"

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static double urand(void) {
    g_rng ^= g_rng << 13, g_rng ^= g_rng >> 7, g_rng ^= g_rng << 17;
    return (double)(g_rng >> 11) * 0x1p-53;
}
static double grand(void) { return sqrt(-2 * log(urand() + 0x1p-60)) * cos(6.283185307179586 * urand()); }

static double bf16_val(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float v;
    memcpy(&v, &u, 4);
    return v;
}

/* nearest of the n non-negative codes 0..n-1 (decoded by dec), ties to the even code, sign kept */
static uint8_t slow_nearest(double x, int n, double (*dec)(uint8_t), uint8_t sign_bit) {
    const double a = fabs(x);
    int best = 0;
    if (a >= dec((uint8_t)(n - 1))) return (uint8_t)((n - 1) | (signbit(x) ? sign_bit : 0));
    double bd = INFINITY;
    for (int c = 0; c < n; c++) {
        const double d = fabs(a - dec((uint8_t)c));
        if (d < bd || (d == bd && !(c & 1))) bd = d, best = c;
    }
    return (uint8_t)(best | (signbit(x) ? sign_bit : 0));
}
static double ref_e4m3(uint8_t b) { return nn_ref_e4m3(b); }
static double ref_e2m1(uint8_t c) { return nn_ref_e2m1(c); }
static uint8_t slow_e4m3(double x) { return isnan(x) ? 0x7f : slow_nearest(x, 0x7f, ref_e4m3, 0x80); }
static uint8_t slow_e2m1(double x) { return slow_nearest(x, 8, ref_e2m1, 8); }

/* every value, both neighbours of every midpoint and the midpoints themselves, all bf16 values, both signs */
static int boundary_inputs(double (*dec)(uint8_t), int n, double *out) {
    int k = 0;
    for (int c = 0; c < n; c++) {
        out[k++] = dec((uint8_t)c);
        if (c + 1 < n) {
            const double mid = (dec((uint8_t)c) + dec((uint8_t)(c + 1))) / 2;
            out[k++] = mid, out[k++] = nextafter(mid, 0), out[k++] = nextafter(mid, INFINITY);
        }
    }
    const double top = dec((uint8_t)(n - 1));
    out[k++] = top * 1.0625, out[k++] = top * 1.07, out[k++] = top * 1e6, out[k++] = INFINITY;
    for (uint32_t h = 0; h < 65536; h++)
        if (!isnan(bf16_val((uint16_t)h))) out[k++] = bf16_val((uint16_t)h);
    const int m = k;
    for (int i = 0; i < m; i++) out[k++] = -out[i];
    return k;
}

static void test_scalar(void) {
    int dec_ok = 1;
    for (int b = 0; b < 256; b++) {
        const double got = nn_e4m3_decode((uint8_t)b), want = nn_ref_e4m3((uint8_t)b);
        dec_ok &= (isnan(got) && isnan(want)) || got == want;
    }
    for (int c = 0; c < 16; c++) dec_ok &= nn_e2m1_decode((uint8_t)c) == nn_ref_e2m1((uint8_t)c);
    CHECK(dec_ok, "e4m3 (256) and e2m1 (16) decoders match tests/ref");

    static double in[2 * (65536 + 4 * 128 + 8)];
    int n = boundary_inputs(ref_e4m3, 0x7f, in), bad = 0;
    for (int i = 0; i < n; i++)
        if (nn_e4m3_encode(in[i]) != slow_e4m3(in[i]) && bad++ < 5)
            printf("  e4m3(%.17g) = %02x, want %02x\n", in[i], nn_e4m3_encode(in[i]), slow_e4m3(in[i]));
    CHECK(bad == 0, "e4m3 encode = nearest finite, ties to even, saturating, over %d boundary and bf16 inputs", n);
    CHECK(nn_e4m3_encode(NAN) == 0x7f && nn_e4m3_encode(-0.0) == 0x80 && nn_e4m3_encode(-1e-9) == 0x80 &&
              nn_e4m3_encode(0x1p-10) == 0 && nn_e4m3_encode(0x1p-10 * 3) == 2 && nn_e4m3_encode(464) == 0x7e,
          "e4m3 edge cases: NaN, -0, sign kept on underflow, subnormal ties to even, 464 saturates");

    n = boundary_inputs(ref_e2m1, 8, in), bad = 0;
    for (int i = 0; i < n; i++)
        if (nn_e2m1_encode(in[i]) != slow_e2m1(in[i]) && bad++ < 5)
            printf("  e2m1(%.17g) = %x, want %x\n", in[i], nn_e2m1_encode(in[i]), slow_e2m1(in[i]));
    CHECK(bad == 0, "e2m1 encode = nearest, ties to even, saturating, over %d boundary and bf16 inputs", n);

    bad = 0;
    for (int i = 0; i < 2000000; i++) {
        const double x = ldexp(urand() + 0.5, (int)(urand() * 30) - 18) * (urand() < 0.5 ? -1 : 1);
        bad += nn_e4m3_encode(x) != slow_e4m3(x);
        bad += nn_e2m1_encode(x) != slow_e2m1(x);
    }
    CHECK(bad == 0, "e4m3 and e2m1 encode match the slow search on 2M log-uniform doubles");
}

typedef struct {
    double mae_chosen, mae6, mae4, max_rel_err;
    int scale_ok, codes_ok, bound_ok;
} block_check_t;

static double block_mae(const double *w, double S, uint8_t *codes) {
    double err = 0;
    for (int i = 0; i < 16; i++) {
        const uint8_t q = S > 0 ? slow_e2m1(w[i] / S) : 0;
        if (codes) codes[i] = q;
        err += fabs(w[i] - nn_ref_e2m1(q) * S);
    }
    return err;
}

static block_check_t check_block(const double *w, float f) {
    block_check_t r = {0};
    uint8_t packed[8];
    const uint8_t s = nn_nvfp4_block(w, f, packed);
    double bmax = 0;
    for (int i = 0; i < 16; i++) bmax = fmax(bmax, fabs(w[i]));
    const double S = nn_ref_e4m3(s) * (double)f;
    uint8_t want[16];
    if (bmax == 0) {
        r.scale_ok = s == 0;
        memset(want, 0, sizeof want);
    } else {
        uint8_t s6 = slow_e4m3(bmax / (6 * (double)f)), s4 = slow_e4m3(bmax / (4 * (double)f));
        s6 = s6 ? s6 : 1, s4 = s4 ? s4 : 1;
        r.mae6 = block_mae(w, nn_ref_e4m3(s6) * (double)f, NULL);
        r.mae4 = block_mae(w, nn_ref_e4m3(s4) * (double)f, NULL);
        r.scale_ok = s == (r.mae4 < r.mae6 ? s4 : s6);
        block_mae(w, S, want);
    }
    r.codes_ok = 1;
    for (int i = 0; i < 16; i++) r.codes_ok &= (i & 1 ? packed[i / 2] >> 4 : packed[i / 2] & 15) == want[i];
    r.mae_chosen = block_mae(w, S, NULL);
    /* per element: half the widest e2m1 gap at the 4 candidate, S <= (17/16) bmax/4, plus the absolute
     * e4m3 subnormal rounding of the scale, 2^-10 f, times 6 when it saturates the block maximum */
    const double bound = 17.0 / 64.0 * bmax + 6 * 0x1p-10 * (double)f;
    r.bound_ok = 1;
    for (int i = 0; i < 16; i++) {
        const uint8_t q = i & 1 ? packed[i / 2] >> 4 : packed[i / 2] & 15;
        const double e = fabs(w[i] - nn_ref_e2m1(q) * S);
        r.bound_ok &= e <= bound;
        if (bmax > 0) r.max_rel_err = fmax(r.max_rel_err, e / bmax);
    }
    return r;
}

static void test_nvfp4_blocks(void) {
    const char *kind[] = {"random",          "all zero",   "negative zero",   "one outlier",
                          "subnormal scale", "exact ties", "block max = amax"};
    for (int k = 0; k < 7; k++) {
        int scale_ok = 1, codes_ok = 1, bound_ok = 1, never_worse = 1, n4 = 0;
        double err46 = 0, err6 = 0, sum2 = 0, max_rel = 0;
        const int trials = k == 0 ? 200000 : 20000;
        for (int t = 0; t < trials; t++) {
            double amax = ldexp(1 + urand(), (int)(urand() * 40) - 30);
            float f = nn_nvfp4_factor(amax);
            double w[16], mag = amax * (k == 4 ? ldexp(1, -(int)(urand() * 12) - 15) : urand());
            for (int i = 0; i < 16; i++) {
                switch (k) {
                case 1: w[i] = 0; break;
                case 2: w[i] = urand() < 0.5 ? -0.0 : 0.0; break;
                case 3: w[i] = i == (t & 15) ? amax : mag * 1e-3 * grand(); break;
                case 5: {
                    const double S = nn_ref_e4m3((uint8_t)(1 + t % 0x7e)) * (double)f;
                    w[i] = S * ((int)(urand() * 25) - 12) / 4.0; /* lands on e2m1 values and midpoints */
                    break;
                }
                case 6: w[i] = i == 0 ? amax : amax * grand() / 3; break;
                default: w[i] = mag * grand(); break;
                }
            }
            if (k == 2) w[t & 15] = -0.0;
            for (int i = 0; i < 16; i++) amax = fmax(amax, fabs(w[i])); /* the matrix amax covers the block */
            f = nn_nvfp4_factor(amax);
            const block_check_t r = check_block(w, f);
            scale_ok &= r.scale_ok, codes_ok &= r.codes_ok, bound_ok &= r.bound_ok;
            never_worse &= r.mae_chosen <= r.mae6 && r.mae_chosen <= r.mae4;
            if (k == 0) {
                err46 += r.mae_chosen, err6 += r.mae6, n4 += r.mae4 < r.mae6;
                double ss = 0;
                for (int i = 0; i < 16; i++) ss += w[i] * w[i];
                sum2 += r.mae_chosen / 16 / sqrt(ss / 16);
            }
            max_rel = fmax(max_rel, r.max_rel_err);
        }
        CHECK(scale_ok && codes_ok, "nvfp4 %s blocks: scale and codes match the independent 4-over-6 search", kind[k]);
        CHECK(bound_ok && never_worse,
              "nvfp4 %s blocks: |err| <= 17/64 bmax + 6 2^-10 f, MAE <= both candidates (max |err|/bmax %.4f)", kind[k],
              max_rel);
        if (k == 0)
            printf("  random blocks: 4-over-6 MAE / 6-only MAE = %.4f, 4 chosen in %.1f%%, mean |err| / rms(w) "
                   "= %.4f\n",
                   err46 / err6, 100.0 * n4 / trials, sum2 / trials);
    }
}

static double u2h_sse(const double *w, double s) {
    double e = 0;
    for (int i = 0; i < 16; i++) {
        const double q = fabs(w[i]) < s ? 0.5 * s : 1.5 * s;
        const double d = fabs(w[i]) - q;
        e += d * d;
    }
    return e;
}

static int u2h_code_at(const uint8_t *codes, int i) {
    const int bit = 2 * (i / 2) + 16 * (i % 2);
    return ((codes[bit / 8] >> (bit % 8)) & 1) | (((codes[(bit + 1) / 8] >> ((bit + 1) % 8)) & 1) << 1);
}

/* Brute force every finite non-negative e4m3 scale. The production search may use its documented tie tolerance,
 * so the scale byte itself is not required bit for bit; its error must tie the true minimum. */
static void test_u2h_blocks(void) {
    int scale_ok = 1, codes_ok = 1, zero_ok = 1;
    double ratio_sum = 0, worst_ratio = 0;
    for (int t = 0; t < 30000; t++) {
        double w[16];
        const double mag = ldexp(1 + urand(), (int)(urand() * 60) - 35);
        for (int i = 0; i < 16; i++) w[i] = t % 11 == 0 ? 0 : t % 11 == 1 && i ? mag * 1e-4 * grand() : mag * grand();
        if (t % 11 == 2) w[t & 15] = -0.0;
        uint8_t packed[4] = {0};
        const uint8_t sb = nn_u2h_block(w, packed);
        double amax = 0;
        for (int i = 0; i < 16; i++) amax = fmax(amax, fabs(w[i]));
        if (!amax) {
            zero_ok &= sb == 0 && !packed[0] && !packed[1] && !packed[2] && !packed[3];
            continue;
        }
        double best = INFINITY;
        for (int b = 0; b <= 0x7e; b++) best = fmin(best, u2h_sse(w, nn_ref_e4m3((uint8_t)b)));
        const double gote = u2h_sse(w, nn_ref_e4m3(sb));
        scale_ok &= sb <= 0x7e && gote <= best + 1e-12 * (best + 1e-300);
        const double s = nn_ref_e4m3(sb);
        for (int i = 0; i < 16; i++) {
            const int high = fabs(w[i]) >= s;
            const int want = signbit(w[i]) ? (high ? 0 : 1) : (high ? 3 : 2);
            codes_ok &= u2h_code_at(packed, i) == want;
        }
        const double base = u2h_sse(w, nn_ref_e4m3(slow_e4m3(amax / 1.5)));
        if (base > 0) {
            ratio_sum += gote / base;
            worst_ratio = fmax(worst_ratio, gote / base);
        }
    }
    CHECK(zero_ok, "u2h all-zero blocks take scale and codes zero");
    CHECK(scale_ok, "u2h blocks: e4m3 scale ties the brute-force minimum squared error");
    CHECK(codes_ok, "u2h blocks: 2-bit codes use the probe bit layout and nearest signed level");
    printf("  u2h random blocks: squared error / nearest amax-scale error mean %.4f, worst %.4f\n", ratio_sum / 30000,
           worst_ratio);
}

static void test_u2h_rows(void) {
    enum { K = 64, N = 3 };
    uint8_t codes[N * K / 2] = {0}, scales[N * K / 16], uc[N * K / 4], us[N * K / 16];
    for (int i = 0; i < N * K / 2; i++) codes[i] = (uint8_t)(i * 37 + 11);
    for (int i = 0; i < N * K / 16; i++) scales[i] = (uint8_t)(0x20 + 3 * i);
    const float factor = 3.1e-4f;
    nn_u2h_from_nvfp4_rows(codes, scales, factor, K, 0, N, uc, us);
    int ok = 1;
    for (int r = 0; r < N; r++)
        for (int b = 0; b < K / 16; b++) {
            double w[16];
            for (int i = 0; i < 16; i++) {
                const uint8_t byte = codes[r * K / 2 + 8 * b + i / 2];
                const uint8_t code = i & 1 ? byte >> 4 : byte & 15;
                w[i] = nn_ref_e2m1(code) * nn_ref_e4m3(scales[r * K / 16 + b]) * factor;
            }
            uint8_t one[4] = {0};
            const uint8_t sb = nn_u2h_block(w, one);
            ok &= us[r * K / 16 + b] == sb && !memcmp(uc + r * K / 4 + 4 * b, one, 4);
        }
    CHECK(ok, "u2h rows dequantize the exact NVFP4 values and keep row/block strides");
}

static void test_mxfp8_blocks(void) {
    int ok = 1, bound_ok = 1;
    double max_rel = 0;
    for (int t = 0; t < 100000; t++) {
        double w[32];
        const double mag = ldexp(1 + urand(), (int)(urand() * 80) - 40);
        for (int i = 0; i < 32; i++) w[i] = t % 7 == 0 ? 0 : t % 7 == 1 && i ? mag * 1e-4 * grand() : mag * grand();
        if (t % 7 == 2) w[t & 31] = -0.0;
        uint8_t v[32];
        const uint8_t s = nn_mxfp8_block(w, v);
        double bmax = 0;
        for (int i = 0; i < 32; i++) bmax = fmax(bmax, fabs(w[i]));
        const int k = (int)s - 127;
        ok &= bmax == 0 ? s == 0 : ldexp(bmax, -k) <= 448 && (k == -127 || ldexp(bmax, 1 - k) > 448);
        for (int i = 0; i < 32; i++) {
            ok &= v[i] == slow_e4m3(ldexp(w[i], -k));
            const double e = fabs(w[i] - (double)nn_ref_e4m3(v[i]) * nn_ref_ue8m0(s));
            bound_ok &= e <= fmax(fabs(w[i]) * 0x1p-4, ldexp(0x1p-10, k));
            if (w[i] != 0) max_rel = fmax(max_rel, e / fabs(w[i]) * (fabs(w[i]) >= ldexp(0x1p-6, k)));
        }
    }
    CHECK(ok, "mxfp8 blocks: smallest 2^k with bmax / 2^k <= 448, values e4m3(w / 2^k)");
    CHECK(bound_ok, "mxfp8 blocks: |err| <= max(|w| 2^-4, 2^-10 2^k) (max normal relative error %.4f)", max_rel);
}

static void put_bf16(uint8_t *p, double x) {
    float v = (float)x;
    uint32_t u;
    memcpy(&u, &v, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    const uint16_t h = (uint16_t)u;
    memcpy(p, &h, 2);
}

static void test_matrices(void) {
    enum { N1 = 40, N2 = 24, K = 256 };
    uint8_t *bf = malloc(N1 * K * 2), *mx = malloc(N1 * K), *mxs = malloc(N1 * K / 32);
    float *f32 = malloc(N2 * K * sizeof(float));
    for (int i = 0; i < N1 * K; i++) put_bf16(bf + 2 * i, grand() * (i % K < 16 ? 30 : 1));
    for (int i = 0; i < N2 * K; i++) f32[i] = (float)(grand() * 0.5);
    for (int i = 0; i < N1 * K; i++) mx[i] = (uint8_t)(urand() * 256) & 0xf7; /* no NaN codes */
    for (int i = 0; i < N1 * K / 32; i++) mxs[i] = (uint8_t)(120 + urand() * 10);
    nn_qmat_t m = {
        .piece = {{NN_QSRC_BF16, bf, NULL, N1}, {NN_QSRC_F32, f32, NULL, N2}}, .n_pieces = 2, .N = N1 + N2, .K = K};
    nn_qmat_t mm = {.piece = {{NN_QSRC_MXFP8, mx, mxs, N1}}, .n_pieces = 1, .N = N1, .K = K};
    int row_ok = 1;
    double row[K];
    for (int r = 0; r < N1; r++) {
        nn_qmat_row(&mm, r, row);
        for (int c = 0; c < K; c++)
            row_ok &= row[c] == (double)nn_ref_e4m3(mx[r * K + c]) * nn_ref_ue8m0(mxs[(r * K + c) / 32]);
    }
    CHECK(row_ok, "MXFP8 source rows decode exactly to e4m3 * 2^(s - 127)");

    const nn_qmat_t *mats[2] = {&m, &mm};
    for (int j = 0; j < 2; j++) {
        const nn_qmat_t *q = mats[j];
        const double amax = fmax(nn_qmat_amax(q, 0, q->N / 2), nn_qmat_amax(q, q->N / 2, q->N));
        double want = 0;
        for (int r = 0; r < q->N; r++) {
            nn_qmat_row(q, r, row);
            for (int c = 0; c < K; c++) want = fmax(want, fabs(row[c]));
        }
        const float f = nn_nvfp4_factor(amax);
        uint8_t *codes = calloc((size_t)q->N * K / 2, 1), *scales = calloc((size_t)q->N * K / 16, 1);
        nn_nvfp4_rows(q, f, 0, 7, codes, scales);
        nn_nvfp4_rows(q, f, 7, q->N, codes, scales);
        int same = 1, bound_ok = 1;
        for (int r = 0; r < q->N; r++) {
            nn_qmat_row(q, r, row);
            for (int b = 0; b < K / 16; b++) {
                uint8_t c8[8];
                same &= nn_nvfp4_block(row + 16 * b, f, c8) == scales[r * K / 16 + b] &&
                        memcmp(c8, codes + r * K / 2 + 8 * b, 8) == 0;
                bound_ok &= check_block(row + 16 * b, f).bound_ok;
            }
        }
        CHECK(amax == want && f == (float)(amax / 2688) && same && bound_ok,
              "%s matrix: chunked amax, f = amax / 2688, rows equal per-block quantization within bound",
              j ? "MXFP8" : "bf16 + f32");
        free(codes);
        free(scales);
    }
    f32[5] = NAN;
    CHECK(nn_qmat_amax(&m, 0, m.N) == -1, "a NaN source value is reported");
    CHECK(nn_nvfp4_factor(0) == 1 && nn_nvfp4_factor(1e-300) == 0x1p-126f, "factor guards amax 0 and underflow");
    free(bf);
    free(mx);
    free(mxs);
    free(f32);
}

int main(void) {
    test_scalar();
    test_nvfp4_blocks();
    test_mxfp8_blocks();
    test_u2h_blocks();
    test_u2h_rows();
    test_matrices();
    printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
