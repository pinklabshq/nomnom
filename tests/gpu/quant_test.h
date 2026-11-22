/* quant_test - random NVFP4 / MXFP8 data and the tolerance check shared by t_gemv_q and t_moe.
 * Include after gpu_test.h. */
#ifndef NN_QUANT_TEST_H
#define NN_QUANT_TEST_H

#include "gpu/gpu_test.h"
#include "ref/ref_quant.h"

static inline uint64_t gq_bits(void) {
    gt_rng = gt_rng * 6364136223846793005ull + 1442695040888963407ull;
    return gt_rng >> 16;
}

static inline int64_t gq_code_bytes(int fmt, int64_t N, int64_t K) { return fmt == NN_QFMT_NVFP4 ? N * K / 2 : N * K; }
static inline int64_t gq_scale_bytes(int fmt, int64_t N, int64_t K) { return fmt == NN_QFMT_NVFP4 ? N * K / 16 : N * K / 32; }

/* NVFP4: every code. MXFP8: every e4m3 value except the NaN codes. */
static inline void gq_fill_codes(int fmt, uint8_t *p, int64_t n) {
    for (int64_t i = 0; i < n; i += 6) {
        uint64_t b = gq_bits();
        for (int64_t j = i; j < i + 6 && j < n; j++, b >>= 8) {
            p[j] = (uint8_t)b;
            if (fmt == NN_QFMT_MXFP8 && (p[j] & 0x7f) == 0x7f) p[j] ^= 1;
        }
    }
}

/* positive scales spread over 8 binades so that, with an NVFP4 factor around 3e-4, weights stay
 * below ~0.03 like the checkpoint's: e4m3 2^-4 .. 2^3, ue8m0 2^-15 .. 2^-8 */
static inline void gq_fill_scales(int fmt, uint8_t *p, int64_t n) {
    for (int64_t i = 0; i < n; i++)
        p[i] = (uint8_t)(fmt == NN_QFMT_NVFP4 ? 0x18 + gq_bits() % 0x40 : 112 + gq_bits() % 8);
}

/* Each got[i] must equal the epilogue of some value within delta of the exact pre-epilogue value
 * v[i], delta = tol * vabs[i] (vabs = sum |w x|, the f32 accumulation error scale): with round,
 * a bf16 value in [bf16(v - delta), bf16(v + delta)] (one value unless v is within delta of a
 * rounding tie); softcap then allows tanh error. err is reported in units of the allowance without
 * round, in bf16 steps of v beyond the interval with round. Returns the number of failures. */
static inline int64_t gq_check(const char *name, const float *got, const float *v, const float *vabs, int64_t n,
                               int round, float softcap, double tol) {
    int64_t bad = 0, differ = 0, wi = 0;
    double worst = 0;
    for (int64_t i = 0; i < n; i++) {
        const double d = tol * (double)vabs[i] + 1e-30;
        double err;
        if (round) {
            /* bf16 rounding and softcap are monotonic, so the admissible outputs form an interval */
            double lo = nn_ref_bf16_round((float)(v[i] - d)), hi = nn_ref_bf16_round((float)(v[i] + d));
            double slack = 0;
            if (softcap > 0) {
                lo = softcap * tanh(lo / softcap);
                hi = softcap * tanh(hi / softcap);
                slack = 2e-6 * softcap;
            }
            const double g = got[i];
            err = g < lo - slack ? lo - slack - g : g > hi + slack ? g - hi - slack : 0;
            const int on_grid = softcap > 0 || nn_ref_bf16_round(got[i]) == got[i];
            if (!(err == 0) || !on_grid) bad++;
            err = on_grid ? err / (fabs((double)v[i]) * 0x1p-8 + 1e-30) : INFINITY;
            differ += softcap <= 0 && got[i] != nn_ref_bf16_round(v[i]);
        } else {
            const double want = softcap > 0 ? softcap * tanh((double)v[i] / softcap) : v[i];
            err = fabs((double)got[i] - want) / (d + (softcap > 0 ? 2e-6 * softcap : 0));
            if (!(err <= 1)) bad++;
        }
        if (err != err) err = INFINITY;
        if (err > worst || i == 0) { worst = err; wi = i; }
    }
    printf("%-52s %s  worst err %.3f at %lld (got %g want %g) bad=%lld rounding_flips=%lld/%lld\n", name,
           bad ? "FAIL" : "ok  ", worst, (long long)wi, (double)got[wi], (double)v[wi], (long long)bad,
           (long long)differ, (long long)n);
    if (bad) gt_fails++;
    return bad;
}

#endif
