/* quant_test - random NVFP4 / MXFP8 data shared by t_gemv_q and t_moe. */
#ifndef NN_QUANT_TEST_H
#define NN_QUANT_TEST_H

#include "gpu/gpu_test.h"
#include "ref/ref_quant.h"

static inline uint64_t gq_bits(void) {
    gt_rng = gt_rng * 6364136223846793005ull + 1442695040888963407ull;
    return gt_rng >> 16;
}

static inline int64_t gq_code_bytes(int fmt, int64_t N, int64_t K) { return fmt == NN_QFMT_NVFP4 ? N * K / 2 : N * K; }
static inline int64_t gq_scale_bytes(int fmt, int64_t N, int64_t K) {
    return fmt == NN_QFMT_NVFP4 ? N * K / 16 : N * K / 32;
}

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

#endif
