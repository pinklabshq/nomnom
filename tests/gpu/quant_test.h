/* quant_test - random NVFP4 / MXFP8 weights and MoE layers for the quantized-weight tests. */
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

/* random NVFP4 codes and scales for n_el elements */
static inline void gq_new_nvfp4(__strong id<MTLBuffer> *codes, __strong id<MTLBuffer> *scales, int64_t n_el) {
    *codes = gt_buf(NULL, (size_t)(n_el / 2));
    *scales = gt_buf(NULL, (size_t)(n_el / 16));
    gq_fill_codes(NN_QFMT_NVFP4, (*codes).contents, n_el / 2);
    gq_fill_scales(NN_QFMT_NVFP4, (*scales).contents, n_el / 16);
}

/* matrix g of a stack of NVFP4 [N, K] matrices in codes / scales, factor f */
static inline nn_ref_qmat
gq_nvfp4_mat(id<MTLBuffer> codes, id<MTLBuffer> scales, int g, int64_t N, int64_t K, float f) {
    return (nn_ref_qmat){NN_QFMT_NVFP4,
                         N,
                         K,
                         (const uint8_t *)codes.contents + g * N * K / 2,
                         (const uint8_t *)scales.contents + g * N * K / 16,
                         f};
}

/* One MoE layer's experts as four separate part arrays with distinct strides, every part base 16-byte
 * aligned as the uint4 code loads require, and each expert's
 * w13 and w2 NVFP4 factors f13, f2 f32 [E]. */
typedef struct {
    int fmt, E, k;
    int64_t D, I;
    nn_moe_args args;
    id<MTLBuffer> blk, f13, f2;
} gq_layer_t;

static inline uint32_t gq_align16(int64_t n) { return (uint32_t)((n + 15) & ~15); }

static inline gq_layer_t gq_layer_new(int fmt, int64_t D, int64_t I, int E, int k) {
    gq_layer_t L = {fmt, E, k, D, I, {.D = (int32_t)D, .I = (int32_t)I, .k = k}, nil, nil, nil};
    const int64_t c13 = gq_code_bytes(fmt, 2 * I, D), s13 = gq_scale_bytes(fmt, 2 * I, D);
    const int64_t c2 = gq_code_bytes(fmt, D, I), s2 = gq_scale_bytes(fmt, D, I);
    L.args.w13_stride = (uint32_t)c13;
    L.args.w13_scale_stride = (uint32_t)s13;
    L.args.w2_stride = (uint32_t)c2;
    L.args.w2_scale_stride = (uint32_t)s2;
    L.args.w13_off = 32;
    L.args.w13_scale_off = gq_align16(L.args.w13_off + (int64_t)E * L.args.w13_stride + 16);
    L.args.w2_off = gq_align16(L.args.w13_scale_off + (int64_t)E * L.args.w13_scale_stride + 32);
    L.args.w2_scale_off = gq_align16(L.args.w2_off + (int64_t)E * L.args.w2_stride + 48);
    const size_t total = (size_t)L.args.w2_scale_off + (size_t)E * L.args.w2_scale_stride + 64;
    L.blk = gt_buf(NULL, total);
    for (int e = 0; e < E; e++) {
        uint8_t *b = (uint8_t *)L.blk.contents;
        gq_fill_codes(fmt, b + L.args.w13_off + (size_t)e * L.args.w13_stride, c13);
        gq_fill_scales(fmt, b + L.args.w13_scale_off + (size_t)e * L.args.w13_scale_stride, s13);
        gq_fill_codes(fmt, b + L.args.w2_off + (size_t)e * L.args.w2_stride, c2);
        gq_fill_scales(fmt, b + L.args.w2_scale_off + (size_t)e * L.args.w2_scale_stride, s2);
    }
    /* f_e = amax_e / denominator with the tiny checkpoint's distinct w13 / w2 denominators */
    float f13[NN_ROUTER_MAX_E], f2[NN_ROUTER_MAX_E];
    for (int e = 0; e < E; e++) {
        f13[e] = (3.0f + gt_frand()) / 2688.0f;
        f2[e] = (3.0f + gt_frand()) / 2700.5f;
    }
    L.f13 = gt_buf(f13, (size_t)E * 4);
    L.f2 = gt_buf(f2, (size_t)E * 4);
    return L;
}

/* expert e's w13 [2I, D] or (w2) w2 [D, I] */
static inline nn_ref_qmat gq_expert(const gq_layer_t *L, int e, int w2) {
    const uint8_t *b = (const uint8_t *)L->blk.contents;
    const float *f = (w2 ? L->f2 : L->f13).contents;
    if (w2)
        return (nn_ref_qmat){L->fmt,
                             L->D,
                             L->I,
                             b + L->args.w2_off + (size_t)e * L->args.w2_stride,
                             b + L->args.w2_scale_off + (size_t)e * L->args.w2_scale_stride,
                             f[e]};
    return (nn_ref_qmat){L->fmt,
                         2 * L->I,
                         L->D,
                         b + L->args.w13_off + (size_t)e * L->args.w13_stride,
                         b + L->args.w13_scale_off + (size_t)e * L->args.w13_scale_stride,
                         f[e]};
}

/* An expert activation got must be bf16(p(g', u')), p evaluated to within 1e-6 relative (f32
 * tanh / exp), for some bf16 g', u' between the bf16 roundings of the exact gate and up dots g, u
 * -+ dg, du (their f32 accumulation error). p(g, u) = f(g) h(u) with h monotonic: for each g' the
 * admissible u' give an interval. */
static inline int gq_act_ok(float got, double g, double u, double dg, double du) {
    const double ulo = 25.0 * tanh(gt_bf16_at(u - du) / 25.0), uhi = 25.0 * tanh(gt_bf16_at(u + du) / 25.0);
    int ok = 0;
    for (float gc = gt_bf16_at(g - dg); gc <= gt_bf16_at(g + dg) && !ok; gc = gt_bf16_next(gc)) {
        const double f = 4.0 * tanh(gc / 4.0) / (1.0 + exp(-(double)gc));
        const double a = f * ulo, b = f * uhi, lo = fmin(a, b), hi = fmax(a, b);
        ok = got >= gt_bf16_at(lo - 1e-6 * fabs(lo)) && got <= gt_bf16_at(hi + 1e-6 * fabs(hi));
    }
    return ok && gt_on_bf16(got);
}

#endif
