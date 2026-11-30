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

/* One MoE layer's experts as four separate part arrays with distinct strides, every part base
 * 16-byte aligned as the uint4 code loads require, and each expert's
 * w13 and w2 NVFP4 factors f13, f2 f32 [E]. */
typedef struct {
    int fmt, E, k;
    int64_t D, I;
    nn_moe_args args;
    id<MTLBuffer> w13, w13s, w2, w2s, f13, f2;
    size_t w13_off, w13_soff, w2_off, w2_soff;
} gq_layer_t;

static inline uint32_t gq_align16(int64_t n) { return (uint32_t)((n + 15) & ~15); }

static inline id<MTLBuffer> gq_part_new(int fmt, int codes, int64_t nbytes, uint32_t stride, int E, size_t off) {
    id<MTLBuffer> b = gt_buf(NULL, off + (size_t)E * stride + 16);
    uint8_t *p = (uint8_t *)b.contents + off;
    for (int e = 0; e < E; e++) {
        if (codes) gq_fill_codes(fmt, p + (size_t)e * stride, nbytes);
        else gq_fill_scales(fmt, p + (size_t)e * stride, nbytes);
    }
    return b;
}

static inline gq_layer_t gq_layer_new(int fmt, int64_t D, int64_t I, int E, int k) {
    gq_layer_t L = {.fmt = fmt, .E = E, .k = k, .D = D, .I = I, .args = {.D = (int32_t)D, .I = (int32_t)I, .k = k}};
    const int64_t nbytes[4] = {gq_code_bytes(fmt, 2 * I, D), gq_scale_bytes(fmt, 2 * I, D), gq_code_bytes(fmt, D, I),
                               gq_scale_bytes(fmt, D, I)};
    uint32_t stride[4];
    for (int i = 0; i < 4; i++) stride[i] = gq_align16(nbytes[i] + 16 * (i + 1));
    for (int i = 1; i < 4; i++) {
        int clash;
        do {
            clash = 0;
            for (int j = 0; j < i; j++)
                if (stride[i] == stride[j]) {
                    stride[i] += 16;
                    clash = 1;
                }
        } while (clash);
    }
    L.args.w13_stride = stride[0];
    L.args.w13_scale_stride = stride[1];
    L.args.w2_stride = stride[2];
    L.args.w2_scale_stride = stride[3];
    L.w13_off = 32;
    L.w13_soff = 48;
    L.w2_off = 64;
    L.w2_soff = 80;
    L.w13 = gq_part_new(fmt, 1, nbytes[0], stride[0], E, L.w13_off);
    L.w13s = gq_part_new(fmt, 0, nbytes[1], stride[1], E, L.w13_soff);
    L.w2 = gq_part_new(fmt, 1, nbytes[2], stride[2], E, L.w2_off);
    L.w2s = gq_part_new(fmt, 0, nbytes[3], stride[3], E, L.w2_soff);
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

static inline void
gq_bind_expert(id<MTLComputeCommandEncoder> enc, const gq_layer_t *L, int w2, NSUInteger wi, NSUInteger si) {
    [enc setBuffer:w2 ? L->w2 : L->w13 offset:w2 ? L->w2_off : L->w13_off atIndex:wi];
    [enc setBuffer:w2 ? L->w2s : L->w13s offset:w2 ? L->w2_soff : L->w13_soff atIndex:si];
}

/* expert e's w13 [2I, D] or (w2) w2 [D, I] */
static inline nn_ref_qmat gq_expert(const gq_layer_t *L, int e, int w2) {
    const float *f = (w2 ? L->f2 : L->f13).contents;
    if (w2)
        return (nn_ref_qmat){L->fmt,
                             L->D,
                             L->I,
                             (const uint8_t *)L->w2.contents + L->w2_off + (size_t)e * L->args.w2_stride,
                             (const uint8_t *)L->w2s.contents + L->w2_soff + (size_t)e * L->args.w2_scale_stride,
                             f[e]};
    return (nn_ref_qmat){L->fmt,
                         2 * L->I,
                         L->D,
                         (const uint8_t *)L->w13.contents + L->w13_off + (size_t)e * L->args.w13_stride,
                         (const uint8_t *)L->w13s.contents + L->w13_soff + (size_t)e * L->args.w13_scale_stride,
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
