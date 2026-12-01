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

/* One MoE layer's experts as four separate part arrays. Expert e's bytes sit at off[p][e], a
 * shuffled and variably padded slot, so addresses are neither contiguous nor a fixed stride apart;
 * xtab is the [NN_XPARTS][E] GPU-address table the kernels read. f13, f2: the w13 and w2 NVFP4
 * factors f32 [E]. */
typedef struct {
    int fmt, E, k;
    int64_t D, I;
    nn_moe_args args;
    id<MTLBuffer> w13, w13s, w2, w2s, f13, f2, xtab;
    size_t off[NN_XPARTS][NN_ROUTER_MAX_E];
} gq_layer_t;

static inline uint32_t gq_align16(int64_t n) { return (uint32_t)((n + 15) & ~15); }

static inline id<MTLBuffer>
gq_part_new(int fmt, int codes, int64_t nbytes, int part, int E, size_t base, size_t *off) {
    const size_t stride = gq_align16(nbytes) + 64 + 16 * (size_t)part;
    id<MTLBuffer> b = gt_buf(NULL, base + (size_t)E * stride + 64);
    /* a generator of its own: drawing from the shared one would change every later test input */
    uint64_t rng = 0x9e3779b97f4a7c15ull * (uint64_t)(part + 1);
    int slot[NN_ROUTER_MAX_E];
    for (int e = 0; e < E; e++) slot[e] = e;
    for (int e = E - 1; e > 0; e--) {
        rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
        const int j = (int)(rng % (uint64_t)(e + 1));
        const int t = slot[e];
        slot[e] = slot[j];
        slot[j] = t;
    }
    for (int e = 0; e < E; e++) {
        off[e] = base + (size_t)slot[e] * stride + (size_t)((e * 5 + part * 3) % 4) * 16;
        if (codes) gq_fill_codes(fmt, (uint8_t *)b.contents + off[e], nbytes);
        else gq_fill_scales(fmt, (uint8_t *)b.contents + off[e], nbytes);
    }
    return b;
}

static inline id<MTLBuffer> gq_part_buf(const gq_layer_t *L, int part) {
    if (part == NN_XPART_W13) return L->w13;
    if (part == NN_XPART_W13S) return L->w13s;
    if (part == NN_XPART_W2) return L->w2;
    return L->w2s;
}

static inline gq_layer_t gq_layer_new(int fmt, int64_t D, int64_t I, int E, int k) {
    gq_layer_t L = {.fmt = fmt,
                    .E = E,
                    .k = k,
                    .D = D,
                    .I = I,
                    .args = {.D = (int32_t)D, .I = (int32_t)I, .k = k, .E = E}};
    const int64_t nbytes[4] = {gq_code_bytes(fmt, 2 * I, D), gq_scale_bytes(fmt, 2 * I, D), gq_code_bytes(fmt, D, I),
                               gq_scale_bytes(fmt, D, I)};
    L.w13 = gq_part_new(fmt, 1, nbytes[0], NN_XPART_W13, E, 32, L.off[NN_XPART_W13]);
    L.w13s = gq_part_new(fmt, 0, nbytes[1], NN_XPART_W13S, E, 48, L.off[NN_XPART_W13S]);
    L.w2 = gq_part_new(fmt, 1, nbytes[2], NN_XPART_W2, E, 64, L.off[NN_XPART_W2]);
    L.w2s = gq_part_new(fmt, 0, nbytes[3], NN_XPART_W2S, E, 80, L.off[NN_XPART_W2S]);
    L.xtab = gt_buf(NULL, (size_t)NN_XPARTS * (size_t)E * 8);
    uint64_t *tab = L.xtab.contents;
    for (int p = 0; p < NN_XPARTS; p++) {
        const uint64_t base = gq_part_buf(&L, p).gpuAddress;
        for (int e = 0; e < E; e++) tab[p * E + e] = base + L.off[p][e];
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

static inline void gq_bind_xtab(id<MTLComputeCommandEncoder> enc, const gq_layer_t *L, NSUInteger i) {
    [enc useResource:L->w13 usage:MTLResourceUsageRead];
    [enc useResource:L->w13s usage:MTLResourceUsageRead];
    [enc useResource:L->w2 usage:MTLResourceUsageRead];
    [enc useResource:L->w2s usage:MTLResourceUsageRead];
    [enc setBuffer:L->xtab offset:0 atIndex:i];
}

/* expert e's w13 [2I, D] or (w2) w2 [D, I] */
static inline nn_ref_qmat gq_expert(const gq_layer_t *L, int e, int w2) {
    const float *f = (w2 ? L->f2 : L->f13).contents;
    const int pc = w2 ? NN_XPART_W2 : NN_XPART_W13, ps = w2 ? NN_XPART_W2S : NN_XPART_W13S;
    return (nn_ref_qmat){L->fmt,
                         w2 ? L->D : 2 * L->I,
                         w2 ? L->I : L->D,
                         (const uint8_t *)gq_part_buf(L, pc).contents + L->off[pc][e],
                         (const uint8_t *)gq_part_buf(L, ps).contents + L->off[ps][e],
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
