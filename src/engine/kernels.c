/* kernels.c - CPU kernels for the engine class table (Phase F2).
 *
 * I8_G32_T4x64 kernels read the artifact's 144 B tiles DIRECTLY (int8
 * rows + inline f32 scales) - no load-time expansion, single copy.
 * Accumulation order mirrors mac_accel.c's q8t rowblock (per-row
 * sequential 32-block dots, acc += s_w * sx * (float)dot), so results
 * are bit-identical to the old engine's int8 class given the same tile
 * values (pack.c uses the same d = amax/127, lrintf quantizer with the
 * 1e-12f zero guard).
 *
 * BF16_T4x64 delegates to nn_gemv_fp16_tiled_spin (the artifact payload
 * IS the nn_repack_fp16_tiles layout byte-for-byte).
 *
 * Pool: nn_pw (core pipeline.c spin pool - the pool-v2 seed). The
 * executor drives epochs; these kernels are the per-epoch work fns.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "mac_accel.h"      /* nn_gemv_fp16_tiled_spin, nn_rmsnorm, nn_dot4, nn_dot_f32_f16 */
#include "pipeline.h"
#include "nomnom/nomnom.h"  /* nn_rmsnorm, nn_dot4 */

#include "ctx.h"
#include "kernels.h"

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

/* ---- shared helpers ------------------------------------------------- */

static inline float eng_b2f(const uint16_t *p) {
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)*p << 16;
    return v.f;
}

/* f32 -> f16 RNE (mirror of the old engine's f32_to_f16_rne; used by the
 * f16 KV store epilogue). */
static uint16_t eng_f32_to_f16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int e32 = (int)((u >> 23) & 0xffu);
    const uint32_t mant = u & 0x7fffffu;
    const int e16 = e32 - 112;
    if (e32 == 0xff) return (uint16_t)(sign | (mant ? 0x7e00u : 0x7c00u));
    if (e16 >= 0x1f) return (uint16_t)(sign | 0x7c00u);
    if (e16 > 0) {
        uint32_t h = sign | ((uint32_t)e16 << 10) | (mant >> 13);
        const uint32_t rest = mant & 0x1fffu;
        if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) h += 1u;
        return (uint16_t)h;
    }
    if (e16 < -10) return (uint16_t)sign;
    const uint32_t m = mant | 0x800000u;
    const int sh = 14 - e16;
    uint32_t h = m >> sh;
    const uint32_t rest = m & ((1u << sh) - 1u);
    const uint32_t half = 1u << (sh - 1);
    if (rest > half || (rest == half && (h & 1u))) h += 1u;
    return (uint16_t)(sign | h);
}

static float eng_half_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1fu, ma = h & 0x3ffu;
    union { uint32_t u; float f; } e;
    if (ex == 0) {
        if (ma == 0) { e.u = sign; return e.f; }
        uint32_t m = ma; int e2 = -14;
        while ((m & 0x400u) == 0) { m <<= 1; e2--; }
        m &= 0x3ffu;
        e.u = sign | ((uint32_t)(e2 + 127) << 23) | (m << 13);
        return e.f;
    }
    if (ex == 0x1f) { e.u = sign | 0x7f800000u | (ma << 13); return e.f; }
    e.u = sign | ((ex + 112u) << 23) | (ma << 13);
    return e.f;
}

/* activation quant: f32_to_q8block semantics (d = amax/127, 1e-12f
 * zero guard, lrintf, clamp) */
void eng_q8_prep(const float *x, int in, int8_t *x8, float *xsc) {
    const int nb = in / 32;
    for (int b = 0; b < nb; b++) {
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            const float f = fabsf(x[b * 32 + i]);
            if (f > amax) amax = f;
        }
        float d = amax / 127.0f;
        if (d == 0) d = 1e-12f;
        xsc[b] = d;
        for (int i = 0; i < 32; i++) {
            const float v = x[b * 32 + i] / d;
            int q = (int)lrintf(v);
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            x8[b * 32 + i] = (int8_t)q;
        }
    }
}



/* ---- I8 tile kernels -------------------------------------------------
 * tile: [rb][kb64][144] - row r4's int8 at r4*32 (FIRST 32-k half) and
 * r4*32+16.. wait: byte j of half h holds k(h*32+j) low, k(h*32+16+j)
 * high. The int8 plane is 128 B = 4 rows x 32 BYTES, one byte = 2 k's.
 * A 32-k activation block pairs with half h of one 64-k tile:
 *   block b (32 k) -> h = b&1, kb64 = b>>1.
 * scale: ((float*)(tile+128))[r4]. */

static inline const unsigned char *i8_tile(const unsigned char *pk,
                                           int in, int rb, int kb64) {
    return pk + ((size_t)(rb * (in / 64) + kb64)) * 144;
}

/* y[r] over rows [r0, r1): sequential 32-block accumulation */
void eng_gemv_i8_rows(const unsigned char *pk,
                             const int8_t *x8, const float *xsc,
                             float *y, int in,
                             int r0, int r1) {

    const int kb32 = in / 32;
#ifdef __ARM_NEON
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const int8x16_t s8b = vdupq_n_s8(0x8);
#endif
    for (int r = r0; r < r1; r++) {
        const int rb = r / 4, r4 = r % 4;
        float acc = 0.0f;
        for (int b = 0; b < kb32; b++) {
            const int h = b & 1, kb64 = b >> 1;
            const unsigned char *tile = i8_tile(pk, in, rb, kb64);
            const float sw = ((const float *)(tile + 128))[r4];
            const unsigned char *nib =
                tile + (size_t)r4 * 32 + (size_t)h * 16;
#ifdef __ARM_NEON
            /* byte j of half h: low nibble = k(h*32+j),
             * high nibble = k(h*32+16+j) - BOTH nibbles of the SAME
             * 16 bytes pair with x8[b*32 .. +31] (lo with the first
             * 16 x values, hi with the second 16) */
            const int8x16_t v = vld1q_s8((const int8_t *)nib);
            const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(
                                     vreinterpretq_u8_s8(v), m4b)), s8b);
            const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(
                                     vreinterpretq_u8_s8(v), 4)), s8b);
            const int8x16_t x0 = vld1q_s8(x8 + b * 32);
            const int8x16_t x1 = vld1q_s8(x8 + b * 32 + 16);
            int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), lo, x0);
            int32x4_t s1 = vdotq_s32(vdupq_n_s32(0), hi, x1);
            const int32_t dot = vaddvq_s32(s0) + vaddvq_s32(s1);
#else
            int32_t dot = 0;
            for (int i = 0; i < 16; i++) {
                dot += (int)nib[i] * (int)x8[b * 32 + i];
                dot += (int)nib[i + 16] * (int)x8[b * 32 + i + 16];
            }
#endif
            acc += sw * xsc[b] * (float)dot;
        }
        y[r] = acc;
    }
}

/* activations (default relu preserves the oracle; silu for real models) */
static float eng_act_silu(float x) { return x / (1.0f + expf(-x)); }
static float eng_act_relu(float x) { return x > 0 ? x : 0.0f; }
static float eng_act_gelu(float x) {
    const float c = 0.7978845608028654f;   /* sqrt(2/pi) */
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
}
typedef float (*eng_act_fn)(float);

eng_act_fn eng_act_get(int activation) {
    return activation == 1 ? eng_act_silu
         : activation == 2 ? eng_act_gelu : eng_act_relu;
}

/* gate: y[r] = act(acc1) * acc3 over rows [r0, r1) */
void eng_gate_i8_rows(const unsigned char *p1,
                             const unsigned char *p3,
                             const int8_t *x8, const float *xsc,
                             float *y, int in,
                             int r0, int r1, eng_act_fn act) {
    const int kb32 = in / 32;
    for (int r = r0; r < r1; r++) {
        const int rb = r / 4, r4 = r % 4;
        float acc1 = 0.0f, acc3 = 0.0f;
        for (int b = 0; b < kb32; b++) {
            const int h = b & 1, kb64 = b >> 1;
            const unsigned char *t1 = i8_tile(p1, in, rb, kb64);
            const unsigned char *t3 = i8_tile(p3, in, rb, kb64);
            const float s1 = ((const float *)(t1 + 128))[r4];
            const float s3 = ((const float *)(t3 + 128))[r4];
            const unsigned char *n1 =
                t1 + (size_t)r4 * 32 + (size_t)h * 16;
            const unsigned char *n3 =
                t3 + (size_t)r4 * 32 + (size_t)h * 16;
#ifdef __ARM_NEON
            const int8x16_t a0 = vld1q_s8((const int8_t *)n1);
            const int8x16_t a1 = vld1q_s8((const int8_t *)n1 + 16);
            const int8x16_t b0 = vld1q_s8((const int8_t *)n3);
            const int8x16_t b1 = vld1q_s8((const int8_t *)n3 + 16);
            const int8x16_t x0 = vld1q_s8(x8 + b * 32);
            const int8x16_t x1 = vld1q_s8(x8 + b * 32 + 16);
            int32x4_t u0 = vdotq_s32(vdupq_n_s32(0), a0, x0);
            int32x4_t u1 = vdotq_s32(vdupq_n_s32(0), a1, x1);
            int32x4_t v0 = vdotq_s32(vdupq_n_s32(0), b0, x0);
            int32x4_t v1 = vdotq_s32(vdupq_n_s32(0), b1, x1);
            const int32_t d1 = vaddvq_s32(u0) + vaddvq_s32(u1);
            const int32_t d3 = vaddvq_s32(v0) + vaddvq_s32(v1);
#else
            int32_t d1 = 0, d3 = 0;
            for (int i = 0; i < 16; i++) {
                d1 += (int)n1[i] * (int)x8[b * 32 + i];
                d1 += (int)n1[i + 16] * (int)x8[b * 32 + i + 16];
                d3 += (int)n3[i] * (int)x8[b * 32 + i];
                d3 += (int)n3[i + 16] * (int)x8[b * 32 + i + 16];
            }
#endif
            acc1 += s1 * xsc[b] * (float)d1;
            acc3 += s3 * xsc[b] * (float)d3;
        }
        y[r] = act(acc1) * acc3;
    }
}

/* ---- elementwise / norm / rope / attention --------------------------- */

void eng_rms(float *out, const float *x, const uint16_t *gamma_bf16,
             int n, float eps) {
    nn_rmsnorm(out, x, NULL, n, eps);
    if (gamma_bf16)
        for (int i = 0; i < n; i++) out[i] *= eng_b2f(gamma_bf16 + i);
}

void eng_rope(float *v, int pos, int hd, int n_heads,
              const double *powval, double theta) {
    const int half = hd / 2;
    for (int h = 0; h < n_heads; h++) {
        float *x = v + (size_t)h * hd;
        for (int i = 0; i < half; i++) {
            const double den = powval ? powval[i]
                                      : pow(theta, (double)(2 * i) / hd);
            const double ang = (double)pos / den;
            const float c = (float)cos(ang), s = (float)sin(ang);
            const float a = x[i], b = x[i + half];
            x[i] = a * c - b * s;
            x[i + half] = b * c + a * s;
        }
    }
}

void eng_add_bias(float *row, const uint16_t *b_bf16, int n) {
    if (!b_bf16) return;
    for (int i = 0; i < n; i++) row[i] += eng_b2f(b_bf16 + i);
}

void eng_softmax_prefix(float *s, int n) {
    float mx = s[0];
    for (int i = 1; i < n; i++) if (s[i] > mx) mx = s[i];
    double sum = 0.0;
    for (int i = 0; i < n; i++) { s[i] = expf(s[i] - mx); sum += s[i]; }
    for (int i = 0; i < n; i++) s[i] = (float)(s[i] / sum);
}

/* decode attention for heads [h0, h1): identical math to the old
 * decode_attn_job (f64 contract dot on f32 KV, f32-acc f16 dot on f16
 * KV; f16 V mix via NEON FMA). */
void eng_attn_dec(const void *k_cache, const void *v_cache, int kv16,
                  int max_ctx, int kvd, int L, int pos,
                  const float *q, float *att, float *scores,
                  int nh, int hd, int kvh, float inv,
                  int h0, int h1) {
    for (int h = h0; h < h1; h++) {
        const int g = (h * kvh) / nh;
        const float *qh = q + (size_t)h * hd;
        float *sh = scores + (size_t)h * max_ctx;
        for (int j = 0; j <= pos; j++) {
            const void *kr = (const char *)k_cache
                + ((size_t)L * max_ctx + (size_t)j) * (size_t)kvd
                  * (kv16 ? 2u : 4u)
                + (size_t)g * hd * (kv16 ? 2u : 4u);
            sh[j] = kv16
                ? nn_dot_f32_f16(qh, (const uint16_t *)kr, hd) * inv
                : nn_dot4(qh, (const float *)kr, hd) * inv;
        }
        eng_softmax_prefix(sh, pos + 1);
        float *Ah = att + (size_t)h * hd;
        memset(Ah, 0, (size_t)hd * sizeof(float));
        for (int j = 0; j <= pos; j++) {
            const float wgt = sh[j];
            const void *vr = (const char *)v_cache
                + ((size_t)L * max_ctx + (size_t)j) * (size_t)kvd
                  * (kv16 ? 2u : 4u)
                + (size_t)g * hd * (kv16 ? 2u : 4u);
            if (kv16) {
                const uint16_t *v16 = (const uint16_t *)vr;
#ifdef __ARM_NEON
                int i = 0;
                for (; i + 4 <= hd; i += 4) {
                    const float32x4_t vf = vcvt_f32_f16(
                        vreinterpret_f16_u16(vld1_u16(v16 + i)));
                    float32x4_t a = vld1q_f32(Ah + i);
                    a = vmlaq_n_f32(a, vf, wgt);
                    vst1q_f32(Ah + i, a);
                }
                for (; i < hd; i++) Ah[i] += wgt * eng_half_to_f32(v16[i]);
#else
                for (int i = 0; i < hd; i++)
                    Ah[i] += wgt * eng_half_to_f32(v16[i]);
#endif
            } else {
                const float *vf = (const float *)vr;
                for (int i = 0; i < hd; i++) Ah[i] += wgt * vf[i];
            }
        }
    }
}

/* f16 KV store epilogue (f32 rows in, f16 slab out) */
void eng_kv_store_f16(void *cache, size_t layer, size_t max_ctx,
                      size_t kvd, size_t pos, const float *src) {
    uint16_t *dst = (uint16_t *)cache
                  + ((layer * max_ctx) + pos) * kvd;
    for (size_t i = 0; i < kvd; i++) dst[i] = eng_f32_to_f16(src[i]);
}

void eng_kv_store_f32(void *cache, size_t layer, size_t max_ctx,
                      size_t kvd, size_t pos, const float *src) {
    float *dst = (float *)cache + ((layer * max_ctx) + pos) * kvd;
    memcpy(dst, src, kvd * sizeof(float));
}
