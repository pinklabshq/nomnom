/* NVFP4 / MXFP8 decoding and the row-dot core shared by the quantized-weight kernels
 * (docs/inkling2.md §5). Layouts and reserved-code handling: src/gpu/abi.h. */
#ifndef NN_KERNELS_QUANT_H
#define NN_KERNELS_QUANT_H

#include "gpu/kernels/common.h"

constant uint q_nan_bits = 0x7fc00000u;

/* every kernel of the quant block plants its own bug under this one constant (pipelines differ) */
constant bool fc_q_mutate [[function_constant(NN_FC_Q_MUTATE)]];
constant bool q_mutate = is_function_constant_defined(fc_q_mutate) && fc_q_mutate;

/* e4m3fn -> f32, exact: bias 7, subnormals at exponent 0, no inf, 0x7F/0xFF NaN */
static inline float q_e4m3(uint b) {
    const uint e = (b >> 3) & 15u, m = b & 7u;
    float v = e ? as_type<float>(((e + 120u) << 23) | (m << 20)) : float(m) * 0x1p-9f;
    if ((b & 0x7fu) == 0x7fu) v = as_type<float>(q_nan_bits);
    return (b & 0x80u) ? -v : v;
}

/* ue8m0 -> 2^(s - 127) * 2^8, the factor that undoes q_e4m3x4's 2^-8. s = 255 is NaN (OCP MX);
 * s >= 247 saturates to inf. */
static inline float q_ue8m0_x256(uint s) {
    return s == 255u ? as_type<float>(q_nan_bits) : as_type<float>(min(s + 8u, 255u) << 23);
}

/* 8 e2m1 codes of one word (element 2j in the low nibble of byte j) -> elements 0-3 and 4-7, each
 * times 2^-14. Code bits s.ee.m placed at half bits 15 and 11..9 make a half whose value is the
 * e2m1 value times 2^-14 (code 1 lands on the half subnormal 2^-15). Each half2 takes its two
 * nibbles (bits 4k and 16 + 4k) with one shift for the magnitudes and one for the signs. */
static inline void q_e2m1x8(uint w, thread float4 &lo, thread float4 &hi) {
    const half2 h0 = as_type<half2>(((w << 9) & 0x0e000e00u) | ((w << 12) & 0x80008000u));
    const half2 h1 = as_type<half2>(((w << 5) & 0x0e000e00u) | ((w << 8) & 0x80008000u));
    const half2 h2 = as_type<half2>(((w << 1) & 0x0e000e00u) | ((w << 4) & 0x80008000u));
    const half2 h3 = as_type<half2>(((w >> 3) & 0x0e000e00u) | (w & 0x80008000u));
    lo = float4(h0.x, h1.x, h2.x, h3.x);
    hi = float4(h0.y, h1.y, h2.y, h3.y);
}

/* e2m1 code -> value */
constant float q_e2m1_lut[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                 -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

/* Element c of row `row` of an embedding table in format fmt (NN_EMBED_*, abi.h embed_gather), with
 * odd the parity of the element read (c's, unless a test flips it). §5.2: e2m1 * scale is exact in
 * f32, so the factor rounds once; the fma (adding -0, which keeps the sign of zero) stops fast math
 * from reassociating into scale * factor first. */
static inline float
q_embed_elem(int fmt, device const uchar *w, device const uchar *s, ulong row, uint c, uint D, uint odd, float factor) {
    if (fmt == NN_EMBED_NVFP4) {
        const uint b = w[row * (D / 2) + c / 2];
        const float ws = q_e2m1_lut[odd ? b >> 4 : b & 15u] * q_e4m3(s[row * (D / 16) + c / 16]);
        return fma(ws, factor, -0.0f);
    }
    const uint u = ((device const ushort *)w)[row * D + (c & ~1u) + odd];
    return as_type<float>(u << 16);
}

/* 4 e4m3 bytes -> values times 2^-8 (e4m3 exponent bias 7 under half's 15). Reserved 0x7F codes come
 * out finite here; callers test q_e4m3_nan. */
static inline float4 q_e4m3x4(uint w) {
    const half2 a = as_type<half2>(((w & 0x007f007fu) << 7) | ((w & 0x00800080u) << 8));
    w >>= 8;
    const half2 b = as_type<half2>(((w & 0x007f007fu) << 7) | ((w & 0x00800080u) << 8));
    return float4(a.x, b.x, a.y, b.y);
}

/* nonzero iff a byte of w is 0x7F or 0xFF */
static inline uint q_e4m3_nan(uint w) { return ((w & 0x7f7f7f7fu) + 0x01010101u) & 0x80808080u; }

/* One lane's share of R row dots. Lanes form groups of LPR consecutive lanes; a group owns R rows
 * (pointers in codes/scales, already at the row start) and lane `sub` of the group takes chunks
 * sub, sub + LPR, ... of 32 elements. Each chunk is one 16-byte load (NVFP4) or two (MXFP8) per
 * row, shared x loads across the R rows. acc[r] ends as the full dot of row r for every lane of
 * the group. mutate plants a nibble-order (NVFP4) or element-order (MXFP8) bug. */
template <int FMT, int LPR, int R>
static inline void q_rows_dot(device const uchar *const thread *codes,
                              device const uchar *const thread *scales,
                              device const float4 *x,
                              uint nchunk,
                              uint sub,
                              bool mutate,
                              thread float *acc) {
    for (int r = 0; r < R; r++) acc[r] = 0;
    for (uint c = sub; c < nchunk; c += LPR) {
        float4 xv[8];
        for (int i = 0; i < 8; i++) xv[i] = x[8 * c + i];
        for (int r = 0; r < R; r++) {
            if (FMT == NN_QFMT_NVFP4) {
                uint4 u = ((device const uint4 *)codes[r])[c];
                const uint sb = ((device const ushort *)scales[r])[c];
                if (mutate) u = ((u >> 4) & 0x0f0f0f0fu) | ((u << 4) & 0xf0f0f0f0u);
                float4 a, b, p, q;
                q_e2m1x8(u.x, a, b);
                q_e2m1x8(u.y, p, q);
                const float s0 = dot(a, xv[0]) + dot(b, xv[1]) + dot(p, xv[2]) + dot(q, xv[3]);
                q_e2m1x8(u.z, a, b);
                q_e2m1x8(u.w, p, q);
                const float s1 = dot(a, xv[4]) + dot(b, xv[5]) + dot(p, xv[6]) + dot(q, xv[7]);
                acc[r] += q_e4m3(sb & 0xffu) * 0x1p14f * s0 + q_e4m3(sb >> 8) * 0x1p14f * s1;
            } else {
                const device uint4 *p = (device const uint4 *)codes[r] + 2 * c;
                const uint4 u0 = p[0], u1 = p[1];
                float s = 0;
                for (int i = 0; i < 4; i++) {
                    const uint w = mutate ? u0[i] >> 8 | u0[i] << 24 : u0[i];
                    s += dot(q_e4m3x4(w), xv[i]) + dot(q_e4m3x4(u1[i]), xv[4 + i]);
                }
                uint nan = 0;
                for (int i = 0; i < 4; i++) nan |= q_e4m3_nan(u0[i]) | q_e4m3_nan(u1[i]);
                if (nan) s = as_type<float>(q_nan_bits);
                acc[r] += q_ue8m0_x256(scales[r][c]) * s;
            }
        }
    }
    for (uint o = LPR / 2; o > 0; o >>= 1)
        for (int r = 0; r < R; r++) acc[r] += simd_shuffle_xor(acc[r], o);
}

#endif
