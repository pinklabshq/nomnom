/* NVFP4 / MXFP8 decoding and the row-dot core shared by the quantized-weight kernels
 * (docs/inkling2.md §5). Layouts and reserved-code handling: src/gpu/abi.h. */
#ifndef NN_KERNELS_QUANT_H
#define NN_KERNELS_QUANT_H

#include "gpu/kernels/common.h"

constant uint q_nan_bits = 0x7fc00000u;

/* every kernel of the quant block plants its own bug under this one constant (pipelines differ) */
constant bool fc_q_mutate [[function_constant(NN_FC_Q_MUTATE)]];
constant bool q_mutate = is_function_constant_defined(fc_q_mutate) && fc_q_mutate;

/* e4m3 0x7F/0xFF are NaN scale codes. The loader scans every NVFP4 and u2h scale at open, so only
 * the scale decoders need the tests, and only unit tests that feed reserved codes turn them on. */
constant bool fc_q_check_nan [[function_constant(NN_FC_Q_CHECK_NAN)]];
constant bool q_check_nan = is_function_constant_defined(fc_q_check_nan) && fc_q_check_nan;

/* e4m3fn -> f32, exact: bias 7, subnormals at exponent 0, no inf, 0x7F/0xFF NaN */
static inline float q_e4m3(uint b) {
    const uint e = (b >> 3) & 15u, m = b & 7u;
    float v = e ? as_type<float>(((e + 120u) << 23) | (m << 20)) : float(m) * 0x1p-9f;
    if (q_check_nan && (b & 0x7fu) == 0x7fu) v = as_type<float>(q_nan_bits);
    return (b & 0x80u) ? -v : v;
}

/* ue8m0 -> 2^(s - 127) * 2^8, the factor that undoes q_e4m3x4's 2^-8. s = 255 is NaN (OCP MX);
 * s >= 247 saturates to inf. */
static inline float q_ue8m0_x256(uint s) {
    return s == 255u ? as_type<float>(q_nan_bits) : as_type<float>(min(s + 8u, 255u) << 23);
}

/* 8 e2m1 codes of one word (element 2j in the low nibble of byte j) -> h[k] = elements k and 4 + k,
 * each times 2^-14. Code bits s.ee.m placed at half bits 15 and 11..9 make a half whose value is the
 * e2m1 value times 2^-14 (code 1 lands on the half subnormal 2^-15). Each half2 takes its two
 * nibbles (bits 4k and 16 + 4k) with one shift for the magnitudes and one for the signs. */
static inline void q_e2m1h8(uint w, thread half2 *h) {
    h[0] = as_type<half2>(((w << 9) & 0x0e000e00u) | ((w << 12) & 0x80008000u));
    h[1] = as_type<half2>(((w << 5) & 0x0e000e00u) | ((w << 8) & 0x80008000u));
    h[2] = as_type<half2>(((w << 1) & 0x0e000e00u) | ((w << 4) & 0x80008000u));
    h[3] = as_type<half2>(((w >> 3) & 0x0e000e00u) | (w & 0x80008000u));
}

/* q_e2m1h8 as elements 0-3 and 4-7 */
static inline void q_e2m1x8(uint w, thread float4 &lo, thread float4 &hi) {
    half2 h[4];
    q_e2m1h8(w, h);
    lo = float4(h[0].x, h[1].x, h[2].x, h[3].x);
    hi = float4(h[0].y, h[1].y, h[2].y, h[3].y);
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

/* e4m3fn -> half, exact: e4m3's normals and subnormals land in half's (q_e4m3x4's 2^-8, undone);
 * 0x7F/0xFF NaN */
static inline half q_e4m3h(uint b) {
    const half v = as_type<half>((ushort)(((b & 0x7fu) << 7) | ((b & 0x80u) << 8))) * 256.0h;
    return q_check_nan && (b & 0x7fu) == 0x7fu ? as_type<half>((ushort)0x7e00) : v;
}

/* nonzero iff a byte of w is 0x7F or 0xFF */
static inline uint q_e4m3_nan(uint w) { return ((w & 0x7f7f7f7fu) + 0x01010101u) & 0x80808080u; }

/* q_e4m3(b) * 2^14 for both scale bytes of an NVFP4 chunk, through half as q_e4m3x4 */
static inline float2 q_nv_scales(uint sb) {
    const uint v = (sb & 0xffu) | ((sb & 0xff00u) << 8);
    float2 s = float2(as_type<half2>(((v & 0x007f007fu) << 7) | ((v & 0x00800080u) << 8))) * 0x1p22f;
    if (q_check_nan) {
        s.x = (v & 0x7fu) == 0x7fu ? as_type<float>(q_nan_bits) : s.x;
        s.y = (v & 0x7f0000u) == 0x7f0000u ? as_type<float>(q_nan_bits) : s.y;
    }
    return s;
}

/* One lane's share of R row dots. Lanes form groups of P * LPR consecutive lanes; a group owns R rows
 * (pointers in codes/scales, already at the row start) and each row is summed as by LPR lanes: lane
 * s < LPR adds chunks s, s + LPR, ... of 32 elements in order, then the LPR lanes combine with a
 * shuffle tree. With P = 2, lane s + LPR loads and decodes every other of lane s's chunks and hands
 * it over, which doubles the bytes in flight per row without changing a sum. Each chunk is one
 * 16-byte load (NVFP4) or two (MXFP8) per row, shared x loads across the R rows. acc[r] ends as the
 * full dot of row r on lanes s < LPR. mutate plants a nibble-order (NVFP4) or element-order (MXFP8)
 * bug. NVFP4 holds half of x at a time: its decode costs about as much ALU time as the bytes take to
 * arrive, so the registers saved buy the occupancy that overlaps the two. */
template <int FMT, int LPR, int R, int P = 1>
static inline void q_rows_dot(device const uchar *const thread *codes,
                              device const uchar *const thread *scales,
                              device const float4 *x,
                              uint nchunk,
                              uint sub,
                              bool mutate,
                              thread float *acc) {
    static_assert(P == 1 || P == 2, "pair");
    for (int r = 0; r < R; r++) acc[r] = 0;
    const uint s = sub % LPR;
    for (uint c0 = s; c0 < nchunk; c0 += P * LPR) {
        const uint c = sub < LPR || c0 + LPR >= nchunk ? c0 : c0 + LPR;
        float v[R];
        if (FMT == NN_QFMT_NVFP4) {
            uint4 u[R];
            uint sb[R];
            for (int r = 0; r < R; r++) {
                u[r] = ((device const uint4 *)codes[r])[c];
                sb[r] = ((device const ushort *)scales[r])[c];
                if (mutate) u[r] = ((u[r] >> 4) & 0x0f0f0f0fu) | ((u[r] << 4) & 0xf0f0f0f0u);
            }
            float s0[R];
            float4 xh[4];
            for (int i = 0; i < 4; i++) xh[i] = x[8 * c + i];
            for (int r = 0; r < R; r++) {
                float4 a, b, p, q;
                q_e2m1x8(u[r].x, a, b);
                q_e2m1x8(u[r].y, p, q);
                s0[r] = dot(a, xh[0]) + dot(b, xh[1]) + dot(p, xh[2]) + dot(q, xh[3]);
            }
            for (int i = 0; i < 4; i++) xh[i] = x[8 * c + 4 + i];
            for (int r = 0; r < R; r++) {
                float4 a, b, p, q;
                q_e2m1x8(u[r].z, a, b);
                q_e2m1x8(u[r].w, p, q);
                const float s1 = dot(a, xh[0]) + dot(b, xh[1]) + dot(p, xh[2]) + dot(q, xh[3]);
                const float2 sc = q_nv_scales(sb[r]);
                v[r] = fma(sc.y, s1, sc.x * s0[r]);
            }
        } else {
            float4 xv[8];
            for (int i = 0; i < 8; i++) xv[i] = x[8 * c + i];
            for (int r = 0; r < R; r++) {
                const device uint4 *p = (device const uint4 *)codes[r] + 2 * c;
                const uint4 u0 = p[0], u1 = p[1];
                float d = 0;
                for (int i = 0; i < 4; i++) {
                    const uint w = mutate ? u0[i] >> 8 | u0[i] << 24 : u0[i];
                    d += dot(q_e4m3x4(w), xv[i]) + dot(q_e4m3x4(u1[i]), xv[4 + i]);
                }
                uint nan = 0;
                for (int i = 0; i < 4; i++) nan |= q_e4m3_nan(u0[i]) | q_e4m3_nan(u1[i]);
                if (nan) d = as_type<float>(q_nan_bits);
                v[r] = q_ue8m0_x256(scales[r][c]) * d;
            }
        }
        for (int r = 0; r < R; r++) {
            acc[r] = acc[r] + v[r];
            if (P == 2) {
                const float t = simd_shuffle_xor(v[r], (ushort)LPR);
                if (c0 + LPR < nchunk) acc[r] = acc[r] + t;
            }
        }
    }
    for (uint o = LPR / 2; o > 0; o >>= 1)
        for (int r = 0; r < R; r++) acc[r] += simd_shuffle_xor(acc[r], o);
}

/* q_rows_dot over NT inputs at once: acc[r NT + t] ends as the dot of row r with input t (t < nt, nt
 * uniform over the simdgroup), summed exactly as q_rows_dot<FMT, LPR, R, P> sums it for that input
 * alone. xrow(t) gives input t's start. Each chunk's weights are loaded and decoded once for every
 * input; NVFP4 decodes half a chunk at a time, as q_rows_dot does, to keep registers for occupancy. */
template <int FMT, int LPR, int R, int P, int NT, typename XR>
static inline void q_rows_dot_n(device const uchar *const thread *codes,
                                device const uchar *const thread *scales,
                                XR xrow,
                                int nt,
                                uint nchunk,
                                uint sub,
                                bool mutate,
                                thread float *acc) {
    static_assert(P == 1 || P == 2, "pair");
#pragma clang loop unroll(full)
    for (int i = 0; i < R * NT; i++) acc[i] = 0;
    const uint s = sub % LPR;
    for (uint c0 = s; c0 < nchunk; c0 += P * LPR) {
        const uint c = sub < LPR || c0 + LPR >= nchunk ? c0 : c0 + LPR;
        float v[R][NT];
        if (FMT == NN_QFMT_NVFP4) {
            uint4 u[R];
            float2 sc[R];
            for (int r = 0; r < R; r++) {
                u[r] = ((device const uint4 *)codes[r])[c];
                sc[r] = q_nv_scales(((device const ushort *)scales[r])[c]);
                if (mutate) u[r] = ((u[r] >> 4) & 0x0f0f0f0fu) | ((u[r] << 4) & 0xf0f0f0f0u);
            }
            float s0[R][NT];
            for (int h = 0; h < 2; h++) {
                float4 wv[R][4];
                for (int r = 0; r < R; r++) {
                    q_e2m1x8(u[r][2 * h], wv[r][0], wv[r][1]);
                    q_e2m1x8(u[r][2 * h + 1], wv[r][2], wv[r][3]);
                }
#pragma clang loop unroll(full)
                for (int t = 0; t < NT; t++) {
                    if (t >= nt) continue;
                    device const float4 *xt = xrow(t) + 8 * c + 4 * h;
                    float4 xh[4];
                    for (int i = 0; i < 4; i++) xh[i] = xt[i];
                    for (int r = 0; r < R; r++) {
                        const float d =
                            dot(wv[r][0], xh[0]) + dot(wv[r][1], xh[1]) + dot(wv[r][2], xh[2]) + dot(wv[r][3], xh[3]);
                        if (h) v[r][t] = fma(sc[r].y, d, sc[r].x * s0[r][t]);
                        else s0[r][t] = d;
                    }
                }
            }
        } else {
            float4 wv[R][8];
            float sc[R];
            uint nan[R];
            for (int r = 0; r < R; r++) {
                const device uint4 *p = (device const uint4 *)codes[r] + 2 * c;
                const uint4 u0 = p[0], u1 = p[1];
                nan[r] = 0;
                for (int i = 0; i < 4; i++) {
                    wv[r][i] = q_e4m3x4(mutate ? u0[i] >> 8 | u0[i] << 24 : u0[i]);
                    wv[r][4 + i] = q_e4m3x4(u1[i]);
                    nan[r] |= q_e4m3_nan(u0[i]) | q_e4m3_nan(u1[i]);
                }
                sc[r] = q_ue8m0_x256(scales[r][c]);
            }
#pragma clang loop unroll(full)
            for (int t = 0; t < NT; t++) {
                if (t >= nt) continue;
                device const float4 *xt = xrow(t) + 8 * c;
                float4 xv[8];
                for (int i = 0; i < 8; i++) xv[i] = xt[i];
                for (int r = 0; r < R; r++) {
                    float d = 0;
                    for (int i = 0; i < 4; i++) d += dot(wv[r][i], xv[i]) + dot(wv[r][4 + i], xv[4 + i]);
                    if (nan[r]) d = as_type<float>(q_nan_bits);
                    v[r][t] = sc[r] * d;
                }
            }
        }
#pragma clang loop unroll(full)
        for (int t = 0; t < NT; t++) {
            if (t >= nt) continue;
            for (int r = 0; r < R; r++) {
                acc[r * NT + t] = acc[r * NT + t] + v[r][t];
                if (P == 2) {
                    const float o = simd_shuffle_xor(v[r][t], (ushort)LPR);
                    if (c0 + LPR < nchunk) acc[r * NT + t] = acc[r * NT + t] + o;
                }
            }
        }
    }
    for (uint o = LPR / 2; o > 0; o >>= 1)
#pragma clang loop unroll(full)
        for (int i = 0; i < R * NT; i++) acc[i] += simd_shuffle_xor(acc[i], o);
}

#endif
