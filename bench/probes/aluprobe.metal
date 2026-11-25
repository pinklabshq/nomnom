#include <metal_stdlib>
using namespace metal;

/* aluprobe.metal - kernels for aluprobe.m: one GEMV-shaped weight decoder per format (alu_gemv_*)
 * and the quant.h NVFP4 decode helpers (ap_ prefix). */

constant constexpr int ap_K = 2304;
constant constexpr int ap_NCH = ap_K / 32;

/* quant.h's NVFP4 decode helpers, verbatim apart from the ap_ prefix */
constant uint ap_nan_bits = 0x7fc00000u;

/* this copied decoder is the checked baseline (NN_FC_Q_CHECK_NAN on) */
static inline float ap_e4m3(uint b) {
    const uint e = (b >> 3) & 15u, m = b & 7u;
    float v = e ? as_type<float>(((e + 120u) << 23) | (m << 20)) : float(m) * 0x1p-9f;
    if ((b & 0x7fu) == 0x7fu) v = as_type<float>(ap_nan_bits);
    return (b & 0x80u) ? -v : v;
}

static inline void ap_e2m1h8(uint w, thread half2 *h) {
    h[0] = as_type<half2>(((w << 9) & 0x0e000e00u) | ((w << 12) & 0x80008000u));
    h[1] = as_type<half2>(((w << 5) & 0x0e000e00u) | ((w << 8) & 0x80008000u));
    h[2] = as_type<half2>(((w << 1) & 0x0e000e00u) | ((w << 4) & 0x80008000u));
    h[3] = as_type<half2>(((w >> 3) & 0x0e000e00u) | (w & 0x80008000u));
}

static inline void ap_e2m1x8(uint w, thread float4 &lo, thread float4 &hi) {
    half2 h[4];
    ap_e2m1h8(w, h);
    lo = float4(h[0].x, h[1].x, h[2].x, h[3].x);
    hi = float4(h[0].y, h[1].y, h[2].y, h[3].y);
}

static inline float2 ap_nv_scales(uint sb) {
    const uint v = (sb & 0xffu) | ((sb & 0xff00u) << 8);
    float2 s = float2(as_type<half2>(((v & 0x007f007fu) << 7) | ((v & 0x00800080u) << 8))) * 0x1p22f;
    s.x = (v & 0x7fu) == 0x7fu ? as_type<float>(ap_nan_bits) : s.x;
    s.y = (v & 0x7f0000u) == 0x7f0000u ? as_type<float>(ap_nan_bits) : s.y;
    return s;
}

constant constexpr int AP_NVFP4 = 0, AP_U3 = 1, AP_U2 = 2, AP_LUT4TG = 3, AP_LUT4C = 4, AP_LUT3TG = 5, AP_TRELLIS2 = 6,
                       AP_VQ4 = 7;

/* lut4c's 16-entry half table, constant address space; aluprobe.m carries the same values */
constant half ap_lut4c[16] = {half(0.125f), half(-0.375f),   half(0.625f),   half(0.0625f),
                              half(-1.25f), half(0.875f),    half(-0.0625f), half(0.25f),
                              half(-0.5f),  half(1.5f),      half(-0.1875f), half(0.375f),
                              half(0.75f),  half(-0.03125f), half(1.0f),     half(-0.875f)};

static inline int ap_codebytes(int fmt) {
    return fmt == AP_NVFP4 || fmt == AP_LUT4TG || fmt == AP_LUT4C ? 16 : (fmt == AP_U3 || fmt == AP_LUT3TG ? 12 : 8);
}

/* dot of one row's 32 weights in chunk c against xv (8 float4 = x[32c .. 32c + 31]) */
template <int FMT>
static inline float
ap_chunk(device const uchar *cp, device const uchar *sp, uint c, thread const float4 *xv, threadgroup const half *tab) {
    const uint sb = (uint)(*(device const ushort *)(sp + c * 2));
    if (FMT == AP_NVFP4) {
        const uint4 u = *(device const uint4 *)(cp + c * 16);
        const float2 sc = ap_nv_scales(sb);
        float4 a, b, p, q;
        ap_e2m1x8(u.x, a, b);
        float s0 = dot(a, xv[0]) + dot(b, xv[1]);
        ap_e2m1x8(u.y, p, q);
        s0 += dot(p, xv[2]) + dot(q, xv[3]);
        ap_e2m1x8(u.z, a, b);
        float s1 = dot(a, xv[4]) + dot(b, xv[5]);
        ap_e2m1x8(u.w, p, q);
        s1 += dot(p, xv[6]) + dot(q, xv[7]);
        return fma(sc.y, s1, sc.x * s0);
    }
    const float s0 = ap_e4m3(sb), s1 = ap_e4m3((uint)sp[c * 2 + 1]);
    float d0 = 0, d1 = 0;
    if (FMT == AP_U3 || FMT == AP_LUT3TG) {
        const device uint *p = (device const uint *)(cp + c * 12);
#pragma clang loop unroll(full)
        for (int i = 0; i < 32; i++) {
            const uint bit = 3u * (uint)i;
            const uint wd = bit >> 5u;
            const ulong win = wd == 0 ? (((ulong)p[1] << 32) | (ulong)p[0]) : (((ulong)p[2] << 32) | (ulong)p[1]);
            const uint code = (uint)(win >> (wd == 0 ? bit : bit - 32u)) & 7u;
            const float wv = FMT == AP_U3 ? float(code) - 3.5f : float(tab[code]);
            const float xw = xv[i >> 2][i & 3];
            if (i < 16) d0 += wv * xw;
            else d1 += wv * xw;
        }
    } else if (FMT == AP_U2) {
        const device uint *p = (device const uint *)(cp + c * 8);
        const ulong w = ((ulong)p[1] << 32) | (ulong)p[0];
#pragma clang loop unroll(full)
        for (int i = 0; i < 32; i++) {
            const uint code = (uint)(w >> (2u * (uint)i)) & 3u;
            const float wv = float(code) - 1.5f;
            const float xw = xv[i >> 2][i & 3];
            if (i < 16) d0 += wv * xw;
            else d1 += wv * xw;
        }
    } else if (FMT == AP_LUT4TG || FMT == AP_LUT4C) {
        const uint4 u = *(device const uint4 *)(cp + c * 16);
        const uint wd[4] = {u.x, u.y, u.z, u.w};
#pragma clang loop unroll(full)
        for (int i = 0; i < 32; i++) {
            const uint code = (wd[i >> 3] >> (4u * (uint)(i & 7))) & 15u;
            const float wv = FMT == AP_LUT4C ? float(ap_lut4c[code]) : float(tab[code]);
            const float xw = xv[i >> 2][i & 3];
            if (i < 16) d0 += wv * xw;
            else d1 += wv * xw;
        }
    } else if (FMT == AP_TRELLIS2) {
        const device uint *p = (device const uint *)(cp + c * 8);
        const ulong bits = ((ulong)p[1] << 32) | (ulong)p[0];
        uint state = (uint)(bits & 0xffffu);
#pragma clang loop unroll(full)
        for (int i = 0; i < 32; i++) {
            const uint bp = (16u + 2u * (uint)i) & 63u;
            state = ((state << 2) | (uint)((bits >> bp) & 3u)) & 0xffffu;
            const uint z = state * 34038481u + 76625530u;
            const float q = (float)((z & 255u) + ((z >> 8) & 255u) + ((z >> 16) & 255u) + (z >> 24)) - 510.0f;
            const float wv = q * (1.0f / 147.8f);
            const float xw = xv[i >> 2][i & 3];
            if (i < 16) d0 += wv * xw;
            else d1 += wv * xw;
        }
    } else {
        const device uchar *p = cp + c * 8;
#pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++) {
            const half4 hv = ((threadgroup const half4 *)tab)[(uint)p[j]];
            const float4 xw = xv[(4 * j) >> 2];
            const float t = float(hv.x) * xw.x + float(hv.y) * xw.y + float(hv.z) * xw.z + float(hv.w) * xw.w;
            if (j < 4) d0 += t;
            else d1 += t;
        }
    }
    return fma(s1, d1, s0 * d0);
}

struct ap_args {
    uint rows, srcrows;
};

template <int FMT>
static void ap_gemv(device const uchar *codes,
                    device const uchar *scales,
                    device const float *xp,
                    device float *y,
                    device const half *tbl,
                    constant ap_args &a,
                    threadgroup half *tab,
                    uint tg,
                    uint tid,
                    uint sg,
                    uint lane) {
    const int tn = FMT == AP_VQ4 ? 1024 : (FMT == AP_LUT4TG ? 16 : (FMT == AP_LUT3TG ? 8 : 0));
    for (int i = (int)tid; i < tn; i += 256) tab[i] = tbl[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float4 *x = (device const float4 *)xp;
    const uint r0 = (tg * 8u + sg) * 2u;
    if (r0 >= a.rows) return;
    const uint s0 = a.srcrows ? (r0 % a.srcrows) : r0;
    const uint s1 = a.srcrows ? ((r0 + 1u) % a.srcrows) : (r0 + 1u);
    const int cb = ap_NCH * ap_codebytes(FMT);
    device const uchar *c0 = codes + (ulong)s0 * (ulong)cb, *c1 = codes + (ulong)s1 * (ulong)cb;
    device const uchar *q0 = scales + (ulong)s0 * (ulong)(ap_NCH * 2), *q1 = scales + (ulong)s1 * (ulong)(ap_NCH * 2);
    float acc0 = 0, acc1 = 0;
    for (uint c = lane; c < (uint)ap_NCH; c += 32u) {
        float4 xv[8];
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; i++) xv[i] = x[(8u * c) + (uint)i];
        acc0 += ap_chunk<FMT>(c0, q0, c, xv, tab);
        acc1 += ap_chunk<FMT>(c1, q1, c, xv, tab);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        y[r0] = acc0;
        y[r0 + 1] = acc1;
    }
}

#define AP_GEMV(NAME, FMT)                                                                                             \
    kernel void NAME(device const uchar *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],                \
                     device const float *x [[buffer(2)]], device float *y [[buffer(3)]],                               \
                     device const half *tbl [[buffer(4)]], constant ap_args &a [[buffer(5)]],                          \
                     uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],               \
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {            \
        threadgroup half tab[1024];                                                                                    \
        ap_gemv<FMT>(codes, scales, x, y, tbl, a, tab, tg, tid, sg, lane);                                             \
    }

AP_GEMV(alu_gemv_nvfp4, AP_NVFP4)
AP_GEMV(alu_gemv_u3, AP_U3)
AP_GEMV(alu_gemv_u2, AP_U2)
AP_GEMV(alu_gemv_lut4tg, AP_LUT4TG)
AP_GEMV(alu_gemv_lut4c, AP_LUT4C)
AP_GEMV(alu_gemv_lut3tg, AP_LUT3TG)
AP_GEMV(alu_gemv_trellis2, AP_TRELLIS2)
AP_GEMV(alu_gemv_vq4, AP_VQ4)
