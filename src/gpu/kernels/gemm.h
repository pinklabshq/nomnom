/* The tiled simdgroup-matrix core shared by the prefill GEMMs (gemm.metal, moe_prefill.metal).
 * A threadgroup computes a tile of out[m, n] = sum_k X[m, k] W[n, k] with X rows (tokens) and W rows
 * (weight rows) staged per gm_bk-wide K step in threadgroup memory as bfloat; each simdgroup owns an
 * 8 MI x 32 block as MI x 4 accumulators of 8 x 8 floats.
 *
 * Numerics (docs/inkling2.md §6): X holds bf16 values (every projection input is a bf16 rounding
 * point), and every weight format dequantizes exactly to bfloat: bf16 as is, NVFP4 e2m1 * e4m3 needs
 * at most 6 significant bits, MXFP8 e4m3 * 2^e at most 4. The MMA multiplies exactly and accumulates
 * in f32, so a GEMM row equals the decode GEMV's f32 dot up to summation order. half would not do:
 * small bf16 activations and MXFP8 weights fall into its subnormal range. */
#ifndef NN_KERNELS_GEMM_H
#define NN_KERNELS_GEMM_H

#include "gpu/kernels/prefill.h"
#include "gpu/kernels/quant.h"

constant constexpr int gm_bk = 32;
constant constexpr int gm_ld = gm_bk + 8; /* bfloat per staged row; the pad staggers banks */

/* row-major [N, K] weights of one format; rows past the last are clamped by the caller */
struct gm_wmat {
    device const uchar *codes, *scales;
    ulong cstride, sstride; /* bytes per row */
};

template <int FMT> static inline gm_wmat gm_wmat_at(device const uchar *codes, device const uchar *scales, int K) {
    gm_wmat m;
    m.codes = codes;
    m.scales = scales;
    m.cstride = FMT == NN_QFMT_NVFP4 ? (ulong)K / 2 : FMT == NN_QFMT_MXFP8 ? (ulong)K : (ulong)K * 2;
    m.sstride = FMT == NN_QFMT_NVFP4 ? (ulong)K / 16 : (ulong)K / 32;
    return m;
}

constant constexpr int gm_bf16 = 2; /* FMT value of bf16 weights, beside NN_QFMT_* */

/* 16 consecutive elements of one row as loaded from memory, before decoding: bf16 in a and b, NVFP4
 * codes in a.xy, MXFP8 values in a; s is the block scale byte. */
struct gm_raw {
    uint4 a, b;
    uint s;
};

/* Loads weights (row, k..k+15); past K (K % 16 == 0) the codes are zero, which decode to zero. */
template <int FMT> static inline gm_raw gm_fetch_w16(gm_wmat m, int row, int k, int K) {
    gm_raw r;
    r.a = r.b = uint4(0);
    r.s = 0;
    if (k >= K) return r;
    device const uchar *rp = m.codes + (ulong)row * m.cstride;
    if (FMT == gm_bf16) {
        device const uint4 *p = (device const uint4 *)(rp + (ulong)k * 2);
        r.a = p[0];
        r.b = p[1];
    } else if (FMT == NN_QFMT_NVFP4) {
        r.a.xy = *(device const uint2 *)(rp + k / 2);
        r.s = m.scales[(ulong)row * m.sstride + (uint)k / 16];
    } else {
        r.a = *(device const uint4 *)(rp + k);
        r.s = m.scales[(ulong)row * m.sstride + (uint)k / 32];
    }
    return r;
}

/* two matrices of one shape and format read as one with their rows interleaved: row 2 i is row i of
 * a, row 2 i + 1 row i of b */
struct gm_wpair {
    gm_wmat a, b;
};

template <int FMT> static inline gm_raw gm_fetch_w16(gm_wpair m, int row, int k, int K) {
    return gm_fetch_w16<FMT>(row % 2 ? m.b : m.a, row / 2, k, K);
}

/* Decodes a gm_fetch_w16 result to bfloat at dst. mutate swaps element pairs (an order bug). */
template <int FMT> static inline void gm_put_w16(gm_raw r, threadgroup bfloat *dst, bool mutate) {
    threadgroup bfloat4 *d4 = (threadgroup bfloat4 *)dst;
    if (FMT == gm_bf16) {
        if (mutate) {
            r.a = (r.a << 16) | (r.a >> 16);
            r.b = (r.b << 16) | (r.b >> 16);
        }
        threadgroup uint4 *du = (threadgroup uint4 *)dst;
        du[0] = r.a;
        du[1] = r.b;
    } else if (FMT == NN_QFMT_NVFP4) {
        uint2 u = r.a.xy;
        if (mutate) u = ((u >> 4) & 0x0f0f0f0fu) | ((u << 4) & 0xf0f0f0f0u);
        /* (e2m1 * 2^-14) * e4m3 is exact in half (docs/kernels.md §1.1); gm_block undoes the 2^-14 */
        const half hs = q_e4m3h(r.s);
        half2 h[4];
        q_e2m1h8(u.x, h);
        d4[0] = bfloat4(half4(h[0].x, h[1].x, h[2].x, h[3].x) * hs);
        d4[1] = bfloat4(half4(h[0].y, h[1].y, h[2].y, h[3].y) * hs);
        q_e2m1h8(u.y, h);
        d4[2] = bfloat4(half4(h[0].x, h[1].x, h[2].x, h[3].x) * hs);
        d4[3] = bfloat4(half4(h[0].y, h[1].y, h[2].y, h[3].y) * hs);
    } else {
        uint4 u = r.a;
        if (mutate) u = (u >> 8) | (u << 24);
        const float sc = q_ue8m0_x256(r.s);
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; i++) {
            float4 v = q_e4m3x4(u[i]) * sc;
            const uint nan = q_e4m3_nan(u[i]);
            /* the reserved 0x7F codes decode to NaN, as in the GEMV (abi.h) */
            if (nan)
                for (int j = 0; j < 4; j++)
                    if (nan & (0x80u << (8 * j))) v[j] = as_type<float>(q_nan_bits);
            d4[i] = bfloat4(v);
        }
    }
}

/* 16 activations of one row, zeros past K: f32 holding bf16 values (the conversion to bfloat is then
 * exact) or bf16 bits */
struct gm_xraw {
    float4 v[4];
};

static inline gm_xraw gm_fetch_x16(device const float *src, int k, int K) {
    gm_xraw r;
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) r.v[i] = k < K ? ((device const float4 *)(src + k))[i] : float4(0.0f);
    return r;
}

static inline gm_xraw gm_fetch_x16(device const ushort *src, int k, int K) {
    gm_xraw r;
    uint4 u0 = 0, u1 = 0;
    if (k < K) {
        u0 = ((device const uint4 *)(src + k))[0];
        u1 = ((device const uint4 *)(src + k))[1];
    }
    bf16x8(u0, r.v[0], r.v[1]);
    bf16x8(u1, r.v[2], r.v[3]);
    return r;
}

static inline void gm_put_x16(gm_xraw r, threadgroup bfloat *dst) {
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) ((threadgroup bfloat4 *)dst)[i] = bfloat4(r.v[i]);
}

/* One gm_bk step of the simdgroup's 8 MI x 32 block at (row r0 of xs, row c0 of ws). */
template <int MI>
static inline void gm_mma_step(
    threadgroup const bfloat *xs, threadgroup const bfloat *ws, int r0, int c0, thread simdgroup_float8x8 *acc) {
#pragma clang loop unroll(full)
    for (int kk = 0; kk < gm_bk; kk += 8) {
        simdgroup_bfloat8x8 a[MI], b[4];
#pragma clang loop unroll(full)
        for (int i = 0; i < MI; i++) simdgroup_load(a[i], xs + (r0 + 8 * i) * gm_ld + kk, gm_ld);
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; j++) simdgroup_load(b[j], ws + (c0 + 8 * j) * gm_ld + kk, gm_ld, ulong2(0, 0), true);
#pragma clang loop unroll(full)
        for (int i = 0; i < MI; i++)
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[4 * i + j], a[i], b[j], acc[4 * i + j]);
    }
}

/* Staging unit u of a tile is 16 K-consecutive elements of row u / gm_upr at column offset
 * 16 (u % gm_upr). Thread tid stages units tid + i NT, all at the same column offset; this is the
 * row of its i-th unit. */
constant constexpr int gm_upr = gm_bk / 16;

static inline int gm_unit_row(uint tid, int i, int NT) { return (int)tid / gm_upr + i * (NT / gm_upr); }

/* The K loop of a BM x BN tile computed by NT threads, simdgroup block of 8 MI x 32 at (r0, c0): thread tid stages
 * its X units from xrow[i] (the start of X row gm_unit_row(tid, i), for those rows < BM) and its W
 * units from weight rows wrow[i] of W (a gm_wmat or gm_wpair). The next step's loads are issued before this step's
 * MMAs, so memory latency overlaps the math. */
template <int FMT, int BM, int BN, int NT, int MI, typename XT, typename WM>
static inline void gm_block(device const XT *const thread *xrow,
                            const thread int *wrow,
                            WM W,
                            int K,
                            bool mutate,
                            threadgroup bfloat *xs,
                            threadgroup bfloat *ws,
                            uint tid,
                            int r0,
                            int c0,
                            thread simdgroup_float8x8 *acc) {
    constexpr int XU = (BM * gm_upr + NT - 1) / NT, WU = BN * gm_upr / NT;
    static_assert((BN * gm_upr) % NT == 0 && NT % gm_upr == 0, "staging units per thread");
    const int kh = 16 * (int)(tid % gm_upr);
#pragma clang loop unroll(full)
    for (int i = 0; i < 4 * MI; i++) acc[i] = simdgroup_float8x8(0.0f);
    gm_xraw xr[XU];
    gm_raw wr[WU];
#pragma clang loop unroll(full)
    for (int i = 0; i < XU; i++)
        if (gm_unit_row(tid, i, NT) < BM) xr[i] = gm_fetch_x16(xrow[i], kh, K);
#pragma clang loop unroll(full)
    for (int i = 0; i < WU; i++) wr[i] = gm_fetch_w16<FMT>(W, wrow[i], kh, K);
    for (int k0 = 0; k0 < K; k0 += gm_bk) {
#pragma clang loop unroll(full)
        for (int i = 0; i < XU; i++)
            if (gm_unit_row(tid, i, NT) < BM) gm_put_x16(xr[i], xs + gm_unit_row(tid, i, NT) * gm_ld + kh);
#pragma clang loop unroll(full)
        for (int i = 0; i < WU; i++) gm_put_w16<FMT>(wr[i], ws + gm_unit_row(tid, i, NT) * gm_ld + kh, mutate);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + gm_bk < K) {
#pragma clang loop unroll(full)
            for (int i = 0; i < XU; i++)
                if (gm_unit_row(tid, i, NT) < BM) xr[i] = gm_fetch_x16(xrow[i], k0 + gm_bk + kh, K);
#pragma clang loop unroll(full)
            for (int i = 0; i < WU; i++) wr[i] = gm_fetch_w16<FMT>(W, wrow[i], k0 + gm_bk + kh, K);
        }
        gm_mma_step<MI>(xs, ws, r0, c0, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (FMT == NN_QFMT_NVFP4)
#pragma clang loop unroll(full)
        for (int i = 0; i < 4 * MI; i++)
#pragma clang loop unroll(full)
            for (int e = 0; e < 2; e++) acc[i].thread_elements()[e] *= 0x1p14f;
}

/* Lane l of an 8 x 8 matrix holds elements (gm_frag_row, gm_frag_col) and (.., gm_frag_col + 1). */
static inline int gm_frag_row(uint lane) { return (int)((lane / 4 & 4) + (lane / 2) % 4); }
static inline int gm_frag_col(uint lane) { return (int)((lane / 4 & 2) * 2 + (lane % 2) * 2); }

#endif
