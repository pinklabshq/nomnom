#include "common.h"

constant bool fc_gemv_bias [[function_constant(NN_FC_GEMV_BIAS)]];
constant int fc_gemv_epi [[function_constant(NN_FC_GEMV_EPI)]];
constant int fc_gemv_mutate [[function_constant(NN_FC_GEMV_MUTATE)]];
constant bool gemv_bias = is_function_constant_defined(fc_gemv_bias) ? fc_gemv_bias : false;
constant int gemv_epi = is_function_constant_defined(fc_gemv_epi) ? fc_gemv_epi : NN_EPI_STORE_F32;
constant int gemv_mutate = is_function_constant_defined(fc_gemv_mutate) ? fc_gemv_mutate : 0;
constant bool gemv_mul = gemv_epi == NN_EPI_SILU_MUL || gemv_epi == NN_EPI_GELU_MUL;

#define GEMV_STEP 256
#define GEMV_RPS 4
#define GEMV_MUL_RPS 4
#define GEMV_NB_MAX 8
#define GEMV_NB2_BL 1
#define GEMV_NB4_BL 1
#define GEMV_NB8_BL 2

static_assert(NN_GEMV_TG == 128, "4 simdgroups per threadgroup");
static_assert(NN_GEMV_ROWS_PER_TG == 4 * GEMV_RPS, "rows per threadgroup");
static_assert(NN_GEMV_MUL_OUT_PER_TG == 4 * (GEMV_MUL_RPS / 2), "outputs per threadgroup");

/* 8 halves -> f32 pre-scaled by 2^-4i so nibble i is used as float(w & (0xF << 4i)) */
static inline float gemv_x8(uint4 u, thread float *xv) {
    float2 f0 = float2(as_type<half2>(u.x)), f1 = float2(as_type<half2>(u.y));
    float2 f2 = float2(as_type<half2>(u.z)), f3 = float2(as_type<half2>(u.w));
    if (gemv_mutate == 1) { f0 = f0.yx; f1 = f1.yx; f2 = f2.yx; f3 = f3.yx; }
    xv[0] = f0.x;            xv[1] = f0.y * 0x1p-4f;
    xv[2] = f1.x * 0x1p-8f;  xv[3] = f1.y * 0x1p-12f;
    xv[4] = f2.x * 0x1p-16f; xv[5] = f2.y * 0x1p-20f;
    xv[6] = f3.x * 0x1p-24f; xv[7] = f3.y * 0x1p-28f;
    return (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
}

static inline float gemv_dot8(uint w, thread const float *xv) {
    float d = xv[0] * (float)(w & 0x0000000Fu);
    d = fma(xv[1], (float)(w & 0x000000F0u), d);
    d = fma(xv[2], (float)(w & 0x00000F00u), d);
    d = fma(xv[3], (float)(w & 0x0000F000u), d);
    d = fma(xv[4], (float)(w & 0x000F0000u), d);
    d = fma(xv[5], (float)(w & 0x00F00000u), d);
    d = fma(xv[6], (float)(w & 0x0F000000u), d);
    d = fma(xv[7], (float)(w & 0xF0000000u), d);
    return d;
}

static inline void gemv_unpack8(uint w, thread float *wf) {
    wf[0] = (float)(w & 0x0000000Fu); wf[1] = (float)(w & 0x000000F0u);
    wf[2] = (float)(w & 0x00000F00u); wf[3] = (float)(w & 0x0000F000u);
    wf[4] = (float)(w & 0x000F0000u); wf[5] = (float)(w & 0x00F00000u);
    wf[6] = (float)(w & 0x0F000000u); wf[7] = (float)(w & 0xF0000000u);
}

static inline float gemv_dotf(thread const float *wf, thread const float *xv) {
    float d = wf[0] * xv[0];
#pragma unroll
    for (int i = 1; i < 8; i++) d = fma(wf[i], xv[i], d);
    return d;
}

/* A simdgroup owns RPS rows: row_lo + r for r < RPS/2, row_hi + r - RPS/2 above.
 * Plain epilogues: RPS consecutive rows. MUL epilogues: row_lo = gate rows,
 * row_hi = the matching up rows 64 further, out0 = first output index. */
struct gemv_rows {
    int row_lo, row_hi, out0;
};

template <int RPS>
static inline gemv_rows gemv_map(uint tg, uint sg) {
    gemv_rows m;
    if (gemv_mul) {
        m.out0 = ((int)tg * 4 + (int)sg) * (RPS / 2);
        m.row_lo = (m.out0 / 64) * 128 + (m.out0 % 64);
        m.row_hi = m.row_lo + 64;
    } else {
        m.out0 = 0;
        m.row_lo = ((int)tg * 4 + (int)sg) * RPS;
        m.row_hi = m.row_lo + RPS / 2;
    }
    return m;
}

template <int RPS>
static inline int gemv_row(gemv_rows m, int r) {
    return r < RPS / 2 ? m.row_lo + r : m.row_hi + (r - RPS / 2);
}

static inline float gemv_act(float g) {
    if (gemv_epi == NN_EPI_SILU_MUL) return silu_f(g);
    const float z = 1.5957691216057308f * (g + 0.044715f * g * g * g);
    return g / (1.0f + exp(-z));
}

/* lane 0: acc[RPS] (simd-reduced) -> y row yoff */
template <int RPS>
static inline void gemv_store(gemv_rows m, thread const float *acc, device const float *bias,
                              device float *y, int yoff, int N) {
    if (gemv_mul) {
        device half *yh = (device half *)y + yoff;
        const int nout = N / 2;
#pragma unroll
        for (int t = 0; t < RPS / 2; t++) {
            if (m.out0 + t < nout) {
                float g = acc[t], u = acc[t + RPS / 2];
                if (gemv_bias) { g += bias[m.row_lo + t]; u += bias[m.row_hi + t]; }
                yh[m.out0 + t] = (half)(gemv_act(g) * u);
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < RPS; r++) {
            const int row = gemv_row<RPS>(m, r);
            if (row < N) {
                float v = acc[r];
                if (gemv_bias) v += bias[row];
                if (gemv_epi == NN_EPI_STORE_F16) ((device half *)y)[yoff + row] = (half)v;
                else y[yoff + row] = v;
            }
        }
    }
}

template <int RPS>
static inline void gemv_body(device const uint *a, device const uint *b, device const half *x,
                             device const float *bias, device float *y, constant nn_gemv_args &args,
                             uint tg, uint sg, uint lane) {
    const int N = args.N, K = args.K;
    const int kw = K / 8, kg = K / 64;
    const gemv_rows m = gemv_map<RPS>(tg, sg);

    int aoff[RPS], boff[RPS];
    float acc[RPS];
#pragma unroll
    for (int r = 0; r < RPS; r++) {
        const int row = min(gemv_row<RPS>(m, r), N - 1);
        aoff[r] = row * kw; boff[r] = row * kg; acc[r] = 0;
    }

    const int nsteps = (K + GEMV_STEP - 1) / GEMV_STEP;
    for (int s = 0; s < nsteps; s++) {
        const int k0 = s * GEMV_STEP + (int)lane * 8;
        if (k0 < K) {
            const int kword = k0 >> 3, kgrp = k0 >> 6;
            uint w[RPS], sb[RPS];
#pragma unroll
            for (int r = 0; r < RPS; r++) {
                w[r] = a[aoff[r] + kword];
                sb[r] = b[boff[r] + kgrp];
            }
            float xv[8];
            const float sx = gemv_x8(*(device const uint4 *)(x + k0), xv);
#pragma unroll
            for (int r = 0; r < RPS; r++)
                acc[r] = fma(deq_scale(sb[r]), gemv_dot8(w[r], xv), fma(deq_biasv(sb[r]), sx, acc[r]));
        }
    }
#pragma unroll
    for (int r = 0; r < RPS; r++) acc[r] = simd_sum(acc[r]);
    if (lane == 0) gemv_store<RPS>(m, acc, bias, y, 0, N);
}

[[max_total_threads_per_threadgroup(NN_GEMV_TG)]]
kernel void gemv_q4(
    device const uint *a [[buffer(0)]],
    device const uint *b [[buffer(1)]],
    device const half *x [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant nn_gemv_args &args [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (gemv_mul) gemv_body<GEMV_MUL_RPS>(a, b, x, bias, y, args, tg, sg, lane);
    else gemv_body<GEMV_RPS>(a, b, x, bias, y, args, tg, sg, lane);
}

/* 2 rows per simdgroup: doubles threadgroups for latency-bound small-N shapes
 * (qkv N=2048, o N=1536) where 128 TGs can't saturate the memory subsystem. */
[[max_total_threads_per_threadgroup(NN_GEMV_TG)]]
kernel void gemv_q4_2r(
    device const uint *a [[buffer(0)]],
    device const uint *b [[buffer(1)]],
    device const half *x [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant nn_gemv_args &args [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (gemv_mul) gemv_body<GEMV_MUL_RPS>(a, b, x, bias, y, args, tg, sg, lane);
    else gemv_body<2>(a, b, x, bias, y, args, tg, sg, lane);
}

/* Lanes of a simdgroup split into BL groups of KL = 32/BL k-lanes; group bl
 * owns activation rows bl*BPL .. +BPL and lane kl the 8-wide k slice kl of a
 * KL*8-wide step. Lanes sharing kl read the same weight words (one line). */
template <int RPS, int BL, int BPL>
static inline void gemv_nb_body(device const uint *a, device const uint *b, device const half *x,
                                device const float *bias, device float *y, constant nn_gemv_args &args,
                                threadgroup half *xs, uint tg, uint sg, uint lane, uint ti) {
    constexpr int KL = 32 / BL, STEP = KL * 8;
    const int N = args.N, K = args.K, B = clamp(args.B, 1, GEMV_NB_MAX), ldx = args.ldx, ldy = args.ldy;
    const int kw = K / 8, kg = K / 64;
    const bool x_aligned = (ldx & 7) == 0;
    const int kl = (int)lane % KL, bl = (int)lane / KL;
    const gemv_rows m = gemv_map<RPS>(tg, sg);

    int aoff[RPS], boff[RPS];
    float acc[RPS][BPL];
#pragma unroll
    for (int r = 0; r < RPS; r++) {
        const int row = min(gemv_row<RPS>(m, r), N - 1);
        aoff[r] = row * kw; boff[r] = row * kg;
#pragma unroll
        for (int j = 0; j < BPL; j++) acc[r][j] = 0;
    }

    const int nsteps = (K + STEP - 1) / STEP;
    for (int s = 0; s < nsteps; s++) {
        threadgroup half *stage = xs + (s & 1) * (GEMV_NB_MAX * GEMV_STEP);
        for (int c = (int)ti; c < B * KL; c += NN_GEMV_TG) {
            const int brow = c / KL, k = s * STEP + (c % KL) * 8;
            if (k < K) {
                device const half *src = x + brow * ldx + k;
                threadgroup half *dst = stage + brow * STEP + (k - s * STEP);
                if (x_aligned) {
                    *(threadgroup uint4 *)dst = *(device const uint4 *)src;
                } else {
#pragma unroll
                    for (int i = 0; i < 8; i++) dst[i] = src[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int k0 = s * STEP + kl * 8;
        if (k0 < K) {
            const int kword = k0 >> 3, kgrp = k0 >> 6;
            uint w[RPS], sb[RPS];
#pragma unroll
            for (int r = 0; r < RPS; r++) {
                w[r] = a[aoff[r] + kword];
                sb[r] = b[boff[r] + kgrp];
            }
            float xv[BPL][8], sx[BPL];
#pragma unroll
            for (int j = 0; j < BPL; j++) {
                const int bb = bl * BPL + j;
                uint4 u = uint4(0u);
                if (bb < B) u = *(threadgroup const uint4 *)(stage + bb * STEP + kl * 8);
                sx[j] = gemv_x8(u, xv[j]);
            }
#pragma unroll
            for (int r = 0; r < RPS; r++) {
                const float sc = deq_scale(sb[r]), bv = deq_biasv(sb[r]);
                float wf[8];
                gemv_unpack8(w[r], wf);
#pragma unroll
                for (int j = 0; j < BPL; j++)
                    acc[r][j] = fma(sc, gemv_dotf(wf, xv[j]), fma(bv, sx[j], acc[r][j]));
            }
        }
    }
#pragma unroll
    for (int j = 0; j < BPL; j++) {
        const int bb = bl * BPL + j;
        float accb[RPS];
#pragma unroll
        for (int r = 0; r < RPS; r++) {
            float v = acc[r][j];
#pragma unroll
            for (int o = 1; o < KL; o <<= 1) v += simd_shuffle_xor(v, (ushort)o);
            accb[r] = v;
        }
        if (kl == 0 && bb < B) gemv_store<RPS>(m, accb, bias, y, bb * ldy, N);
    }
}

template <int RPS>
static inline void gemv_nb_dispatch(int B, device const uint *a, device const uint *b, device const half *x,
                                    device const float *bias, device float *y, constant nn_gemv_args &args,
                                    threadgroup half *xs, uint tg, uint sg, uint lane, uint ti) {
    switch (B) {
    case 1: gemv_nb_body<RPS, 1, 1>(a, b, x, bias, y, args, xs, tg, sg, lane, ti); break;
    case 2: gemv_nb_body<RPS, GEMV_NB2_BL, 2 / GEMV_NB2_BL>(a, b, x, bias, y, args, xs, tg, sg, lane, ti); break;
    case 3:
    case 4: gemv_nb_body<RPS, GEMV_NB4_BL, 4 / GEMV_NB4_BL>(a, b, x, bias, y, args, xs, tg, sg, lane, ti); break;
    default: gemv_nb_body<RPS, GEMV_NB8_BL, 8 / GEMV_NB8_BL>(a, b, x, bias, y, args, xs, tg, sg, lane, ti); break;
    }
}

[[max_total_threads_per_threadgroup(NN_GEMV_TG)]]
kernel void gemv_q4_nb(
    device const uint *a [[buffer(0)]],
    device const uint *b [[buffer(1)]],
    device const half *x [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant nn_gemv_args &args [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint ti [[thread_index_in_threadgroup]]) {
    threadgroup uint4 xs4[2 * GEMV_NB_MAX * GEMV_STEP / 8];
    threadgroup half *xs = (threadgroup half *)xs4;
    const int B = clamp(args.B, 1, GEMV_NB_MAX);
    if (gemv_mul) gemv_nb_dispatch<GEMV_MUL_RPS>(B, a, b, x, bias, y, args, xs, tg, sg, lane, ti);
    else gemv_nb_dispatch<GEMV_RPS>(B, a, b, x, bias, y, args, xs, tg, sg, lane, ti);
}
