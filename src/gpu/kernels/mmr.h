/* The simdgroup-matrix core of the multi-row matmuls (gemv_rows, and moe_w13_rows, moe_w2_rows for
 * experts with many rows): out[n, t] = W[n, :] . x_t for blocks of 8 weight rows and 8 inputs. A lane
 * decodes exactly the weights it holds in the 8 x 8 weight fragment, so the weights are read and
 * decoded once for all inputs, with no threadgroup memory and no barriers: each simdgroup streams its
 * own rows.
 *
 * K runs in blocks of BK = 8 H (128, then 64 and 32 for the rest; K % 32 == 0). Within a block the
 * MMA's K index is permuted so that a lane's weights are contiguous: fragment column 2 q + p at step
 * j < H is element 2 H q + H p + j. Lane (r, c) then holds row r's 2 H elements from 2 H (c / 2), one
 * load (H / 2 NVFP4 code bytes or 2 H MXFP8 bytes) with their block scales, and its x fragment, rows
 * 2 q + p, is H consecutive floats per input.
 *
 * Numerics as the prefill GEMMs (gemm.h): weights decode exactly (NVFP4 e2m1 * e4m3, MXFP8 e4m3 *
 * 2^e) to bfloat, inputs hold bf16 values, products are exact and sums f32, so a row equals the decode
 * GEMV's dot up to f32 summation order. */
#ifndef NN_KERNELS_MMR_H
#define NN_KERNELS_MMR_H

#include "gpu/kernels/gemm.h"

/* One K block of BK = 8 H at k0 into acc[rb TB + tb] (see above); xr[tb][e] is input 8 tb + fc + e. */
template <int FMT, int H, int RB, int TB>
static inline void mmr_block(device const uchar *const thread *codes,
                             device const uchar *const thread *scales,
                             device const float *const thread (*xr)[2],
                             int k0,
                             int qa,
                             int qb,
                             bool mutate,
                             thread simdgroup_float8x8 *acc) {
    constexpr int NW = 2 * H / 8; /* 32-bit words of NVFP4 codes per lane */
    float4 wl[RB][2 * H / 4];
    float sc[RB][2];
    uint m8[RB][2 * H / 4];
#pragma clang loop unroll(full)
    for (int rb = 0; rb < RB; rb++) {
        if (FMT == NN_QFMT_NVFP4) {
            uint u[NW];
            device const uint *cw = (device const uint *)(codes[rb] + (k0 + qa) / 2);
#pragma clang loop unroll(full)
            for (int i = 0; i < NW; i++) {
                u[i] = cw[i];
                if (mutate) u[i] = ((u[i] >> 4) & 0x0f0f0f0fu) | ((u[i] << 4) & 0xf0f0f0f0u);
                q_e2m1x8(u[i], wl[rb][2 * i], wl[rb][2 * i + 1]);
            }
            /* q_e2m1x8's 2^-14 meets the scales' 2^14; a lane's halves share a scale below 16 + 16 */
            device const uchar *sp = scales[rb] + (k0 + qa) / 16;
            sc[rb][0] = q_e4m3(sp[0]) * 0x1p14f;
            sc[rb][1] = H >= 16 ? q_e4m3(sp[1]) * 0x1p14f : sc[rb][0];
        } else {
            device const uint *cw = (device const uint *)(codes[rb] + k0 + qa);
#pragma clang loop unroll(full)
            for (int i = 0; i < 2 * H / 4; i++) m8[rb][i] = cw[i];
            if (mutate) m8[rb][0] = (m8[rb][0] >> 8) | (m8[rb][0] << 24);
            sc[rb][0] = sc[rb][1] = q_ue8m0_x256(scales[rb][(k0 + qa) / 32]);
        }
    }
    float4 xv[TB][2][H / 4];
#pragma clang loop unroll(full)
    for (int tb = 0; tb < TB; tb++)
#pragma clang loop unroll(full)
        for (int e = 0; e < 2; e++)
#pragma clang loop unroll(full)
            for (int i = 0; i < H / 4; i++) xv[tb][e][i] = ((device const float4 *)(xr[tb][e] + k0 + qb))[i];
#pragma clang loop unroll(full)
    for (int j = 0; j < H; j++) {
        simdgroup_bfloat8x8 b[TB];
#pragma clang loop unroll(full)
        for (int tb = 0; tb < TB; tb++) {
            b[tb].thread_elements()[0] = bfloat(xv[tb][0][j / 4][j % 4]);
            b[tb].thread_elements()[1] = bfloat(xv[tb][1][j / 4][j % 4]);
        }
#pragma clang loop unroll(full)
        for (int rb = 0; rb < RB; rb++) {
            float2 wv;
            if (FMT == NN_QFMT_NVFP4) {
                wv = float2(wl[rb][j / 4][j % 4] * sc[rb][0], wl[rb][(H + j) / 4][j % 4] * sc[rb][1]);
            } else {
                const uint w0 = (m8[rb][j / 4] >> (8 * (j % 4))) & 0xffu;
                const uint w1 = (m8[rb][(H + j) / 4] >> (8 * (j % 4))) & 0xffu;
                wv = q_e4m3x4(w0 | w1 << 8).xy * sc[rb][0];
                if ((w0 & 0x7fu) == 0x7fu) wv.x = as_type<float>(q_nan_bits);
                if ((w1 & 0x7fu) == 0x7fu) wv.y = as_type<float>(q_nan_bits);
            }
            simdgroup_bfloat8x8 a;
            a.thread_elements()[0] = bfloat(wv.x);
            a.thread_elements()[1] = bfloat(wv.y);
#pragma clang loop unroll(full)
            for (int tb = 0; tb < TB; tb++)
                simdgroup_multiply_accumulate(acc[rb * TB + tb], a, b[tb], acc[rb * TB + tb]);
        }
    }
}

/* RB blocks of 8 weight rows (codes and scales already at the lane's row, frag_row, of each block)
 * against TB blocks of 8 inputs: acc[rb TB + tb] = W block rb . x block tb over K. xrow(t) gives input
 * t, clamped by the caller to a live one. */
template <int FMT, int RB, int TB, typename XR>
static inline void mmr_dot(device const uchar *const thread *codes,
                           device const uchar *const thread *scales,
                           XR xrow,
                           int K,
                           bool mutate,
                           uint lane,
                           thread simdgroup_float8x8 *acc) {
    const int fr = gm_frag_row(lane), fc = gm_frag_col(lane);
#pragma clang loop unroll(full)
    for (int i = 0; i < RB * TB; i++) acc[i] = simdgroup_float8x8(0.0f);
    device const float *xr[TB][2];
#pragma clang loop unroll(full)
    for (int tb = 0; tb < TB; tb++)
#pragma clang loop unroll(full)
        for (int e = 0; e < 2; e++) xr[tb][e] = xrow(8 * tb + fc + e);
    int k0 = 0;
    for (; k0 + 128 <= K; k0 += 128)
        mmr_block<FMT, 16, RB, TB>(codes, scales, xr, k0, 32 * (fc / 2), 32 * (fr / 2) + 16 * (fr % 2), mutate, acc);
    if (k0 + 64 <= K) {
        mmr_block<FMT, 8, RB, TB>(codes, scales, xr, k0, 16 * (fc / 2), 16 * (fr / 2) + 8 * (fr % 2), mutate, acc);
        k0 += 64;
    }
    if (k0 < K)
        mmr_block<FMT, 4, RB, TB>(codes, scales, xr, k0, 8 * (fc / 2), 8 * (fr / 2) + 4 * (fr % 2), mutate, acc);
}

#endif
