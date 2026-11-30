/* The simdgroup-matrix core of the multi-row matmuls (gemv_rows, and moe_w13_rows, moe_w2_rows for
 * experts with many rows): out[n, t] = W[n, :] . x_t for blocks of 8 weight rows and 8 inputs. A lane
 * decodes exactly the weights it holds in the 8 x 8 weight fragment, so the weights are read and
 * decoded once for all inputs, with no threadgroup memory and no barriers: each simdgroup streams its
 * own rows.
 *
 * K runs in blocks of BK = 8 H (128, then 64 and 32 for the rest; K % 32 == 0). Within a block the
 * MMA's K index is permuted so that a lane's weights are contiguous: fragment column 2 q + p at step
 * j < H is element 2 H q + H p + j. Lane (r, c) then holds row r's 2 H elements from 2 H (c / 2), one
 * load for a quantized format (H NVFP4 code bytes or 2 H MXFP8 bytes, with their block scales) or
 * 4 H BF16 bytes in 16-byte vectors, and its x fragment, rows 2 q + p, is H consecutive floats per input.
 *
 * Numerics as the prefill GEMMs (gemm.h): weights decode exactly (BF16 as is, NVFP4 e2m1 * e4m3,
 * MXFP8 e4m3 * 2^e) to bfloat, inputs hold bf16 values, products are exact and sums f32, so a row
 * equals the decode GEMV's dot up to f32 summation order. */
#ifndef NN_KERNELS_MMR_H
#define NN_KERNELS_MMR_H

#include "gpu/kernels/gemm.h"

/* One K block of BK = 8 H at k0 into acc[rb TB + tb] (see above). With PX, xp[tb] is the lane's pair of
 * inputs 8 tb + fc, + 1 as bf16 pairs (one 4-byte word per element); else xr[tb][e] is input
 * 8 tb + fc + e in f32. NVFP4 weights multiply in half: e2m1 * 2^-14 times the e4m3 scale has at most
 * 6 significant bits on a grid of 2^-24 below 0.17, so the half product is exact and acc holds the dot
 * times 2^-14. */
template <int FMT, int H, int RB, int TB, bool PX>
static inline void mmr_block(device const uchar *const thread *codes,
                             device const uchar *const thread *scales,
                             device const float *const thread (*xr)[2],
                             device const uint *const thread *xp,
                             int k0,
                             int qa,
                             int qb,
                             bool mutate,
                             thread simdgroup_float8x8 *acc) {
    constexpr int NW = 2 * H / 8; /* 32-bit words of NVFP4 codes per lane */
    half2 wh[RB][H];
    half hs[RB][2];
    float sc[RB];
    uint m8[RB][2 * H / 4];
    uint4 bw[RB][H / 4];
#pragma clang loop unroll(full)
    for (int rb = 0; rb < RB; rb++) {
        if (FMT == NN_QFMT_NVFP4) {
            device const uint *cw = (device const uint *)(codes[rb] + (k0 + qa) / 2);
#pragma clang loop unroll(full)
            for (int i = 0; i < NW; i++) {
                uint u = cw[i];
                if (mutate) u = ((u >> 4) & 0x0f0f0f0fu) | ((u << 4) & 0xf0f0f0f0u);
                q_e2m1h8(u, &wh[rb][4 * i]);
            }
            /* a lane's halves share a scale below 16 + 16 */
            device const uchar *sp = scales[rb] + (k0 + qa) / 16;
            hs[rb][0] = q_e4m3h(sp[0]);
            hs[rb][1] = H >= 16 ? q_e4m3h(sp[1]) : hs[rb][0];
        } else if (FMT == NN_QFMT_MXFP8) {
            device const uint *cw = (device const uint *)(codes[rb] + k0 + qa);
#pragma clang loop unroll(full)
            for (int i = 0; i < 2 * H / 4; i++) m8[rb][i] = cw[i];
            if (mutate) m8[rb][0] = (m8[rb][0] >> 8) | (m8[rb][0] << 24);
            sc[rb] = q_ue8m0_x256(scales[rb][(k0 + qa) / 32]);
        } else {
            device const uint4 *cw = (device const uint4 *)(codes[rb] + 2 * (k0 + qa));
#pragma clang loop unroll(full)
            for (int i = 0; i < H / 4; i++) {
                uint4 u = cw[i];
                if (mutate) u = (u << 16) | (u >> 16);
                bw[rb][i] = u;
            }
        }
    }
    float4 xv[TB][PX ? 1 : 2][PX ? 1 : H / 4];
    uint4 xq[TB][PX ? H / 4 : 1];
#pragma clang loop unroll(full)
    for (int tb = 0; tb < TB; tb++) {
        if (PX) {
#pragma clang loop unroll(full)
            for (int i = 0; i < H / 4; i++) xq[tb][i] = ((device const uint4 *)(xp[tb] + k0 + qb))[i];
        } else {
#pragma clang loop unroll(full)
            for (int e = 0; e < 2; e++)
#pragma clang loop unroll(full)
                for (int i = 0; i < H / 4; i++) xv[tb][e][i] = ((device const float4 *)(xr[tb][e] + k0 + qb))[i];
        }
    }
#pragma clang loop unroll(full)
    for (int j = 0; j < H; j++) {
        simdgroup_bfloat8x8 b[TB];
#pragma clang loop unroll(full)
        for (int tb = 0; tb < TB; tb++) {
            if (PX) {
                const bfloat2 p = as_type<bfloat2>(xq[tb][j / 4][j % 4]);
                b[tb].thread_elements()[0] = p.x;
                b[tb].thread_elements()[1] = p.y;
            } else {
                b[tb].thread_elements()[0] = bfloat(xv[tb][0][j / 4][j % 4]);
                b[tb].thread_elements()[1] = bfloat(xv[tb][1][j / 4][j % 4]);
            }
        }
#pragma clang loop unroll(full)
        for (int rb = 0; rb < RB; rb++) {
            simdgroup_bfloat8x8 a;
            if (FMT == NN_QFMT_NVFP4) {
                /* element i is nibble i % 8 of word i / 8: half2 4 (i / 8) + i % 4, half (i % 8) / 4 */
                const half2 p0 = wh[rb][4 * (j / 8) + j % 4], p1 = wh[rb][4 * ((H + j) / 8) + j % 4];
                a.thread_elements()[0] = bfloat((j % 8 < 4 ? p0.x : p0.y) * hs[rb][0]);
                a.thread_elements()[1] = bfloat(((H + j) % 8 < 4 ? p1.x : p1.y) * hs[rb][1]);
            } else if (FMT == NN_QFMT_MXFP8) {
                const uint w0 = (m8[rb][j / 4] >> (8 * (j % 4))) & 0xffu;
                const uint w1 = (m8[rb][(H + j) / 4] >> (8 * (j % 4))) & 0xffu;
                float2 wv = q_e4m3x4(w0 | w1 << 8).xy * sc[rb];
                if ((w0 & 0x7fu) == 0x7fu) wv.x = as_type<float>(q_nan_bits);
                if ((w1 & 0x7fu) == 0x7fu) wv.y = as_type<float>(q_nan_bits);
                a.thread_elements()[0] = bfloat(wv.x);
                a.thread_elements()[1] = bfloat(wv.y);
            } else {
                /* element i is half i % 2 of word (i % 8) / 2 of vector i / 8 */
                const bfloat2 p0 = as_type<bfloat2>(bw[rb][j / 8][(j % 8) / 2]);
                const bfloat2 p1 = as_type<bfloat2>(bw[rb][(H + j) / 8][((H + j) % 8) / 2]);
                a.thread_elements()[0] = j % 2 ? p0.y : p0.x;
                a.thread_elements()[1] = (H + j) % 2 ? p1.y : p1.x;
            }
#pragma clang loop unroll(full)
            for (int tb = 0; tb < TB; tb++)
                simdgroup_multiply_accumulate(acc[rb * TB + tb], a, b[tb], acc[rb * TB + tb]);
        }
    }
}

/* RB blocks of 8 weight rows (codes and scales already at the lane's row, frag_row, of each block)
 * against TB blocks of 8 inputs: acc[rb TB + tb] = W block rb . x block tb over K. With PX, xin(p)
 * gives the bf16 pair p of inputs 2 p, 2 p + 1 (one 4-byte word per element), else input p in f32;
 * the caller clamps p to a live one. */
template <int FMT, int RB, int TB, bool PX, typename XI>
static inline void mmr_dot(device const uchar *const thread *codes,
                           device const uchar *const thread *scales,
                           XI xin,
                           int K,
                           bool mutate,
                           uint lane,
                           thread simdgroup_float8x8 *acc) {
    const int fr = gm_frag_row(lane), fc = gm_frag_col(lane);
#pragma clang loop unroll(full)
    for (int i = 0; i < RB * TB; i++) acc[i] = simdgroup_float8x8(0.0f);
    device const float *xr[TB][2];
    device const uint *xp[TB];
#pragma clang loop unroll(full)
    for (int tb = 0; tb < TB; tb++) {
        if (PX) {
            xp[tb] = (device const uint *)xin(4 * tb + fc / 2);
        } else {
#pragma clang loop unroll(full)
            for (int e = 0; e < 2; e++) xr[tb][e] = (device const float *)xin(8 * tb + fc + e);
        }
    }
    int k0 = 0;
    for (; k0 + 128 <= K; k0 += 128)
        mmr_block<FMT, 16, RB, TB, PX>(codes, scales, xr, xp, k0, 32 * (fc / 2), 32 * (fr / 2) + 16 * (fr % 2), mutate,
                                       acc);
    if (k0 + 64 <= K) {
        mmr_block<FMT, 8, RB, TB, PX>(codes, scales, xr, xp, k0, 16 * (fc / 2), 16 * (fr / 2) + 8 * (fr % 2), mutate,
                                      acc);
        k0 += 64;
    }
    if (k0 < K)
        mmr_block<FMT, 4, RB, TB, PX>(codes, scales, xr, xp, k0, 8 * (fc / 2), 8 * (fr / 2) + 4 * (fr % 2), mutate,
                                      acc);
    if (FMT == NN_QFMT_NVFP4)
#pragma clang loop unroll(full)
        for (int i = 0; i < RB * TB; i++)
#pragma clang loop unroll(full)
            for (int e = 0; e < 2; e++) acc[i].thread_elements()[e] *= 0x1p14f;
}

#endif
