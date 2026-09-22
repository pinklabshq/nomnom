#include "common.h"

/* gemv_q8: y[N] = W[N][K]·x[K] (+ bias) for Q8A_G64.
 * Mirrors gemv_q4's structure: 4 simdgroups/TG, RPS rows each, lane l owns
 * k ∈ [8l, 8l+8) per 256-wide step. MUL epilogue uses the 64-row interleaved
 * gate/up layout (gate row g pairs with up row g+64 in each 128-row block). */
constant bool fc_q8_bias [[function_constant(NN_FC_GEMV_Q8_BIAS)]];
constant int fc_q8_epi [[function_constant(NN_FC_GEMV_Q8_EPI)]];
constant bool q8_bias = is_function_constant_defined(fc_q8_bias) ? fc_q8_bias : false;
constant int q8_epi = is_function_constant_defined(fc_q8_epi) ? fc_q8_epi : NN_EPI_STORE_F32;
constant bool q8_mul = q8_epi == NN_EPI_SILU_MUL || q8_epi == NN_EPI_GELU_MUL;

static inline float q8_dot4(uint w, thread const float *xv) {
    return (xv[0] * (float)(w & 0xFFu) + xv[1] * (float)((w >> 8) & 0xFFu)) +
           (xv[2] * (float)((w >> 16) & 0xFFu) + xv[3] * (float)((w >> 24) & 0xFFu));
}

static inline float q8_act(float g) {
    if (q8_epi == NN_EPI_SILU_MUL) return silu_f(g);
    const float z = 1.5957691216057308f * (g + 0.044715f * g * g * g);
    return g / (1.0f + exp(-z));
}

[[max_total_threads_per_threadgroup(NN_GEMV_TG)]]
kernel void gemv_q8(
    device const uint *a [[buffer(0)]],
    device const uint *b [[buffer(1)]],
    device const half *x [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant nn_gemv_args &args [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int N = args.N, K = args.K;
    const int kw = K / 4, kg = K / 64;
    const int RPS = q8_mul ? 2 : 4;
    int row_lo, row_hi, out0;

    if (q8_mul) {
        out0 = ((int)tg * 4 + (int)sg) * RPS;
        row_lo = (out0 / 64) * 128 + (out0 % 64);
        row_hi = row_lo + 64;
    } else {
        out0 = 0;
        row_lo = ((int)tg * 4 + (int)sg) * RPS;
        row_hi = row_lo + RPS / 2;
    }

    int aoff[4], boff[4];
    float acc[4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
        const int row = r < 2 ? row_lo + r : row_hi + (r - 2);
        const int cr = min(row, N - 1);
        aoff[r] = cr * kw; boff[r] = cr * kg; acc[r] = 0;
    }

    const int nsteps = (K + 255) / 256;
    for (int s = 0; s < nsteps; s++) {
        const int k0 = s * 256 + (int)lane * 8;
        if (k0 < K) {
            float xv[8];
            device const half *xp = x + k0;
            xv[0] = (float)xp[0]; xv[1] = (float)xp[1];
            xv[2] = (float)xp[2]; xv[3] = (float)xp[3];
            xv[4] = (float)xp[4]; xv[5] = (float)xp[5];
            xv[6] = (float)xp[6]; xv[7] = (float)xp[7];
            const int kword0 = k0 >> 2, kgrp = k0 >> 6;
#pragma unroll
            for (int r = 0; r < 4; r++) {
                uint w_lo = a[aoff[r] + kword0];
                uint w_hi = a[aoff[r] + kword0 + 1];
                uint sb = b[boff[r] + kgrp];
                float sc = deq_scale(sb), bv = deq_biasv(sb);
                acc[r] = fma(sc, q8_dot4(w_lo, xv), fma(bv, xv[0] + xv[1] + xv[2] + xv[3], acc[r]));
                acc[r] = fma(sc, q8_dot4(w_hi, xv + 4), fma(bv, xv[4] + xv[5] + xv[6] + xv[7], acc[r]));
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 4; r++) acc[r] = simd_sum(acc[r]);

    if (lane == 0) {
        if (q8_mul) {
            device half *yh = (device half *)y;
            const int nout = N / 2;
#pragma unroll
            for (int t = 0; t < RPS; t++) {
                if (out0 + t < nout) {
                    float g = acc[t], u = acc[t + RPS];
                    if (q8_bias) { g += bias[row_lo + t]; u += bias[row_hi + t]; }
                    yh[out0 + t] = (half)(q8_act(g) * u);
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < RPS; r++) {
                const int row = r < RPS / 2 ? row_lo + r : row_hi + (r - RPS / 2);
                if (row < N) {
                    float v = acc[r];
                    if (q8_bias) v += bias[row];
                    y[row] = v;
                }
            }
        }
    }
}
