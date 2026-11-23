#include "gpu/kernels/common.h"

constant bool fc_gemv_round [[function_constant(NN_FC_GEMV_ROUND)]];
constant bool fc_gemv_softcap [[function_constant(NN_FC_GEMV_SOFTCAP)]];
constant bool fc_gemv_mutate [[function_constant(NN_FC_GEMV_MUTATE)]];
constant bool gemv_round = is_function_constant_defined(fc_gemv_round) && fc_gemv_round;
constant bool gemv_softcap = is_function_constant_defined(fc_gemv_softcap) && fc_gemv_softcap;
constant bool gemv_mutate = is_function_constant_defined(fc_gemv_mutate) && fc_gemv_mutate;

constant constexpr int gemv_rps = NN_GEMV_ROWS_PER_SG;
constant constexpr int gemv_unroll = 3;
constant constexpr uint gemv_ks = NN_GEMV_KSPLIT;
constant constexpr uint gemv_step = 32 * gemv_ks;

static inline float dot8(uint4 u, float4 x0, float4 x1) {
    if (gemv_mutate) u = (u << 16) | (u >> 16);
    float4 w0, w1;
    bf16x8(u, w0, w1);
    return dot(w0, x0) + dot(w1, x1);
}

/* Each run of NN_GEMV_KSPLIT simdgroups owns gemv_rps rows; they take interleaved 512-byte slices of
 * each row (each lane loads 16 bytes = 8 bf16 per row per step) and meet in threadgroup memory.
 * Splitting K shortens each simdgroup's chain of dependent loads, which bounds small-N latency. */
kernel void gemv_bf16(
    device const bfloat *w [[buffer(NN_GEMV_BUF_W)]],
    device const float4 *x [[buffer(NN_GEMV_BUF_X)]],
    device float *y [[buffer(NN_GEMV_BUF_Y)]],
    constant nn_gemv_args &a [[buffer(NN_GEMV_BUF_ARGS)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int tile_row = ((int)tg * (NN_GEMV_TG / 32 / gemv_ks) + (int)(sg / gemv_ks)) * gemv_rps;
    const uint ks = sg % gemv_ks;
    const uint kv = (uint)a.K / 8;

    device const uint4 *wr[gemv_rps];
    float acc[gemv_rps];
    for (int r = 0; r < gemv_rps; r++) {
        const uint row = (uint)(a.row0 + min(tile_row + r, a.N - 1));
        wr[r] = (device const uint4 *)w + (ulong)row * kv;
        acc[r] = 0;
    }

    uint c = ks * 32 + lane;
    for (; c + gemv_step * (gemv_unroll - 1) < kv; c += gemv_step * gemv_unroll) {
        uint4 u[gemv_unroll][gemv_rps];
        for (int s = 0; s < gemv_unroll; s++)
            for (int r = 0; r < gemv_rps; r++) u[s][r] = wr[r][c + gemv_step * s];
        for (int s = 0; s < gemv_unroll; s++) {
            const float4 x0 = x[2 * (c + gemv_step * s)], x1 = x[2 * (c + gemv_step * s) + 1];
            for (int r = 0; r < gemv_rps; r++) acc[r] += dot8(u[s][r], x0, x1);
        }
    }
    for (; c < kv; c += gemv_step) {
        const float4 x0 = x[2 * c], x1 = x[2 * c + 1];
        for (int r = 0; r < gemv_rps; r++) acc[r] += dot8(wr[r][c], x0, x1);
    }

    threadgroup float part[NN_GEMV_TG / 32][gemv_rps];
    for (int r = 0; r < gemv_rps; r++) {
        const float v = simd_sum(acc[r]);
        if (lane == 0) part[sg][r] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0 && lane < gemv_rps && tile_row + (int)lane < a.N) {
        float v = 0;
        for (uint s = 0; s < gemv_ks; s++) v += part[sg + s][lane];
        if (gemv_round) v = bf16_round(v);
        /* docs/inkling2.md §3.5: logits are the bf16 matmul output, softcapped in f32 */
        if (gemv_softcap) v = a.softcap * precise::tanh(v / a.softcap);
        y[tile_row + lane] = v;
    }
}
