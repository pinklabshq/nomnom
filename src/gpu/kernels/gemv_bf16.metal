#include "gpu/kernels/gemv.h"

constant bool fc_gemv_round [[function_constant(NN_FC_GEMV_ROUND)]];
constant bool fc_gemv_softcap [[function_constant(NN_FC_GEMV_SOFTCAP)]];
constant bool fc_gemv_mutate [[function_constant(NN_FC_GEMV_MUTATE)]];
constant bool gemv_round = is_function_constant_defined(fc_gemv_round) && fc_gemv_round;
constant bool gemv_softcap = is_function_constant_defined(fc_gemv_softcap) && fc_gemv_softcap;
constant bool gemv_mutate = is_function_constant_defined(fc_gemv_mutate) && fc_gemv_mutate;

constant constexpr int gemv_rps = NN_GEMV_ROWS_PER_SG;
constant constexpr uint gemv_ks = NN_GEMV_KSPLIT;

/* Each run of NN_GEMV_KSPLIT simdgroups owns gemv_rps rows and meets in threadgroup memory. */
kernel void gemv_bf16(device const bfloat *w [[buffer(NN_GEMV_BUF_W)]],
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
    }

    bf16_rows_dot<gemv_rps, gemv_ks>(wr, x, kv, ks, lane, gemv_mutate, acc);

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
