#include "gpu/kernels/common.h"

constant bool fc_gemv_round [[function_constant(NN_FC_GEMV_ROUND)]];
constant bool fc_gemv_softcap [[function_constant(NN_FC_GEMV_SOFTCAP)]];
constant bool fc_gemv_mutate [[function_constant(NN_FC_GEMV_MUTATE)]];
constant bool gemv_round = is_function_constant_defined(fc_gemv_round) && fc_gemv_round;
constant bool gemv_softcap = is_function_constant_defined(fc_gemv_softcap) && fc_gemv_softcap;
constant bool gemv_mutate = is_function_constant_defined(fc_gemv_mutate) && fc_gemv_mutate;

#define RPS NN_GEMV_ROWS_PER_SG
#define UNROLL 3
#define KS NN_GEMV_KSPLIT
#define STEP (32 * KS)

static inline float dot8(uint4 u, float4 x0, float4 x1) {
    if (gemv_mutate) u = (u << 16) | (u >> 16);
    float4 w0, w1;
    bf16x8(u, w0, w1);
    return dot(w0, x0) + dot(w1, x1);
}

/* A threadgroup owns RPS rows; its NN_GEMV_KSPLIT simdgroups take interleaved 512-byte slices of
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
    const int row0 = ((int)tg * (NN_GEMV_TG / 32 / KS) + (int)(sg / KS)) * RPS;
    const uint ks = sg % KS;
    const uint kv = (uint)a.K / 8;

    device const uint4 *wr[RPS];
    float acc[RPS];
    for (int r = 0; r < RPS; r++) {
        const uint row = (uint)(a.row0 + min(row0 + r, a.N - 1));
        wr[r] = (device const uint4 *)w + (ulong)row * kv;
        acc[r] = 0;
    }

    uint c = ks * 32 + lane;
    for (; c + STEP * (UNROLL - 1) < kv; c += STEP * UNROLL) {
        uint4 u[UNROLL][RPS];
        for (int s = 0; s < UNROLL; s++)
            for (int r = 0; r < RPS; r++) u[s][r] = wr[r][c + STEP * s];
        for (int s = 0; s < UNROLL; s++) {
            const float4 x0 = x[2 * (c + STEP * s)], x1 = x[2 * (c + STEP * s) + 1];
            for (int r = 0; r < RPS; r++) acc[r] += dot8(u[s][r], x0, x1);
        }
    }
    for (; c < kv; c += STEP) {
        const float4 x0 = x[2 * c], x1 = x[2 * c + 1];
        for (int r = 0; r < RPS; r++) acc[r] += dot8(wr[r][c], x0, x1);
    }

    threadgroup float part[NN_GEMV_TG / 32][RPS];
    for (int r = 0; r < RPS; r++) {
        const float v = simd_sum(acc[r]);
        if (lane == 0) part[sg][r] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0 && lane < RPS && row0 + (int)lane < a.N) {
        float v = 0;
        for (uint s = 0; s < KS; s++) v += part[sg + s][lane];
        if (gemv_round) v = bf16_round(v);
        /* docs/inkling2.md §3.5: logits are the bf16 matmul output, softcapped in f32 */
        if (gemv_softcap) v = a.softcap * precise::tanh(v / a.softcap);
        y[row0 + lane] = v;
    }
}
