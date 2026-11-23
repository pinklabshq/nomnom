#include "gpu/kernels/common.h"

constant bool fc_rmsw_mutate [[function_constant(NN_FC_RMSW_MUTATE)]];
constant bool rmsw_mutate = is_function_constant_defined(fc_rmsw_mutate) && fc_rmsw_mutate;

/* docs/inkling2.md P2: gamma * rms(x) is taken in f32, then rounded to bf16 */
kernel void rmsnorm_w(device const float4 *x [[buffer(NN_RMSW_BUF_X)]],
                      device const bfloat4 *gamma [[buffer(NN_RMSW_BUF_GAMMA)]],
                      device float4 *out [[buffer(NN_RMSW_BUF_OUT)]],
                      constant nn_rmsw_args &a [[buffer(NN_RMSW_BUF_ARGS)]],
                      uint b [[threadgroup_position_in_grid]],
                      uint ti [[thread_position_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint n4 = (uint)a.D / 4;
    device const float4 *xb = x + b * n4;
    device const bfloat4 *gb = gamma + b * (uint)a.gamma_stride / 4;
    device float4 *ob = out + b * n4;

    float ss = 0;
    for (uint i = ti; i < n4; i += NN_RMSW_TG) {
        const float4 v = xb[i];
        ss += dot(v, v);
    }
    threadgroup float part[NN_RMSW_TG / 32];
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0;
    for (uint s = 0; s < (rmsw_mutate ? 1u : NN_RMSW_TG / 32u); s++) ss += part[s];

    const float inv = rsqrt(ss / (float)a.D + a.eps);
    for (uint i = ti; i < n4; i += NN_RMSW_TG) ob[i] = bf16_round(float4(gb[i]) * (xb[i] * inv));
}
