#include "gpu/kernels/common.h"

constant bool fc_attn_res_mutate [[function_constant(NN_FC_ATTN_RES_MUTATE)]];
constant bool attn_res_mutate = is_function_constant_defined(fc_attn_res_mutate) && fc_attn_res_mutate;
constant bool fc_attn_res_norm [[function_constant(NN_FC_ATTN_RES_NORM)]];
constant bool attn_res_norm = is_function_constant_defined(fc_attn_res_norm) && fc_attn_res_norm;

constant constexpr int attn_res_ns = NN_ATTN_RES_MAX_SRC;

/* One threadgroup per query. Q . rms(s_i) = (Q . s_i) * inv_i, so one pass over the sources
 * yields both the norms and the logits; the sources are then read again for the weighted sum.
 * docs/inkling2.md §6: all of it in f32, normalized sources are not rounded. The norm mode runs
 * rmsnorm_w on the output with rmsnorm_w's threadgroup size and summation order, so the result is
 * bit-identical to the two launches. */
kernel void attn_res(device const float4 *src [[buffer(NN_ATTN_RES_BUF_SRC)]],
                     device const float4 *q [[buffer(NN_ATTN_RES_BUF_Q)]],
                     device float4 *out [[buffer(NN_ATTN_RES_BUF_OUT)]],
                     constant nn_attn_res_args &a [[buffer(NN_ATTN_RES_BUF_ARGS)]],
                     constant nn_attn_res_norm_args &na
                     [[buffer(NN_ATTN_RES_BUF_NORM), function_constant(attn_res_norm)]],
                     device const bfloat4 *g0 [[buffer(NN_ATTN_RES_BUF_GAMMA), function_constant(attn_res_norm)]],
                     device const bfloat4 *g1 [[buffer(NN_ATTN_RES_BUF_GAMMA + 1), function_constant(attn_res_norm)]],
                     device const bfloat4 *g2 [[buffer(NN_ATTN_RES_BUF_GAMMA + 2), function_constant(attn_res_norm)]],
                     uint j [[threadgroup_position_in_grid]],
                     uint ti [[thread_position_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint n4 = (uint)a.D / 4;
    const int n = a.n;
    device const float4 *qj = q + j * n4;

    float ss[attn_res_ns], dt[attn_res_ns];
    for (int s = 0; s < attn_res_ns; s++) ss[s] = dt[s] = 0;
    for (uint i = ti; i < n4; i += NN_ATTN_RES_TG) {
        const float4 qv = qj[i];
        for (int s = 0; s < attn_res_ns; s++) {
            if (s < n) {
                const float4 v = src[s * n4 + i];
                ss[s] += dot(v, v);
                dt[s] += dot(qv, v);
            }
        }
    }

    threadgroup float part[NN_ATTN_RES_TG / 32][2 * attn_res_ns];
    for (int s = 0; s < attn_res_ns; s++) {
        const float a0 = simd_sum(ss[s]), a1 = simd_sum(dt[s]);
        if (lane == 0) {
            part[sg][s] = a0;
            part[sg][attn_res_ns + s] = a1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float scale = rsqrt((float)a.D);
    float inv[attn_res_ns], wt[attn_res_ns];
    for (int s = 0; s < attn_res_ns; s++) {
        float sss = 0, dts = 0;
        for (uint g = 0; g < NN_ATTN_RES_TG / 32; g++) {
            sss += part[g][s];
            dts += part[g][attn_res_ns + s];
        }
        inv[s] = rsqrt(sss / (float)a.D + a.eps);
        wt[s] = dts * inv[s] * scale;
    }
    float mx = wt[0];
    for (int s = 1; s < attn_res_ns; s++)
        if (s < n) mx = max(mx, wt[s]);
    float sum = 0;
    for (int s = 0; s < attn_res_ns; s++) {
        wt[s] = s < n ? exp(wt[s] - mx) : 0.0f;
        sum += wt[s];
    }
    for (int s = 0; s < attn_res_ns; s++) wt[s] = wt[s] / sum * (attn_res_mutate ? 1.0f : inv[s]);

    device float4 *oj = out + j * n4;
    float sq = 0;
    for (uint i = ti; i < n4; i += NN_ATTN_RES_TG) {
        float4 acc = 0;
        for (int s = 0; s < attn_res_ns; s++)
            if (s < n) acc += wt[s] * src[s * n4 + i];
        sq += dot(acc, acc);
        oj[i] = acc;
    }
    if (!attn_res_norm) return;

    static_assert(NN_ATTN_RES_TG == NN_RMSW_TG, "rmsnorm_w's summation order");
    threadgroup float nrm[NN_ATTN_RES_TG / 32];
    sq = simd_sum(sq);
    if (lane == 0) nrm[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sq = 0;
    for (uint s = 0; s < NN_ATTN_RES_TG / 32; s++) sq += nrm[s];
    const float iv = rsqrt(sq / (float)a.D + na.eps);
    device const bfloat4 *gm = j == 0 ? g0 : j == 1 ? g1 : g2;
    for (uint i = ti; i < n4; i += NN_ATTN_RES_TG) oj[i] = bf16_round(float4(gm[i]) * (oj[i] * iv));
}
