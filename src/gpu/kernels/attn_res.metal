#include "gpu/kernels/attn_res.h"

constant bool fc_attn_res_mutate [[function_constant(NN_FC_ATTN_RES_MUTATE)]];
constant bool attn_res_mutate = is_function_constant_defined(fc_attn_res_mutate) && fc_attn_res_mutate;

/* One threadgroup per query (attn_res.h). The norm mode runs rmsnorm_w on the output with
 * rmsnorm_w's threadgroup size and summation order, so the result is bit-identical to the two
 * launches. */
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
    device float4 *oj = out + j * n4;
    threadgroup float part[NN_ATTN_RES_TG / 32][2 * attn_res_ns];
    const float sq = attn_res_query(src, n4, q + j * n4, oj, n4, a.n, a.D, a.eps, attn_res_mutate, part, ti, sg, lane);
    threadgroup float nrm[NN_ATTN_RES_TG / 32];
    if (attn_res_norm) attn_res_rmsw(oj, n4, a.D, sq, na.eps, j == 0 ? g0 : j == 1 ? g1 : g2, nrm, ti, sg, lane);
}
