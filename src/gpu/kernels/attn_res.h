/* The P6 attention residual of one query, shared by attn_res and attn_res_T (docs/inkling2.md P6). */
#ifndef NN_KERNELS_ATTN_RES_H
#define NN_KERNELS_ATTN_RES_H

#include "gpu/kernels/common.h"

constant constexpr int attn_res_ns = NN_ATTN_RES_MAX_SRC;
constant bool fc_attn_res_norm [[function_constant(NN_FC_ATTN_RES_NORM)]];
constant bool attn_res_norm = is_function_constant_defined(fc_attn_res_norm) && fc_attn_res_norm;

/* out = sum_i softmax_i(Q . rms(s_i) / sqrt(D)) rms(s_i) over sources s_i < n at src + i sstride,
 * D = 4 n4, by one threadgroup of NN_ATTN_RES_TG threads. Q . rms(s_i) = (Q . s_i) * inv_i, so one
 * pass over the sources yields both the norms and the logits; the sources are then read again for
 * the weighted sum. §6: all of it in f32, normalized sources are not rounded. mutate leaves inv_i
 * out of the mix. Returns this thread's share of |out|^2. */
static inline float attn_res_query(device const float4 *src,
                                   uint sstride,
                                   device const float4 *q,
                                   device float4 *out,
                                   uint n4,
                                   int n,
                                   int D,
                                   float eps,
                                   bool mutate,
                                   threadgroup float (*part)[2 * attn_res_ns],
                                   uint ti,
                                   uint sg,
                                   uint lane) {
    float ss[attn_res_ns], dt[attn_res_ns];
    for (int s = 0; s < attn_res_ns; s++) ss[s] = dt[s] = 0;
    for (uint i = ti; i < n4; i += NN_ATTN_RES_TG) {
        const float4 qv = q[i];
        for (int s = 0; s < attn_res_ns; s++) {
            if (s < n) {
                const float4 v = src[s * sstride + i];
                ss[s] += dot(v, v);
                dt[s] += dot(qv, v);
            }
        }
    }

    for (int s = 0; s < attn_res_ns; s++) {
        const float a0 = simd_sum(ss[s]), a1 = simd_sum(dt[s]);
        if (lane == 0) {
            part[sg][s] = a0;
            part[sg][attn_res_ns + s] = a1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float scale = rsqrt((float)D);
    float inv[attn_res_ns], wt[attn_res_ns];
    for (int s = 0; s < attn_res_ns; s++) {
        float sss = 0, dts = 0;
        for (uint g = 0; g < NN_ATTN_RES_TG / 32; g++) {
            sss += part[g][s];
            dts += part[g][attn_res_ns + s];
        }
        inv[s] = rsqrt(sss / (float)D + eps);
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
    for (int s = 0; s < attn_res_ns; s++) wt[s] = wt[s] / sum * (mutate ? 1.0f : inv[s]);

    float sq = 0;
    for (uint i = ti; i < n4; i += NN_ATTN_RES_TG) {
        float4 acc = 0;
        for (int s = 0; s < attn_res_ns; s++)
            if (s < n) acc += wt[s] * src[s * sstride + i];
        sq += dot(acc, acc);
        out[i] = acc;
    }
    return sq;
}

/* NN_FC_ATTN_RES_NORM: out = bf16(gamma * rms(out)) with rmsnorm_w's threadgroup size and summation
 * order, so the result is bit-identical to the two launches; sq is this thread's share of |out|^2, nrm
 * NN_ATTN_RES_TG / 32 floats */
static inline void attn_res_rmsw(device float4 *out,
                                 uint n4,
                                 int D,
                                 float sq,
                                 float eps,
                                 device const bfloat4 *gamma,
                                 threadgroup float *nrm,
                                 uint ti,
                                 uint sg,
                                 uint lane) {
    static_assert(NN_ATTN_RES_TG == NN_RMSW_TG, "rmsnorm_w's summation order");
    sq = simd_sum(sq);
    if (lane == 0) nrm[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sq = 0;
    for (uint s = 0; s < NN_ATTN_RES_TG / 32; s++) sq += nrm[s];
    const float iv = rsqrt(sq / (float)D + eps);
    for (uint i = ti; i < n4; i += NN_ATTN_RES_TG) out[i] = bf16_round(float4(gamma[i]) * (out[i] * iv));
}

#endif
