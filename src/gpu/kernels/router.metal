#include "gpu/kernels/quant.h"

/* One simdgroup per expert row computes z (f32, §6). The threadgroup that finishes last, found
 * with a device-scope counter, sees every z and selects; one launch per visit. */
kernel void router(
    device const uint4 *w [[buffer(NN_ROUTER_BUF_W)]],
    device const float *bias [[buffer(NN_ROUTER_BUF_BIAS)]],
    device const float4 *y [[buffer(NN_ROUTER_BUF_Y)]],
    coherent(device) device nn_route *rt [[buffer(NN_ROUTER_BUF_ROUTE)]],
    constant nn_router_args &a [[buffer(NN_ROUTER_BUF_ARGS)]],
    uint tg [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    const int e = (int)tg * NN_ROUTER_ROWS_PER_TG + (int)sg;
    if (e < a.E) {
        const uint kv = (uint)a.D / 8;
        device const uint4 *row = w + (ulong)e * kv;
        float acc = 0;
        for (uint c = lane; c < kv; c += 32) {
            float4 w0, w1;
            bf16x8(row[c], w0, w1);
            acc += dot(w0, y[2 * c]) + dot(w1, y[2 * c + 1]);
        }
        acc = simd_sum(acc);
        if (lane == 0) rt->z[e] = acc;
    }

    threadgroup bool last;
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        device atomic_uint *done = (device atomic_uint *)&rt->done;
        last = atomic_fetch_add_explicit(done, 1u, memory_order_relaxed) == ntg - 1;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!last) return;

    /* M2: rank by s + bias, ties to the lower id; selected ids are written in ascending order */
    threadgroup float v[NN_ROUTER_MAX_E], s[NN_ROUTER_MAX_E], ssel[NN_MOE_MAX_K];
    threadgroup int slot[NN_ROUTER_MAX_E];
    for (uint t = tid; t < NN_ROUTER_MAX_E; t += NN_ROUTER_TG) {
        if ((int)t < a.E) {
            const float st = 1.0f / (1.0f + precise::exp(-rt->z[t]));
            s[t] = st;
            v[t] = st + bias[t];
        } else {
            v[t] = -FLT_MAX;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = tid; t < (uint)a.E; t += NN_ROUTER_TG) {
        int rank = 0;
        for (int j = 0; j < a.E; j++) rank += v[j] > v[t] || (v[j] == v[t] && j < (int)t);
        slot[t] = rank < a.k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = tid; t < (uint)a.E; t += NN_ROUTER_TG) {
        if (!slot[t]) continue;
        int n = 0;
        for (uint j = 0; j < t; j++) n += slot[j];
        rt->ids[n] = (int)t;
        /* ambiguity 21: the weights use the unbiased score */
        ssel[n] = q_mutate ? v[t] : s[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float sum = 0;
        for (int j = 0; j < a.k; j++) sum += ssel[j];
        for (int j = 0; j < a.k; j++) rt->w[j] = ssel[j] / (sum + 1e-20f) * a.route_scale;
        atomic_store_explicit((device atomic_uint *)&rt->done, 0u, memory_order_relaxed);
    }
}
