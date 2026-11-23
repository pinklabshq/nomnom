#include "gpu/kernels/quant.h"

/* One simdgroup per expert row computes z (f32, §6). The threadgroup that finishes last, found
 * with a device-scope counter, sees every z and selects; one launch per visit. */
kernel void router(device const uint4 *w [[buffer(NN_ROUTER_BUF_W)]],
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
        uint c = lane;
        for (; c + 64 < kv; c += 96) {
            const uint4 u0 = row[c], u1 = row[c + 32], u2 = row[c + 64];
            float4 w0, w1;
            bf16x8(u0, w0, w1);
            acc += dot(w0, y[2 * c]) + dot(w1, y[2 * c + 1]);
            bf16x8(u1, w0, w1);
            acc += dot(w0, y[2 * c + 64]) + dot(w1, y[2 * c + 65]);
            bf16x8(u2, w0, w1);
            acc += dot(w0, y[2 * c + 128]) + dot(w1, y[2 * c + 129]);
        }
        for (; c < kv; c += 32) {
            float4 w0, w1;
            bf16x8(row[c], w0, w1);
            acc += dot(w0, y[2 * c]) + dot(w1, y[2 * c + 1]);
        }
        acc = simd_sum(acc);
        if (lane == 0) rt->z[e] = acc;
    }

    /* both device fences are needed: without them the last threadgroup can read stale z */
    threadgroup bool last;
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        device atomic_uint *done = (device atomic_uint *)&rt->done;
        last = atomic_fetch_add_explicit(done, 1u, memory_order_relaxed) == ntg - 1;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    /* mem_device too: the other threads of the last threadgroup read z after this barrier */
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!last) return;

    /* M2: k rounds of argmax over s + bias, ties to the lower id. Thread t owns expert t. */
    threadgroup float pm[NN_ROUTER_TG / 32], ssel[NN_MOE_MAX_K];
    threadgroup uint pi[NN_ROUTER_TG / 32], pc[NN_ROUTER_TG / 32];
    static_assert(NN_ROUTER_TG >= NN_ROUTER_MAX_E, "one thread per expert");
    const bool live = (int)tid < a.E;
    const float st = live ? precise::divide(1.0f, 1.0f + precise::exp(-rt->z[tid])) : 0.0f;
    const float vt = live ? st + bias[tid] : -FLT_MAX;
    float cur = vt;
    bool sel = false;
    for (int r = 0; r < a.k; r++) {
        const float m = simd_max(cur);
        const uint idx = simd_min(cur == m ? tid : 0xffffu);
        if (lane == 0) {
            pm[sg] = m;
            pi[sg] = idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bm = pm[0];
        uint bi = pi[0];
        for (uint g = 1; g < NN_ROUTER_TG / 32; g++)
            if (pm[g] > bm) {
                bm = pm[g];
                bi = pi[g];
            }
        if (tid == bi) {
            sel = true;
            cur = -FLT_MAX;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* selected experts in ascending id order */
    const simd_vote vote = simd_ballot(sel);
    const uint below = popcount((uint)((ulong)vote & ((1ul << lane) - 1)));
    if (lane == 0) pc[sg] = popcount((uint)(ulong)vote);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sel) {
        uint n = below;
        for (uint g = 0; g < sg; g++) n += pc[g];
        rt->ids[n] = (int)tid;
        /* ambiguity 21: the weights use the unbiased score */
        ssel[n] = q_mutate ? vt : st;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float sum = 0;
        for (int j = 0; j < a.k; j++) sum += ssel[j];
        for (int j = 0; j < a.k; j++) rt->w[j] = precise::divide(ssel[j], sum + 1e-20f) * a.route_scale;
        atomic_store_explicit((device atomic_uint *)&rt->done, 0u, memory_order_relaxed);
    }
}
