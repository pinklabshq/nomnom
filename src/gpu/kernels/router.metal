#include "gpu/kernels/moe.h"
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

    /* M2-M3: thread t owns expert t */
    threadgroup float pm[NN_ROUTER_TG / 32], ssel[NN_MOE_MAX_K];
    threadgroup uint pi[NN_ROUTER_TG / 32], pc[NN_ROUTER_TG / 32];
    const bool live = (int)tid < a.E;
    const float st = live ? precise::divide(1.0f, 1.0f + precise::exp(-rt->z[tid])) : 0.0f;
    const float vt = live ? st + bias[tid] : -FLT_MAX;
    const int slot = route_select(st, vt, a.k, q_mutate, pm, pi, pc, ssel, tid, sg, lane);
    if (!route_prune) {
        if (slot >= 0) rt->ids[slot] = (int)tid;
        if (tid == 0) {
            const float den = route_denom(ssel, a.k);
            for (int j = 0; j < a.k; j++) rt->w[j] = precise::divide(ssel[j], den) * a.route_scale;
            atomic_store_explicit((device atomic_uint *)&rt->done, 0u, memory_order_relaxed);
        }
        return;
    }
    threadgroup float wsel[NN_MOE_MAX_K];
    threadgroup uint keep;
    if (tid == 0) {
        const float den = route_denom(ssel, a.k);
        for (int j = 0; j < a.k; j++) wsel[j] = precise::divide(ssel[j], den) * a.route_scale;
        keep = route_keep(wsel, a.k, a.keep_k, a.min_rel, a.min_abs, a.mass);
        float tot = 0, kt = 0;
        for (int j = 0; j < a.k; j++) {
            tot += wsel[j];
            kt += keep >> j & 1u ? wsel[j] : 0.0f;
        }
        const float sc = a.renorm ? precise::divide(tot, kt) : 1.0f;
        for (int j = 0; j < a.k; j++) rt->w[j] = keep >> j & 1u ? wsel[j] * sc : 0.0f;
        atomic_store_explicit((device atomic_uint *)&rt->done, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot >= 0) rt->ids[slot] = keep >> slot & 1u ? (int)tid : -1;
}
