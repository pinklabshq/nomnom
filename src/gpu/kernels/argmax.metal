#include "gpu/kernels/common.h"

static inline bool better(float v, uint i, float bv, uint bi) { return v > bv || (v == bv && i < bi); }

kernel void argmax(device const float *logits [[buffer(NN_ARGMAX_BUF_LOGITS)]],
                   device int32_t *ring [[buffer(NN_ARGMAX_BUF_RING)]],
                   device atomic_uint *seq [[buffer(NN_ARGMAX_BUF_SEQ)]],
                   constant nn_argmax_args &args [[buffer(NN_ARGMAX_BUF_ARGS)]],
                   uint ti [[thread_position_in_threadgroup]],
                   uint tpg [[threads_per_threadgroup]],
                   uint sl [[thread_index_in_simdgroup]],
                   uint si [[simdgroup_index_in_threadgroup]]) {
    float best = -INFINITY;
    uint besti = 0xFFFFFFFFu;
    for (uint i = ti; i < (uint)args.V; i += tpg) {
        float v = logits[i];
        if (better(v, i, best, besti)) {
            best = v;
            besti = i;
        }
    }
    for (uint off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best, off);
        uint oi = simd_shuffle_down(besti, off);
        if (sl + off < 32 && better(ov, oi, best, besti)) {
            best = ov;
            besti = oi;
        }
    }
    threadgroup float bv[NN_ARGMAX_TG / 32];
    threadgroup uint bi[NN_ARGMAX_TG / 32];
    if (sl == 0) {
        bv[si] = best;
        bi[si] = besti;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti == 0) {
        uint n = tpg / 32;
        float b = bv[0];
        uint b_i = bi[0];
        for (uint s = 1; s < n; s++)
            if (better(bv[s], bi[s], b, b_i)) {
                b = bv[s];
                b_i = bi[s];
            }
        ring[args.ring_slot] = (int32_t)b_i;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (ti == 0) atomic_store_explicit(seq, args.seq_value, memory_order_relaxed);
}
