#include "gpu/kernels/common.h"
#include "gpu/kernels/rows.h"

/* below every softcapped logit; fast math rules out infinities (docs/kernels.md §1.2) */
constant constexpr float argmax_low = -1.0e30f;

static inline bool argmax_better(float v, uint i, float bv, uint bi) { return v > bv || (v == bv && i < bi); }

/* the threadgroup's best (value, index) pair, in thread 0; argmax_better is a total order, so the
 * result does not depend on the order of the reduction */
static inline void argmax_reduce(
    thread float &best, thread uint &besti, threadgroup float *bv, threadgroup uint *bi, uint ti, uint sl, uint si) {
    for (uint off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(best, off);
        const uint oi = simd_shuffle_down(besti, off);
        if (sl + off < 32 && argmax_better(ov, oi, best, besti)) {
            best = ov;
            besti = oi;
        }
    }
    if (sl == 0) {
        bv[si] = best;
        bi[si] = besti;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti == 0)
        for (uint s = 1; s < NN_ARGMAX_TG / 32; s++)
            if (argmax_better(bv[s], bi[s], best, besti)) {
                best = bv[s];
                besti = bi[s];
            }
}

/* Threadgroup b of nb scans one contiguous slice of logits [V] and leaves its best in part; the
 * threadgroup that finishes last reduces the slices into *out. */
static inline void argmax_slices(device const float *logits,
                                 uint V,
                                 device int32_t *out,
                                 coherent(device) device nn_argmax_part *part,
                                 threadgroup float *bv,
                                 threadgroup uint *bi,
                                 threadgroup bool *last,
                                 uint b,
                                 uint nb,
                                 uint ti,
                                 uint sl,
                                 uint si) {
    static_assert(NN_ARGMAX_TGS <= NN_ARGMAX_TG, "one thread per slice in the final reduction");
    const uint len = (V + nb - 1) / nb, lo = b * len, hi = min(V, lo + len);
    float best = argmax_low;
    uint besti = 0xFFFFFFFFu;
    for (uint i = lo + ti; i < hi; i += NN_ARGMAX_TG) {
        const float v = logits[i];
        if (argmax_better(v, i, best, besti)) {
            best = v;
            besti = i;
        }
    }
    argmax_reduce(best, besti, bv, bi, ti, sl, si);
    if (ti == 0) {
        part->v[b] = best;
        part->i[b] = besti;
    }

    /* the router's handoff: both device fences are needed for the last threadgroup to see every slice */
    threadgroup_barrier(mem_flags::mem_device);
    if (ti == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        device atomic_uint *done = (device atomic_uint *)&part->done;
        *last = atomic_fetch_add_explicit(done, 1u, memory_order_relaxed) == nb - 1;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!*last) return;

    best = ti < nb ? part->v[ti] : argmax_low;
    besti = ti < nb ? part->i[ti] : 0xFFFFFFFFu;
    argmax_reduce(best, besti, bv, bi, ti, sl, si);
    if (ti == 0) {
        *out = (int32_t)besti;
        atomic_store_explicit((device atomic_uint *)&part->done, 0u, memory_order_relaxed);
    }
}

/* Threadgroup b scans one contiguous slice; one threadgroup reading all of the logits takes longer
 * than the cross-threadgroup handoff. */
kernel void argmax(device const float *logits [[buffer(NN_ARGMAX_BUF_LOGITS)]],
                   device int32_t *ring [[buffer(NN_ARGMAX_BUF_RING)]],
                   constant nn_argmax_args &args [[buffer(NN_ARGMAX_BUF_ARGS)]],
                   coherent(device) device nn_argmax_part *part [[buffer(NN_ARGMAX_BUF_PART)]],
                   uint b [[threadgroup_position_in_grid]],
                   uint nb [[threadgroups_per_grid]],
                   uint ti [[thread_position_in_threadgroup]],
                   uint sl [[thread_index_in_simdgroup]],
                   uint si [[simdgroup_index_in_threadgroup]]) {
    threadgroup float bv[NN_ARGMAX_TG / 32];
    threadgroup uint bi[NN_ARGMAX_TG / 32];
    threadgroup bool last;
    argmax_slices(logits, (uint)args.V, ring + args.ring_slot, part, bv, bi, &last, b, nb, ti, sl, si);
}

kernel void argmax_rows(device const float *logits [[buffer(NN_ARGMAX_BUF_LOGITS)]],
                        device int32_t *ring [[buffer(NN_ARGMAX_BUF_RING)]],
                        constant nn_argmax_args &args [[buffer(NN_ARGMAX_BUF_ARGS)]],
                        coherent(device) device nn_argmax_part *part [[buffer(NN_ARGMAX_BUF_PART)]],
                        uint2 b [[threadgroup_position_in_grid]],
                        uint2 nb [[threadgroups_per_grid]],
                        uint2 tid [[thread_position_in_threadgroup]],
                        uint sl [[thread_index_in_simdgroup]],
                        uint si [[simdgroup_index_in_threadgroup]]) {
    threadgroup float bv[NN_ARGMAX_TG / 32];
    threadgroup uint bi[NN_ARGMAX_TG / 32];
    threadgroup bool last;
    const uint V = (uint)args.V, r = b.y;
    device const float *row = logits + (size_t)r * (rows_mutate ? V - 1 : V);
    argmax_slices(row, V, ring + args.ring_slot + r, part + r, bv, bi, &last, b.x, nb.x, tid.x, sl, si);
}
