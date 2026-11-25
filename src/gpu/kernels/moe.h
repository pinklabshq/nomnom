/* Router selection and the expert activation, shared by the decode (router.metal, moe.metal) and
 * prefill (moe_prefill.metal) MoE kernels (docs/inkling2.md §3.4). */
#ifndef NN_KERNELS_MOE_H
#define NN_KERNELS_MOE_H

#include "gpu/kernels/common.h"

/* M2: k rounds of argmax over the biased scores vt, ties to the lower id, thread tid owning expert
 * tid (one threadgroup of NN_ROUTER_TG threads). The selected experts take slots in ascending id
 * order; slot n's weight score goes to ssel[n] (ambiguity 21: the unbiased st, or vt when mutate).
 * Returns tid's slot, -1 when not selected. pm, pi, pc: NN_ROUTER_TG / 32 entries. */
static inline int route_select(float st,
                               float vt,
                               int k,
                               bool mutate,
                               threadgroup float *pm,
                               threadgroup uint *pi,
                               threadgroup uint *pc,
                               threadgroup float *ssel,
                               uint tid,
                               uint sg,
                               uint lane) {
    static_assert(NN_ROUTER_TG >= NN_ROUTER_MAX_E, "one thread per expert");
    float cur = vt;
    bool sel = false;
    for (int r = 0; r < k; r++) {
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

    const simd_vote vote = simd_ballot(sel);
    const uint below = popcount((uint)((ulong)vote & ((1ul << lane) - 1)));
    if (lane == 0) pc[sg] = popcount((uint)(ulong)vote);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int n = -1;
    if (sel) {
        n = (int)below;
        for (uint g = 0; g < sg; g++) n += (int)pc[g];
        ssel[n] = mutate ? vt : st;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return n;
}

/* M3: w_j = route_scale s_j / (sum_j s_j + 1e-20) for the k scores of route_select */
static inline float route_denom(threadgroup const float *ssel, int k) {
    float sum = 0;
    for (int j = 0; j < k; j++) sum += ssel[j];
    return sum + 1e-20f;
}

constant bool fc_route_prune [[function_constant(NN_FC_ROUTE_PRUNE)]];
constant bool route_prune = is_function_constant_defined(fc_route_prune) && fc_route_prune;

/* NN_FC_ROUTE_PRUNE: the slots of the k weights w to keep, as a bit mask (gpu/abi.h, router) */
static inline uint route_keep(threadgroup const float *w, int k, int keep_k, float min_rel, float min_abs, float mass) {
    float tot = 0;
    for (int j = 0; j < k; j++) tot += w[j];
    uint kept = 0;
    float have = 0, top = 0;
    for (int r = 0; r < k; r++) {
        int b = -1;
        for (int j = 0; j < k; j++)
            if (!(kept >> j & 1u) && !(b >= 0 && w[j] <= w[b])) b = j;
        const float wn = precise::divide(w[b], tot);
        if (r == 0) top = wn;
        else if ((keep_k > 0 && r >= keep_k) || wn < min_rel * top || wn < min_abs || (mass > 0 && have >= mass)) break;
        kept |= 1u << b;
        have += wn;
    }
    return kept;
}

/* M4, §6: the expert GEMM outputs g, u are bf16; the activation runs in f32 on them and rounds
 * (M:768-771) */
static inline float moe_act(float g, float u) {
    const float gc = 4.0f * precise::tanh(precise::divide(g, 4.0f));
    const float uc = 25.0f * precise::tanh(precise::divide(u, 25.0f));
    return bf16_round(gc * precise::divide(1.0f, 1.0f + precise::exp(-g)) * uc);
}

#endif
