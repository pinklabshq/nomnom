/* The P9 message-gate norms shared by msg_gate_down, msg_gate_down_q and msg_norm (docs/inkling2.md P9). */
#ifndef NN_KERNELS_MSG_H
#define NN_KERNELS_MSG_H

#include "gpu/kernels/common.h"

/* (1 / rms(x), 1 / rms(m)) over D = 4 n4 elements, eps inside the root; the NT threads of the
 * threadgroup sum in one fixed order, so every caller with the same NT gets the same bits */
template <uint NT>
static inline float2 msg_inv_rms(device const float4 *x,
                                 device const float4 *m,
                                 uint n4,
                                 int D,
                                 float eps,
                                 threadgroup float2 *part,
                                 uint ti,
                                 uint sg,
                                 uint lane) {
    float sx = 0, sm = 0;
    for (uint i = ti; i < n4; i += NT) {
        const float4 u = x[i], v = m[i];
        sx += dot(u, u);
        sm += dot(v, v);
    }
    sx = simd_sum(sx);
    sm = simd_sum(sm);
    if (lane == 0) part[sg] = float2(sx, sm);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 ss = 0;
    for (uint s = 0; s < NT / 32; s++) ss += part[s];
    return float2(rsqrt(ss.x / (float)D + eps), rsqrt(ss.y / (float)D + eps));
}

#endif
