/* The bf16 row-dot core shared by gemv_bf16 and gemv_seg_bf16. */
#ifndef NN_KERNELS_GEMV_H
#define NN_KERNELS_GEMV_H

#include "gpu/kernels/common.h"

static inline float gemv_dot8(uint4 u, float4 x0, float4 x1, bool mutate) {
    if (mutate) u = (u << 16) | (u >> 16);
    float4 w0, w1;
    bf16x8(u, w0, w1);
    return dot(w0, x0) + dot(w1, x1);
}

/* One lane's share of R row dots of K = 8 kv: KS simdgroups take interleaved 512-byte slices of
 * each row (each lane loads 16 bytes = 8 bf16 per row per step), simdgroup ks the slices
 * ks, ks + KS, ...; acc[r] is the lane's partial sum. Splitting K shortens each simdgroup's chain
 * of dependent loads, which bounds small-N latency. */
template <int R, int KS>
static inline void bf16_rows_dot(device const uint4 *const thread *wr,
                                 device const float4 *x,
                                 uint kv,
                                 uint ks,
                                 uint lane,
                                 bool mutate,
                                 thread float *acc) {
    constexpr int unroll = 3;
    constexpr uint step = 32 * KS;
    for (int r = 0; r < R; r++) acc[r] = 0;
    uint c = ks * 32 + lane;
    for (; c + step * (unroll - 1) < kv; c += step * unroll) {
        uint4 u[unroll][R];
        for (int s = 0; s < unroll; s++)
            for (int r = 0; r < R; r++) u[s][r] = wr[r][c + step * s];
        for (int s = 0; s < unroll; s++) {
            const float4 x0 = x[2 * (c + step * s)], x1 = x[2 * (c + step * s) + 1];
            for (int r = 0; r < R; r++) acc[r] += gemv_dot8(u[s][r], x0, x1, mutate);
        }
    }
    for (; c < kv; c += step) {
        const float4 x0 = x[2 * c], x1 = x[2 * c + 1];
        for (int r = 0; r < R; r++) acc[r] += gemv_dot8(wr[r][c], x0, x1, mutate);
    }
}

#endif
