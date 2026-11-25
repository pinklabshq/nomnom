#include <metal_stdlib>
using namespace metal;

/* Grid-strided float4 read, `passes` sweeps over the buffer, one sum per simdgroup. */
kernel void read_sum(const device float4 *x [[buffer(0)]],
                     device float *out [[buffer(1)]],
                     constant uint &n4 [[buffer(2)]],
                     constant uint &nthreads [[buffer(3)]],
                     constant uint &passes [[buffer(4)]],
                     constant uint &ngroups [[buffer(5)]],
                     uint gid [[thread_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint tg [[threadgroup_position_in_grid]]) {
    float4 acc = 0;
    for (uint p = 0; p < passes; p++)
        for (uint j = gid; j < n4; j += nthreads) acc += x[j];
    float s = acc.x + acc.y + acc.z + acc.w;
    s = simd_sum(s);
    if ((tid & 31) == 0) out[tg * ngroups + (tid >> 5)] = s;
}

/* Latency-bound chain of dependent FMAs, one threadgroup; thread 0 publishes k + 1 when the chain ends.
   The published value depends on the chain so the loop cannot be moved past the atomic store. */
kernel void chain_step(device atomic_uint *progress [[buffer(0)]],
                       device float *sink [[buffer(1)]],
                       constant uint &iters [[buffer(2)]],
                       constant uint &k [[buffer(3)]],
                       uint tid [[thread_index_in_threadgroup]]) {
    float a = 1.0f + (float)tid;
    for (uint i = 0; i < iters; i++) a = fma(a, 1.0000001f, 1e-7f);
    sink[tid] = a;
    uint done = k + 1;
    if (a < 0.0f) done = 0;
    if (tid == 0) atomic_store_explicit(progress, done, memory_order_relaxed);
}
