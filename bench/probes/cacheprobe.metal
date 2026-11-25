#include <metal_stdlib>
using namespace metal;

/* Pointer-chase slots are 128 bytes apart (32 uints); a slot holds the index of the next slot. */
constant constexpr uint cp_stride = 32;

/* Grid-strided float4 reads of the working set, `passes` times, one sum per simdgroup. */
kernel void bw_read(const device float4 *x [[buffer(0)]],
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

/* One dependent load chain, run by a single thread. */
kernel void chase_one(const device uint *next [[buffer(0)]],
                      device uint *out [[buffer(1)]],
                      constant uint &steps [[buffer(2)]],
                      constant uint &start [[buffer(3)]]) {
    uint i = start;
    for (uint k = 0; k < steps; k++) i = next[(ulong)i * cp_stride];
    out[0] = i;
}

/* 32 independent chains, one per lane, each over its own contiguous chunk of the working set. */
kernel void chase_simd(const device uint *next [[buffer(0)]],
                       device uint *out [[buffer(1)]],
                       constant uint &steps [[buffer(2)]],
                       constant uint &chunk [[buffer(3)]],
                       uint lane [[thread_index_in_threadgroup]]) {
    uint i = lane * chunk;
    for (uint k = 0; k < steps; k++) i = next[(ulong)i * cp_stride];
    out[lane] = i;
}
