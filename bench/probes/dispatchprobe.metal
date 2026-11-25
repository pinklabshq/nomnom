#include <metal_stdlib>
using namespace metal;

kernel void tiny(device float *y [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    y[gid] = y[gid] * 1.0001f + 1.0f;
}

kernel void
fma_chain(device float *y [[buffer(0)]], constant uint &n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    float x = y[gid];
    for (uint i = 0; i < n; i++) x = fma(x, 1.0000001f, 1e-7f);
    y[gid] = x;
}

kernel void stream_region(const device float4 *x [[buffer(0)]],
                          device float *out [[buffer(1)]],
                          constant uint &n4 [[buffer(2)]],
                          constant uint &nthreads [[buffer(3)]],
                          uint gid [[thread_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint tg [[threadgroup_position_in_grid]]) {
    float4 acc = 0.0f;
    for (uint j = gid; j < n4; j += nthreads) acc += x[j];
    float s = acc.x + acc.y + acc.z + acc.w;
    s = simd_sum(s);
    if ((tid & 31u) == 0u) out[tg * 8u + (tid >> 5u)] = s;
}
