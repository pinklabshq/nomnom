#include <metal_stdlib>
using namespace metal;

#define NT (1024u * 256u)

kernel void buf_sum(const device uint4 *src [[buffer(0)]],
                    device uint *out [[buffer(1)]],
                    constant uint &n [[buffer(2)]],
                    uint gid [[thread_position_in_grid]]) {
    uint acc = 0;
    for (uint i = gid; i < n; i += NT) {
        uint4 v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    out[gid] = acc;
}

kernel void tex_sum(texture2d<uint, access::read> tex [[texture(0)]],
                    device uint *out [[buffer(1)]],
                    constant uint &n [[buffer(2)]],
                    uint gid [[thread_position_in_grid]]) {
    uint acc = 0;
    for (uint i = gid; i < n; i += NT) {
        uint4 v = tex.read(uint2(i & 4095u, i >> 12));
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    out[gid] = acc;
}
