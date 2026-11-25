#include <metal_stdlib>
using namespace metal;

struct gp_chunk {
    uint buf;
    uint pad;
    ulong base;
    ulong bytes;
    ulong start;
    ulong ntgs;
};

/* One threadgroup reads a contiguous 16 KB span of one chunk: 256 threads x 4 uint4, so a simdgroup
 * covers 512 B per load and each thread keeps 4 loads in flight. Chunk selection is a scan of the
 * per-chunk threadgroup start indices; the pointer comes from the buffer bound at that index. */
kernel void gp_read(const device uint4 *b0 [[buffer(0)]],
                    const device uint4 *b1 [[buffer(1)]],
                    const device uint4 *b2 [[buffer(2)]],
                    const device uint4 *b3 [[buffer(3)]],
                    const device uint4 *b4 [[buffer(4)]],
                    const device uint4 *b5 [[buffer(5)]],
                    const device uint4 *b6 [[buffer(6)]],
                    const device uint4 *b7 [[buffer(7)]],
                    const device uint4 *b8 [[buffer(8)]],
                    const device uint4 *b9 [[buffer(9)]],
                    const device uint4 *b10 [[buffer(10)]],
                    const device uint4 *b11 [[buffer(11)]],
                    const device uint4 *b12 [[buffer(12)]],
                    const device uint4 *b13 [[buffer(13)]],
                    const device uint4 *b14 [[buffer(14)]],
                    const device uint4 *b15 [[buffer(15)]],
                    constant gp_chunk *chunks [[buffer(16)]],
                    constant uint &nchunks [[buffer(17)]],
                    constant uint &bptg [[buffer(18)]],
                    device float *out [[buffer(19)]],
                    uint tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    const device uint4 *bufs[16] = {b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15};
    uint c = 0;
    for (uint i = 1; i < nchunks; i++)
        if (tg >= (uint)chunks[i].start) c = i;
    const gp_chunk ch = chunks[c];
    const ulong off = (ulong)(tg - (uint)ch.start) * (ulong)bptg;
    const uint nvec = (uint)(min((ulong)bptg, ch.bytes - off) >> 4);
    const device uint4 *p = (const device uint4 *)((const device char *)bufs[ch.buf] + ch.base + off);
    uint4 acc = uint4(0);
    const uint i0 = tid, i1 = tid + 256u, i2 = tid + 512u, i3 = tid + 768u;
    if (i0 < nvec) acc += p[i0];
    if (i1 < nvec) acc += p[i1];
    if (i2 < nvec) acc += p[i2];
    if (i3 < nvec) acc += p[i3];
    uint s = acc.x + acc.y + acc.z + acc.w;
    s = simd_sum(s);
    if ((tid & 31u) == 0) out[tg * 8u + (tid >> 5)] = (float)s;
}
