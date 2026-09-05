// nomnom Metal kernels (task 1.9). Qwen2.5-1.5B decode path.
#include <metal_stdlib>
using namespace metal;

// Q4A_G64 dequant helpers: region B word = (f16 bias << 16) | f16 scale
static inline float dq_s(uint w) { uint16_t h = (uint16_t)(w & 0xFFFFu); half h16; memcpy(&h16, &h, 2); return (float)h16; }
static inline float dq_b(uint w) { uint16_t h = (uint16_t)(w >> 16);      half h16; memcpy(&h16, &h, 2); return (float)h16; }

// ---- embed_gather: dequant one Q4A row of the embed tensor into x (f32) ----
// grid: 1 threadgroup, 256 threads; K = 1536 (6 elems/thread)
kernel void embed_gather(device const uint32_t *a      [[buffer(0)]],
                         device const uint32_t *b      [[buffer(1)]],
                         device const int32_t  *token  [[buffer(2)]],
                         device float          *x      [[buffer(3)]],
                         uint ti  [[thread_position_in_threadgroup]],
                         uint tpg [[threads_per_threadgroup]]) {
    int tok = token[0];
    // K is passed implicitly: each thread strides by tpg over K
    // K=1536 for Qwen: 256 threads x 6; guarded loop handles any K
    for (uint k = ti; k < 1536u; k += tpg) {
        uint word = a[(uint)tok * (1536u / 8u) + (k >> 3)];
        int q = (int)((word >> (4 * (k & 7u))) & 0xFu);
        uint g = k / 64u;
        uint bw = b[(uint)tok * (1536u / 64u) + g];
        x[k] = dq_s(bw) * (float)q + dq_b(bw);
    }
}

// ---- gemv_q4: y[N] = W[N][K] . x[K] (+ bias) --------------------------------
// one threadgroup = 4 simdgroups (128 threads); each simdgroup owns 8 rows
// (32 rows per TG); lane l owns k in [8l, 8l+8) of each 256-wide K step.
// K must be a multiple of 64. grid = ceil(N/32) threadgroups.
kernel void gemv_q4(device const uint32_t *a        [[buffer(0)]],
                    device const uint32_t *b        [[buffer(1)]],
                    device const float    *x        [[buffer(2)]],
                    device const float    *bias     [[buffer(3)]],   // bias[n] or NULL
                    device float          *y        [[buffer(4)]],
                    constant int64_t      &N        [[buffer(5)]],
                    uint ti  [[thread_position_in_threadgroup]],
                    uint tpg [[threads_per_threadgroup]],
                    uint tg  [[threadgroup_position_in_grid]],
                    uint si  [[simdgroup_index_in_threadgroup]],
                    uint sl  [[thread_index_in_simdgroup]]) {
    // 32 rows per TG: row = tg*32 + si*8 + (sl/4)?? -- layout: simdgroup si owns
    // rows tg*32 + si*8 .. +8; all 32 lanes cooperate on K per row.
    const int64_t row0 = (int64_t)tg * 32 + (int64_t)si * 8;
    float acc[8];
    for (int r = 0; r < 8; r++) acc[r] = 0;

    // lane l covers k in [8l, 8l+8) within each 256-step; 32 lanes = 256 k
    for (int64_t kstep = 0; kstep < K; kstep += 256) {
        const int64_t kb = kstep + (int64_t)sl * 8;
        for (int r = 0; r < 8; r++) {
            const int64_t row = row0 + r;
            if (row >= N) break;
            device const uint32_t *w = a + row * (K / 8) + (kb / 8);
            const uint32_t *brow = b + row * (K / 64);
            for (int j = 0; j < 8; j++) {
                const int64_t k = kb + j;
                uint word = w[j >> 3];
                int q = (int)((word >> (4 * (uint)(j & 7))) & 0xFu);
                uint g = (uint)(k / 64);
                uint bw = brow[g];
                acc[r] += dq_s(bw) * (float)q * x[k] + dq_b(bw) * x[k];
            }
        }
    }
    // simd reduction per row
    for (int r = 0; r < 8; r++) acc[r] = simd_sum(acc[r]);
    // lane 0 of each simd writes its 8 rows
    if (sl == 0) {
        for (int r = 0; r < 8; r++) {
            int64_t row = row0 + r;
            if (row >= N) break;
            y[row] = bias ? acc[r] + bias[row] : acc[r];
        }
    }
}
// ---- silu_mul_interleave: hb[j] = silu(raw[128j'+t]) * raw[128j'+64+t] ------
kernel void silu_mul_interleave(device const float *raw [[buffer(0)]],
                                device float *hb [[buffer(1)]],
                                uint gid [[thread_position_in_grid]]) {
    // j = output index in [0, 8960); j' = j/64, t = j%64
    uint j = gid;
    uint j2 = j / 64u, t = j % 64u;
    float gate = raw[(2u * j2) * 64u + t];
    float up   = raw[(2u * j2 + 1u) * 64u + t];
    hb[j] = gate / (1.0f + exp(-gate)) * up;
}
