/* Metal backend - MPS bootstrap.
 *
 * On macOS this implements matmul_f32 and matmul_f32_T using
 * MPSMatrixMultiplication. Wf (the pre-widened f32 weight cache) is used
 * zero-copy when it is page-aligned; otherwise it is copied to a GPU
 * buffer. Inputs and outputs are copied unless they are page-aligned.
 *
 * matmul_bf16 is not implemented yet; it falls back to CPU/Accelerate.
 */
#include "metal.h"
#include "mac_accel.h"
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <Foundation/Foundation.h>
#include <Metal/Metal.h>
#include <MetalPerformanceShaders/MetalPerformanceShaders.h>

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static int g_inited = 0;
static int g_available = 0;

static size_t metal_page_size(void) {
    long ps = sysconf(_SC_PAGESIZE);
    return ps > 0 ? (size_t)ps : 4096;
}

static size_t metal_pad_size(size_t n) {
    size_t ps = metal_page_size();
    return (n + ps - 1) / ps * ps;
}

static int metal_page_aligned(const void *p) {
    return ((uintptr_t)p & (metal_page_size() - 1)) == 0;
}

static int metal_init(void) {
    if (g_inited) return g_available;
    g_inited = 1;
    g_device = MTLCreateSystemDefaultDevice();
    if (!g_device) return 0;
    g_queue = [g_device newCommandQueue];
    if (!g_queue) return 0;
    g_available = 1;
    return 1;
}

/* Wrap a read-only CPU region in an MTLBuffer. Zero-copy when page-aligned
 * and page-padded; otherwise copy to a GPU-private/shared buffer. */
static id<MTLBuffer> metal_buf_ro(const void *p, size_t bytes) {
    if (metal_page_aligned(p)) {
        return [g_device newBufferWithBytesNoCopy:(void *)p
                                           length:(NSUInteger)metal_pad_size(bytes)
                                          options:MTLResourceStorageModeShared
                                      deallocator:nil];
    }
    return [g_device newBufferWithBytes:p
                                 length:(NSUInteger)bytes
                                options:MTLResourceStorageModeShared];
}

/* Wrap a writable CPU region. Returns a GPU-side temporary if the host
 * pointer is not page-aligned; in that case the caller must copy back. */
static id<MTLBuffer> metal_buf_rw(float *p, size_t bytes, int *copied) {
    if (metal_page_aligned(p)) {
        *copied = 0;
        return [g_device newBufferWithBytesNoCopy:p
                                           length:(NSUInteger)metal_pad_size(bytes)
                                          options:MTLResourceStorageModeShared
                                      deallocator:nil];
    }
    *copied = 1;
    return [g_device newBufferWithLength:(NSUInteger)metal_pad_size(bytes)
                                 options:MTLResourceStorageModeShared];
}

/* ---- zero-copy regions: page-aligned host allocations wrapped ONCE ----
 * The resident weight blob and the prefill scratch block are registered by
 * model.c; any pointer inside them binds as (buffer, byte offset) - no copy,
 * no per-call MTLBuffer object. */
#define METAL_MAX_REGIONS 16
typedef struct { const uint8_t *base; size_t len; id<MTLBuffer> buf; } metal_region_t;
static metal_region_t g_regions[METAL_MAX_REGIONS];
static int g_nregions = 0;

void nn_metal_register_region(const void *p, size_t len)
{
    if (!p || !len || !metal_init() || !g_available) return;
    if (!metal_page_aligned(p)) return;            /* contract: page-aligned */
    const size_t plen = metal_pad_size(len);
    for (int i = 0; i < g_nregions; i++)
        if (g_regions[i].base == (const uint8_t *)p) {
            if (g_regions[i].len >= plen) return;  /* already covered */
            nn_metal_unregister_region(p);
            break;
        }
    if (g_nregions >= METAL_MAX_REGIONS) return;
    id<MTLBuffer> b = [g_device newBufferWithBytesNoCopy:(void *)p
                                                  length:(NSUInteger)plen
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
    if (!b) return;
    g_regions[g_nregions].base = (const uint8_t *)p;
    g_regions[g_nregions].len = plen;
    g_regions[g_nregions].buf = b;
    g_nregions++;
}

void nn_metal_unregister_region(const void *p)
{
    for (int i = 0; i < g_nregions; i++)
        if (g_regions[i].base == (const uint8_t *)p) {
            g_regions[i].buf = nil;
            g_nregions--;
            if (i != g_nregions) {
                g_regions[i] = g_regions[g_nregions];
                g_regions[g_nregions].buf = nil;
            }
            g_regions[g_nregions].base = NULL;
            g_regions[g_nregions].len = 0;
            return;
        }
}

/* Resolve a host pointer to (buffer, byte offset): registered region first,
 * then page-aligned zero-copy, else a shared copy (rw callers copy back). */
static id<MTLBuffer> metal_locate(const void *p, size_t bytes, int rw,
                                  size_t *off, int *copied)
{
    *off = 0; *copied = 0;
    const uint8_t *q = (const uint8_t *)p;
    for (int i = 0; i < g_nregions; i++)
        if (q >= g_regions[i].base && q + bytes <= g_regions[i].base + g_regions[i].len) {
            *off = (size_t)(q - g_regions[i].base);
            return g_regions[i].buf;
        }
    if (rw) return metal_buf_rw((float *)p, bytes, copied);
    return metal_buf_ro(p, bytes);
}

/* ---- Phase 2: custom .metal matmul via simdgroup_float8x8 ----
 *
 * C[M x N] = A[M x K] * B[K x N] for row-major f32 (A row stride = K, B row
 * stride = N), all dims multiples of 8 (caller falls back to MPS otherwise).
 * B is the TRANSPOSED weight cache Wf^T [in x out], produced once per unique
 * Wf by a tiny transpose kernel and kept resident on the GPU (weights live on
 * the device; X and Y stay CPU-shared zero-copy). Requires Apple GPU family
 * 9+ (M3/M4); library compiled at first use, stub build reports not-ready.
 */
static const char *const g_metal_src =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "// Wt[j][i] = W[i][j], W row-major [in x out], Wt row-major [out x in]\n"
    "kernel void nn_transpose_f32(const device float *W [[buffer(0)]],\n"
    "                             device float *Wt [[buffer(1)]],\n"
    "                             const device uint2 &dim [[buffer(2)]],\n"
    "                             uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    const uint R = dim.x, C = dim.y;   // R = W rows (= in), C = W cols (= out)\n"
    "    if (gid.x >= R || gid.y >= C) return;\n"
    "    Wt[gid.x * C + gid.y] = W[gid.y * R + gid.x];\n"
    "}\n"
    "// C[M x N] = A[M x K] * B[K x N], all row-major f32, dims %8==0\n"
    "kernel void nn_mm_f32(const device float *A [[buffer(0)]],\n"
    "                      const device float *B [[buffer(1)]],\n"
    "                      device float *C [[buffer(2)]],\n"
    "                      const device uint2 &dims [[buffer(3)]],\n"
    "                      uint2 tg [[threadgroup_position_in_grid]],\n"
    "                      uint2 tl [[thread_position_in_threadgroup]])\n"
    "{\n"
    "    (void)tl;\n"
    "    const uint K = dims.x, N = dims.y;\n"
    "    const uint m0 = tg.x * 8, n0 = tg.y * 8;\n"
    "    simdgroup_float8x8 acc(0.0f);\n"
    "    for (uint k0 = 0; k0 < K; k0 += 8) {\n"
    "        simdgroup_float8x8 a, b;\n"
    "        simdgroup_load(a, A + m0 * K + k0, K);\n"
    "        simdgroup_load(b, B + k0 * N + n0, N);\n"
    "        simdgroup_multiply_accumulate(acc, a, b, acc);\n"
    "    }\n"
    "    simdgroup_store(acc, C + m0 * N + n0, N);\n"
    "}\n"
    "// y[out] = W_bf16[out x in] * x[in]; bf16->f32 is an EXACT left shift,\n"
    "// f32 products accumulated per row (deterministic per thread;\n"
    "// summation-order class differs from the NEON reference).\n"
    "kernel void nn_gemv_bf16(const device uint16_t *W [[buffer(0)]],\n"
    "                         const device float *x [[buffer(1)]],\n"
    "                         device float *y [[buffer(2)]],\n"
    "                         const device uint2 &dims [[buffer(3)]],\n"
    "                         uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    const uint in = dims.x, out = dims.y;\n"
    "    if (gid >= out) return;\n"
    "    float acc = 0.0f;\n"
    "    for (uint k = 0; k < in; k++)\n"
    "        acc += as_type<float>(((uint32_t)W[gid * in + k]) << 16) * x[k];\n"
    "    y[gid] = acc;\n"
    "}\n";

/* ---- Phase 3: tiled bf16-weight GEMM (iteration 47) - separate library so a
 * compile failure here never takes the Phase 2 shaders offline. ---- */
static const char *const g_metal_gemm_src =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct nn_gemm_params { ulong x_off; ulong w_off; ulong y_off; uint K; uint N; uint T; uint split; uint ldy; uint vec; };\n"
    "struct nn_stage_params { ulong x_off; uint T; uint K; uint split; uint vec; uint gx; };\n"
    "// B1: activations are staged to bf16 hi/lo ONCE per GEMM by nn_stage_bf16 (rows\n"
    "// [T, srow) are left at the buffer's initial zeros, srow = round_up(T,64)), then\n"
    "// the GEMM threadgroups only READ staged bf16. Before this, every one of the N/64\n"
    "// threadgroups re-read and re-converted the same f32 X tile. The stage kernel is\n"
    "// dispatched in the same command buffer, right before the GEMM.\n"
    "kernel void nn_stage_bf16(const device float *Xb [[buffer(0)]],\n"
    "                          device bfloat *Ah [[buffer(1)]],\n"
    "                          device bfloat *Al [[buffer(2)]],\n"
    "                          constant nn_stage_params &p [[buffer(3)]],\n"
    "                          uint2 tg [[threadgroup_position_in_grid]],\n"
    "                          uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    const device float *X = Xb + p.x_off;\n"
    "    const uint K = p.K;\n"
    "    const uint n4 = (p.T * K) >> 2;             /* K % 32 == 0 -> K % 4 == 0 */\n"
    "    const uint stride = p.gx << 8;\n"
    "    for (uint e = tg.x * 256u + tid; e < n4; e += stride) {\n"
    "        const uint idx = e << 2, r = idx / K, c = idx - r * K;\n"
    "        if (p.vec) {\n"
    "            const float4 a = *reinterpret_cast<const device float4 *>(X + (ulong)r * K + c);\n"
    "            const bfloat4 ah = bfloat4(a);\n"
    "            *reinterpret_cast<device bfloat4 *>(Ah + (ulong)r * K + c) = ah;\n"
    "            if (p.split)\n"
    "                *reinterpret_cast<device bfloat4 *>(Al + (ulong)r * K + c) = bfloat4(a - float4(ah));\n"
    "        } else {\n"
    "            for (uint q = 0; q < 4; q++) {\n"
    "                const uint iq = idx + q, rq = iq / K, cq = iq - rq * K;\n"
    "                const float a = X[(ulong)rq * K + cq];\n"
    "                const bfloat ah = bfloat(a);\n"
    "                Ah[(ulong)rq * K + cq] = ah;\n"
    "                if (p.split) Al[(ulong)rq * K + cq] = bfloat(a - float(ah));\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "// Tile-load helper: one device->threadgroup stage of (Ah 2048 + Al 2048 + B 4096)\n"
    "// bfloats through slot [Ahs | Als | Bs]. K % 32 == 0, so 4-element chunks line up.\n"
    "static inline void nn_ld_tile(threadgroup bfloat *sb,\n"
    "                              const device bfloat *A, const device bfloat *Alo,\n"
    "                              const device bfloat *W,\n"
    "                              uint tid, uint m0, uint n0, uint K, uint N, uint k0,\n"
    "                              uint split, uint vec, uint Ahs, uint Als, uint Bs)\n"
    "{\n"
    "    if (vec) {\n"
    "        for (uint e4 = tid; e4 < 512u; e4 += 256u) {        /* A: 64x32 staged hi (+lo) */\n"
    "            const uint r = e4 >> 3, c4 = (e4 & 7u) * 4u;\n"
    "            const ulong s = (ulong)(m0 + r) * K + k0 + c4;\n"
    "            *reinterpret_cast<threadgroup bfloat4 *>(sb + Ahs + r * 32u + c4) =\n"
    "                *reinterpret_cast<const device bfloat4 *>(A + s);\n"
    "            if (split)\n"
    "                *reinterpret_cast<threadgroup bfloat4 *>(sb + Als + r * 32u + c4) =\n"
    "                    *reinterpret_cast<const device bfloat4 *>(Alo + s);\n"
    "        }\n"
    "        for (uint f4 = tid; f4 < 1024u; f4 += 256u) {       /* B: 128x32 weights */\n"
    "            const uint r = (f4 >> 3) & 127u, c4 = (f4 & 7u) * 4u;\n"
    "            const ulong s = (ulong)(n0 + r) * K + k0 + c4;\n"
    "            const bfloat4 wv = (n0 + r < N)\n"
    "                ? *reinterpret_cast<const device bfloat4 *>(W + s)\n"
    "                  : bfloat4(float4(0.0f));\n"
    "            *reinterpret_cast<threadgroup bfloat4 *>(sb + Bs + r * 32u + c4) = wv;\n"
    "        }\n"
    "    } else {\n"
    "        for (uint e2 = tid; e2 < 2048u; e2 += 256u) {\n"
    "            const uint r = e2 >> 5, c2 = e2 & 31u;\n"
    "            const ulong s = (ulong)(m0 + r) * K + k0 + c2;\n"
    "            sb[Ahs + e2] = A[s];\n"
    "            if (split) sb[Als + e2] = Alo[s];\n"
    "        }\n"
    "        for (uint f2 = tid; f2 < 4096u; f2 += 256u) {\n"
    "            const uint r = f2 >> 5, c2 = f2 & 31u;\n"
    "            const ulong s = (ulong)(n0 + r) * K + k0 + c2;\n"
    "            sb[Bs + f2] = (n0 + r < N) ? W[s] : bfloat(0.0f);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "// Y[T x N] (f32) = X[T x K] (f32, staged) . W[N x K]^T, W in its natural row-major\n"
    "// bf16 weight layout (no transpose pass, no widened copy). One 64x128 output tile\n"
    "// per 256-thread threadgroup: 8 simdgroups in a 2x4 grid x (32x32 = 4x4 float8x8\n"
    "// accumulators), K-step 32 DOUBLE-BUFFERED through the full 32 KB of threadgroup\n"
    "// memory (two 16 KB slots); the next tile loads while the current one is MMA'd.\n"
    "// split=1 keeps the bf16 residual and does a second MMA with it (reference class:\n"
    "// bit-identical to iteration 47, only the work layout changed); split=0 is\n"
    "// single-pass bf16 (faster, tolerance class).\n"
    "kernel void nn_gemm_bf16_T(const device bfloat *Ab [[buffer(0)]],\n"
    "                           const device bfloat *Alb [[buffer(1)]],\n"
    "                           const device bfloat *Wb [[buffer(2)]],\n"
    "                           device float *Yb [[buffer(3)]],\n"
    "                           constant nn_gemm_params &p [[buffer(4)]],\n"
    "                           uint2 tg [[threadgroup_position_in_grid]],\n"
    "                           uint tid [[thread_index_in_threadgroup]],\n"
    "                           uint sgid [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    const device bfloat *A = Ab + p.x_off;\n"
    "    const device bfloat *Alo = Alb;\n"
    "    const device bfloat *W = Wb + p.w_off;\n"
    "    device float *Y = Yb + p.y_off;\n"
    "    const uint K = p.K, T = p.T;\n"
    "    const uint m0 = tg.y * 64u, n0 = tg.x * 128u;\n"
    "    threadgroup bfloat sb[16384];   /* 32 KB: two double-buffer slots */\n"
    "    const uint A0 = 0u, L0 = 2048u, B0 = 4096u, A1 = 8192u, L1 = 10240u, B1 = 12288u;\n"
    "    const uint sm = (sgid >> 2) * 32u, sn = (sgid & 3u) * 32u;\n"
    "    simdgroup_float8x8 acc[4][4];\n"
    "    for (uint i = 0; i < 4; i++)\n"
    "        for (uint j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.0f);\n"
    "    nn_ld_tile(sb, A, Alo, W, tid, m0, n0, K, p.N, 0u, p.split, p.vec, A0, L0, B0);\n"
    "    uint cur = 0u;\n"
    "    for (uint k0 = 0; k0 < K; k0 += 32u) {\n"
    "        if (k0 + 32u < K)        /* prefetch the next tile while MMA runs */\n"
    "            nn_ld_tile(sb, A, Alo, W, tid, m0, n0, K, p.N, k0 + 32u, p.split, p.vec,\n"
    "                       cur ? A0 : A1, cur ? L0 : L1, cur ? B0 : B1);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        const threadgroup bfloat *Ahs = sb + (cur ? A1 : A0);\n"
    "        const threadgroup bfloat *Als = sb + (cur ? L1 : L0);\n"
    "        const threadgroup bfloat *Bhs = sb + (cur ? B1 : B0);\n"
    "        for (uint kk = 0; kk < 32u; kk += 8u) {\n"
    "            simdgroup_bfloat8x8 a[4], b[4];\n"
    "            for (uint i = 0; i < 4; i++)\n"
    "                simdgroup_load(a[i], Ahs + (sm + i * 8u) * 32u + kk, 32u);\n"
    "            for (uint j = 0; j < 4; j++)\n"
    "                simdgroup_load(b[j], Bhs + (sn + j * 8u) * 32u + kk, 32u, ulong2(0, 0), true);\n"
    "            for (uint i = 0; i < 4; i++)\n"
    "                for (uint j = 0; j < 4; j++)\n"
    "                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);\n"
    "            if (p.split) {\n"
    "                for (uint i = 0; i < 4; i++)\n"
    "                    simdgroup_load(a[i], Als + (sm + i * 8u) * 32u + kk, 32u);\n"
    "                for (uint i = 0; i < 4; i++)\n"
    "                    for (uint j = 0; j < 4; j++)\n"
    "                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        cur ^= 1u;\n"
    "    }\n"
    "    if (m0 + 64u <= T) {\n"
    "        for (uint i = 0; i < 4; i++)\n"
    "            for (uint j = 0; j < 4; j++) {\n"
    "                const uint nc = n0 + sn + j * 8u;\n"
    "                if (nc < p.N)   /* N % 64 == 0: 8-col blocks never straddle N */\n"
    "                    simdgroup_store(acc[i][j], Y + (ulong)(m0 + sm + i * 8u) * p.ldy + nc, p.ldy);\n"
    "            }\n"
    "        return;\n"
    "    }\n"
    "    /* partial M tile (T % 64 != 0): the K-loop is done, so the whole 32 KB\n"
    "     * doubles as the C staging area; simdgroups write their 32x32 blocks and a\n"
    "     * guarded per-element copy-out keeps rows >= T and columns >= N untouched */\n"
    "    {\n"
    "        threadgroup float *C = reinterpret_cast<threadgroup float *>(sb);\n"
    "        for (uint i = 0; i < 4; i++)\n"
    "            for (uint j = 0; j < 4; j++)\n"
    "                simdgroup_store(acc[i][j], C + (sm + i * 8u) * 128u + sn + j * 8u, 128u);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint e = tid; e < 8192u; e += 256u) {\n"
    "            const uint r = e >> 7, c = e & 127u;\n"
    "            if (m0 + r < T && n0 + c < p.N)\n"
    "                Y[(ulong)(m0 + r) * p.ldy + n0 + c] = C[e];\n"
    "        }\n"
    "    }\n"
    "}\n"
    "// Single-buffer scheduler (the measured B1 default): same 64x128 tile math\n"
    "// with ONE 16 KB slot - the tile load and the MMA share the buffer behind\n"
    "// barriers, so the driver keeps two threadgroups resident per core where the\n"
    "// double-buffered 32 KB sibling keeps one; the 5-mode interleaved A/B measured\n"
    "// that occupancy win at +12-20% on every shape. Partial-M C staging goes in\n"
    "// two rounds of four simdgroup blocks. Math is bit-identical to\n"
    "// nn_gemm_bf16_T (same values, same sums); the scheduling differs.\n"
    "kernel void nn_gemm_bf16_S(const device bfloat *Ab [[buffer(0)]],\n"
    "                           const device bfloat *Alb [[buffer(1)]],\n"
    "                           const device bfloat *Wb [[buffer(2)]],\n"
    "                           device float *Yb [[buffer(3)]],\n"
    "                           constant nn_gemm_params &p [[buffer(4)]],\n"
    "                           uint2 tg [[threadgroup_position_in_grid]],\n"
    "                           uint tid [[thread_index_in_threadgroup]],\n"
    "                           uint sgid [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    const device bfloat *A = Ab + p.x_off;\n"
    "    const device bfloat *Alo = Alb;\n"
    "    const device bfloat *W = Wb + p.w_off;\n"
    "    device float *Y = Yb + p.y_off;\n"
    "    const uint K = p.K, T = p.T;\n"
    "    const uint m0 = tg.y * 64u, n0 = tg.x * 128u;\n"
    "    threadgroup bfloat sb[8192];    /* 16 KB: one slot */\n"
    "    const uint A0 = 0u, L0 = 2048u, B0 = 4096u;\n"
    "    const uint sm = (sgid >> 2) * 32u, sn = (sgid & 3u) * 32u;\n"
    "    simdgroup_float8x8 acc[4][4];\n"
    "    for (uint i = 0; i < 4; i++)\n"
    "        for (uint j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.0f);\n"
    "    for (uint k0 = 0; k0 < K; k0 += 32u) {\n"
    "        nn_ld_tile(sb, A, Alo, W, tid, m0, n0, K, p.N, k0, p.split, p.vec, A0, L0, B0);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint kk = 0; kk < 32u; kk += 8u) {\n"
    "            simdgroup_bfloat8x8 a[4], b[4];\n"
    "            for (uint i = 0; i < 4; i++)\n"
    "                simdgroup_load(a[i], sb + (sm + i * 8u) * 32u + kk, 32u);\n"
    "            for (uint j = 0; j < 4; j++)\n"
    "                simdgroup_load(b[j], sb + B0 + (sn + j * 8u) * 32u + kk, 32u, ulong2(0, 0), true);\n"
    "            for (uint i = 0; i < 4; i++)\n"
    "                for (uint j = 0; j < 4; j++)\n"
    "                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);\n"
    "            if (p.split) {\n"
    "                for (uint i = 0; i < 4; i++)\n"
    "                    simdgroup_load(a[i], sb + L0 + (sm + i * 8u) * 32u + kk, 32u);\n"
    "                for (uint i = 0; i < 4; i++)\n"
    "                    for (uint j = 0; j < 4; j++)\n"
    "                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (m0 + 64u <= T) {\n"
    "        for (uint i = 0; i < 4; i++)\n"
    "            for (uint j = 0; j < 4; j++) {\n"
    "                const uint nc = n0 + sn + j * 8u;\n"
    "                if (nc < p.N)\n"
    "                    simdgroup_store(acc[i][j], Y + (ulong)(m0 + sm + i * 8u) * p.ldy + nc, p.ldy);\n"
    "            }\n"
    "        return;\n"
    "    }\n"
    "    /* partial M tile: two rounds of four simdgroup 32x32 blocks through the\n"
    "     * (now free) 16 KB, guarded per-element copy-out */\n"
    "    for (uint round = 0; round < 2; round++) {\n"
    "        const uint lo = round * 4u, hi = lo + 4u;\n"
    "        if (sgid >= lo && sgid < hi) {\n"
    "            threadgroup float *C = reinterpret_cast<threadgroup float *>(sb) + (sgid - lo) * 1024u;\n"
    "            for (uint i = 0; i < 4; i++)\n"
    "                for (uint j = 0; j < 4; j++)\n"
    "                    simdgroup_store(acc[i][j], C + (i * 8u) * 32u + j * 8u, 32u);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint e = tid; e < 4096u; e += 256u) {\n"
    "            const uint s = lo + (e >> 10), r = (e >> 5) & 31u, c = e & 31u;\n"
    "            const uint gm = m0 + (s >> 2) * 32u + r, gc = n0 + (s & 3u) * 32u + c;\n"
    "            if (gm < T && gc < p.N)\n"
    "                Y[(ulong)gm * p.ldy + gc] =\n"
    "                    reinterpret_cast<const threadgroup float *>(sb)[(e >> 10) * 1024u + (e & 1023u)];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "// ---- B2: whole-layer elementwise/reduction kernels (one command buffer per\n"
    "// layer; CPU stays the bit-exact authority for these via the gates) ----\n"
    "struct nn_rms_params { ulong x_off; ulong y_off; ulong g_off; uint H; uint rrows; uint wg; float eps; };\n"
    "// XN[t] = rms(X[t]) then * gamma (bf16 widened exactly) - TWO rounding steps,\n"
    "// mirroring the CPU rms_g order (out = x*inv; out *= b2f(gamma)). The row sum\n"
    "// of squares is f32 here (CPU uses double) - a ~1e-6 relative drift, tolerance\n"
    "// class, far inside the metal prefill probe bar. One 256-thread threadgroup\n"
    "// per row, workgroup reduction for the sum.\n"
    "kernel void nn_rms_bf16_g(const device float *Xb [[buffer(0)]],\n"
    "                          device float *Yb [[buffer(1)]],\n"
    "                          const device bfloat *Gb [[buffer(2)]],\n"
    "                          constant nn_rms_params &p [[buffer(3)]],\n"
    "                          uint2 tg [[threadgroup_position_in_grid]],\n"
    "                          uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    const device float *x = Xb + p.x_off + (ulong)tg.x * p.H;\n"
    "    float acc = 0.0f;\n"
    "    for (uint i = tid; i < p.H; i += 256u) acc += x[i] * x[i];\n"
    "    threadgroup float sp[256];\n"
    "    sp[tid] = acc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128u; s > 0; s >>= 1) {\n"
    "        if (tid < s) sp[tid] += sp[tid + s];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    /* f32 throughout (MSL has no double here); ~1e-7 relative drift vs the\n"
    "     * CPU's double sum, far inside the metal prefill probe bar */\n"
    "    const float inv = 1.0f / sqrt(sp[0] / (float)p.H + p.eps);\n"
    "    device float *y = Yb + p.y_off + (ulong)tg.x * p.H;\n"
    "    for (uint i = tid; i < p.H; i += 256u) {\n"
    "        float o = x[i] * inv;\n"
    "        if (p.wg) o = o * float(Gb[p.g_off + i]);\n"
    "        y[i] = o;\n"
    "    }\n"
    "}\n"
    "struct nn_rope_params { ulong v_off; ulong cs_off; uint H; uint n_heads; uint head_dim; uint hhalf; uint rrows; uint padf; };\n"
    "// RoPE (HF half-split): x[i],x[i+half] rotated per head per position with the\n"
    "// SAME cos/sin table and the SAME f32 expression order as the CPU rope_apply_cs\n"
    "// -> bit-identical output. One thread per (t, head, pair).\n"
    "kernel void nn_rope(device float *Vb [[buffer(0)]],\n"
    "                     const device float *Cs [[buffer(1)]],\n"
    "                     constant nn_rope_params &p [[buffer(2)]],\n"
    "                     uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (!p.n_heads) return;\n"
    "    const uint nhp = p.n_heads * p.hhalf;\n"
    "    const uint t = gid / nhp, hp = gid - t * nhp;\n"
    "    if (t >= p.rrows) return;\n"
    "    const uint h = hp / p.hhalf, i = hp - h * p.hhalf;\n"
    "    device float *x = Vb + p.v_off + (ulong)t * p.H + h * p.head_dim;\n"
    "    const float c = Cs[p.cs_off + ((ulong)t * 2u + 0u) * p.hhalf + i];\n"
    "    const float s = Cs[p.cs_off + ((ulong)t * 2u + 1u) * p.hhalf + i];\n"
    "    const float a = x[i], b = x[i + p.hhalf];\n"
    "    const float ac = a * c, bs = b * s, bc = b * c, as2 = a * s;\n"
    "    x[i]          = ac - bs;\n"
    "    x[i + p.hhalf] = bc + as2;\n"
    "}\n"
    "struct nn_act_params { ulong a_off; ulong b_off; ulong y_off; uint FF; uint rrows; uint f3; uint silu; uint pad2; };\n"
    "// in-place act: hb[i] = silu(hb[i]) [* hb3[i]]; 4 elements per thread. The\n"
    "// exp/division may differ from libm expf in the last bits (tolerance class).\n"
    "kernel void nn_act_silu_mul(const device float *Ab [[buffer(0)]],\n"
    "                            const device float *Bb [[buffer(1)]],\n"
    "                            device float *Yb [[buffer(2)]],\n"
    "                            constant nn_act_params &p [[buffer(3)]],\n"
    "                            uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    const ulong e4 = (ulong)gid * 4u, n = (ulong)p.rrows * p.FF;\n"
    "    if (e4 >= n) return;\n"
    "    float4 a = *reinterpret_cast<const device float4 *>(Ab + p.a_off + e4);\n"
    "    if (p.silu) a = a / (1.0f + exp(-a));\n"
    "    else a = select(0.0f, a, a > 0.0f);\n"
    "    if (p.f3) {\n"
    "        const float4 b3 = *reinterpret_cast<const device float4 *>(Bb + p.b_off + e4);\n"
    "        a = a * b3;\n"
    "    }\n"
    "    *reinterpret_cast<device float4 *>(Yb + p.y_off + e4) = a;\n"
    "}\n"
    "struct nn_resid_params { ulong d_off; ulong s_off; uint n; uint padf; };\n"
    "struct nn_bias_params { ulong y_off; ulong b_off; uint n; uint padf; };\n"
    "// y[t*n + i] += b2f(bias[i]), bias vector (bf16) broadcast per row, one\n"
    "// exact add with the EXACT bits<<16 widen - bit-identical to add_attn_bias.\n"
    "kernel void nn_add_bias(const device ushort *Bb [[buffer(0)]],\n"
    "                        device float *Yb [[buffer(1)]],\n"
    "                        constant nn_bias_params &p [[buffer(2)]],\n"
    "                        uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    const ulong e4 = (ulong)gid * 4u;\n"
    "    if (e4 >= (ulong)p.padf) return;\n"
    "    const ushort4 b16 = *reinterpret_cast<const device ushort4 *>(Bb + p.b_off + (e4 % p.n));\n"
    "    const float4 b4 = as_type<float4>(((uint4)b16) << 16);\n"
    "    float4 y4 = *reinterpret_cast<const device float4 *>(Yb + p.y_off + e4);\n"
    "    *reinterpret_cast<device float4 *>(Yb + p.y_off + e4) = y4 + b4;\n"
    "}\n"
    "kernel void nn_resid_add(const device float *Sb [[buffer(0)]],\n"
    "                         device float *Db [[buffer(1)]],\n"
    "                         constant nn_resid_params &p [[buffer(2)]],\n"
    "                         uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    const ulong e4 = (ulong)gid * 4u;\n"
    "    if (e4 >= p.n) return;\n"
    "    const float4 s = *reinterpret_cast<const device float4 *>(Sb + p.s_off + e4);\n"
    "    float4 d = *reinterpret_cast<const device float4 *>(Db + p.d_off + e4);\n"
    "    *reinterpret_cast<device float4 *>(Db + p.d_off + e4) = d + s;\n"
    "}\n"
    "struct nn_flash_params { ulong q_off; ulong k_off; ulong v_off; ulong y_off;\n"
    "                         uint H; uint hd; uint kvh; uint nh; uint T; uint S;\n"
    "                         uint start; uint kvd; uint kstep; uint kv16; float inv; };\n"
    "// B3: causal flash attention for the GEMM-batch prefill, one 256-thread\n"
    "// threadgroup per (query row, head). Reads Q[T][H] and the shared KV cache\n"
    "// (f16 or f32, zero-copy, byte-addressed) for keys 0..start+i; chunked\n"
    "// 64-key tiles with ONLINE softmax (llama rescale math: acc *= exp(mold-mnew)\n"
    "// when the row max grows), weights p = exp(s*inv - m), out = acc * (1/s).\n"
    "// hd <= 256. Tolerance class (per-thread score dot order, Metal exp).\n"
    "kernel void nn_flash_attn_pf(const device float *Qb [[buffer(0)]],\n"
    "                             const device uint8_t *Kb [[buffer(1)]],\n"
    "                             const device uint8_t *Vb [[buffer(2)]],\n"
    "                             device float *Yb [[buffer(3)]],\n"
    "                             constant nn_flash_params &p [[buffer(4)]],\n"
    "                             uint2 tg [[threadgroup_position_in_grid]],\n"
    "                             uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    const uint i = tg.x, h = tg.y;\n"
    "    const uint g = (h * p.kvh) / p.nh;            /* GQA key group */\n"
    "    const uint hoff = h * p.hd;\n"
    "    const ulong qbase = p.q_off + (ulong)i * p.H + hoff;\n"
    "    const ulong kvb = (p.kv16 ? 2u : 4u);\n"
    "    threadgroup float sb[320];     /* [0..63] weights, [64..319] reduce */\n"
    "    threadgroup float tacc[256];   /* unnormalized acc, d = 0..hd-1 */\n"
    "    threadgroup float tms[2];      /* [0]=row max m, [1]=softmax sum s */\n"
    "    for (uint d = tid; d < p.hd; d += 256u) tacc[d] = 0.0f;\n"
    "    if (tid == 0) { tms[0] = -INFINITY; tms[1] = 0.0f; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const uint upto = p.start + i;                /* causal key bound */\n"
    "    for (uint jb = 0; jb < p.S; jb += 64u) {\n"
    "        const uint jj = min(64u, p.S - jb);\n"
    "        if (jb > upto) break;                     /* whole tile masked */\n"
    "        const uint jv = min(jj, upto - jb + 1u);  /* valid keys in tile */\n"
    "        for (uint t = tid; t < jj; t += 256u) {   /* scores: q . k[j] * inv */\n"
    "            const uint j = jb + t;\n"
    "            float acc = -INFINITY;\n"
    "            if (j <= upto) {\n"
    "                acc = 0.0f;\n"
    "                const ulong kb = p.k_off + ((ulong)j * p.kstep + (ulong)g * p.hd) * kvb;\n"
    "                if (p.kv16) {\n"
    "                    const device half *kr = (const device half *)(Kb + kb);\n"
    "                    for (uint d = 0; d < p.hd; d++) acc += Qb[qbase + d] * (float)kr[d];\n"
    "                } else {\n"
    "                    const device float *kr = (const device float *)(Kb + kb);\n"
    "                    for (uint d = 0; d < p.hd; d++) acc += Qb[qbase + d] * kr[d];\n"
    "                }\n"
    "                acc *= p.inv;\n"
    "            }\n"
    "            sb[t] = acc;\n"
    "        }\n"
    "        /* tile max over valid keys: reduce a COPY so the weight array\n"
    "         * sb[0..63] keeps the original scores (an in-place tree would\n"
    "         * destroy them and poison exp(sb[t] - m)) */\n"
    "        for (uint t = tid; t < jj; t += 256u) sb[64u + t] = sb[t];\n"
    "        for (uint stp = 1u; stp < 64u; stp <<= 1u) {\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (tid < 64u && (tid & stp) == 0u && tid + stp < jv)\n"
    "                sb[64u + tid] = max(sb[64u + tid], sb[64u + tid + stp]);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        const float tmax = (jv == 0u) ? -INFINITY : sb[64u];\n"
    "        const float mnew = max(tms[0], tmax);\n"
    "        if (mnew > tms[0]) {\n"
    "            const float er = exp(tms[0] - mnew);\n"
    "            for (uint d = tid; d < p.hd; d += 256u) tacc[d] *= er;\n"
    "            if (tid == 0) { tms[0] = mnew; tms[1] *= er; }\n"
    "        } else if (tid == 0) {\n"
    "            tms[0] = mnew;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        /* weights p = exp(s - m) and the chunk sum */\n"
    "        float ssum = 0.0f;\n"
    "        for (uint t = tid; t < jv; t += 256u) {\n"
    "            sb[t] = exp(sb[t] - tms[0]);\n"
    "            ssum += sb[t];\n"
    "        }\n"
    "        sb[64u + tid] = ssum;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint stp = 1u; stp < 256u; stp <<= 1u) {\n"
    "            if (tid < 256u && (tid & stp) == 0u && tid + stp < 256u)\n"
    "                sb[64u + tid] += sb[64u + tid + stp];\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        if (tid == 0) tms[1] += sb[64u];\n"
    "        /* PV: acc[d] += sum_j p_j * v[j][g][d] */\n"
    "        for (uint d = tid; d < p.hd; d += 256u) {\n"
    "            float a = 0.0f;\n"
    "            for (uint t = 0; t < jv; t++) {\n"
    "                const uint j = jb + t;\n"
    "                const ulong vb = p.v_off + ((ulong)j * p.kstep + (ulong)g * p.hd) * kvb;\n"
    "                if (p.kv16) {\n"
    "                    const device half *vr = (const device half *)(Vb + vb);\n"
    "                    a += sb[t] * (float)vr[d];\n"
    "                } else {\n"
    "                    const device float *vr = (const device float *)(Vb + vb);\n"
    "                    a += sb[t] * vr[d];\n"
    "                }\n"
    "            }\n"
    "            tacc[d] += a;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    const float nrm = (tms[1] == 0.0f) ? 0.0f : 1.0f / tms[1];\n"
    "    for (uint d = tid; d < p.hd; d += 256u)\n"
    "        Yb[p.y_off + (ulong)i * p.H + hoff + d] = tacc[d] * nrm;\n"
    "}\n"
    "// B4: argmax over a float vector (decode): one 256-thread threadgroup,\n"
    "// per-thread slice scan (strict > keeps the first max in the slice) then\n"
    "// a threadgroup reduce that breaks exact ties to the SMALLEST index - the\n"
    "// total order of the CPU nn_argmax, so reading the SAME logits gives the\n"
    "// same id. Deterministic. Writes the winning index to Ob[0].\n"
    "kernel void nn_argmax_vec(const device float *Lb [[buffer(0)]],\n"
    "                          device uint *Ob [[buffer(1)]],\n"
    "                          constant uint &N [[buffer(2)]],\n"
    "                          uint gid [[thread_position_in_grid]],\n"
    "                          uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    const uint nthreads = 256u;\n"
    "    float bv = -INFINITY; uint bi = 0u;\n"
    "    for (uint e = gid; e < N; e += nthreads)\n"
    "        if (Lb[e] > bv) { bv = Lb[e]; bi = e; }\n"
    "    threadgroup float tv[256];\n"
    "    threadgroup uint ti[256];\n"
    "    tv[tid] = bv; ti[tid] = bi;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint st = 128u; st > 0u; st >>= 1u) {\n"
    "        if (tid < st) {\n"
    "            const float v2 = tv[tid + st], v1 = tv[tid];\n"
    "            const uint i2 = ti[tid + st], i1 = ti[tid];\n"
    "            if (v2 > v1 || (v2 == v1 && i2 < i1)) { tv[tid] = v2; ti[tid] = i2; }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u) Ob[0] = ti[0];\n"
    "}\n";

static id<MTLComputePipelineState> g_mm_pipe = nil;
static id<MTLComputePipelineState> g_tr_pipe = nil;
static id<MTLComputePipelineState> g_b16_pipe = nil;
static id<MTLComputePipelineState> g_gemm_pipe = nil;    /* double-buffered 32 KB (A/B retainer) */
static id<MTLComputePipelineState> g_gemm_S_pipe = nil;  /* single-buffer 16 KB (default) */
static id<MTLComputePipelineState> g_stage_pipe = nil;
static id<MTLComputePipelineState> g_rms_pipe = nil;    /* B2 layer kernels */
static id<MTLComputePipelineState> g_rope_pipe = nil;
static id<MTLComputePipelineState> g_act_pipe = nil;
static id<MTLComputePipelineState> g_resid_pipe = nil;
static id<MTLComputePipelineState> g_bias_pipe = nil;
static id<MTLComputePipelineState> g_flash_pipe = nil;   /* B3 flash attention */
static id<MTLComputePipelineState> g_argmax_pipe = nil;  /* B4 decode argmax */
/* B1: persistent staged-activation scratch. The stage kernel converts the
 * caller's f32 X to bf16 hi (+lo residual when split) ONCE per GEMM; the size
 * grows to the largest request seen. One command queue serializes all uses, so
 * a single buffer is safe. */
static id<MTLBuffer> g_stage_buf = nil;
static size_t g_stage_bytes = 0;
static int g_mm_shader_tried = 0;
static id<MTLBuffer> g_wt_buf = nil;   /* resident Wf^T [in x out] */
static const void *g_wt_key = NULL;
static int g_wt_in = 0, g_wt_out = 0;

static int metal_shader_try(void)
{
    if (g_mm_shader_tried) return g_mm_pipe != nil;
    g_mm_shader_tried = 1;
    if (!metal_init() || !g_available) return 0;
    NSError *err = nil;
    NSString *src = [NSString stringWithUTF8String:g_metal_src];
    id<MTLLibrary> lib = [g_device newLibraryWithSource:src options:nil error:&err];
    if (!lib) {
        fprintf(stderr, "[metal] custom shader compile failed: %s\n",
                err ? [[err localizedDescription] UTF8String] : "?");
        return 0;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:@"nn_mm_f32"];
    if (!fn) return 0;
    g_mm_pipe = [g_device newComputePipelineStateWithFunction:fn error:&err];
    if (!g_mm_pipe) {
        fprintf(stderr, "[metal] custom shader pipeline failed: %s\n",
                err ? [[err localizedDescription] UTF8String] : "?");
        return 0;
    }
    fn = [lib newFunctionWithName:@"nn_transpose_f32"];
    if (!fn) return 0;
    g_tr_pipe = [g_device newComputePipelineStateWithFunction:fn error:&err];
    if (!g_tr_pipe) {
        fprintf(stderr, "[metal] transpose pipeline failed: %s\n",
                err ? [[err localizedDescription] UTF8String] : "?");
        return 0;
    }
    fn = [lib newFunctionWithName:@"nn_gemv_bf16"];
    if (!fn) return 0;
    g_b16_pipe = [g_device newComputePipelineStateWithFunction:fn error:&err];
    if (!g_b16_pipe) {
        fprintf(stderr, "[metal] bf16 gemv pipeline failed: %s\n",
                err ? [[err localizedDescription] UTF8String] : "?");
        return 0;
    }
    {
        NSError *gerr = nil;
        NSString *gsrc = [NSString stringWithUTF8String:g_metal_gemm_src];
        id<MTLLibrary> glib = [g_device newLibraryWithSource:gsrc options:nil error:&gerr];
        id<MTLFunction> gfn = glib ? [glib newFunctionWithName:@"nn_gemm_bf16_T"] : nil;
        id<MTLFunction> gs2 = glib ? [glib newFunctionWithName:@"nn_gemm_bf16_S"] : nil;
        id<MTLFunction> sfn = glib ? [glib newFunctionWithName:@"nn_stage_bf16"] : nil;
        id<MTLFunction> rfn = glib ? [glib newFunctionWithName:@"nn_rms_bf16_g"] : nil;
        id<MTLFunction> pfn = glib ? [glib newFunctionWithName:@"nn_rope"] : nil;
        id<MTLFunction> afn = glib ? [glib newFunctionWithName:@"nn_act_silu_mul"] : nil;
        id<MTLFunction> dfn = glib ? [glib newFunctionWithName:@"nn_resid_add"] : nil;
        id<MTLFunction> bfn = glib ? [glib newFunctionWithName:@"nn_add_bias"] : nil;
        id<MTLFunction> ffn = glib ? [glib newFunctionWithName:@"nn_flash_attn_pf"] : nil;
        id<MTLFunction> amx = glib ? [glib newFunctionWithName:@"nn_argmax_vec"] : nil;
        g_gemm_pipe = gfn ? [g_device newComputePipelineStateWithFunction:gfn error:&gerr] : nil;
        g_gemm_S_pipe = gs2 ? [g_device newComputePipelineStateWithFunction:gs2 error:&gerr] : nil;
        g_stage_pipe = sfn ? [g_device newComputePipelineStateWithFunction:sfn error:&gerr] : nil;
        g_rms_pipe = rfn ? [g_device newComputePipelineStateWithFunction:rfn error:&gerr] : nil;
        g_rope_pipe = pfn ? [g_device newComputePipelineStateWithFunction:pfn error:&gerr] : nil;
        g_act_pipe = afn ? [g_device newComputePipelineStateWithFunction:afn error:&gerr] : nil;
        g_resid_pipe = dfn ? [g_device newComputePipelineStateWithFunction:dfn error:&gerr] : nil;
        g_bias_pipe = bfn ? [g_device newComputePipelineStateWithFunction:bfn error:&gerr] : nil;
        g_flash_pipe = ffn ? [g_device newComputePipelineStateWithFunction:ffn error:&gerr] : nil;
        g_argmax_pipe = amx ? [g_device newComputePipelineStateWithFunction:amx error:&gerr] : nil;
        if (!g_gemm_pipe || !g_gemm_S_pipe || !g_stage_pipe ||
            !g_rms_pipe || !g_rope_pipe || !g_act_pipe || !g_resid_pipe ||
            !g_bias_pipe || !g_flash_pipe || !g_argmax_pipe) {
            g_gemm_pipe = nil; g_gemm_S_pipe = nil; g_stage_pipe = nil;  /* all-or-nothing */
            g_rms_pipe = nil; g_rope_pipe = nil; g_act_pipe = nil; g_resid_pipe = nil;
            g_bias_pipe = nil; g_flash_pipe = nil; g_argmax_pipe = nil;
            fprintf(stderr, "[metal] bf16 GEMM pipeline unavailable: %s\n",
                    gerr ? [[gerr localizedDescription] UTF8String] : "?");
        }
    }
    fprintf(stderr, "[metal] custom shader online (f32 nn + transpose + bf16 gemv%s)\n",
            g_gemm_pipe ? " + bf16 tiled gemm (B1: staged, 64x128, dbl+sb variants)" : "");
    return 1;
}

int nn_metal_shader_ready(void) { return metal_shader_try() ? 1 : 0; }

/* Refresh the GPU-resident transposed Wf cache when the source changes. */
static int metal_wt_refresh(const float *Wf, int in, int out)
{
    if (Wf == g_wt_key && in == g_wt_in && out == g_wt_out) return 0;
    const size_t elems = (size_t)in * out;
    if (!g_wt_buf || (size_t)g_wt_in * g_wt_out < elems) {
        g_wt_buf = [g_device newBufferWithLength:elems * sizeof(float)
                                         options:MTLResourceStorageModeShared];
        if (!g_wt_buf) return -1;
    }
    id<MTLBuffer> src = metal_buf_ro(Wf, elems * sizeof(float));
    if (!src) return -1;
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:g_tr_pipe];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:g_wt_buf offset:0 atIndex:1];
        uint32_t dim[2] = { (uint32_t)in, (uint32_t)out };
        [enc setBytes:dim length:sizeof(dim) atIndex:2];
        MTLSize grid = MTLSizeMake((NSUInteger)in, (NSUInteger)out, 1);
        MTLSize tg = MTLSizeMake(16, 16, 1);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) return -1;
    }
    g_wt_key = Wf;
    g_wt_in = in;
    g_wt_out = out;
    return 0;
}

/* The GPU f32 GEMM/GEMV paths lose to Accelerate at every model shape on
 * this machine (docs/perf/goal.md s5e: custom shader 0.42x, MPS 0.93x of
 * cblas), so under NN_BACKEND=metal the f32 entry points run Accelerate and
 * the GPU is spent where it pays: the tiled bf16 GEMM in heterogeneous
 * splits (gemm_bf16_T_begin/end). NN_METAL_MM=shader|mps re-routes the f32
 * GEMM/GEMV to the GPU for A/B; read per call so tests can toggle it. */
static int metal_f32_mode(void)
{
    const char *e = getenv("NN_METAL_MM");
    if (!e) return 0;
    if (strcmp(e, "shader") == 0) return 1;
    if (strcmp(e, "mps") == 0) return 2;
    return 0;
}

static int metal_mm_abt_shader(float *Y, const float *X, const float *Wf,
                               int in, int out, int T)
{
    if (!metal_shader_try()) return -1;
    if (in <= 0 || out <= 0 || T <= 0) return -1;
    if ((in & 7) || (out & 7) || (T & 7)) return -1;   /* 8x8 tiles need 8s */
    if (metal_wt_refresh(Wf, in, out) != 0) return -1;

    const size_t Xsz = (size_t)T * in * sizeof(float);
    const size_t Ysz = (size_t)T * out * sizeof(float);
    if (Ysz > (1u << 30)) return -1;

    @autoreleasepool {
        id<MTLBuffer> bufA = metal_buf_ro(X, Xsz);
        int y_copied = 0;
        id<MTLBuffer> bufC = metal_buf_rw(Y, Ysz, &y_copied);
        if (!bufA || !bufC) return -1;

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:g_mm_pipe];
        [enc setBuffer:bufA offset:0 atIndex:0];
        [enc setBuffer:g_wt_buf offset:0 atIndex:1];
        [enc setBuffer:bufC offset:0 atIndex:2];
        uint32_t dims[2] = { (uint32_t)in, (uint32_t)out };
        [enc setBytes:dims length:sizeof(dims) atIndex:3];
        MTLSize grid = MTLSizeMake((NSUInteger)(T / 8), (NSUInteger)(out / 8), 1);
        MTLSize tg = MTLSizeMake(32, 1, 1);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) return -1;
        if (y_copied) memcpy(Y, [bufC contents], Ysz);
    }
    return 0;
}

static int metal_matmul_f32(float *y, const float *x, const float *Wf,
                            int in, int out) {
    if (!metal_init() || !g_available) return -1;
    if (in <= 0 || out <= 0) return -1;
    if (metal_f32_mode() == 0)            /* default: Accelerate (see above) */
        return nn_matmul_bf16_mac_cached(y, x, Wf, in, out);

    const size_t Wsz = (size_t)in * out * sizeof(float);
    const size_t Xsz = (size_t)in * sizeof(float);
    const size_t Ysz = (size_t)out * sizeof(float);

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];

        MPSMatrixDescriptor *descW = [MPSMatrixDescriptor
            matrixDescriptorWithRows:(NSUInteger)out
                             columns:(NSUInteger)in
                            rowBytes:(NSUInteger)(in * sizeof(float))
                            dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *descX = [MPSMatrixDescriptor
            matrixDescriptorWithRows:(NSUInteger)in
                             columns:1
                            rowBytes:(NSUInteger)sizeof(float)
                            dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *descY = [MPSMatrixDescriptor
            matrixDescriptorWithRows:(NSUInteger)out
                             columns:1
                            rowBytes:(NSUInteger)sizeof(float)
                            dataType:MPSDataTypeFloat32];

        id<MTLBuffer> bufW = metal_buf_ro(Wf, Wsz);
        id<MTLBuffer> bufX = metal_buf_ro(x, Xsz);
        int y_copied = 0;
        id<MTLBuffer> bufY = metal_buf_rw(y, Ysz, &y_copied);
        if (!bufW || !bufX || !bufY) return -1;

        MPSMatrix *mW = [[MPSMatrix alloc] initWithBuffer:bufW descriptor:descW];
        MPSMatrix *mX = [[MPSMatrix alloc] initWithBuffer:bufX descriptor:descX];
        MPSMatrix *mY = [[MPSMatrix alloc] initWithBuffer:bufY descriptor:descY];

        MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:g_device
             transposeLeft:NO
            transposeRight:NO
               resultRows:(NSUInteger)out
            resultColumns:1
            interiorColumns:(NSUInteger)in
                   alpha:1.0f
                    beta:0.0f];

        [mm encodeToCommandBuffer:cmd leftMatrix:mW rightMatrix:mX resultMatrix:mY];
        [cmd commit];
        [cmd waitUntilCompleted];

        if (cmd.error) return -1;
        if (y_copied)
            memcpy(y, [bufY contents], Ysz);
    }
    return 0;
}

static int metal_matmul_f32_T(float *Y, const float *X, const float *Wf,
                              int in, int out, int T) {
    if (!metal_init() || !g_available) return -1;
    if (in <= 0 || out <= 0 || T <= 0) return -1;

    /* Default: Accelerate (GPU f32 GEMMs lose here - see metal_f32_mode).
     * NN_METAL_MM=shader: the Phase 2 simdgroup_float8x8 shader when
     * tile-friendly, MPS otherwise; NN_METAL_MM=mps: MPSMatrixMultiplication.
     * All three are gate-checked against the same pinned refs. */
    const int mode = metal_f32_mode();
    if (mode == 0) return nn_matmul_bf16_mac_cached_T(Y, X, Wf, in, out, T);
    if (mode == 1 && metal_mm_abt_shader(Y, X, Wf, in, out, T) == 0) return 0;

    const size_t Wsz = (size_t)in * out * sizeof(float);
    const size_t Xsz = (size_t)T * in * sizeof(float);
    const size_t Ysz = (size_t)T * out * sizeof(float);

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];

        MPSMatrixDescriptor *descW = [MPSMatrixDescriptor
            matrixDescriptorWithRows:(NSUInteger)out
                             columns:(NSUInteger)in
                            rowBytes:(NSUInteger)(in * sizeof(float))
                            dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *descX = [MPSMatrixDescriptor
            matrixDescriptorWithRows:(NSUInteger)T
                             columns:(NSUInteger)in
                            rowBytes:(NSUInteger)(in * sizeof(float))
                            dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *descY = [MPSMatrixDescriptor
            matrixDescriptorWithRows:(NSUInteger)T
                             columns:(NSUInteger)out
                            rowBytes:(NSUInteger)(out * sizeof(float))
                            dataType:MPSDataTypeFloat32];

        id<MTLBuffer> bufW = metal_buf_ro(Wf, Wsz);
        id<MTLBuffer> bufX = metal_buf_ro(X, Xsz);
        int y_copied = 0;
        id<MTLBuffer> bufY = metal_buf_rw(Y, Ysz, &y_copied);
        if (!bufW || !bufX || !bufY) return -1;

        MPSMatrix *mW = [[MPSMatrix alloc] initWithBuffer:bufW descriptor:descW];
        MPSMatrix *mX = [[MPSMatrix alloc] initWithBuffer:bufX descriptor:descX];
        MPSMatrix *mY = [[MPSMatrix alloc] initWithBuffer:bufY descriptor:descY];

        /* Y[T x out] = X[T x in] * Wf[out x in]^T: with transposeRight:YES the
         * LEFT operand is X (M=T, K=in) and the transposed RIGHT operand is
         * Wf (N=out, K=in). Swapping them once aborted in MPS with "requested
         * rows in right input matrix exceeds right input matrix size" (the
         * right matrix must expose N rows, not T). */
        MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:g_device
             transposeLeft:NO
            transposeRight:YES
               resultRows:(NSUInteger)T
            resultColumns:(NSUInteger)out
            interiorColumns:(NSUInteger)in
                   alpha:1.0f
                    beta:0.0f];

        [mm encodeToCommandBuffer:cmd leftMatrix:mX rightMatrix:mW resultMatrix:mY];
        [cmd commit];
        [cmd waitUntilCompleted];

        if (cmd.error) return -1;
        if (y_copied)
            memcpy(Y, [bufY contents], Ysz);
    }
    return 0;
}

/* matmul_bf16 on GPU: exact bf16->f32 widening (left shift), one thread per
 * output row, f32 accumulation in row-k order (deterministic, tolerance-class
 * vs the NEON reference). Falls back to the CPU backend for tiny rows where a
 * GPU round-trip costs more than the dot. */
static int metal_matmul_bf16(float *y, const float *x, const uint16_t *W,
                             int in, int out) {
    if (!metal_shader_try()) return -1;
    if (in < 64 || out < 16) return -1;          /* GPU round-trip threshold */
    const size_t Wsz = (size_t)in * out * sizeof(uint16_t);
    const size_t Xsz = (size_t)in * sizeof(float);
    const size_t Ysz = (size_t)out * sizeof(float);
    if (Ysz > (1u << 30)) return -1;

    @autoreleasepool {
        id<MTLBuffer> bufW = metal_buf_ro(W, Wsz);
        id<MTLBuffer> bufX = metal_buf_ro(x, Xsz);
        int y_copied = 0;
        id<MTLBuffer> bufY = metal_buf_rw(y, Ysz, &y_copied);
        if (!bufW || !bufX || !bufY) return -1;

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:g_b16_pipe];
        [enc setBuffer:bufW offset:0 atIndex:0];
        [enc setBuffer:bufX offset:0 atIndex:1];
        [enc setBuffer:bufY offset:0 atIndex:2];
        uint32_t dims[2] = { (uint32_t)in, (uint32_t)out };
        [enc setBytes:dims length:sizeof(dims) atIndex:3];
        MTLSize grid = MTLSizeMake((NSUInteger)out, 1, 1);
        MTLSize tg = MTLSizeMake(128, 1, 1);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) return -1;
        if (y_copied) memcpy(y, [bufY contents], Ysz);
    }
    return 0;
}

/* ---- Phase 3 host side: Y[T][out] = X[T][in] . W[out][in]^T, W bf16 ----
 * encode = bind (zero-copy via regions where possible), commit, return;
 * finish = wait (+ copy back a non-zero-copy Y). The sync entry is
 * encode+finish; begin/end expose the two halves so a CPU GEMM can run on
 * the other output columns of the same Y meanwhile (heterogeneous split). */
typedef struct { uint64_t x_off, w_off, y_off; uint32_t K, N, T, split, ldy, vec; } nn_gemm_params_t;
typedef struct { uint64_t x_off; uint32_t T, K, split, vec, gx; } nn_stage_params_t;
typedef struct { uint64_t x_off, y_off, g_off; uint32_t H, T, wg; float eps; } nn_rms_params_t;
typedef struct { uint64_t v_off, cs_off; uint32_t H, n_heads, head_dim, half, T, pad; } nn_rope_params_t;
typedef struct { uint64_t a_off, b_off, y_off; uint32_t FF, T, f3, silu, pad2; } nn_act_params_t;
typedef struct { uint64_t d_off, s_off; uint32_t n, pad; } nn_resid_params_t;
typedef struct { uint64_t y_off, b_off; uint32_t n, pad; } nn_bias_params_t;
typedef struct { uint64_t q_off, k_off, v_off, y_off;
                 uint32_t H, hd, kvh, nh, T, S, start, kvd, kstep, kv16;
                 float inv; } nn_flash_params_t;
typedef struct { void *cmd; void *bufY; float *Y; size_t Ysz; int copied; } metal_gemm_handle_t;

/* NN_METAL_GEMM selects the activation class and the scheduler variant
 * (read per call so tests can toggle it):
 *   (unset) -> split hi+lo (reference-class) on the SINGLE-BUFFER 16 KB kernel.
 *              The 5-mode interleaved A/B (2026-09-03) measured the single-
 *              buffer scheduler 12-20% faster than the double-buffered 32 KB
 *              sibling on every shape (two threadgroups per core beat the
 *              prefetch overlap); it is bit-identical math, so it is default.
 *   bf16    -> single-pass bf16 (fast, tolerance-class), single-buffer kernel
 *   dbsplit -> split hi+lo on the double-buffered 32 KB kernel (A/B retainer)
 *   dbbf16  -> single-pass on the double-buffered kernel (A/B retainer)
 * Bit 0 = split flag (1 = hi+lo reference class); bit 1 = double-buffered. */
static int metal_gemm_mode(void)
{
    const char *e = getenv("NN_METAL_GEMM");
    if (e && strcmp(e, "bf16") == 0) return 0;
    if (e && strcmp(e, "dbsplit") == 0) return 3;
    if (e && strcmp(e, "dbbf16") == 0) return 2;
    return 1;
}

static int metal_gemm_encode(float *Y, int ldy, const float *X, const uint16_t *W,
                             int in, int out, int T, metal_gemm_handle_t *h)
{
    memset(h, 0, sizeof *h);
    if (!metal_shader_try() || !g_gemm_pipe || !g_stage_pipe) return -1;
    if (in <= 0 || out <= 0 || T <= 0 || ldy < out) return -1;
    if ((in & 31) || (out & 63)) return -1;   /* tile contract: K%32, N%64 */
    const size_t Xsz = (size_t)T * in * sizeof(float);
    const size_t Wsz = (size_t)in * out * sizeof(uint16_t);
    const size_t Ysz = ((size_t)(T - 1) * (size_t)ldy + (size_t)out) * sizeof(float);
    size_t xo, wo, yo;
    int xc, wc, yc;
    id<MTLBuffer> bX = metal_locate(X, Xsz, 0, &xo, &xc);
    id<MTLBuffer> bW = metal_locate(W, Wsz, 0, &wo, &wc);
    id<MTLBuffer> bY = metal_locate(Y, Ysz, 1, &yo, &yc);
    if (!bX || !bW || !bY) return -1;
    if ((xo & 3) || (wo & 1) || (yo & 3)) return -1;
    if (yc && ldy != out) return -1;   /* copy-back needs a dense Y: strided callers register Y */
    const int mode = metal_gemm_mode(), split = mode & 1;
    /* B1: staged-activation scratch: srow x K bfloats per plane (hi, and lo
     * when split), srow = round_up(T, 64) so every GEMM tile reads in bounds;
     * rows [T, srow) stay zero from the allocation (never written). */
    const uint32_t srow = (((uint32_t)T + 63u) / 64u) * 64u;
    const size_t bplane = (size_t)srow * (size_t)in;   /* bfloats per plane */
    const size_t need = bplane * (size_t)(split ? 2u : 1u) * sizeof(uint16_t);
    if (!g_stage_buf || g_stage_bytes < need) {
        g_stage_buf = [g_device newBufferWithLength:need options:MTLResourceStorageModeShared];
        if (!g_stage_buf) return -1;
        g_stage_bytes = need;
    }
    const size_t lo_off = split ? bplane * sizeof(uint16_t) : 0;

    id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
    {   /* encoder 1: stage X -> bf16 hi (+lo). Encoder order within one
         * command buffer is sequential, so the GEMM below sees the result. */
        id<MTLComputeCommandEncoder> senc = [cmd computeCommandEncoder];
        [senc setComputePipelineState:g_stage_pipe];
        [senc setBuffer:bX offset:0 atIndex:0];
        [senc setBuffer:g_stage_buf offset:0 atIndex:1];
        [senc setBuffer:g_stage_buf offset:lo_off atIndex:2];
        nn_stage_params_t sp;
        sp.x_off = xo / sizeof(float);
        sp.T = (uint32_t)T; sp.K = (uint32_t)in;
        sp.split = (uint32_t)split;
        sp.vec = ((xo & 15) == 0) ? 1u : 0u;
        const uint32_t n4 = ((uint32_t)T * (uint32_t)in) >> 2;
        sp.gx = (n4 + 255u) / 256u;
        [senc setBytes:&sp length:sizeof sp atIndex:3];
        MTLSize sg = MTLSizeMake((NSUInteger)sp.gx, 1, 1);
        MTLSize st = MTLSizeMake(256, 1, 1);
        [senc dispatchThreadgroups:sg threadsPerThreadgroup:st];
        [senc endEncoding];
    }
    {   /* encoder 2: the tiled bf16 GEMM reading the staged planes */
        nn_gemm_params_t prm;
        prm.x_off = 0;                         /* staged hi plane starts at 0 */
        prm.w_off = wo / sizeof(uint16_t);
        prm.y_off = yo / sizeof(float);
        prm.K = (uint32_t)in; prm.N = (uint32_t)out; prm.T = (uint32_t)T;
        prm.split = (uint32_t)split;
        prm.ldy = (uint32_t)ldy;
        prm.vec = ((wo & 7) == 0) ? 1u : 0u;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:(mode & 2) ? g_gemm_pipe : g_gemm_S_pipe];
        [enc setBuffer:g_stage_buf offset:0 atIndex:0];
        [enc setBuffer:g_stage_buf offset:lo_off atIndex:1];
        [enc setBuffer:bW offset:0 atIndex:2];
        [enc setBuffer:bY offset:0 atIndex:3];
        [enc setBytes:&prm length:sizeof prm atIndex:4];
        MTLSize grid = MTLSizeMake((NSUInteger)((out + 127) / 128), (NSUInteger)((T + 63) / 64), 1);
        MTLSize tg = MTLSizeMake(256, 1, 1);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
    }
    [cmd commit];
    h->cmd = (__bridge_retained void *)cmd;
    h->bufY = yc ? (__bridge_retained void *)bY : NULL;
    h->Y = Y; h->Ysz = Ysz; h->copied = yc;
    return 0;
}

static double g_gemm_gpu_busy = 0.0;   /* sum of GPUEndTime-GPUStartTime */
double nn_metal_gemm_gpu_seconds(int reset)
{
    const double v = g_gemm_gpu_busy;
    if (reset) g_gemm_gpu_busy = 0.0;
    return v;
}

static int metal_gemm_finish(metal_gemm_handle_t *h)
{
    if (!h->cmd) return -1;
    id<MTLCommandBuffer> cmd = (__bridge_transfer id<MTLCommandBuffer>)h->cmd;
    id<MTLBuffer> bY = h->bufY ? (__bridge_transfer id<MTLBuffer>)h->bufY : nil;
    h->cmd = NULL; h->bufY = NULL;
    [cmd waitUntilCompleted];
    if (cmd.error) return -1;
    g_gemm_gpu_busy += (double)(cmd.GPUEndTime - cmd.GPUStartTime);
    if (h->copied && bY) memcpy(h->Y, [bY contents], h->Ysz);
    return 0;
}

static int metal_gemm_bf16_T(float *Y, const float *X, const uint16_t *W,
                             int in, int out, int T)
{
    metal_gemm_handle_t h;
    @autoreleasepool {
        if (metal_gemm_encode(Y, out, X, W, in, out, T, &h) != 0) return -1;
        return metal_gemm_finish(&h);
    }
}

static int metal_gemm_begin(float *Y, int ldy, const float *X, const uint16_t *W,
                            int in, int out, int T, void *handle)
{
    _Static_assert(sizeof(metal_gemm_handle_t) <= NN_GEMM_HANDLE_BYTES,
                   "gemm handle exceeds NN_GEMM_HANDLE_BYTES");
    @autoreleasepool {
        return metal_gemm_encode(Y, ldy, X, W, in, out, T,
                                 (metal_gemm_handle_t *)handle);
    }
}

static int metal_gemm_end(void *handle)
{
    @autoreleasepool { return metal_gemm_finish((metal_gemm_handle_t *)handle); }
}

/* ---------------- B2: one command buffer per layer (sequence) --------------
 * A sequence collects every GPU op of a layer chunk into ONE command buffer:
 * encoded in order, a single commit+wait at seq_end. Each op opens its own
 * encoder (encoder boundaries within a command buffer are ordered), so the
 * stage->GEMM dependencies hold without explicit barriers. */
struct nn_metal_seq {
    id<MTLCommandBuffer> cmd;
    /* stage cache: consecutive rmsnorm->GEMM groups share one staged X;
     * queue order makes reuse safe (nothing rewrites X mid-sequence). */
    const float *st_x;
    int st_T, st_K, st_split, st_ok;
};

static int metal_seq_stage(nn_metal_seq_t *s, const float *X, int in, int T,
                           int split)
{
    if (s->st_ok && s->st_x == X && s->st_T == T && s->st_K == in &&
        s->st_split == split)
        return 0;
    const size_t Xsz = (size_t)T * in * sizeof(float);
    size_t xo; int xc;
    id<MTLBuffer> bX = metal_locate(X, Xsz, 0, &xo, &xc);
    if (!bX || (xo & 3)) return -1;
    const uint32_t srow = (((uint32_t)T + 63u) / 64u) * 64u;
    const size_t bplane = (size_t)srow * (size_t)in;
    const size_t need = bplane * (size_t)(split ? 2u : 1u) * sizeof(uint16_t);
    if (!g_stage_buf || g_stage_bytes < need) {
        g_stage_buf = [g_device newBufferWithLength:need options:MTLResourceStorageModeShared];
        if (!g_stage_buf) return -1;
        g_stage_bytes = need;
    }
    const size_t lo_off = split ? bplane * sizeof(uint16_t) : 0;
    nn_stage_params_t sp;
    sp.x_off = xo / sizeof(float);
    sp.T = (uint32_t)T; sp.K = (uint32_t)in;
    sp.split = (uint32_t)split;
    sp.vec = ((xo & 15) == 0) ? 1u : 0u;
    const uint32_t n4 = ((uint32_t)T * (uint32_t)in) >> 2;
    sp.gx = (n4 + 255u) / 256u;
    id<MTLComputeCommandEncoder> enc = [s->cmd computeCommandEncoder];
    [enc setComputePipelineState:g_stage_pipe];
    [enc setBuffer:bX offset:0 atIndex:0];
    [enc setBuffer:g_stage_buf offset:0 atIndex:1];
    [enc setBuffer:g_stage_buf offset:lo_off atIndex:2];
    [enc setBytes:&sp length:sizeof sp atIndex:3];
    MTLSize sg = MTLSizeMake((NSUInteger)sp.gx, 1, 1);
    MTLSize st = MTLSizeMake(256, 1, 1);
    [enc dispatchThreadgroups:sg threadsPerThreadgroup:st];
    [enc endEncoding];
    s->st_x = X; s->st_T = T; s->st_K = in; s->st_split = split; s->st_ok = 1;
    return 0;
}

int nn_metal_seq_available(void)
{
    return (metal_shader_try() && g_gemm_pipe && g_gemm_S_pipe && g_stage_pipe &&
            g_rms_pipe && g_rope_pipe && g_act_pipe && g_resid_pipe &&
            g_bias_pipe && g_flash_pipe && g_argmax_pipe) ? 1 : 0;
}

int nn_metal_seq_begin(nn_metal_seq_t **out)
{
    if (!nn_metal_seq_available()) return -1;
    nn_metal_seq_t *s = calloc(1, sizeof *s);
    if (!s) return -1;
    s->cmd = [g_queue commandBuffer];
    *out = s;
    return 0;
}

int nn_metal_seq_end(nn_metal_seq_t *s)
{
    if (!s || !s->cmd) return -1;
    id<MTLCommandBuffer> cmd = s->cmd;
    [cmd commit];
    [cmd waitUntilCompleted];
    const int rc = cmd.error ? -1 : 0;
    s->cmd = nil;
    free(s);
    return rc;
}

int nn_metal_seq_stage_gemm(nn_metal_seq_t *s, float *Y, int ldy,
                            const float *X, const uint16_t *W,
                            int in, int out, int T)
{
    if (!s || !s->cmd || in <= 0 || out <= 0 || T <= 0 || ldy < out) return -1;
    if ((in & 31) || (out & 63)) return -1;
    const size_t Wsz = (size_t)in * out * sizeof(uint16_t);
    const size_t Ysz = ((size_t)(T - 1) * (size_t)ldy + (size_t)out) * sizeof(float);
    size_t wo, yo; int wc, yc;
    id<MTLBuffer> bW = metal_locate(W, Wsz, 0, &wo, &wc);
    id<MTLBuffer> bY = metal_locate(Y, Ysz, 1, &yo, &yc);
    if (!bW || !bY || (wo & 1) || (yo & 3)) return -1;
    if (yc && ldy != out) return -1;
    const int mode = metal_gemm_mode(), split = mode & 1;
    if (metal_seq_stage(s, X, in, T, split) != 0) return -1;
    const size_t bplane = (size_t)((((uint32_t)T + 63u) / 64u) * 64u) * (size_t)in;
    const size_t lo_off = split ? bplane * sizeof(uint16_t) : 0;
    nn_gemm_params_t prm;
    prm.x_off = 0;
    prm.w_off = wo / sizeof(uint16_t);
    prm.y_off = yo / sizeof(float);
    prm.K = (uint32_t)in; prm.N = (uint32_t)out; prm.T = (uint32_t)T;
    prm.split = (uint32_t)split;
    prm.ldy = (uint32_t)ldy;
    prm.vec = ((wo & 7) == 0) ? 1u : 0u;
    id<MTLComputeCommandEncoder> enc = [s->cmd computeCommandEncoder];
    [enc setComputePipelineState:(mode & 2) ? g_gemm_pipe : g_gemm_S_pipe];
    [enc setBuffer:g_stage_buf offset:0 atIndex:0];
    [enc setBuffer:g_stage_buf offset:lo_off atIndex:1];
    [enc setBuffer:bW offset:0 atIndex:2];
    [enc setBuffer:bY offset:0 atIndex:3];
    [enc setBytes:&prm length:sizeof prm atIndex:4];
    MTLSize grid = MTLSizeMake((NSUInteger)((out + 127) / 128), (NSUInteger)((T + 63) / 64), 1);
    MTLSize tg = MTLSizeMake(256, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    return 0;
}

int nn_metal_seq_rmsnorm(nn_metal_seq_t *s, float *Y, const float *X,
                         const uint16_t *gamma, int T, int H, float eps)
{
    if (!s || !s->cmd || T <= 0 || H <= 0) return -1;
    const size_t sz = (size_t)T * H * sizeof(float);
    size_t xo, yo, go; int xc, yc, gc;
    id<MTLBuffer> bX = metal_locate(X, sz, 0, &xo, &xc);
    id<MTLBuffer> bY = metal_locate(Y, sz, 1, &yo, &yc);
    if (!bX || !bY || (xo & 3) || (yo & 3)) return -1;
    if (yc) return -1;   /* in-place friendly; registered Y expected */
    id<MTLBuffer> bG = gamma ? metal_locate(gamma, (size_t)H * 2, 0, &go, &gc) : bY;
    if (!bG) return -1;
    nn_rms_params_t prm;
    prm.x_off = xo / sizeof(float);
    prm.y_off = yo / sizeof(float);
    prm.g_off = go / sizeof(uint16_t);
    prm.H = (uint32_t)H; prm.T = (uint32_t)T;
    prm.wg = gamma ? 1u : 0u;
    prm.eps = eps;
    id<MTLComputeCommandEncoder> enc = [s->cmd computeCommandEncoder];
    [enc setComputePipelineState:g_rms_pipe];
    [enc setBuffer:bX offset:0 atIndex:0];
    [enc setBuffer:bY offset:0 atIndex:1];
    [enc setBuffer:bG offset:0 atIndex:2];
    [enc setBytes:&prm length:sizeof prm atIndex:3];
    MTLSize grid = MTLSizeMake((NSUInteger)T, 1, 1);
    MTLSize tg = MTLSizeMake(256, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    return 0;
}

int nn_metal_seq_rope(nn_metal_seq_t *s, float *v, const float *cs,
                      int n_heads, int head_dim, int half, int T)
{
    if (!s || !s->cmd || n_heads <= 0 || head_dim <= 0 || half <= 0 || T <= 0)
        return -1;
    const size_t vsz = (size_t)T * n_heads * head_dim * sizeof(float);
    const size_t csz = (size_t)T * 2 * half * sizeof(float);
    size_t vo, co; int vc, cc;
    id<MTLBuffer> bV = metal_locate(v, vsz, 1, &vo, &vc);
    id<MTLBuffer> bC = metal_locate(cs, csz, 0, &co, &cc);
    if (!bV || !bC || (vo & 3) || (co & 3)) return -1;
    if (vc) return -1;              /* in-place: registered v expected */
    nn_rope_params_t prm;
    prm.v_off = vo / sizeof(float);
    prm.cs_off = co / sizeof(float);
    prm.H = (uint32_t)(n_heads * head_dim);
    prm.n_heads = (uint32_t)n_heads;
    prm.head_dim = (uint32_t)head_dim;
    prm.half = (uint32_t)half;
    prm.T = (uint32_t)T;
    prm.pad = 0;
    id<MTLComputeCommandEncoder> enc = [s->cmd computeCommandEncoder];
    [enc setComputePipelineState:g_rope_pipe];
    [enc setBuffer:bV offset:0 atIndex:0];
    [enc setBuffer:bC offset:0 atIndex:1];
    [enc setBytes:&prm length:sizeof prm atIndex:2];
    const NSUInteger n = (NSUInteger)T * n_heads * half;
    MTLSize grid = MTLSizeMake((n + 255) / 256, 1, 1);
    MTLSize tg = MTLSizeMake(256, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    return 0;
}

int nn_metal_seq_act(nn_metal_seq_t *s, float *hb, const float *hb3,
                     int T, int FF, int silu, int f3)
{
    if (!s || !s->cmd || T <= 0 || FF <= 0) return -1;
    const size_t sz = (size_t)T * FF * sizeof(float);
    size_t ao, bo; int ac, bc;
    id<MTLBuffer> bA = metal_locate(hb, sz, 1, &ao, &ac);
    if (!bA || (ao & 15) || ac) return -1;
    id<MTLBuffer> bB = f3 ? metal_locate(hb3, sz, 0, &bo, &bc) : bA;
    if (!bB || (bo & 15)) return -1;   /* float4 element offsets */
    nn_act_params_t prm;
    prm.a_off = ao / sizeof(float);
    prm.b_off = bo / sizeof(float);
    prm.y_off = ao / sizeof(float);
    prm.FF = (uint32_t)FF; prm.T = (uint32_t)T;
    prm.f3 = (uint32_t)f3; prm.silu = (uint32_t)silu;
    prm.pad2 = 0;
    id<MTLComputeCommandEncoder> enc = [s->cmd computeCommandEncoder];
    [enc setComputePipelineState:g_act_pipe];
    [enc setBuffer:bA offset:0 atIndex:0];
    [enc setBuffer:bB offset:0 atIndex:1];
    [enc setBuffer:bA offset:0 atIndex:2];
    [enc setBytes:&prm length:sizeof prm atIndex:3];
    const NSUInteger n4 = ((size_t)T * FF + 3) / 4;
    MTLSize grid = MTLSizeMake((n4 + 255) / 256, 1, 1);
    MTLSize tg = MTLSizeMake(256, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    return 0;
}

int nn_metal_seq_addbias(nn_metal_seq_t *s, float *Y, const uint16_t *bias,
                        int T, int n)
{
    if (!s || !s->cmd || T <= 0 || n <= 0 || (n & 3)) return -1;
    const size_t ysz = (size_t)T * n * sizeof(float);
    const size_t bsz = (size_t)n * sizeof(uint16_t);
    size_t yo, bo; int yc, bc;
    id<MTLBuffer> bY = metal_locate(Y, ysz, 1, &yo, &yc);
    id<MTLBuffer> bB = metal_locate(bias, bsz, 0, &bo, &bc);
    if (!bY || !bB || (yo & 15) || (bo & 7) || yc) return -1;
    nn_bias_params_t prm;
    prm.y_off = yo / sizeof(float);
    prm.b_off = bo / sizeof(uint16_t);
    prm.n = (uint32_t)n;
    prm.pad = (uint32_t)((size_t)T * n);
    id<MTLComputeCommandEncoder> enc = [s->cmd computeCommandEncoder];
    [enc setComputePipelineState:g_bias_pipe];
    [enc setBuffer:bB offset:0 atIndex:0];
    [enc setBuffer:bY offset:0 atIndex:1];
    [enc setBytes:&prm length:sizeof prm atIndex:2];
    const NSUInteger n4 = ((size_t)T * n) / 4;
    MTLSize grid = MTLSizeMake((n4 + 255) / 256, 1, 1);
    MTLSize tg = MTLSizeMake(256, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    return 0;
}

int nn_metal_seq_resid(nn_metal_seq_t *s, float *dest, const float *src,
                       int T, int n)
{
    if (!s || !s->cmd || T <= 0 || n <= 0) return -1;
    const size_t sz = (size_t)T * n * sizeof(float);
    size_t do_, so; int dc, sc;
    id<MTLBuffer> bD = metal_locate(dest, sz, 1, &do_, &dc);
    id<MTLBuffer> bS = metal_locate(src, sz, 0, &so, &sc);
    if (!bD || !bS || (do_ & 15) || (so & 15) || dc) return -1;  /* float4 */
    nn_resid_params_t prm;
    prm.d_off = do_ / sizeof(float);
    prm.s_off = so / sizeof(float);
    prm.n = (uint32_t)((size_t)T * n);
    prm.pad = 0;
    id<MTLComputeCommandEncoder> enc = [s->cmd computeCommandEncoder];
    [enc setComputePipelineState:g_resid_pipe];
    [enc setBuffer:bS offset:0 atIndex:0];
    [enc setBuffer:bD offset:0 atIndex:1];
    [enc setBytes:&prm length:sizeof prm atIndex:2];
    if ((T * n) % 4) return -1;      /* float4 path contract */
    const NSUInteger n4 = ((size_t)T * n) / 4;
    MTLSize grid = MTLSizeMake((n4 + 255) / 256, 1, 1);
    MTLSize tg = MTLSizeMake(256, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    return 0;
}

int nn_metal_seq_flash_attn(nn_metal_seq_t *s, float *Y, const float *Q,
                            const void *kcache, const void *vcache,
                            int L, int T, int S, int start,
                            int nh, int hd, int kvh, int H, int kvd,
                            int max_ctx, int kv16, float inv)
{
    if (!s || !s->cmd || T <= 0 || S <= 0 || nh <= 0 || hd <= 0 || hd > 256 ||
        kvh <= 0 || H <= 0 || kvd <= 0 || max_ctx <= 0)
        return -1;
    const size_t elem = kv16 ? 2u : 4u;
    const size_t ksz = (size_t)L * (size_t)max_ctx * (size_t)kvd * elem
                       + ((size_t)max_ctx * (size_t)kvd) * elem;   /* layer slice + 1 stride */
    size_t ko, vo, qo, yo; int kc, vc, qc, yc;
    id<MTLBuffer> bK = metal_locate(kcache, ksz, 0, &ko, &kc);
    id<MTLBuffer> bV = metal_locate(vcache, ksz, 0, &vo, &vc);
    id<MTLBuffer> bQ = metal_locate(Q, (size_t)T * H * sizeof(float), 0, &qo, &qc);
    id<MTLBuffer> bY = metal_locate(Y, (size_t)T * H * sizeof(float), 1, &yo, &yc);
    if (!bK || !bV || !bQ || !bY || yc || (qo & 3) || (yo & 3)) return -1;
    nn_flash_params_t prm;
    prm.q_off = qo / sizeof(float);
    prm.k_off = ko + (size_t)L * (size_t)max_ctx * (size_t)kvd * elem;
    prm.v_off = vo + (size_t)L * (size_t)max_ctx * (size_t)kvd * elem;
    prm.y_off = yo / sizeof(float);
    prm.H = (uint32_t)H; prm.hd = (uint32_t)hd; prm.kvh = (uint32_t)kvh;
    prm.nh = (uint32_t)nh; prm.T = (uint32_t)T; prm.S = (uint32_t)S;
    prm.start = (uint32_t)start; prm.kvd = (uint32_t)kvd;
    prm.kstep = (uint32_t)kvd;   /* position stride within the layer */
    (void)max_ctx;               /* the layer offset was baked into k_off/v_off */
    prm.kv16 = (uint32_t)(kv16 ? 1 : 0);
    prm.inv = inv;
    id<MTLComputeCommandEncoder> enc = [s->cmd computeCommandEncoder];
    [enc setComputePipelineState:g_flash_pipe];
    [enc setBuffer:bQ offset:0 atIndex:0];
    [enc setBuffer:bK offset:0 atIndex:1];
    [enc setBuffer:bV offset:0 atIndex:2];
    [enc setBuffer:bY offset:0 atIndex:3];
    [enc setBytes:&prm length:sizeof prm atIndex:4];
    MTLSize grid = MTLSizeMake((NSUInteger)T, (NSUInteger)nh, 1);
    MTLSize tg = MTLSizeMake(256, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    return 0;
}

int nn_metal_seq_argmax(nn_metal_seq_t *s, uint32_t *out_idx,
                        const float *logits, int N)
{
    if (!s || !s->cmd || !out_idx || !logits || N <= 0) return -1;
    size_t lo, oo; int lc, oc;
    id<MTLBuffer> bL = metal_locate(logits, (size_t)N * sizeof(float), 0, &lo, &lc);
    id<MTLBuffer> bO = metal_locate(out_idx, sizeof(uint32_t), 1, &oo, &oc);
    if (!bL || !bO || (lo & 3) || (oo & 3) || oc) return -1;   /* registered out */
    id<MTLComputeCommandEncoder> enc = [s->cmd computeCommandEncoder];
    [enc setComputePipelineState:g_argmax_pipe];
    [enc setBuffer:bL offset:lo atIndex:0];   /* the kernel indexes Lb[e] from the buffer */
    [enc setBuffer:bO offset:oo atIndex:1];
    uint32_t nn = (uint32_t)N;
    [enc setBytes:&nn length:sizeof nn atIndex:2];
    MTLSize grid = MTLSizeMake(1, 1, 1);
    MTLSize tg = MTLSizeMake(256, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    return 0;
}

void nn_metal_backend_register(void) {
    static const nn_backend_t metal_backend = {
        .name         = "metal",
        .available    = metal_init,
        .matmul_bf16  = metal_matmul_bf16,
        .matmul_f32   = metal_matmul_f32,
        .matmul_f32_T = metal_matmul_f32_T,
        .matmul_bf16_T = metal_gemm_bf16_T,
        .gemm_bf16_T_begin = metal_gemm_begin,
        .gemm_bf16_T_end   = metal_gemm_end,
        .rmsnorm      = NULL,
        .softmax      = NULL,
        .rope         = NULL,
        .q8_gemv      = NULL,
    };
    (void)nn_backend_register(&metal_backend);
}

#else
/* Non-Apple builds: the portable C stub in metal_backend.c is used. */
void nn_metal_backend_register(void) { }
#endif
