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
    "// Y[T x N] (f32) = X[T x K] (f32) . W[N x K]^T, W in its natural row-major bf16\n"
    "// weight layout (no transpose pass, no widened copy). One 64x64 output tile per\n"
    "// 128-thread threadgroup: 4 simdgroups x (32x32 = 4x4 float8x8 accumulators),\n"
    "// K-step 32 staged through 12 KB of threadgroup memory. X is converted to bf16\n"
    "// on load; split=1 keeps a bf16 residual and does a second MMA with it (~16-bit\n"
    "// activation mantissa: same numerics class as the f32 CPU reference, only the\n"
    "// summation order differs); split=0 is single-pass bf16 (faster, coarser).\n"
    "kernel void nn_gemm_bf16_T(const device float *Xb [[buffer(0)]],\n"
    "                           const device bfloat *Wb [[buffer(1)]],\n"
    "                           device float *Yb [[buffer(2)]],\n"
    "                           constant nn_gemm_params &p [[buffer(3)]],\n"
    "                           uint2 tg [[threadgroup_position_in_grid]],\n"
    "                           uint tid [[thread_index_in_threadgroup]],\n"
    "                           uint sgid [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    const device float *X = Xb + p.x_off;\n"
    "    const device bfloat *W = Wb + p.w_off;\n"
    "    device float *Y = Yb + p.y_off;\n"
    "    const uint K = p.K, T = p.T;\n"
    "    const uint m0 = tg.x * 64, n0 = tg.y * 64;\n"
    "    threadgroup float smem[3072];\n"
    "    threadgroup bfloat *As = reinterpret_cast<threadgroup bfloat *>(smem);\n"
    "    threadgroup bfloat *Al = As + 2048;\n"
    "    threadgroup bfloat *Bs = As + 4096;\n"
    "    const uint sm = (sgid >> 1) * 32, sn = (sgid & 1) * 32;\n"
    "    simdgroup_float8x8 acc[4][4];\n"
    "    for (uint i = 0; i < 4; i++)\n"
    "        for (uint j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.0f);\n"
    "    for (uint k0 = 0; k0 < K; k0 += 32) {\n"
    "        if (p.vec) {  // 16-byte X rows / 8-byte W rows: 4 elements per thread per pass\n"
    "            for (uint e4 = tid; e4 < 512; e4 += 128) {\n"
    "                const uint r = e4 >> 3, c4 = (e4 & 7) * 4;\n"
    "                const uint gm = m0 + r;\n"
    "                const float4 a = (gm < T) ? *reinterpret_cast<const device float4 *>(X + (ulong)gm * K + k0 + c4) : float4(0.0f);\n"
    "                const bfloat4 ah = bfloat4(a);\n"
    "                *reinterpret_cast<threadgroup bfloat4 *>(As + r * 32 + c4) = ah;\n"
    "                if (p.split) *reinterpret_cast<threadgroup bfloat4 *>(Al + r * 32 + c4) = bfloat4(a - float4(ah));\n"
    "                const ushort4 w4 = *reinterpret_cast<const device ushort4 *>(reinterpret_cast<const device ushort *>(W) + (ulong)(n0 + r) * K + k0 + c4);\n"
    "                *reinterpret_cast<threadgroup bfloat4 *>(Bs + r * 32 + c4) = as_type<bfloat4>(w4);\n"
    "            }\n"
    "        } else {\n"
    "        for (uint e = tid; e < 2048; e += 128) {\n"
    "            const uint r = e >> 5, c = e & 31;\n"
    "            const uint gm = m0 + r;\n"
    "            const float a = (gm < T) ? X[(ulong)gm * K + k0 + c] : 0.0f;\n"
    "            const bfloat ah = bfloat(a);\n"
    "            As[e] = ah;\n"
    "            if (p.split) Al[e] = bfloat(a - float(ah));\n"
    "            Bs[e] = W[(ulong)(n0 + r) * K + k0 + c];\n"
    "        }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint kk = 0; kk < 32; kk += 8) {\n"
    "            simdgroup_bfloat8x8 a[4], b[4];\n"
    "            for (uint i = 0; i < 4; i++)\n"
    "                simdgroup_load(a[i], As + (sm + i * 8) * 32 + kk, 32);\n"
    "            for (uint j = 0; j < 4; j++)\n"
    "                simdgroup_load(b[j], Bs + (sn + j * 8) * 32 + kk, 32, ulong2(0, 0), true);\n"
    "            for (uint i = 0; i < 4; i++)\n"
    "                for (uint j = 0; j < 4; j++)\n"
    "                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);\n"
    "            if (p.split) {\n"
    "                for (uint i = 0; i < 4; i++)\n"
    "                    simdgroup_load(a[i], Al + (sm + i * 8) * 32 + kk, 32);\n"
    "                for (uint i = 0; i < 4; i++)\n"
    "                    for (uint j = 0; j < 4; j++)\n"
    "                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (m0 + 64 <= T) {\n"
    "        for (uint i = 0; i < 4; i++)\n"
    "            for (uint j = 0; j < 4; j++)\n"
    "                simdgroup_store(acc[i][j], Y + (ulong)(m0 + sm + i * 8) * p.ldy + n0 + sn + j * 8, p.ldy);\n"
    "        return;\n"
    "    }\n"
    "    // partial M tile: stage 32x32 per simdgroup through smem (3 fit per round), guarded copy-out\n"
    "    for (uint round = 0; round < 2; round++) {\n"
    "        const uint lo = (round == 0) ? 0u : 3u, hi = (round == 0) ? 3u : 4u;\n"
    "        if (sgid >= lo && sgid < hi) {\n"
    "            threadgroup float *C = smem + (sgid - lo) * 1024;\n"
    "            for (uint i = 0; i < 4; i++)\n"
    "                for (uint j = 0; j < 4; j++)\n"
    "                    simdgroup_store(acc[i][j], C + (i * 8) * 32 + j * 8, 32);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint e = tid; e < (hi - lo) * 1024; e += 128) {\n"
    "            const uint s = lo + (e >> 10), r = (e >> 5) & 31, c = e & 31;\n"
    "            const uint gm = m0 + (s >> 1) * 32 + r;\n"
    "            if (gm < T) Y[(ulong)gm * p.ldy + n0 + (s & 1) * 32 + c] = smem[e];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n";

static id<MTLComputePipelineState> g_mm_pipe = nil;
static id<MTLComputePipelineState> g_tr_pipe = nil;
static id<MTLComputePipelineState> g_b16_pipe = nil;
static id<MTLComputePipelineState> g_gemm_pipe = nil;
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
        g_gemm_pipe = gfn ? [g_device newComputePipelineStateWithFunction:gfn error:&gerr] : nil;
        if (!g_gemm_pipe)
            fprintf(stderr, "[metal] bf16 GEMM pipeline unavailable: %s\n",
                    gerr ? [[gerr localizedDescription] UTF8String] : "?");
    }
    fprintf(stderr, "[metal] custom shader online (f32 nn + transpose + bf16 gemv%s)\n",
            g_gemm_pipe ? " + bf16 tiled gemm" : "");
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
typedef struct { void *cmd; void *bufY; float *Y; size_t Ysz; int copied; } metal_gemm_handle_t;

/* NN_METAL_GEMM=bf16 -> single-pass bf16 activations (fast, tolerance-class).
 * Default: split hi+lo activations (reference-class). Read per call. */
static int metal_gemm_split(void)
{
    const char *e = getenv("NN_METAL_GEMM");
    return (e && strcmp(e, "bf16") == 0) ? 0 : 1;
}

static int metal_gemm_encode(float *Y, int ldy, const float *X, const uint16_t *W,
                             int in, int out, int T, metal_gemm_handle_t *h)
{
    memset(h, 0, sizeof *h);
    if (!metal_shader_try() || !g_gemm_pipe) return -1;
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
    nn_gemm_params_t prm;
    prm.x_off = xo / sizeof(float);
    prm.w_off = wo / sizeof(uint16_t);
    prm.y_off = yo / sizeof(float);
    prm.K = (uint32_t)in; prm.N = (uint32_t)out; prm.T = (uint32_t)T;
    prm.split = (uint32_t)metal_gemm_split();
    prm.ldy = (uint32_t)ldy;
    prm.vec = ((xo & 15) == 0 && (wo & 7) == 0) ? 1u : 0u;
    id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:g_gemm_pipe];
    [enc setBuffer:bX offset:0 atIndex:0];
    [enc setBuffer:bW offset:0 atIndex:1];
    [enc setBuffer:bY offset:0 atIndex:2];
    [enc setBytes:&prm length:sizeof prm atIndex:3];
    MTLSize grid = MTLSizeMake((NSUInteger)((T + 63) / 64), (NSUInteger)(out / 64), 1);
    MTLSize tg = MTLSizeMake(128, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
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
