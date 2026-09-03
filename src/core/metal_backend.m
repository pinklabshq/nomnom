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

static id<MTLComputePipelineState> g_mm_pipe = nil;
static id<MTLComputePipelineState> g_tr_pipe = nil;
static id<MTLComputePipelineState> g_b16_pipe = nil;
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
    fprintf(stderr, "[metal] custom shader online (f32 nn + transpose + bf16 gemv)\n");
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

/* NN_METAL_MM=mps: bypass the custom GEMM shader and use MPS (A/B knob).
 * Read per call (a getenv is nothing next to a GEMM) so tests can toggle it. */
static int metal_force_mps(void)
{
    const char *e = getenv("NN_METAL_MM");
    return (e && strcmp(e, "mps") == 0) ? 1 : 0;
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

    /* Phase 2: custom simdgroup_float8x8 shader when tile-friendly; the
     * MPSMatrixMultiplication path below remains the fallback.
     * NN_METAL_MM=mps forces the MPS path (A/B knob: both are GPU-f32
     * tolerance-class and are checked against the same pinned refs). */
    if (!metal_force_mps() &&
        metal_mm_abt_shader(Y, X, Wf, in, out, T) == 0) return 0;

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

void nn_metal_backend_register(void) {
    static const nn_backend_t metal_backend = {
        .name         = "metal",
        .available    = metal_init,
        .matmul_bf16  = metal_matmul_bf16,
        .matmul_f32   = metal_matmul_f32,
        .matmul_f32_T = metal_matmul_f32_T,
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
