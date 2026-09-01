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
static id<MTLBuffer> metal_buf_ro(const float *p, size_t bytes) {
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

void nn_metal_backend_register(void) {
    static const nn_backend_t metal_backend = {
        .name         = "metal",
        .available    = metal_init,
        .matmul_bf16  = NULL,  /* fallback to CPU/Accelerate for now */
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
