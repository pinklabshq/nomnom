// mmaprobe.m - the compute ceiling of the prefill matmuls on this GPU (kernels: mmaprobe.metal):
//   (1) simdgroup_matrix peak from registers: half -> half, half -> float, bfloat -> float, float -> float
//   (2) a tiled GEMM (64 x 64 tiles, 32-wide K steps through threadgroup memory) with dense half or
//       bfloat weights, and with NVFP4 weights decoded on staging
//   (3) the same kernels without the multiply-accumulates, and with cache-resident loads, which
//       split a GEMM's time into MMA, decode and memory
// Run from the repository root (it reads bench/probes/mmaprobe.metal).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int M, N, K, pad;
} pb_args;

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;

static id<MTLComputePipelineState> pipe_for(const char *name) {
    NSError *err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&err] : nil;
    if (!p) {
        fprintf(stderr, "pipeline %s: %s\n", name, err ? err.localizedDescription.UTF8String : "missing");
        exit(1);
    }
    return p;
}

/* best GPU time of 7 command buffers after 2 warm-ups, each running the dispatch reps times */
static double best_time(
    id<MTLComputePipelineState> p, void (^bind)(id<MTLComputeCommandEncoder>), MTLSize grid, NSUInteger tg, int reps) {
    double best = 1e9;
    for (int it = -2; it < 7; it++) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p];
        bind(e);
        for (int r = 0; r < reps; r++) [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (it >= 0 && cb.GPUEndTime - cb.GPUStartTime < best) best = cb.GPUEndTime - cb.GPUStartTime;
    }
    return best / reps;
}

int main(void) {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:@"bench/probes/mmaprobe.metal"
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) {
            fprintf(stderr, "read bench/probes/mmaprobe.metal: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.languageVersion = MTLLanguageVersion3_2;
        opt.mathMode = MTLMathModeFast;
        lib = [dev newLibraryWithSource:src options:opt error:&err];
        if (!lib) {
            fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        printf("device: %s\n", dev.name.UTF8String);

        id<MTLBuffer> sink = [dev newBufferWithLength:1 << 20 options:MTLResourceStorageModeShared];
        const int n = 2048, ntg = 20 * 96;
        printf("(1) register-resident simdgroup MMA, %d threadgroups of 128 threads, 16 accumulators per simdgroup\n",
               ntg);
        const char *const reg[4] = {"reg_h_h", "reg_h_f", "reg_bf_f", "reg_f_f"};
        const char *const reg_what[4] = {"half x half -> half", "half x half -> float", "bfloat x bfloat -> float",
                                         "float x float -> float"};
        for (int i = 0; i < 4; i++) {
            const double t = best_time(
                pipe_for(reg[i]),
                ^(id<MTLComputeCommandEncoder> e) {
                    [e setBuffer:sink offset:0 atIndex:0];
                    [e setBytes:&n length:4 atIndex:1];
                },
                MTLSizeMake(ntg, 1, 1), 128, 1);
            const double flop = (double)ntg * 4 * n * 16 * 512 * 2;
            printf("  %-26s %8.3f ms  %5.2f TFLOP/s\n", reg_what[i], t * 1e3, flop / t / 1e12);
        }

        printf("(1b) simdgroup MMA fed from threadgroup memory (bfloat -> float), MI x NJ fragments per simdgroup\n");
        const char *const tgk[] = {"tg_1x4", "tg_2x4", "tg_4x4", "tg_4x8", "tg_8x4", "tg_8x8"};
        const int tg_mma[] = {4, 8, 16, 32, 32, 64};
        for (int i = 0; i < 6; i++) {
            const int nt = 4096 / tg_mma[i];
            const double t = best_time(
                pipe_for(tgk[i]),
                ^(id<MTLComputeCommandEncoder> e) {
                    [e setBuffer:sink offset:0 atIndex:0];
                    [e setBytes:&nt length:4 atIndex:1];
                },
                MTLSizeMake(ntg, 1, 1), 128, 1);
            const double flop = (double)ntg * 4 * nt * 4 * tg_mma[i] * 512 * 2;
            printf("  %-26s %8.3f ms  %5.2f TFLOP/s\n", tgk[i], t * 1e3, flop / t / 1e12);
        }

        /* the shape of one prefill chunk's fused q projection, rounded to whole tiles */
        const pb_args a = {512, 6592, 2304, 0};
        const size_t xbytes = (size_t)a.M * a.K * 2, wbytes = (size_t)a.N * a.K * 2;
        id<MTLBuffer> x = [dev newBufferWithLength:xbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> w = [dev newBufferWithLength:wbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> s = [dev newBufferWithLength:(size_t)a.N * a.K / 16 options:MTLResourceStorageModeShared];
        id<MTLBuffer> c = [dev newBufferWithLength:(size_t)a.M * a.N * 4 options:MTLResourceStorageModeShared];
        uint16_t *xp = x.contents, *wp = w.contents;
        for (size_t i = 0; i < xbytes / 2; i++) xp[i] = 0x3c00 + (uint16_t)(rand() & 0x3ff); /* half in [1, 2) */
        for (size_t i = 0; i < wbytes / 2; i++) wp[i] = 0x3c00 + (uint16_t)(rand() & 0x3ff);
        uint8_t *sp = s.contents;
        for (size_t i = 0; i < (size_t)a.N * a.K / 16; i++) sp[i] = 0x30 + (uint8_t)(rand() & 15);
        printf("(2, 3) GEMM M=%d N=%d K=%d, 64 x 64 tiles, 128 threads\n", a.M, a.N, a.K);
        const char *const gm[] = {"gemm_h_h",
                                  "gemm_h_f",
                                  "gemm_bf_f",
                                  "gemm_bf_f_nofetch",
                                  "gemm_nv_h_f",
                                  "gemm_nv_bf_f",
                                  "gemm_nv_bf_f_nofetch",
                                  "stage_bf",
                                  "stage_nv_bf",
                                  "stage_nv_bf_nofetch",
                                  "stage_nv_h_nofetch",
                                  "gemm_bf_f_db",
                                  "gemm_nv_bf_f_db"};
        const char *const gm_what[] = {"dense half -> half acc",
                                       "dense half -> float acc",
                                       "dense bfloat -> float acc",
                                       "dense bfloat, cached loads",
                                       "NVFP4 -> half, float acc",
                                       "NVFP4 -> bfloat, float acc",
                                       "NVFP4 -> bfloat, cached loads",
                                       "staging only, dense bfloat",
                                       "staging only, NVFP4 -> bfloat",
                                       "staging only, NVFP4, cached",
                                       "staging only, NVFP4 -> half, cached",
                                       "dense bfloat, double-buffered",
                                       "NVFP4 -> bfloat, double-buffered"};
        for (size_t i = 0; i < sizeof gm / sizeof gm[0]; i++) {
            const double t = best_time(
                pipe_for(gm[i]),
                ^(id<MTLComputeCommandEncoder> e) {
                    [e setBuffer:x offset:0 atIndex:0];
                    [e setBuffer:w offset:0 atIndex:1];
                    [e setBuffer:s offset:0 atIndex:2];
                    [e setBuffer:c offset:0 atIndex:3];
                    [e setBytes:&a length:sizeof a atIndex:4];
                },
                MTLSizeMake((NSUInteger)(a.M / 64), (NSUInteger)(a.N / 64), 1), 128, 4);
            const double flop = 2.0 * a.M * a.N * a.K;
            printf("  %-38s %8.1f us  %5.2f TFLOP/s\n", gm_what[i], t * 1e6, flop / t / 1e12);
        }
    }
    return 0;
}
