// dispatchprobe.m - dependent-dispatch cost and overlap on Metal 3 and Metal 4 encoders on this GPU:
//   (1) 500 dependent tiny dispatches (one 32-thread threadgroup, 32-float buffer): Metal 3 serial encoder,
//       Metal 3 concurrent encoder with a buffer barrier, Metal 4 intra-pass barrier, Metal 4 without a barrier
//   (2) 500 dependent latency-bound dispatches (8 threadgroups of 256 threads, --fma FMAs per thread): same
//       four variants, against the time of one dispatch of the same kernel
//   (3) 200 independent pairs of an 8 MB stream over a 1 GiB buffer and the latency kernel, with no barrier
//       inside a pair, against each kernel run alone (ratio < 1 means the two overlap)
// GPU times are MTLCommandBuffer start/end for Metal 3 and MTL4CommitFeedback for Metal 4, so they exclude host
// overhead. Kernel source: bench/probes/dispatchprobe.metal. Run from the repository root.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHAIN_DISPATCHES 500
#define LATENCY_GROUPS 8
#define LATENCY_THREADS 256
#define STREAM_GROUPS 512
#define STREAM_THREADS 256
#define OVERLAP_PAIRS 200
#define REGIONS 128
#define REGION_BYTES (8u << 20)

typedef struct {
    double gpu;
    double wall;
    int fallback;
} sample;

typedef struct {
    uint32_t fma;
    uint32_t n4;
    uint32_t nthreads;
} probe_consts;

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_queue3;
static id<MTL4CommandQueue> g_queue4;
static id<MTL4CommandAllocator> g_alloc4;
static id<MTLResidencySet> g_residency;
static id<MTLSharedEvent> g_event;
static id<MTL4ArgumentTable> g_args_chain;
static id<MTL4ArgumentTable> g_args_stream;
static id<MTLComputePipelineState> g_pipe_tiny;
static id<MTLComputePipelineState> g_pipe_fma;
static id<MTLComputePipelineState> g_pipe_stream;
static id<MTLBuffer> g_tiny;
static id<MTLBuffer> g_y;
static id<MTLBuffer> g_consts;
static id<MTLBuffer> g_big;
static id<MTLBuffer> g_out;
static uint64_t g_event_value;
static int g_m4_fallback;

static double now_s(void) { return (double)clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) * 1e-9; }

static id<MTLComputePipelineState> pipe_for(id<MTLLibrary> lib, const char *name) {
    NSError *err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    id<MTLComputePipelineState> p = f ? [g_dev newComputePipelineStateWithFunction:f error:&err] : nil;
    if (!p) {
        fprintf(stderr, "pipeline %s: %s\n", name, err ? err.localizedDescription.UTF8String : "missing function");
        exit(1);
    }
    return p;
}

static sample m3_run(int concurrent, void (^encode)(id<MTLComputeCommandEncoder>)) {
    sample best = {1e9, 1e9, 0};
    for (int it = -2; it < 5; it++) {
        id<MTLCommandBuffer> cb = [g_queue3 commandBuffer];
        id<MTLComputeCommandEncoder> enc = concurrent
                                               ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                                               : [cb computeCommandEncoder];
        encode(enc);
        [enc endEncoding];
        double t0 = now_s();
        [cb commit];
        [cb waitUntilCompleted];
        double wall = now_s() - t0;
        if (cb.status == MTLCommandBufferStatusError) {
            fprintf(stderr, "Metal 3 command buffer: %s\n", cb.error.localizedDescription.UTF8String);
            exit(1);
        }
        if (it >= 0) {
            double gpu = cb.GPUEndTime - cb.GPUStartTime;
            if (gpu < best.gpu) best.gpu = gpu;
            if (wall < best.wall) best.wall = wall;
        }
    }
    return best;
}

static sample m4_run(void (^encode)(id<MTL4ComputeCommandEncoder>)) {
    sample best = {1e9, 1e9, 0};
    for (int it = -2; it < 5; it++) {
        [g_alloc4 reset];
        id<MTL4CommandBuffer> cb = [g_dev newCommandBuffer];
        [cb beginCommandBufferWithAllocator:g_alloc4];
        [cb useResidencySet:g_residency];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode(enc);
        [enc endEncoding];
        [cb endCommandBuffer];

        __block double gpu_start = 0, gpu_end = 0;
        __block NSError *commit_error = nil;
        dispatch_semaphore_t feedback = dispatch_semaphore_create(0);
        MTL4CommitOptions *opts = [MTL4CommitOptions new];
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            gpu_start = fb.GPUStartTime;
            gpu_end = fb.GPUEndTime;
            commit_error = fb.error;
            dispatch_semaphore_signal(feedback);
        }];
        double t0 = now_s();
        [g_queue4 commit:&cb count:1 options:opts];
        [g_queue4 signalEvent:g_event value:++g_event_value];
        [g_event waitUntilSignaledValue:g_event_value timeoutMS:10000];
        double wall = now_s() - t0;
        dispatch_semaphore_wait(feedback, dispatch_time(DISPATCH_TIME_NOW, 5ull * 1000000000ull));
        if (commit_error) {
            fprintf(stderr, "Metal 4 commit: %s\n", commit_error.localizedDescription.UTF8String);
            exit(1);
        }
        double gpu = gpu_end > gpu_start ? gpu_end - gpu_start : 0;
        if (it >= 0) {
            double t = gpu;
            if (t <= 0) {
                t = wall;
                best.fallback = 1;
            }
            if (t < best.gpu) best.gpu = t;
            if (wall < best.wall) best.wall = wall;
            if (best.fallback) g_m4_fallback = 1;
        }
    }
    return best;
}

static void barrier3(id<MTLComputeCommandEncoder> enc) { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; }

static void barrier4(id<MTL4ComputeCommandEncoder> enc) {
    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];
}

int main(int argc, char **argv) {
    @autoreleasepool {
        uint32_t fma_n = 2000;
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--fma") == 0 && i + 1 < argc) {
                long v = strtol(argv[++i], NULL, 10);
                if (v < 1 || v > 1000000) {
                    fprintf(stderr, "--fma out of range: %ld\n", v);
                    return 1;
                }
                fma_n = (uint32_t)v;
            } else {
                fprintf(stderr, "usage: dispatchprobe [--fma N]\n");
                return 1;
            }
        }

        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) {
            fprintf(stderr, "no Metal device\n");
            return 1;
        }
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:@"bench/probes/dispatchprobe.metal"
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) {
            fprintf(stderr, "read bench/probes/dispatchprobe.metal: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.languageVersion = MTLLanguageVersion3_2;
        opt.mathMode = MTLMathModeFast;
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:src options:opt error:&err];
        if (!lib) {
            fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        g_pipe_tiny = pipe_for(lib, "tiny");
        g_pipe_fma = pipe_for(lib, "fma_chain");
        g_pipe_stream = pipe_for(lib, "stream_region");

        g_queue3 = [g_dev newCommandQueue];
        g_queue4 = [g_dev newMTL4CommandQueue];
        g_alloc4 = [g_dev newCommandAllocator];
        g_event = [g_dev newSharedEvent];
        if (!g_queue3 || !g_queue4 || !g_alloc4 || !g_event) {
            fprintf(stderr, "queue, allocator or event creation failed\n");
            return 1;
        }

        const size_t y_elems = LATENCY_GROUPS * LATENCY_THREADS;
        g_tiny = [g_dev newBufferWithLength:32 * sizeof(float) options:MTLResourceStorageModeShared];
        g_y = [g_dev newBufferWithLength:y_elems * sizeof(float) options:MTLResourceStorageModeShared];
        g_consts = [g_dev newBufferWithLength:sizeof(probe_consts) options:MTLResourceStorageModeShared];
        g_big = [g_dev newBufferWithLength:(NSUInteger)REGIONS * REGION_BYTES options:MTLResourceStorageModePrivate];
        g_out = [g_dev newBufferWithLength:STREAM_GROUPS * 8 * sizeof(float) options:MTLResourceStorageModeShared];
        if (!g_tiny || !g_y || !g_consts || !g_big || !g_out) {
            fprintf(stderr, "buffer allocation failed\n");
            return 1;
        }
        memset(g_tiny.contents, 0, 32 * sizeof(float));
        memset(g_y.contents, 0, y_elems * sizeof(float));
        memset(g_out.contents, 0, STREAM_GROUPS * 8 * sizeof(float));
        probe_consts *pc = g_consts.contents;
        pc->fma = fma_n;
        pc->n4 = (uint32_t)(REGION_BYTES / 16);
        pc->nthreads = STREAM_GROUPS * STREAM_THREADS;

        MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
        rd.initialCapacity = 8;
        g_residency = [g_dev newResidencySetWithDescriptor:rd error:&err];
        if (!g_residency) {
            fprintf(stderr, "residency set: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        [g_residency addAllocation:g_tiny];
        [g_residency addAllocation:g_y];
        [g_residency addAllocation:g_consts];
        [g_residency addAllocation:g_big];
        [g_residency addAllocation:g_out];
        [g_residency commit];
        [g_residency requestResidency];
        [g_queue4 addResidencySet:g_residency];

        MTL4ArgumentTableDescriptor *ad = [MTL4ArgumentTableDescriptor new];
        ad.maxBufferBindCount = 4;
        ad.initializeBindings = YES;
        g_args_chain = [g_dev newArgumentTableWithDescriptor:ad error:&err];
        g_args_stream = [g_dev newArgumentTableWithDescriptor:ad error:&err];
        if (!g_args_chain || !g_args_stream) {
            fprintf(stderr, "argument table: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        [g_args_chain setAddress:g_y.gpuAddress atIndex:0];
        [g_args_chain setAddress:g_consts.gpuAddress + offsetof(probe_consts, fma) atIndex:1];
        [g_args_stream setAddress:g_big.gpuAddress atIndex:0];
        [g_args_stream setAddress:g_out.gpuAddress atIndex:1];
        [g_args_stream setAddress:g_consts.gpuAddress + offsetof(probe_consts, n4) atIndex:2];
        [g_args_stream setAddress:g_consts.gpuAddress + offsetof(probe_consts, nthreads) atIndex:3];

        printf("dispatchprobe: %s, %u FMAs per latency thread\n", g_dev.name.UTF8String, (unsigned)fma_n);
        sample s;

        printf("(1) %d dependent tiny dispatches, 1 threadgroup x 32 threads, 32-float buffer\n", CHAIN_DISPATCHES);
        printf("  %-38s %12s\n", "variant", "us/dispatch");

        s = m3_run(0, ^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:g_pipe_tiny];
            [e setBuffer:g_tiny offset:0 atIndex:0];
            for (int i = 0; i < CHAIN_DISPATCHES; i++)
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        });
        printf("  %-38s %12.2f\n", "Metal 3 serial encoder", s.gpu * 1e6 / CHAIN_DISPATCHES);

        s = m3_run(1, ^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:g_pipe_tiny];
            [e setBuffer:g_tiny offset:0 atIndex:0];
            for (int i = 0; i < CHAIN_DISPATCHES; i++) {
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier3(e);
            }
        });
        printf("  %-38s %12.2f\n", "Metal 3 concurrent + buffer barrier", s.gpu * 1e6 / CHAIN_DISPATCHES);

        s = m4_run(^(id<MTL4ComputeCommandEncoder> e) {
            [g_args_chain setAddress:g_tiny.gpuAddress atIndex:0];
            [e setComputePipelineState:g_pipe_tiny];
            [e setArgumentTable:g_args_chain];
            for (int i = 0; i < CHAIN_DISPATCHES; i++) {
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier4(e);
            }
        });
        printf("  %-38s %12.2f\n", "Metal 4 intra-pass barrier", s.gpu * 1e6 / CHAIN_DISPATCHES);

        s = m4_run(^(id<MTL4ComputeCommandEncoder> e) {
            [g_args_chain setAddress:g_tiny.gpuAddress atIndex:0];
            [e setComputePipelineState:g_pipe_tiny];
            [e setArgumentTable:g_args_chain];
            for (int i = 0; i < CHAIN_DISPATCHES; i++)
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        });
        printf("  %-38s %12.2f\n", "Metal 4 no barrier (floor)", s.gpu * 1e6 / CHAIN_DISPATCHES);
        if (g_m4_fallback) printf("  note: a Metal 4 row fell back to commit-to-completion wall time\n");

        printf("(2) %d dependent latency dispatches, %d threadgroups x %d threads, %u FMAs per thread\n",
               CHAIN_DISPATCHES, LATENCY_GROUPS, LATENCY_THREADS, (unsigned)fma_n);
        sample single = m3_run(0, ^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:g_pipe_fma];
            [e setBuffer:g_y offset:0 atIndex:0];
            [e setBytes:&fma_n length:4 atIndex:1];
            [e dispatchThreadgroups:MTLSizeMake(LATENCY_GROUPS, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(LATENCY_THREADS, 1, 1)];
        });
        printf("  single dispatch alone: %.2f us\n", single.gpu * 1e6);
        printf("  %-38s %12s %16s\n", "variant", "us/dispatch", "overhead us/disp");

        s = m3_run(0, ^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:g_pipe_fma];
            [e setBuffer:g_y offset:0 atIndex:0];
            [e setBytes:&fma_n length:4 atIndex:1];
            for (int i = 0; i < CHAIN_DISPATCHES; i++)
                [e dispatchThreadgroups:MTLSizeMake(LATENCY_GROUPS, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(LATENCY_THREADS, 1, 1)];
        });
        printf("  %-38s %12.2f %14.2f\n", "Metal 3 serial encoder", s.gpu * 1e6 / CHAIN_DISPATCHES,
               (s.gpu - single.gpu) * 1e6 / CHAIN_DISPATCHES);

        s = m3_run(1, ^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:g_pipe_fma];
            [e setBuffer:g_y offset:0 atIndex:0];
            [e setBytes:&fma_n length:4 atIndex:1];
            for (int i = 0; i < CHAIN_DISPATCHES; i++) {
                [e dispatchThreadgroups:MTLSizeMake(LATENCY_GROUPS, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(LATENCY_THREADS, 1, 1)];
                barrier3(e);
            }
        });
        printf("  %-38s %12.2f %14.2f\n", "Metal 3 concurrent + buffer barrier", s.gpu * 1e6 / CHAIN_DISPATCHES,
               (s.gpu - single.gpu) * 1e6 / CHAIN_DISPATCHES);

        s = m4_run(^(id<MTL4ComputeCommandEncoder> e) {
            [g_args_chain setAddress:g_y.gpuAddress atIndex:0];
            [e setComputePipelineState:g_pipe_fma];
            [e setArgumentTable:g_args_chain];
            for (int i = 0; i < CHAIN_DISPATCHES; i++) {
                [e dispatchThreadgroups:MTLSizeMake(LATENCY_GROUPS, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(LATENCY_THREADS, 1, 1)];
                barrier4(e);
            }
        });
        printf("  %-38s %12.2f %14.2f\n", "Metal 4 intra-pass barrier", s.gpu * 1e6 / CHAIN_DISPATCHES,
               (s.gpu - single.gpu) * 1e6 / CHAIN_DISPATCHES);

        s = m4_run(^(id<MTL4ComputeCommandEncoder> e) {
            [g_args_chain setAddress:g_y.gpuAddress atIndex:0];
            [e setComputePipelineState:g_pipe_fma];
            [e setArgumentTable:g_args_chain];
            for (int i = 0; i < CHAIN_DISPATCHES; i++)
                [e dispatchThreadgroups:MTLSizeMake(LATENCY_GROUPS, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(LATENCY_THREADS, 1, 1)];
        });
        printf("  %-38s %12.2f %14.2f\n", "Metal 4 no barrier (floor)", s.gpu * 1e6 / CHAIN_DISPATCHES,
               (s.gpu - single.gpu) * 1e6 / CHAIN_DISPATCHES);
        if (g_m4_fallback) printf("  note: a Metal 4 row fell back to commit-to-completion wall time\n");

        const uint32_t stream_n4 = (uint32_t)(REGION_BYTES / 16);
        const uint32_t stream_threads = STREAM_GROUPS * STREAM_THREADS;
        printf("(3) overlap: %d independent pairs of an 8 MB stream and the latency kernel, no barrier inside a "
               "pair\n",
               OVERLAP_PAIRS);
        printf("  values are us per pair\n");
        printf("  %-26s %10s %11s %9s %9s %7s\n", "variant", "stream us", "latency us", "sum us", "pair us", "ratio");

        sample stream3 = m3_run(1, ^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:g_pipe_stream];
            [e setBuffer:g_out offset:0 atIndex:1];
            [e setBytes:&stream_n4 length:4 atIndex:2];
            [e setBytes:&stream_threads length:4 atIndex:3];
            for (int i = 0; i < OVERLAP_PAIRS; i++) {
                [e setBuffer:g_big offset:(NSUInteger)(i % REGIONS) * REGION_BYTES atIndex:0];
                [e dispatchThreadgroups:MTLSizeMake(STREAM_GROUPS, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(STREAM_THREADS, 1, 1)];
                barrier3(e);
            }
        });
        sample lat3 = m3_run(1, ^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:g_pipe_fma];
            [e setBuffer:g_y offset:0 atIndex:0];
            [e setBytes:&fma_n length:4 atIndex:1];
            for (int i = 0; i < OVERLAP_PAIRS; i++) {
                [e dispatchThreadgroups:MTLSizeMake(LATENCY_GROUPS, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(LATENCY_THREADS, 1, 1)];
                barrier3(e);
            }
        });
        sample pair3 = m3_run(1, ^(id<MTLComputeCommandEncoder> e) {
            for (int i = 0; i < OVERLAP_PAIRS; i++) {
                [e setComputePipelineState:g_pipe_stream];
                [e setBuffer:g_big offset:(NSUInteger)(i % REGIONS) * REGION_BYTES atIndex:0];
                [e setBuffer:g_out offset:0 atIndex:1];
                [e setBytes:&stream_n4 length:4 atIndex:2];
                [e setBytes:&stream_threads length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(STREAM_GROUPS, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(STREAM_THREADS, 1, 1)];
                [e setComputePipelineState:g_pipe_fma];
                [e setBuffer:g_y offset:0 atIndex:0];
                [e setBytes:&fma_n length:4 atIndex:1];
                [e dispatchThreadgroups:MTLSizeMake(LATENCY_GROUPS, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(LATENCY_THREADS, 1, 1)];
                barrier3(e);
            }
        });
        {
            double st = stream3.gpu * 1e6 / OVERLAP_PAIRS, la = lat3.gpu * 1e6 / OVERLAP_PAIRS;
            double pa = pair3.gpu * 1e6 / OVERLAP_PAIRS;
            printf("  %-26s %10.2f %11.2f %9.2f %9.2f %7.3f\n", "Metal 3 concurrent", st, la, st + la, pa,
                   pa / (st + la));
        }

        sample stream4 = m4_run(^(id<MTL4ComputeCommandEncoder> e) {
            [e setComputePipelineState:g_pipe_stream];
            [e setArgumentTable:g_args_stream];
            for (int i = 0; i < OVERLAP_PAIRS; i++) {
                [g_args_stream setAddress:g_big.gpuAddress + (NSUInteger)(i % REGIONS) * REGION_BYTES atIndex:0];
                [e dispatchThreadgroups:MTLSizeMake(STREAM_GROUPS, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(STREAM_THREADS, 1, 1)];
                barrier4(e);
            }
        });
        sample lat4 = m4_run(^(id<MTL4ComputeCommandEncoder> e) {
            [g_args_chain setAddress:g_y.gpuAddress atIndex:0];
            [e setComputePipelineState:g_pipe_fma];
            [e setArgumentTable:g_args_chain];
            for (int i = 0; i < OVERLAP_PAIRS; i++) {
                [e dispatchThreadgroups:MTLSizeMake(LATENCY_GROUPS, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(LATENCY_THREADS, 1, 1)];
                barrier4(e);
            }
        });
        sample pair4 = m4_run(^(id<MTL4ComputeCommandEncoder> e) {
            [g_args_chain setAddress:g_y.gpuAddress atIndex:0];
            for (int i = 0; i < OVERLAP_PAIRS; i++) {
                [g_args_stream setAddress:g_big.gpuAddress + (NSUInteger)(i % REGIONS) * REGION_BYTES atIndex:0];
                [e setComputePipelineState:g_pipe_stream];
                [e setArgumentTable:g_args_stream];
                [e dispatchThreadgroups:MTLSizeMake(STREAM_GROUPS, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(STREAM_THREADS, 1, 1)];
                [e setComputePipelineState:g_pipe_fma];
                [e setArgumentTable:g_args_chain];
                [e dispatchThreadgroups:MTLSizeMake(LATENCY_GROUPS, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(LATENCY_THREADS, 1, 1)];
                barrier4(e);
            }
        });
        {
            double st = stream4.gpu * 1e6 / OVERLAP_PAIRS, la = lat4.gpu * 1e6 / OVERLAP_PAIRS;
            double pa = pair4.gpu * 1e6 / OVERLAP_PAIRS;
            printf("  %-26s %10.2f %11.2f %9.2f %9.2f %7.3f\n", "Metal 4 intra-pass barrier", st, la, st + la, pa,
                   pa / (st + la));
        }
        if (g_m4_fallback) printf("  note: a Metal 4 row fell back to commit-to-completion wall time\n");
    }
    return 0;
}
