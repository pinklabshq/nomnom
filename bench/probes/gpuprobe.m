// gpuprobe.m - measure the GPU-side numbers that size a decode loop on this machine:
//   (1) device read bandwidth: stream a 1 GiB shared buffer (float4 sum), several grid sizes
//   (2) dispatch floor: 200 tiny dependent kernels in one command buffer (serial encoder, or concurrent
//       with barriers), and the launch rate of 200 independent ones
//   (3) round trip: CPU encode cost, commit -> waitUntilCompleted beyond GPU time, completion-handler latency
//   (4) MTLSharedEvent CPU->GPU gate: a command buffer waits on an event, the CPU signals it
//   (5) spin-poll: how long before waitUntilCompleted returns the CPU sees a GPU write to shared memory
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <stdio.h>

static double now_s(void) { return (double)clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) * 1e-9; }

static const char *SRC =
    "#include <metal_stdlib>\n using namespace metal;\n"
    "kernel void stream_sum(const device float4 *x [[buffer(0)]], device float *out [[buffer(1)]],"
    "    constant uint &n4 [[buffer(2)]], constant uint &per [[buffer(3)]],"
    "    uint gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint tg "
    "[[threadgroup_position_in_grid]]) {\n"
    "  float4 acc = 0; uint base = gid * per; for (uint i = 0; i < per; i++) { uint j = base + i; if (j < n4) acc += "
    "x[j]; }\n"
    "  float s = acc.x + acc.y + acc.z + acc.w; s = simd_sum(s); if ((tid & 31) == 0) out[tg * 8 + (tid >> 5)] = s; }\n"
    "kernel void stream_sum_strided(const device float4 *x [[buffer(0)]], device float *out [[buffer(1)]],"
    "    constant uint &n4 [[buffer(2)]], constant uint &nthreads [[buffer(3)]],"
    "    uint gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint tg "
    "[[threadgroup_position_in_grid]]) {\n"
    "  float4 acc = 0; for (uint j = gid; j < n4; j += nthreads) acc += x[j];\n"
    "  float s = acc.x + acc.y + acc.z + acc.w; s = simd_sum(s); if ((tid & 31) == 0) out[tg * 8 + (tid >> 5)] = s; }\n"
    "kernel void tiny(device float *y [[buffer(0)]], uint gid [[thread_position_in_grid]]) { y[gid] = y[gid] * 1.0001f "
    "+ 1.0f; }\n"
    "kernel void tiny_chain(device float *y [[buffer(0)]], constant uint &k [[buffer(1)]], uint gid "
    "[[thread_position_in_grid]]) { y[gid] = y[gid] + (float)k; }\n";

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:SRC] options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        id<MTLComputePipelineState> p_sum =
            [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stream_sum"] error:&err];
        id<MTLComputePipelineState> p_sums =
            [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stream_sum_strided"] error:&err];
        id<MTLComputePipelineState> p_tiny = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tiny"]
                                                                                error:&err];
        id<MTLComputePipelineState> p_chain =
            [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tiny_chain"] error:&err];
        printf("device: %s, unified=%d, maxTG=%lu, recommendedMaxWorkingSet=%.1f GB\n", dev.name.UTF8String,
               dev.hasUnifiedMemory, (unsigned long)p_sum.maxTotalThreadsPerThreadgroup,
               dev.recommendedMaxWorkingSetSize / 1e9);

        // (1) bandwidth: 1 GiB
        const size_t BYTES = 1ull << 30;
        const uint32_t n4 = (uint32_t)(BYTES / 16);
        id<MTLBuffer> big = [dev newBufferWithLength:BYTES options:MTLResourceStorageModeShared];
        memset(big.contents, 0, BYTES); // touch pages
        id<MTLBuffer> out = [dev newBufferWithLength:1 << 24 options:MTLResourceStorageModeShared];
        uint32_t tgs_list[] = {20, 40, 80, 160, 320, 640, 1280, 2560, 5120};
        for (int mode = 0; mode < 2; mode++) {
            printf("bandwidth (%s): 1 GiB float4 stream, 1024-thread TGs\n",
                   mode ? "grid-strided" : "contiguous per-thread");
            for (size_t ti = 0; ti < sizeof tgs_list / sizeof tgs_list[0]; ti++) {
                uint32_t tgs = tgs_list[ti], nthreads = tgs * 1024, per = (n4 + nthreads - 1) / nthreads;
                double best = 1e9;
                for (int rep = 0; rep < 5; rep++) {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:mode ? p_sums : p_sum];
                    [e setBuffer:big offset:0 atIndex:0];
                    [e setBuffer:out offset:0 atIndex:1];
                    [e setBytes:&n4 length:4 atIndex:2];
                    [e setBytes:(mode ? &nthreads : &per) length:4 atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                    [e endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    double dt = cb.GPUEndTime - cb.GPUStartTime;
                    if (dt < best) best = dt;
                }
                printf("  TGs=%5u threads=%8u : %.3f ms -> %.1f GB/s (GPU timestamps)\n", tgs, nthreads, best * 1e3,
                       BYTES / best / 1e9);
            }
        }

        // (2) dispatch floor: N dependent tiny kernels, one encoder (concurrent type + barrier) vs serial encoder
        id<MTLBuffer> y = [dev newBufferWithLength:1 << 20 options:MTLResourceStorageModeShared];
        for (int serial = 0; serial < 2; serial++) {
            for (int nth_i = 0; nth_i < 3; nth_i++) {
                uint32_t nthreads = (uint32_t[]){1024, 32768, 262144}[nth_i];
                const int N = 200;
                double best = 1e9, best_wall = 1e9;
                for (int rep = 0; rep < 5; rep++) {
                    id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
                    id<MTLComputeCommandEncoder> e =
                        serial ? [cb computeCommandEncoder]
                               : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    [e setComputePipelineState:p_chain];
                    [e setBuffer:y offset:0 atIndex:0];
                    for (uint32_t k = 0; k < (uint32_t)N; k++) {
                        [e setBytes:&k length:4 atIndex:1];
                        [e dispatchThreads:MTLSizeMake(nthreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        if (!serial) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    [e endEncoding];
                    double t0 = now_s();
                    [cb commit];
                    [cb waitUntilCompleted];
                    double wall = now_s() - t0;
                    double dt = cb.GPUEndTime - cb.GPUStartTime;
                    if (dt < best) best = dt;
                    if (wall < best_wall) best_wall = wall;
                }
                printf("dispatch floor (%s, %u threads x 200 dependent): GPU %.3f ms = %.2f us/dispatch; commit->done "
                       "wall %.3f ms\n",
                       serial ? "serial encoder" : "concurrent+barrier", nthreads, best * 1e3, best * 1e6 / N,
                       best_wall * 1e3);
            }
        }
        // same but N independent dispatches (no barrier) to see the pure launch rate
        {
            const int N = 200;
            double best = 1e9;
            for (int rep = 0; rep < 5; rep++) {
                id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [e setComputePipelineState:p_tiny];
                for (int k = 0; k < N; k++) {
                    [e setBuffer:y offset:(k % 64) * 4096 atIndex:0];
                    [e dispatchThreads:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                double dt = cb.GPUEndTime - cb.GPUStartTime;
                if (dt < best) best = dt;
            }
            printf("dispatch rate (200 INDEPENDENT tiny kernels, no barrier): GPU %.3f ms = %.2f us/dispatch\n",
                   best * 1e3, best * 1e6 / N);
        }

        // (3) round trip of 150 tiny dispatches with barriers: encode cost, commit -> waitUntilCompleted, completion
        // handler
        {
            double best_rt = 1e9, best_cb = 1e9, sum_enc = 0;
            for (int rep = 0; rep < 50; rep++) {
                double te0 = now_s();
                id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [e setComputePipelineState:p_tiny];
                [e setBuffer:y offset:0 atIndex:0];
                for (int k = 0; k < 150; k++) {
                    [e dispatchThreads:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [e endEncoding];
                sum_enc += now_s() - te0;
                __block double t_handler = 0;
                double t0 = now_s();
                [cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
                    (void)c;
                    t_handler = now_s();
                }];
                [cb commit];
                [cb waitUntilCompleted];
                double t1 = now_s();
                double gpu = cb.GPUEndTime - cb.GPUStartTime;
                double rt = (t1 - t0) - gpu;
                if (rt < best_rt) best_rt = rt;
                // spin until handler fired
                while (t_handler == 0) {}
                double hl = t_handler - t1;
                if (hl < best_cb) best_cb = hl;
            }
            printf("round trip: encode 150 dispatches+barriers = %.0f us CPU; commit->waitUntilCompleted minus GPU "
                   "time = %.0f us (best); completion-handler after wait = %+.0f us\n",
                   sum_enc / 50 * 1e6, best_rt * 1e6, best_cb * 1e6);
        }

        // (4) shared event gate: CPU signal -> command buffer complete, minus GPU time
        {
            id<MTLSharedEvent> ev = [dev newSharedEvent];
            uint64_t val = 1;
            double best_gap = 1e9;
            for (int rep = 0; rep < 30; rep++, val++) {
                id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
                [cb encodeWaitForEvent:ev value:val];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:p_tiny];
                [e setBuffer:y offset:0 atIndex:0];
                [e dispatchThreads:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding];
                [cb commit];
                usleep(2000); // let the GPU park on the wait
                double t0 = now_s();
                ev.signaledValue = val;
                [cb waitUntilCompleted];
                double t1 = now_s();
                double gap = (t1 - t0) - (cb.GPUEndTime - cb.GPUStartTime);
                if (gap < best_gap) best_gap = gap;
            }
            printf("shared-event gate: CPU signal -> CB complete (minus GPU time) = %.0f us (best of 30)\n",
                   best_gap * 1e6);
        }
        // (5) CPU spin-poll on a GPU-written flag: latency from GPU write to CPU observing it
        {
            volatile uint32_t *flag = (volatile uint32_t *)y.contents;
            double best = 1e9;
            for (int rep = 0; rep < 30; rep++) {
                flag[0] = 0;
                uint32_t k = 12345u + rep;
                id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:p_chain];
                [e setBuffer:y offset:0 atIndex:0];
                [e setBytes:&k length:4 atIndex:1];
                [e dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [e endEncoding];
                [cb commit];
                while (flag[0] == 0) {}
                double t_seen = now_s();
                [cb waitUntilCompleted];
                double t_wait = now_s();
                double d = t_wait - t_seen;
                if (d < best) best = d;
            }
            printf("spin-poll on GPU-written shared flag: CPU sees the write %.0f us BEFORE waitUntilCompleted returns "
                   "(best of 30)\n",
                   best * 1e6);
        }
    }
    return 0;
}
