// cacheprobe.m - find the L1, L2 and SLC knees of this GPU (kernels: cacheprobe.metal):
//   (1) read bandwidth against working-set size: grid-strided float4 streaming, 16 KB to 512 MB
//   (2) load latency from one thread chasing a random cyclic permutation, 128-byte slots
//   (3) the same permutation chased by 32 independent chains in one simdgroup, reported separately
//   (4) the sizes where bandwidth drops by more than 25% and where latency rises by more than 1.5x
// Run from the repository root (it reads bench/probes/cacheprobe.metal).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SLOT_U32 32u

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static uint32_t rng_state = 0x9e3779b9u;

static uint32_t rng_next(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state;
}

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

/* best GPU time of `reps` command buffers after `warmups` untimed ones, one dispatch each */
static double time_dispatch(id<MTLComputePipelineState> p,
                            void (^bind)(id<MTLComputeCommandEncoder>),
                            MTLSize grid,
                            NSUInteger tg,
                            int warmups,
                            int reps) {
    double best = 1e9;
    for (int it = -warmups; it < reps; it++) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p];
        bind(e);
        [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (it >= 0 && cb.GPUEndTime - cb.GPUStartTime < best) best = cb.GPUEndTime - cb.GPUStartTime;
    }
    return best;
}

/* one random cyclic permutation over n slots, written to the 128-byte-strided slot table */
static void build_cycle(uint32_t *slots, uint32_t *idx, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) idx[i] = i;
    for (uint32_t i = n - 1; i > 0; i--) {
        uint32_t j = rng_next() % (i + 1);
        uint32_t t = idx[i];
        idx[i] = idx[j];
        idx[j] = t;
    }
    for (uint32_t i = 0; i < n; i++) slots[(size_t)idx[i] * SLOT_U32] = idx[(i + 1) % n];
}

/* 32 disjoint cyclic permutations, one per lane, covering the first 32 * chunk slots */
static void build_split(uint32_t *slots, uint32_t *idx, uint32_t chunk) {
    for (uint32_t lane = 0; lane < 32; lane++) {
        const uint32_t base = lane * chunk;
        for (uint32_t i = 0; i < chunk; i++) idx[i] = i;
        for (uint32_t i = chunk - 1; i > 0; i--) {
            uint32_t j = rng_next() % (i + 1);
            uint32_t t = idx[i];
            idx[i] = idx[j];
            idx[j] = t;
        }
        for (uint32_t i = 0; i < chunk; i++) slots[(size_t)(base + idx[i]) * SLOT_U32] = base + idx[(i + 1) % chunk];
    }
}

static void fmt_size(size_t b, char *s, size_t cap) {
    if (b >= (size_t)1 << 20) snprintf(s, cap, "%.2f MB", (double)b / 1048576.0);
    else snprintf(s, cap, "%.0f KB", (double)b / 1024.0);
}

typedef struct {
    size_t bytes;
    double bw, lat1, lat32;
} row;

static void usage(void) { fprintf(stderr, "usage: cacheprobe [--max-mb 512] [--tg 256] [--quick]\n"); }

int main(int argc, char **argv) {
    @autoreleasepool {
        int max_mb = 512, quick = 0;
        uint32_t tg = 256;
        for (int i = 1; i < argc; i++) {
            if (!strcmp(argv[i], "--max-mb") && i + 1 < argc) {
                max_mb = atoi(argv[++i]);
            } else if (!strcmp(argv[i], "--tg") && i + 1 < argc) {
                tg = (uint32_t)strtoul(argv[++i], NULL, 10);
            } else if (!strcmp(argv[i], "--quick")) {
                quick = 1;
            } else {
                usage();
                return 2;
            }
        }
        if (max_mb < 1) max_mb = 1;
        if (max_mb > 512) max_mb = 512;
        if (tg < 32) tg = 32;
        const size_t max_bytes = (size_t)max_mb << 20;
        const size_t pool_bytes = (size_t)512 << 20;

        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:@"bench/probes/cacheprobe.metal"
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) {
            fprintf(stderr, "read bench/probes/cacheprobe.metal: %s\n", err.localizedDescription.UTF8String);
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
        id<MTLComputePipelineState> p_bw = pipe_for("bw_read");
        id<MTLComputePipelineState> p_one = pipe_for("chase_one");
        id<MTLComputePipelineState> p_simd = pipe_for("chase_simd");
        if ((NSUInteger)tg > p_bw.maxTotalThreadsPerThreadgroup) tg = (uint32_t)p_bw.maxTotalThreadsPerThreadgroup;

        size_t sizes[64];
        int nsizes = 0;
        const double factor = quick ? 2.0 : sqrt(2.0);
        for (double sz = 16384.0; sz <= (double)max_bytes * 1.000001; sz *= factor) {
            size_t b = (size_t)sz & ~(size_t)4095;
            if (b < 4096) b = 4096;
            if (nsizes && b <= sizes[nsizes - 1]) continue;
            sizes[nsizes++] = b;
        }

        const uint32_t tgs = 20 * 8;
        const uint32_t ngroups = (tg + 31) / 32;
        const uint32_t nthreads = tgs * tg;
        const uint32_t steps = quick ? 1u << 17 : 1u << 20;
        const uint64_t target = quick ? 64ull << 20 : 256ull << 20;

        id<MTLBuffer> pool = [dev newBufferWithLength:pool_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> out = [dev newBufferWithLength:1 << 16 options:MTLResourceStorageModeShared];
        memset(pool.contents, 1, pool_bytes);
        uint32_t *slots = (uint32_t *)pool.contents;
        uint32_t *idx = malloc(pool_bytes / 128 * sizeof(uint32_t));
        if (!idx) {
            fprintf(stderr, "out of memory\n");
            return 1;
        }

        printf("device: %s, working set 16 KB..", dev.name.UTF8String);
        {
            char lbl[32];
            fmt_size(sizes[nsizes - 1], lbl, sizeof lbl);
            printf("%s, %u threadgroups of %u threads\n", lbl, tgs, tg);
        }

        row rows[64];
        for (int i = 0; i < nsizes; i++) {
            const size_t bytes = sizes[i];
            const uint32_t n4 = (uint32_t)(bytes / 16);
            uint32_t passes = (uint32_t)((target + bytes - 1) / bytes);
            if (passes < 1) passes = 1;
            rows[i].bytes = bytes;
            rows[i].bw = (double)bytes * passes /
                         time_dispatch(
                             p_bw,
                             ^(id<MTLComputeCommandEncoder> e) {
                                 [e setBuffer:pool offset:0 atIndex:0];
                                 [e setBuffer:out offset:0 atIndex:1];
                                 [e setBytes:&n4 length:4 atIndex:2];
                                 [e setBytes:&nthreads length:4 atIndex:3];
                                 [e setBytes:&passes length:4 atIndex:4];
                                 [e setBytes:&ngroups length:4 atIndex:5];
                             },
                             MTLSizeMake(tgs, 1, 1), tg, 2, 5) /
                         1e9;

            const uint32_t nslots = (uint32_t)(bytes / 128);
            build_cycle(slots, idx, nslots);
            const uint32_t start = 0;
            rows[i].lat1 = time_dispatch(
                               p_one,
                               ^(id<MTLComputeCommandEncoder> e) {
                                   [e setBuffer:pool offset:0 atIndex:0];
                                   [e setBuffer:out offset:0 atIndex:1];
                                   [e setBytes:&steps length:4 atIndex:2];
                                   [e setBytes:&start length:4 atIndex:3];
                               },
                               MTLSizeMake(1, 1, 1), 1, 1, 3) /
                           steps * 1e9;

            const uint32_t chunk = nslots / 32;
            build_split(slots, idx, chunk);
            rows[i].lat32 = time_dispatch(
                                p_simd,
                                ^(id<MTLComputeCommandEncoder> e) {
                                    [e setBuffer:pool offset:0 atIndex:0];
                                    [e setBuffer:out offset:0 atIndex:1];
                                    [e setBytes:&steps length:4 atIndex:2];
                                    [e setBytes:&chunk length:4 atIndex:3];
                                },
                                MTLSizeMake(1, 1, 1), 32, 1, 3) /
                            steps * 1e9;
        }
        free(idx);

        printf("\n%11s %11s %11s %11s\n", "size", "GB/s", "lat 1 ns", "lat 32 ns");
        for (int i = 0; i < nsizes; i++) {
            char lbl[32];
            fmt_size(rows[i].bytes, lbl, sizeof lbl);
            printf("%11s %11.1f %11.2f %11.2f\n", lbl, rows[i].bw, rows[i].lat1, rows[i].lat32);
        }

        printf("\nknees (step to step):\n");
        int any = 0;
        for (int i = 1; i < nsizes; i++) {
            if (rows[i].bw < rows[i - 1].bw * 0.75) {
                char a[32], b[32];
                fmt_size(rows[i - 1].bytes, a, sizeof a);
                fmt_size(rows[i].bytes, b, sizeof b);
                printf("  bandwidth  %s -> %s : %.1f -> %.1f GB/s (%.0f%%)\n", a, b, rows[i - 1].bw, rows[i].bw,
                       (rows[i].bw / rows[i - 1].bw - 1.0) * 100.0);
                any = 1;
            }
        }
        for (int i = 1; i < nsizes; i++) {
            if (rows[i].lat1 > rows[i - 1].lat1 * 1.5) {
                char a[32], b[32];
                fmt_size(rows[i - 1].bytes, a, sizeof a);
                fmt_size(rows[i].bytes, b, sizeof b);
                printf("  latency 1 chain   %s -> %s : %.2f -> %.2f ns (%.1fx)\n", a, b, rows[i - 1].lat1, rows[i].lat1,
                       rows[i].lat1 / rows[i - 1].lat1);
                any = 1;
            }
            if (rows[i].lat32 > rows[i - 1].lat32 * 1.5) {
                char a[32], b[32];
                fmt_size(rows[i - 1].bytes, a, sizeof a);
                fmt_size(rows[i].bytes, b, sizeof b);
                printf("  latency 32 chains %s -> %s : %.2f -> %.2f ns (%.1fx)\n", a, b, rows[i - 1].lat32,
                       rows[i].lat32, rows[i].lat32 / rows[i - 1].lat32);
                any = 1;
            }
        }
        if (!any) printf("  none\n");
    }
    return 0;
}
