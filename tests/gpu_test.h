/* gpu_test - shared helpers for the per-kernel Metal tests:
 * device init, shared buffers, one-dispatch command buffers, tolerance
 * checks with named failures, a fixed-seed RNG. Include from .m files. */
#ifndef NN_GPU_TEST_H
#define NN_GPU_TEST_H

#import <Metal/Metal.h>
#include "gpu/device.h"
#include "gpu/kernel_args.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static nn_gpu_t *gt_gpu;
static int gt_fails;
static uint64_t gt_rng = 0x9E3779B97F4A7C15ull;

static inline float gt_frand(void) {
    gt_rng = gt_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((gt_rng >> 40) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f;
}

static inline void gt_init(void) {
    char err[512];
    if (nn_gpu_init(&gt_gpu, err, sizeof err) != 0) { fprintf(stderr, "gpu init: %s\n", err); exit(1); }
}

static inline id<MTLBuffer> gt_buf(const void *src, size_t n) {
    id<MTLBuffer> b = [gt_gpu->dev newBufferWithLength:(n ? n : 16) options:MTLResourceStorageModeShared];
    if (src) memcpy(b.contents, src, n); else memset(b.contents, 0, n);
    return b;
}

static inline float *gt_fill(int64_t n) {
    float *p = malloc((size_t)n * 4);
    for (int64_t i = 0; i < n; i++) p[i] = gt_frand();
    return p;
}

typedef struct {
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;
} gt_dispatch_t;

static inline gt_dispatch_t gt_begin(id<MTLComputePipelineState> p) {
    gt_dispatch_t d;
    d.cb = [gt_gpu->queue commandBuffer];
    d.enc = [d.cb computeCommandEncoder];
    [d.enc setComputePipelineState:p];
    return d;
}

static inline id<MTLComputePipelineState> gt_pipeline(const char *fn, const nn_fc_t *fcs, int n) {
    id<MTLComputePipelineState> p = nn_gpu_pipeline_fc(gt_gpu, fn, fcs, n);
    if (!p) { fprintf(stderr, "missing kernel %s\n", fn); exit(1); }
    return p;
}

/* dispatch (tgx, tgy) threadgroups of tg threads, wait, and return GPU seconds */
static inline double gt_run(gt_dispatch_t d, NSUInteger tgx, NSUInteger tgy, NSUInteger tg) {
    [d.enc dispatchThreadgroups:MTLSizeMake(tgx, tgy, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [d.enc endEncoding];
    [d.cb commit];
    [d.cb waitUntilCompleted];
    if (d.cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "GPU error: %s\n", d.cb.error.localizedDescription.UTF8String);
        exit(1);
    }
    return d.cb.GPUEndTime - d.cb.GPUStartTime;
}

/* max |got - want| relative to max |want| must be <= tol */
static inline int gt_check(const char *name, const float *got, const float *want, int64_t n, double tol) {
    double worst = 0, scale = 1e-6;
    int64_t wi = 0;
    for (int64_t i = 0; i < n; i++) if (fabs((double)want[i]) > scale) scale = fabs((double)want[i]);
    for (int64_t i = 0; i < n; i++) {
        double d = fabs((double)got[i] - (double)want[i]);
        if (d != d) d = INFINITY;
        if (d > worst) { worst = d; wi = i; }
    }
    double rel = worst / scale;
    int ok = rel <= tol;
    printf("%-40s %s  max_abs_err=%.3e (rel %.3e) at %lld  got=%g want=%g\n", name,
           ok ? "ok  " : "FAIL", worst, rel, (long long)wi, (double)got[wi], (double)want[wi]);
    if (!ok) gt_fails++;
    return ok;
}

static inline void gt_expect(const char *name, int cond) {
    printf("%-40s %s\n", name, cond ? "ok  " : "FAIL");
    if (!cond) gt_fails++;
}

static inline float gt_f16_to_f32(uint16_t h) {
    _Float16 f; memcpy(&f, &h, 2); return (float)f;
}

static inline float gt_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f;
}

static inline int gt_finish(const char *suite) {
    printf("%s: %s\n", suite, gt_fails ? "FAILED" : "all passed");
    return gt_fails ? 1 : 0;
}

#endif
