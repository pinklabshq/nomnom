/* gpu_test - shared helpers for the per-kernel Metal tests:
 * device init and flags (--mutate, --bench), shared buffers, one-dispatch command buffers,
 * tolerance checks with named failures, a fixed-seed RNG. Include from .m files. */
#ifndef NN_GPU_TEST_H
#define NN_GPU_TEST_H

#import <Metal/Metal.h>
#include "gpu/device.h"
#include "gpu/abi.h"
#include "ref/ref_kernels.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static nn_gpu_t *gt_gpu;
static int gt_fails;
static int gt_mutate, gt_bench;
static uint64_t gt_rng = 0x9E3779B97F4A7C15ull;

static inline float gt_frand(void) {
    gt_rng = gt_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((gt_rng >> 40) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f;
}

static inline void gt_init(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mutate")) gt_mutate = 1;
        else if (!strcmp(argv[i], "--bench")) gt_bench = 1;
        else {
            fprintf(stderr, "usage: %s [--mutate] [--bench]\n", argv[0]);
            exit(2);
        }
    }
    char err[512];
    if (nn_gpu_init(&gt_gpu, err, sizeof err) != 0) {
        fprintf(stderr, "gpu init: %s\n", err);
        exit(1);
    }
}

static inline id<MTLBuffer> gt_buf(const void *src, size_t n) {
    id<MTLBuffer> b = [gt_gpu->dev newBufferWithLength:(n ? n : 16) options:MTLResourceStorageModeShared];
    if (src) memcpy(b.contents, src, n);
    else memset(b.contents, 0, n);
    return b;
}

static inline float *gt_fill(int64_t n) {
    float *p = malloc((size_t)n * 4);
    for (int64_t i = 0; i < n; i++) p[i] = gt_frand();
    return p;
}

/* n random bf16 values in [-scale, scale] */
static inline void gt_fill_bf16(uint16_t *p, int64_t n, float scale) {
    for (int64_t i = 0; i < n; i++) p[i] = nn_ref_f32_to_bf16(gt_frand() * scale);
}

/* n random f32 in [-scale, scale], rounded to bf16 like activations at a §6 rounding point */
static inline float *gt_fill_act(int64_t n, float scale) {
    float *p = malloc((size_t)n * 4);
    for (int64_t i = 0; i < n; i++) p[i] = nn_ref_bf16_round(gt_frand() * scale);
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
    if (!p) {
        fprintf(stderr, "missing kernel %s\n", fn);
        exit(1);
    }
    return p;
}

static inline void gt_run_encoded(gt_dispatch_t d) {
    [d.enc endEncoding];
    [d.cb commit];
    [d.cb waitUntilCompleted];
    if (d.cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "GPU error: %s\n", d.cb.error.localizedDescription.UTF8String);
        exit(1);
    }
}

static inline void gt_run(gt_dispatch_t d, NSUInteger tgx, NSUInteger tgy, NSUInteger tg) {
    [d.enc dispatchThreadgroups:MTLSizeMake(tgx, tgy, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    gt_run_encoded(d);
}

/* max |got - want| relative to max |want| must be <= tol */
static inline int gt_check(const char *name, const float *got, const float *want, int64_t n, double tol) {
    double worst = 0, scale = 1e-6;
    int64_t wi = 0;
    for (int64_t i = 0; i < n; i++)
        if (fabs((double)want[i]) > scale) scale = fabs((double)want[i]);
    for (int64_t i = 0; i < n; i++) {
        double d = fabs((double)got[i] - (double)want[i]);
        if (d != d) d = INFINITY;
        if (d > worst) {
            worst = d;
            wi = i;
        }
    }
    double rel = worst / scale;
    int ok = rel <= tol;
    printf("%-44s %s  max_abs_err=%.3e (rel %.3e) at %lld  got=%g want=%g\n", name, ok ? "ok  " : "FAIL", worst, rel,
           (long long)wi, (double)got[wi], (double)want[wi]);
    if (!ok) gt_fails++;
    return ok;
}

static inline void gt_expect(const char *name, int cond) {
    printf("%-44s %s\n", name, cond ? "ok  " : "FAIL");
    if (!cond) gt_fails++;
}

/* bf16 steps between two bf16-valued floats, through zero */
static inline int64_t gt_bf16_ulps(float a, float b) {
    uint32_t ua, ub;
    memcpy(&ua, &a, 4);
    memcpy(&ub, &b, 4);
    int64_t oa = ua >> 31 ? -(int64_t)((ua >> 16) & 0x7fff) : (int64_t)(ua >> 16);
    int64_t ob = ub >> 31 ? -(int64_t)((ub >> 16) & 0x7fff) : (int64_t)(ub >> 16);
    return oa > ob ? oa - ob : ob - oa;
}

/* bf16-rounded outputs: every got[i] must be bf16-representable and within 1 bf16 step of
 * want[i] (f32 vs f64 accumulation may flip a rounding), and at most max_frac of them may differ */
static inline int gt_check_bf16(const char *name, const float *got, const float *want, int64_t n, double max_frac) {
    double worst = 0, scale = 1e-30;
    int64_t diff = 0, ulps = 0, unrounded = 0;
    for (int64_t i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, &got[i], 4);
        if (u & 0xffff) unrounded++;
        if (fabs((double)want[i]) > scale) scale = fabs((double)want[i]);
        double d = fabs((double)got[i] - (double)want[i]);
        if (d != d) d = INFINITY;
        if (d > worst) worst = d;
        if (got[i] != want[i]) diff++;
        int64_t s = gt_bf16_ulps(got[i], want[i]);
        if (s > ulps) ulps = s;
    }
    int ok = unrounded == 0 && ulps <= 1 && (double)diff <= max_frac * (double)n;
    printf("%-44s %s  max_abs_err=%.3e (rel %.3e) max_ulps=%lld differ=%lld/%lld unrounded=%lld\n", name,
           ok ? "ok  " : "FAIL", worst, worst / scale, (long long)ulps, (long long)diff, (long long)n,
           (long long)unrounded);
    if (!ok) gt_fails++;
    return ok;
}

/* Each got[i] must equal the epilogue of some value within delta of the exact pre-epilogue value
 * v[i], delta = tol * vabs[i] (vabs = sum |w x|, the f32 accumulation error scale): with round,
 * a bf16 value in [bf16(v - delta), bf16(v + delta)] (one value unless v is within delta of a
 * rounding tie); softcap then allows tanh error. err is reported in units of the allowance without
 * round, in bf16 steps of v beyond the interval with round. Returns the number of failures. */
static inline int64_t gt_check_dot(const char *name,
                                   const float *got,
                                   const float *v,
                                   const float *vabs,
                                   int64_t n,
                                   int round,
                                   float softcap,
                                   double tol) {
    int64_t bad = 0, differ = 0, wi = 0;
    double worst = 0;
    for (int64_t i = 0; i < n; i++) {
        const double d = tol * (double)vabs[i] + 1e-30;
        double err;
        if (round) {
            /* bf16 rounding and softcap are monotonic, so the admissible outputs form an interval */
            double lo = nn_ref_bf16_round((float)(v[i] - d)), hi = nn_ref_bf16_round((float)(v[i] + d));
            double slack = 0;
            if (softcap > 0) {
                lo = softcap * tanh(lo / softcap);
                hi = softcap * tanh(hi / softcap);
                slack = 2e-6 * softcap;
            }
            const double g = got[i];
            err = g < lo - slack ? lo - slack - g : g > hi + slack ? g - hi - slack : 0;
            const int on_grid = softcap > 0 || nn_ref_bf16_round(got[i]) == got[i];
            if (!(err == 0) || !on_grid) bad++;
            err = on_grid ? err / (fabs((double)v[i]) * 0x1p-8 + 1e-30) : INFINITY;
            differ += softcap <= 0 && got[i] != nn_ref_bf16_round(v[i]);
        } else {
            const double want = softcap > 0 ? softcap * tanh((double)v[i] / softcap) : v[i];
            err = fabs((double)got[i] - want) / (d + (softcap > 0 ? 2e-6 * softcap : 0));
            if (!(err <= 1)) bad++;
        }
        if (err != err) err = INFINITY;
        if (err > worst || i == 0) {
            worst = err;
            wi = i;
        }
    }
    printf("%-52s %s  worst err %.3f at %lld (got %g want %g) bad=%lld rounding_flips=%lld/%lld\n", name,
           bad ? "FAIL" : "ok  ", worst, (long long)wi, (double)got[wi], (double)v[wi], (long long)bad,
           (long long)differ, (long long)n);
    if (bad) gt_fails++;
    return bad;
}

static inline int gt_finish(const char *suite) {
    printf("%s%s: %s\n", suite, gt_mutate ? " --mutate" : "", gt_fails ? "FAILED" : "all passed");
    return gt_fails ? 1 : 0;
}

#endif
