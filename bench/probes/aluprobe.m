// aluprobe.m - what a quantized GEMV's weight decode costs on this GPU (kernels:
// bench/probes/aluprobe.metal): weight decoders in a GEMV shape (y = W x, K = 2304, one simdgroup
// per 2 rows, 32-weight chunks per lane) for nvfp4, u3, u2, lut4tg, lut4c, lut3tg, trellis2 and vq4,
// measured from DRAM (>= 512 MB of compressed weights per format) and cache-resident (64 copies of
// one matrix), and checked against a double-precision CPU reference with --check.
// Run from the repository root (it reads bench/probes/aluprobe.metal).
//   aluprobe [--check] [--only FORMAT]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NCH 72
#define KROW 2304
#define TG 256
#define ROWS_PER_TG 16

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_queue;
static id<MTLLibrary> g_lib;

enum { F_NVFP4, F_U3, F_U2, F_LUT4TG, F_LUT4C, F_LUT3TG, F_TRELLIS2, F_VQ4, NFMT };

typedef struct {
    const char *name;
    const char *kernel;
    int codebytes;
    int table;
} fmt_info;

static const fmt_info FMTS[NFMT] = {
    {"nvfp4", "alu_gemv_nvfp4", 16, 0},      {"u3", "alu_gemv_u3", 12, 0},       {"u2", "alu_gemv_u2", 8, 0},
    {"lut4tg", "alu_gemv_lut4tg", 16, 16},   {"lut4c", "alu_gemv_lut4c", 16, 0}, {"lut3tg", "alu_gemv_lut3tg", 12, 8},
    {"trellis2", "alu_gemv_trellis2", 8, 0}, {"vq4", "alu_gemv_vq4", 8, 1024},
};

static const double FMTS_BPW[NFMT] = {4.5, 3.5, 2.5, 4.5, 4.5, 3.5, 2.5, 2.5};

/* lut4c's table as aluprobe.metal bakes it, in the constant address space */
static const float LUT4C[16] = {0.125f, -0.375f, 0.625f,   0.0625f, -1.25f, 0.875f,    -0.0625f, 0.25f,
                                -0.5f,  1.5f,    -0.1875f, 0.375f,  0.75f,  -0.03125f, 1.0f,     -0.875f};

typedef struct {
    uint32_t rows, srcrows;
} ap_args;

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;

static uint64_t rnd64(void) {
    uint64_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return g_rng = x;
}

static uint32_t rnd32(void) { return (uint32_t)(rnd64() >> 32); }

static void die(const char *msg) {
    fprintf(stderr, "%s\n", msg);
    exit(1);
}

static id<MTLComputePipelineState> pipe_for(const char *name) {
    NSError *err = nil;
    id<MTLFunction> f = [g_lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    id<MTLComputePipelineState> p = f ? [g_dev newComputePipelineStateWithFunction:f error:&err] : nil;
    if (!p) {
        fprintf(stderr, "pipeline %s: %s\n", name, err ? err.localizedDescription.UTF8String : "missing");
        exit(1);
    }
    return p;
}

/* best GPU time of 5 command buffers after 2 warm-ups, each holding one dispatch */
static double
best_dispatch(id<MTLComputePipelineState> p, MTLSize grid, NSUInteger tg, void (^bind)(id<MTLComputeCommandEncoder>)) {
    double best = 1e9;
    for (int it = -2; it < 5; it++) {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p];
        bind(e);
        [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        double t = cb.GPUEndTime - cb.GPUStartTime;
        if (it >= 0 && t < best) best = t;
    }
    return best;
}

static void fill_repeat(uint8_t *dst, size_t n, size_t blk, int scale_bytes) {
    uint8_t *tmp = malloc(blk);
    if (!tmp) die("malloc failed");
    if (scale_bytes) {
        /* finite e4m3fn, |value| in [2^-8, 2^-2] */
        for (size_t i = 0; i < blk; i++) {
            uint32_t ex = rnd32() % 6u, m = rnd32() % 8u;
            if (ex == 0 && m < 2) m = 2;
            tmp[i] = (uint8_t)(((rnd32() & 1u) << 7) | (ex << 3) | m);
        }
    } else {
        for (size_t i = 0; i < blk / 8; i++) ((uint64_t *)tmp)[i] = rnd64();
    }
    for (size_t o = 0; o < n; o += blk) memcpy(dst + o, tmp, n - o < blk ? n - o : blk);
    free(tmp);
}

static uint8_t rnd_scale(void) {
    uint32_t ex = rnd32() % 6u, m = rnd32() % 8u;
    if (ex == 0 && m < 2) m = 2;
    return (uint8_t)(((rnd32() & 1u) << 7) | (ex << 3) | m);
}

static double cpu_e4m3(uint32_t b) {
    const int e = (int)((b >> 3) & 15u), m = (int)(b & 7u);
    const double v = e ? ldexp(1.0 + (double)m / 8.0, e - 7) : ldexp((double)m, -9);
    return (b & 0x80u) ? -v : v;
}

static const double E2M1[16] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0};

static uint32_t take_bits(const uint8_t *p, int bit, int n) {
    uint32_t v = 0;
    for (int i = 0; i < n; i++, bit++)
        if (p[bit >> 3] & (1u << (bit & 7))) v |= 1u << i;
    return v;
}

/* double-precision dot of one row; *absx gets sum |w x| */
static double
cpu_rowdot(int f, const uint8_t *c, const uint8_t *s, const double *x, const float *tab, int cb, double *absx) {
    double acc = 0, ab = 0;
    for (int ch = 0; ch < NCH; ch++) {
        const uint8_t *cp = c + ch * cb;
        const double s0 = cpu_e4m3(s[2 * ch]), s1 = cpu_e4m3(s[2 * ch + 1]);
        for (int i = 0; i < 32; i++) {
            double w = 0, v = 0;
            if (f == F_NVFP4) {
                const uint32_t code = (cp[i >> 1] >> (4 * (i & 1))) & 15u;
                w = E2M1[code] * (i < 16 ? s0 : s1);
            } else if (f == F_U3 || f == F_LUT3TG) {
                const uint32_t code = take_bits(cp, 3 * i, 3);
                w = (f == F_U3 ? (double)code - 3.5 : (double)tab[code]) * (i < 16 ? s0 : s1);
            } else if (f == F_U2) {
                const uint32_t code = take_bits(cp, 2 * i, 2);
                w = ((double)code - 1.5) * (i < 16 ? s0 : s1);
            } else if (f == F_LUT4TG || f == F_LUT4C) {
                const uint32_t code = (cp[i >> 1] >> (4 * (i & 1))) & 15u;
                w = (double)tab[code] * (i < 16 ? s0 : s1);
            } else if (f == F_TRELLIS2) {
                /* state is carried across i, handled below */
                continue;
            } else {
                const uint32_t idx = cp[i >> 2];
                w = (double)tab[idx * 4 + (i & 3)] * (i < 16 ? s0 : s1);
            }
            v = w * x[32 * ch + i];
            acc += v;
            ab += fabs(v);
        }
        if (f == F_TRELLIS2) {
            uint64_t bits = 0;
            for (int i = 0; i < 8; i++) bits |= (uint64_t)cp[i] << (8 * i);
            uint32_t state = (uint32_t)(bits & 0xffffu);
            for (int i = 0; i < 32; i++) {
                const int bp = (16 + 2 * i) % 64;
                state = ((state << 2) | (uint32_t)((bits >> bp) & 3u)) & 0xffffu;
                const uint32_t z = state * 34038481u + 76625530u;
                const double q = (double)((z & 255u) + ((z >> 8) & 255u) + ((z >> 16) & 255u) + (z >> 24)) - 510.0;
                const double v = q * (1.0 / 147.8) * (i < 16 ? s0 : s1) * x[32 * ch + i];
                acc += v;
                ab += fabs(v);
            }
        }
    }
    *absx = ab;
    return acc;
}

/* random codes/scales for one 2304 x 2304 matrix of format f, plus its table */
static void setup_matrix(int f, id<MTLBuffer> cm, id<MTLBuffer> sm, id<MTLBuffer> tbl, float *tabf) {
    const int cb = NCH * FMTS[f].codebytes;
    uint8_t *cp = cm.contents, *sp = sm.contents;
    for (size_t i = 0; i < (size_t)KROW * (size_t)cb; i++) cp[i] = (uint8_t)rnd32();
    for (size_t i = 0; i < (size_t)KROW * 144u; i++) sp[i] = rnd_scale();
    const int tn = f == F_LUT4C ? 16 : FMTS[f].table;
    if (f == F_LUT4C) {
        memcpy(tabf, LUT4C, sizeof LUT4C);
    } else {
        for (int i = 0; i < tn; i++) {
            const float v = (float)((int)(rnd32() % 513u) - 256) / 256.0f;
            tabf[i] = v;
            ((_Float16 *)tbl.contents)[i] = (_Float16)v;
        }
    }
}

static double gemv_time(id<MTLComputePipelineState> p,
                        id<MTLBuffer> codes,
                        id<MTLBuffer> scales,
                        id<MTLBuffer> xb,
                        id<MTLBuffer> yb,
                        id<MTLBuffer> tbl,
                        uint32_t rows,
                        uint32_t srcrows) {
    ap_args a = {rows, srcrows};
    return best_dispatch(p, MTLSizeMake(rows / ROWS_PER_TG, 1, 1), TG, ^(id<MTLComputeCommandEncoder> e) {
        [e setBuffer:codes offset:0 atIndex:0];
        [e setBuffer:scales offset:0 atIndex:1];
        [e setBuffer:xb offset:0 atIndex:2];
        [e setBuffer:yb offset:0 atIndex:3];
        [e setBuffer:tbl offset:0 atIndex:4];
        [e setBytes:&a length:sizeof a atIndex:5];
    });
}

static uint32_t dram_copies(int f) {
    const size_t copy = (size_t)KROW * ((size_t)NCH * (size_t)FMTS[f].codebytes + (size_t)NCH * 2u);
    return (uint32_t)(((512ull << 20) + copy - 1) / copy);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    @autoreleasepool {
        int check = 0, only = -1;
        for (int i = 1; i < argc; i++) {
            if (!strcmp(argv[i], "--check")) { check = 1; }
        }
        else if (!strcmp(argv[i], "--only") && i + 1 < argc) {
            const char *w = argv[++i];
            for (int k = 0; k < NFMT; k++)
                if (!strcmp(w, FMTS[k].name)) only = k;
            if (only < 0) die("--only: unknown format");
        }
        else {
            fprintf(stderr, "usage: %s [--check] [--only FORMAT]\n", argv[0]);
            fprintf(stderr, "formats:");
            for (int k = 0; k < NFMT; k++) fprintf(stderr, " %s", FMTS[k].name);
            fprintf(stderr, "\n");
            return 1;
        }
    }

    g_dev = MTLCreateSystemDefaultDevice();
    g_queue = [g_dev newCommandQueue];
    NSError *err = nil;
    NSString *src = [NSString stringWithContentsOfFile:@"bench/probes/aluprobe.metal"
                                              encoding:NSUTF8StringEncoding
                                                 error:&err];
    if (!src) {
        fprintf(stderr, "read bench/probes/aluprobe.metal: %s\n", err.localizedDescription.UTF8String);
        return 1;
    }
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.languageVersion = MTLLanguageVersion3_2;
    opt.mathMode = MTLMathModeFast;
    g_lib = [g_dev newLibraryWithSource:src options:opt error:&err];
    if (!g_lib) {
        fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String);
        return 1;
    }
    printf("device: %s\n", g_dev.name.UTF8String);
    NSString *kern =
        [[g_lib.functionNames sortedArrayUsingSelector:@selector(compare:)] componentsJoinedByString:@", "];
    printf("kernels: %s\n", kern.UTF8String);

    id<MTLComputePipelineState> gemv[NFMT];
    for (int f = 0; f < NFMT; f++) gemv[f] = pipe_for(FMTS[f].kernel);

    id<MTLBuffer> xb = [g_dev newBufferWithLength:KROW * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> tbl = [g_dev newBufferWithLength:2048 options:MTLResourceStorageModeShared];
    uint32_t rows_max = KROW * 64u;
    for (int f = 0; f < NFMT; f++) {
        const uint32_t r = KROW * dram_copies(f);
        if (r > rows_max) rows_max = r;
    }
    id<MTLBuffer> yb = [g_dev newBufferWithLength:(NSUInteger)rows_max * 4u options:MTLResourceStorageModeShared];
    float *xf = xb.contents;
    for (int i = 0; i < KROW; i++) xf[i] = (float)((int)(rnd32() % 2001u) - 1000) * 1e-3f;
    float tabf[1024];
    memset(tabf, 0, sizeof tabf);

    if (check) {
        double *xd = malloc(sizeof(double) * KROW);
        if (!xd) die("malloc failed");
        for (int i = 0; i < KROW; i++) xd[i] = (double)xf[i];
        const size_t cbytes = (size_t)KROW * NCH * 16u, sbytes = (size_t)KROW * 144u;
        id<MTLBuffer> cm = [g_dev newBufferWithLength:cbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> sm = [g_dev newBufferWithLength:sbytes options:MTLResourceStorageModeShared];
        int fails = 0;
        printf("\n(B) --check: 2304 x 2304 against a double-precision CPU reference\n");
        printf("  %-9s %9s %8s   %s\n", "format", "max rel", "bpw", "result");
        for (int f = 0; f < NFMT; f++) {
            if (only >= 0 && f != only) continue;
            setup_matrix(f, cm, sm, tbl, tabf);
            (void)gemv_time(gemv[f], cm, sm, xb, yb, tbl, KROW, 0);
            const float *yp = yb.contents;
            const uint8_t *cp = cm.contents, *sp = sm.contents;
            const int cb = NCH * FMTS[f].codebytes;
            double maxrel = 0, wy = 0, wc = 0;
            int nbad = 0, wr = 0;
            for (int r = 0; r < KROW; r++) {
                double ab = 0;
                const double yc =
                    cpu_rowdot(f, cp + (size_t)r * cb, sp + (size_t)r * 144u, xd, tabf, FMTS[f].codebytes, &ab);
                const double rel = fabs((double)yp[r] - yc) / (ab > 0 ? ab : 1.0);
                nbad += rel >= 1e-3;
                if (rel > maxrel) maxrel = rel, wr = r, wy = yp[r], wc = yc;
            }
            if (maxrel >= 1e-3)
                printf("  %-9s %d rows off; worst row %d: GPU %.6g, CPU %.6g\n", FMTS[f].name, nbad, wr, wy, wc);
            const int pass = maxrel < 1e-3;
            if (!pass) fails++;
            printf("  %-9s %9.2e %8.1f   %s\n", FMTS[f].name, maxrel, FMTS_BPW[f], pass ? "PASS" : "FAIL");
        }
        free(xd);
        if (fails) {
            fprintf(stderr, "%d format(s) outside 1e-3 relative of sum |w x|\n", fails);
            return 1;
        }
        return 0;
    }

    const size_t cmax_codes = (size_t)KROW * NCH * 16u, cmax_scales = (size_t)KROW * 144u;
    id<MTLBuffer> cm = [g_dev newBufferWithLength:cmax_codes options:MTLResourceStorageModeShared];
    id<MTLBuffer> sm = [g_dev newBufferWithLength:cmax_scales options:MTLResourceStorageModeShared];
    if (!cm || !sm) die("matrix buffer allocation failed");
    if (!yb) die("y buffer allocation failed");

    size_t cd_bytes = 0, sd_bytes = 0;
    for (int f = 0; f < NFMT; f++) {
        const uint32_t m = dram_copies(f);
        const size_t c = (size_t)m * KROW * (size_t)NCH * (size_t)FMTS[f].codebytes;
        const size_t s = (size_t)m * KROW * 144u;
        if (c > cd_bytes) cd_bytes = c;
        if (s > sd_bytes) sd_bytes = s;
    }
    id<MTLBuffer> cd = [g_dev newBufferWithLength:cd_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> sd = [g_dev newBufferWithLength:sd_bytes options:MTLResourceStorageModeShared];
    if (!cd || !sd) die("DRAM buffer allocation failed");
    fill_repeat(cd.contents, cd_bytes, 64u << 20, 0);
    fill_repeat(sd.contents, sd_bytes, 1u << 20, 1);

    printf("\n(B) decoders, y = W x with K = 2304: DRAM is >= 512 MB of codes+scales per format,\n");
    printf("    cached is 64 copies of one 2304 x 2304 matrix (row index modulo 2304)\n");
    printf("  %-9s %11s %10s %12s %13s\n", "format", "bits/weight", "DRAM GB/s", "DRAM Gw/s", "cached Gw/s");
    for (int f = 0; f < NFMT; f++) {
        if (only >= 0 && f != only) continue;
        const uint32_t m = dram_copies(f);
        const uint32_t rows = KROW * m;
        const double bytes = (double)m * KROW * ((double)NCH * FMTS[f].codebytes + (double)NCH * 2.0);
        setup_matrix(f, cm, sm, tbl, tabf);
        const double td = gemv_time(gemv[f], cd, sd, xb, yb, tbl, rows, 0);
        const double tc = gemv_time(gemv[f], cm, sm, xb, yb, tbl, KROW * 64u, KROW);
        printf("  %-9s %11.1f %10.1f %12.2f %13.2f\n", FMTS[f].name, FMTS_BPW[f], bytes / td / 1e9,
               (double)rows * KROW / td / 1e9, (double)KROW * 64.0 * KROW / tc / 1e9);
    }
}
return 0;
}
