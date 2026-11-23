#include "gpu/quant_test.h"

#define PAD 64
/* f32 accumulation error allowance relative to sum |w x|; measured worst is ~9e-8 (K = 32) */
#define GQ_TOL 2e-7
#define SENTINEL 12345.0f

static const char *fmt_name(int fmt) { return fmt == NN_QFMT_NVFP4 ? "nvfp4" : "mxfp8"; }

static id<MTLComputePipelineState> gemvq_pipe(int fmt, int round, int softcap) {
    nn_fc_t fc[3] = {{NN_FC_GEMVQ_ROUND, 1, round}, {NN_FC_GEMVQ_SOFTCAP, 1, softcap}, {NN_FC_Q_MUTATE, 1, gt_mutate}};
    return gt_pipeline(fmt == NN_QFMT_NVFP4 ? "gemv_nvfp4" : "gemv_mxfp8", fc, 3);
}

static void encode_gemvq(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> w,
                         id<MTLBuffer> s,
                         id<MTLBuffer> x,
                         id<MTLBuffer> y,
                         nn_gemvq_args args) {
    [enc setBuffer:w offset:0 atIndex:NN_GEMVQ_BUF_W];
    [enc setBuffer:s offset:0 atIndex:NN_GEMVQ_BUF_S];
    [enc setBuffer:x offset:0 atIndex:NN_GEMVQ_BUF_X];
    [enc setBuffer:y offset:0 atIndex:NN_GEMVQ_BUF_Y];
    [enc setBytes:&args length:sizeof args atIndex:NN_GEMVQ_BUF_ARGS];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(args.N + NN_GEMVQ_ROWS_PER_TG - 1) / NN_GEMVQ_ROWS_PER_TG, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(NN_GEMVQ_TG, 1, 1)];
}

/* run one gemv over a [rows, K] matrix whose bytes are already in w/s; y gets N + PAD floats */
static float *run_gemvq(int fmt,
                        id<MTLBuffer> w,
                        id<MTLBuffer> s,
                        const float *x,
                        int64_t K,
                        int64_t row0,
                        int64_t N,
                        int round,
                        float softcap,
                        float factor,
                        id<MTLBuffer> *ybuf) {
    id<MTLBuffer> xb = gt_buf(x, (size_t)K * 4), yb = gt_buf(NULL, (size_t)(N + PAD) * 4);
    float *y = yb.contents;
    for (int64_t i = 0; i < N + PAD; i++) y[i] = SENTINEL;
    nn_gemvq_args args = {(int32_t)N, (int32_t)K, (int32_t)row0, softcap, factor};
    gt_dispatch_t d = gt_begin(gemvq_pipe(fmt, round, softcap > 0));
    encode_gemvq(d.enc, w, s, xb, yb, args);
    gt_run_encoded(d);
    *ybuf = yb;
    return y;
}

/* rows [row0, row0 + N) of a random [rows, K] matrix */
static void
case_gemvq(int fmt, const char *what, int64_t rows, int64_t K, int64_t row0, int64_t N, int round, float softcap) {
    const float factor = fmt == NN_QFMT_NVFP4 ? 3.1e-4f : 1.0f; /* amax / 2688 scale, as data */
    id<MTLBuffer> wb = gt_buf(NULL, (size_t)gq_code_bytes(fmt, rows, K));
    id<MTLBuffer> sb = gt_buf(NULL, (size_t)gq_scale_bytes(fmt, rows, K));
    gq_fill_codes(fmt, wb.contents, gq_code_bytes(fmt, rows, K));
    gq_fill_scales(fmt, sb.contents, gq_scale_bytes(fmt, rows, K));
    float *x = gt_fill_act(K, 1.0f);
    id<MTLBuffer> yb;
    const float *y = run_gemvq(fmt, wb, sb, x, K, row0, N, round, softcap, factor, &yb);

    nn_ref_qmat m = {fmt,
                     N,
                     K,
                     (const uint8_t *)wb.contents + gq_code_bytes(fmt, row0, K),
                     (const uint8_t *)sb.contents + gq_scale_bytes(fmt, row0, K),
                     factor};
    float *v = malloc((size_t)N * 4), *va = malloc((size_t)N * 4);
    nn_ref_gemv_q(&m, x, 0, 0, v, va);
    char nm[160];
    snprintf(nm, sizeof nm, "gemv_%s %s N=%lld K=%lld row0=%lld r=%d c=%g", fmt_name(fmt), what, (long long)N,
             (long long)K, (long long)row0, round, softcap);
    gt_check_dot(nm, y, v, va, N, round, softcap, GQ_TOL);
    int clean = 1;
    for (int64_t i = N; i < N + PAD; i++) clean &= y[i] == SENTINEL;
    snprintf(nm, sizeof nm, "gemv_%s %s writes only y[0..N)", fmt_name(fmt), what);
    gt_expect(nm, clean);
    free(x);
    free(v);
    free(va);
}

static int same(float a, float b) { return a == b || (a != a && b != b); }

/* minifloat with ebits exponent bits, mbits mantissa bits and the given bias, by repeated
 * doubling/halving rather than ldexp: an independent check of the nn_ref_* decoders */
static double slow_minifloat(unsigned bits, int ebits, int mbits, int bias) {
    const unsigned e = (bits >> mbits) & ((1u << ebits) - 1), m = bits & ((1u << mbits) - 1);
    double v = e ? 1.0 + (double)m / (double)(1u << mbits) : (double)m / (double)(1u << mbits);
    int p = (e ? (int)e : 1) - bias;
    for (; p > 0; p--) v *= 2;
    for (; p < 0; p++) v /= 2;
    return (bits >> (ebits + mbits)) & 1 ? -v : v;
}

static void decoders_ref(void) {
    int ok = 1;
    for (unsigned c = 0; c < 16; c++) ok &= same(nn_ref_e2m1((uint8_t)c), (float)slow_minifloat(c, 2, 1, 1));
    gt_expect("decode e2m1 ref, all 16 codes", ok);
    ok = 1;
    for (unsigned b = 0; b < 256; b++) {
        const float want = (b & 0x7f) == 0x7f ? NAN : (float)slow_minifloat(b, 4, 3, 7);
        ok &= same(nn_ref_e4m3((uint8_t)b), want);
    }
    ok &= nn_ref_e4m3(0x7e) == 448.0f && nn_ref_e4m3(0x01) == 0x1p-9f && nn_ref_e4m3(0x38) == 1.0f;
    gt_expect("decode e4m3fn ref, all 256 codes (0x7F/0xFF NaN)", ok);
    ok = 1;
    for (unsigned s = 0; s < 256; s++) {
        double want = 1;
        for (int p = (int)s - 127; p > 0; p--) want *= 2;
        for (int p = (int)s - 127; p < 0; p++) want /= 2;
        ok &= same(nn_ref_ue8m0((uint8_t)s), s == 255 ? NAN : (float)want);
    }
    gt_expect("decode ue8m0 ref, all 256 codes (255 NaN)", ok);
}

/* The kernels' decoders, exhaustively: one row per (scale, code) pair with the code in column 0 and
 * zero codes elsewhere, x = 1, so y is exactly the decoded weight. */
static void decoders_gpu(void) {
    const int64_t K = 32;
    float *x = malloc((size_t)K * 4);
    for (int64_t i = 0; i < K; i++) x[i] = 1.0f;
    id<MTLBuffer> yb;

    int64_t N = 256 * 16, bad = 0;
    id<MTLBuffer> wb = gt_buf(NULL, (size_t)gq_code_bytes(NN_QFMT_NVFP4, N, K));
    id<MTLBuffer> sb = gt_buf(NULL, (size_t)gq_scale_bytes(NN_QFMT_NVFP4, N, K));
    uint8_t *w = wb.contents, *s = sb.contents;
    for (int64_t r = 0; r < N; r++) {
        w[r * K / 2] = (uint8_t)(r % 16);
        s[r * 2] = (uint8_t)(r / 16);
        s[r * 2 + 1] = 0x38;
    }
    const float *y = run_gemvq(NN_QFMT_NVFP4, wb, sb, x, K, 0, N, 0, 0, 1.0f, &yb);
    for (int64_t r = 0; r < N; r++) {
        const float want = nn_ref_e2m1((uint8_t)(r % 16)) * nn_ref_e4m3((uint8_t)(r / 16));
        if (!same(y[r], want) && !(want == 0 && y[r] == 0)) {
            if (bad++ < 4) printf("  nvfp4 scale 0x%02llx code %lld: got %g want %g\n", r / 16, r % 16, y[r], want);
        }
    }
    gt_expect("decode gemv_nvfp4: 16 codes x 256 e4m3 scales exact, NaN scales NaN", bad == 0);

    /* ue8m0 >= 247 is outside the kernel's range (abi.h); results below 2^-126 may flush to zero */
    N = 256 * 256;
    bad = 0;
    wb = gt_buf(NULL, (size_t)gq_code_bytes(NN_QFMT_MXFP8, N, K));
    sb = gt_buf(NULL, (size_t)gq_scale_bytes(NN_QFMT_MXFP8, N, K));
    w = wb.contents;
    s = sb.contents;
    for (int64_t r = 0; r < N; r++) {
        w[r * K] = (uint8_t)(r % 256);
        s[r] = (uint8_t)(r / 256);
    }
    y = run_gemvq(NN_QFMT_MXFP8, wb, sb, x, K, 0, N, 0, 0, 1.0f, &yb);
    int64_t checked = 0;
    for (int64_t r = 0; r < N; r++) {
        const unsigned sc = (unsigned)(r / 256);
        if (sc >= 247 && sc != 255) continue;
        checked++;
        const float want = nn_ref_e4m3((uint8_t)(r % 256)) * nn_ref_ue8m0((uint8_t)sc);
        const int flushed = fabsf(want) < 0x1p-126f && y[r] == 0;
        if (!same(y[r], want) && !(want == 0 && y[r] == 0) && !flushed) {
            if (bad++ < 4) printf("  mxfp8 scale %u value 0x%02llx: got %g want %g\n", sc, r % 256, y[r], want);
        }
    }
    char nm[128];
    snprintf(nm, sizeof nm, "decode gemv_mxfp8: %lld (value, scale) pairs exact", (long long)checked);
    gt_expect(nm, bad == 0);
    free(x);
}

static int cmp_double(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

#define BENCH_RUNS 20
#define BENCH_WARM_S 0.2
#define BENCH_FOOTPRINT (512ull << 20)

/* as t_gemv_bf16's bench: weights rotate over copies so runs miss the system-level cache */
static void bench_gemvq(int fmt, int64_t N, int64_t K, int softcap) {
    const size_t cb = (size_t)gq_code_bytes(fmt, N, K), sb = (size_t)gq_scale_bytes(fmt, N, K);
    const int copies = (int)((BENCH_FOOTPRINT + cb + sb - 1) / (cb + sb)) + 1;
    id<MTLBuffer> w[128], s[128];
    if (copies > 128) {
        fprintf(stderr, "bench: %lld x %lld too small\n", (long long)N, (long long)K);
        exit(1);
    }
    for (int c = 0; c < copies; c++) {
        w[c] = gt_buf(NULL, cb);
        s[c] = gt_buf(NULL, sb);
        if (c) {
            memcpy(w[c].contents, w[0].contents, cb);
            memcpy(s[c].contents, s[0].contents, sb);
        } else {
            gq_fill_codes(fmt, w[0].contents, (int64_t)cb);
            gq_fill_scales(fmt, s[0].contents, (int64_t)sb);
        }
    }
    float *x = gt_fill_act(K, 1.0f);
    id<MTLBuffer> xb = gt_buf(x, (size_t)K * 4), yb = gt_buf(NULL, (size_t)N * 4);
    id<MTLComputePipelineState> p = gemvq_pipe(fmt, 1, softcap);
    nn_gemvq_args args = {(int32_t)N, (int32_t)K, 0, 30.0f, 1e-3f};
    for (double busy = 0; busy < BENCH_WARM_S;) {
        gt_dispatch_t d = gt_begin(p);
        for (int i = 0; i < 64; i++) encode_gemvq(d.enc, w[i % copies], s[i % copies], xb, yb, args);
        gt_run_encoded(d);
        busy += d.cb.GPUEndTime - d.cb.GPUStartTime;
    }
    id<MTLCommandBuffer> cbs[BENCH_RUNS];
    for (int i = 0; i < BENCH_RUNS; i++) {
        gt_dispatch_t d = gt_begin(p);
        encode_gemvq(d.enc, w[i % copies], s[i % copies], xb, yb, args);
        [d.enc endEncoding];
        [d.cb commit];
        cbs[i] = d.cb;
    }
    double t[BENCH_RUNS];
    for (int i = 0; i < BENCH_RUNS; i++) {
        [cbs[i] waitUntilCompleted];
        if (cbs[i].status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "bench: GPU error\n");
            exit(1);
        }
        t[i] = cbs[i].GPUEndTime - cbs[i].GPUStartTime;
    }
    qsort(t, BENCH_RUNS, sizeof t[0], cmp_double);
    const double med = (t[BENCH_RUNS / 2 - 1] + t[BENCH_RUNS / 2]) / 2;
    gt_dispatch_t d = gt_begin(p);
    for (int i = 0; i < BENCH_RUNS; i++) encode_gemvq(d.enc, w[i % copies], s[i % copies], xb, yb, args);
    gt_run_encoded(d);
    const double batched = (d.cb.GPUEndTime - d.cb.GPUStartTime) / BENCH_RUNS;
    const double bytes = (double)(cb + sb) + (double)K * 4 + (double)N * 4;
    printf("bench gemv_%s %6lld x %4lld  %7.1f MB  median %8.1f us %6.1f GB/s   batched %8.1f us %6.1f GB/s\n",
           fmt_name(fmt), (long long)N, (long long)K, bytes / 1e6, med * 1e6, bytes / med / 1e9, batched * 1e6,
           bytes / batched / 1e9);
    free(x);
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    if (gt_bench) {
        bench_gemvq(NN_QFMT_NVFP4, 6552, 2304, 0);
        bench_gemvq(NN_QFMT_MXFP8, 6552, 2304, 0);
        bench_gemvq(NN_QFMT_NVFP4, 200058, 2304, 1);
        bench_gemvq(NN_QFMT_MXFP8, 200058, 2304, 1);
        return 0;
    }
    if (!gt_mutate) decoders_ref();
    decoders_gpu();
    /* Inkling-2-Mini fused u_q projection and unembedding; tiny model equivalents */
    for (int fmt = NN_QFMT_NVFP4; fmt <= NN_QFMT_MXFP8; fmt++) {
        case_gemvq(fmt, "real fused", 6552, 2304, 0, 6552, 1, 0);
        case_gemvq(fmt, "real fused gate rows", 6552, 2304, 3072, 3072, 1, 0);
        case_gemvq(fmt, "real k f32", 1024, 2304, 0, 1024, 0, 0);
        case_gemvq(fmt, "real wo", 2304, 3072, 0, 2304, 1, 0);
        case_gemvq(fmt, "tiny fused", 486, 256, 0, 486, 1, 0);
        case_gemvq(fmt, "tiny unembed", 2003, 256, 0, 2003, 1, 30.0f);
        case_gemvq(fmt, "tiny softcap f32", 2003, 256, 0, 2003, 0, 30.0f);
        case_gemvq(fmt, "N=1", 7, 256, 3, 1, 0, 0);
        case_gemvq(fmt, "N=7 K=32", 7, 32, 0, 7, 0, 0);
    }
    case_gemvq(NN_QFMT_MXFP8, "real unembed", 200058, 2304, 0, 200058, 1, 30.0f);
    return gt_finish("t_gemv_q");
}
