#include "gpu/gpu_test.h"

#define PAD 64
#define SENTINEL 12345.0f

static id<MTLComputePipelineState> gemv_pipe(int round, int softcap) {
    nn_fc_t fc[3] = {{NN_FC_GEMV_ROUND, 1, round}, {NN_FC_GEMV_SOFTCAP, 1, softcap}, {NN_FC_GEMV_MUTATE, 1, gt_mutate}};
    return gt_pipeline("gemv_bf16", fc, 3);
}

static void
encode_gemv(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> w, id<MTLBuffer> x, id<MTLBuffer> y, nn_gemv_args args) {
    [enc setBuffer:w offset:0 atIndex:NN_GEMV_BUF_W];
    [enc setBuffer:x offset:0 atIndex:NN_GEMV_BUF_X];
    [enc setBuffer:y offset:0 atIndex:NN_GEMV_BUF_Y];
    [enc setBytes:&args length:sizeof args atIndex:NN_GEMV_BUF_ARGS];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(args.N + NN_GEMV_ROWS_PER_TG - 1) / NN_GEMV_ROWS_PER_TG, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(NN_GEMV_TG, 1, 1)];
}

static void run_gemv(id<MTLBuffer> w, id<MTLBuffer> x, id<MTLBuffer> y, nn_gemv_args args, int round, int softcap) {
    gt_dispatch_t d = gt_begin(gemv_pipe(round, softcap));
    encode_gemv(d.enc, w, x, y, args);
    gt_run_encoded(d);
}

#define SOFTCAP_ULPS 4

/* rows [row0, row0 + N) of a random [rows, K] weight. softcap > 0 also runs the softcap epilogue,
 * which must equal c tanh(p / c) of the GPU's own pre-activation p (§3.5: softcap(bf16(U y))). */
static void case_gemv(const char *what, int64_t rows, int64_t K, int64_t row0, int64_t N, int round, float softcap) {
    if (K % 32 || row0 + N > rows) {
        fprintf(stderr, "bad case %s\n", what);
        exit(1);
    }
    id<MTLBuffer> wb = gt_buf(NULL, (size_t)(rows * K) * 2);
    gt_fill_bf16(wb.contents, rows * K, 1.0f);
    float *x = gt_fill_act(K, 1.0f);
    id<MTLBuffer> xb = gt_buf(x, (size_t)K * 4), yb = gt_buf(NULL, (size_t)(N + PAD) * 4);
    float *y = yb.contents;
    for (int64_t i = 0; i < N + PAD; i++) y[i] = SENTINEL;

    nn_gemv_args args = {(int32_t)N, (int32_t)K, (int32_t)row0, softcap};
    id<MTLBuffer> pb = softcap > 0 ? gt_buf(NULL, (size_t)N * 4) : yb;
    run_gemv(wb, xb, pb, args, round, 0);
    if (softcap > 0) run_gemv(wb, xb, yb, args, round, 1);
    const float *p = pb.contents;

    const uint16_t *w = (const uint16_t *)wb.contents + row0 * K;
    float *v = malloc((size_t)N * 4), *va = malloc((size_t)N * 4);
    nn_ref_gemv_bf16(w, x, N, K, v, va);
    char nm[128];
    snprintf(nm, sizeof nm, "gemv %s N=%lld K=%lld row0=%lld r=%d", what, (long long)N, (long long)K, (long long)row0,
             round);
    gt_check_dot(nm, p, v, va, N, round, 0, GT_GEMV_TOL);
    if (softcap > 0) {
        double worst = 0;
        int64_t bad = 0, wi = 0;
        for (int64_t i = 0; i < N; i++) {
            const double c = softcap, s = c * tanh((double)p[i] / c);
            const double ulp = s == 0 ? 0x1p-149 : ldexp(1.0, ilogb(s) - 23);
            const double e = fabs((double)y[i] - s) / ulp;
            if (!(e <= SOFTCAP_ULPS)) bad++;
            if (!(e <= worst)) {
                worst = e;
                wi = i;
            }
        }
        snprintf(nm, sizeof nm, "gemv %s softcap %g of the GPU's p", what, softcap);
        printf("%-44s %s  worst %.2f f32 ulps at %lld (p=%g y=%g) bad=%lld/%lld\n", nm, bad ? "FAIL" : "ok  ", worst,
               (long long)wi, (double)p[wi], (double)y[wi], (long long)bad, (long long)N);
        if (bad) gt_fails++;
    }
    int clean = 1;
    for (int64_t i = N; i < N + PAD; i++) clean &= y[i] == SENTINEL;
    snprintf(nm, sizeof nm, "gemv %s writes only y[0..N)", what);
    gt_expect(nm, clean);
    free(x);
    free(v);
    free(va);
}

/* Weights rotate over enough copies that consecutive runs miss the system-level cache. */
static void bench_gemv(int64_t N, int64_t K) {
    const size_t wbytes = (size_t)(N * K) * 2;
    const int copies = (int)((GT_BENCH_FOOTPRINT + wbytes - 1) / wbytes);
    if (copies > 128) {
        fprintf(stderr, "bench: %lld x %lld too small\n", (long long)N, (long long)K);
        exit(1);
    }
    NSMutableArray<id<MTLBuffer>> *w = [NSMutableArray array];
    for (int c = 0; c < copies; c++) {
        [w addObject:gt_buf(NULL, wbytes)];
        if (c) memcpy(w[c].contents, w[0].contents, wbytes);
        else gt_fill_bf16(w[0].contents, N * K, 1.0f);
    }
    float *x = gt_fill_act(K, 1.0f);
    id<MTLBuffer> xb = gt_buf(x, (size_t)K * 4), yb = gt_buf(NULL, (size_t)N * 4);
    const nn_gemv_args args = {(int32_t)N, (int32_t)K, 0, 0};
    gt_encode_fn enc =
        ^(id<MTLComputeCommandEncoder> e, int i) { encode_gemv(e, w[(NSUInteger)(i % copies)], xb, yb, args); };
    id<MTLComputePipelineState> p = gemv_pipe(1, 0);
    const double med = gt_bench_median(p, enc), batched = gt_bench_batched(p, enc);
    const double bytes = (double)wbytes + (double)K * 4 + (double)N * 4;
    printf("bench gemv_bf16 %6lld x %4lld  %7.1f MB  median %8.1f us %6.1f GB/s   batched %8.1f us %6.1f GB/s\n",
           (long long)N, (long long)K, bytes / 1e6, med * 1e6, bytes / med / 1e9, batched * 1e6, bytes / batched / 1e9);
    free(x);
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    if (gt_bench) {
        bench_gemv(6552, 2304);
        bench_gemv(1024, 2304);
        bench_gemv(2304, 3072);
        bench_gemv(200058, 2304);
        return 0;
    }
    /* Inkling-2-Mini: fused u_q projections [q 3072 | gate 3072 | wr 384 | sink 24], k/v, wo, unembed */
    case_gemv("real fused", 6552, 2304, 0, 6552, 1, 0);
    case_gemv("real fused gate rows", 6552, 2304, 3072, 3072, 1, 0);
    case_gemv("real fused sink rows", 6552, 2304, 6528, 24, 1, 0);
    case_gemv("real k", 1024, 2304, 0, 1024, 1, 0);
    case_gemv("real k f32", 1024, 2304, 0, 1024, 0, 0);
    case_gemv("real wo", 2304, 3072, 0, 2304, 1, 0);
    case_gemv("real unembed", 200058, 2304, 0, 200058, 1, 30.0f);
    /* tiny model: hidden 256, 6 heads x 32, 2 kv heads, d_rel 16 */
    case_gemv("tiny fused", 486, 256, 0, 486, 1, 0);
    case_gemv("tiny k", 64, 256, 0, 64, 1, 0);
    case_gemv("tiny wo", 256, 192, 0, 256, 1, 0);
    case_gemv("tiny unembed", 2003, 256, 0, 2003, 1, 30.0f);
    case_gemv("tiny softcap f32", 2003, 256, 0, 2003, 0, 30.0f);
    case_gemv("N=1", 7, 256, 3, 1, 0, 0);
    case_gemv("N=7 K=32", 7, 32, 0, 7, 0, 0);
    return gt_finish("t_gemv_bf16");
}
