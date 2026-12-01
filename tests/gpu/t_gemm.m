#include "gpu/gpu_test.h"

#define SENTINEL 12345.0f

/* the kernel whose bug --mutate plants */
enum { MUT_NONE, MUT_BF16 };
static int g_mut;

static id<MTLComputePipelineState> gemm_pipe(int round, int softcap) {
    nn_fc_t fc[3] = {{NN_FC_GEMM_ROUND, 1, round},
                     {NN_FC_GEMM_SOFTCAP, 1, softcap},
                     {NN_FC_PF_MUTATE, 0, g_mut == MUT_BF16 ? NN_PFM_GEMM : NN_PFM_NONE}};
    return gt_pipeline("gemm_bf16", fc, 3);
}

/* split-K partials and tile counters, shared by every launch; the counters must stay zero */
static id<MTLBuffer> g_part, g_cnt;

static void encode_gemm(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> w,
                        id<MTLBuffer> s,
                        id<MTLBuffer> x,
                        id<MTLBuffer> y,
                        nn_gemm_args a,
                        int batch) {
    if (!g_part) {
        g_part = gt_buf(NULL, (size_t)NN_GEMM_SPLIT_TGS * NN_GEMM_BM * NN_GEMM_BN * 4);
        g_cnt = gt_buf(NULL, (size_t)NN_GEMM_SPLIT_TGS * 4);
    }
    [enc setBuffer:w offset:0 atIndex:NN_GEMM_BUF_W];
    [enc setBuffer:s offset:0 atIndex:NN_GEMM_BUF_S];
    [enc setBuffer:x offset:0 atIndex:NN_GEMM_BUF_X];
    [enc setBuffer:y offset:0 atIndex:NN_GEMM_BUF_Y];
    [enc setBytes:&a length:sizeof a atIndex:NN_GEMM_BUF_ARGS];
    [enc setBuffer:g_part offset:0 atIndex:NN_GEMM_BUF_PART];
    [enc setBuffer:g_cnt offset:0 atIndex:NN_GEMM_BUF_CNT];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(a.T + NN_GEMM_BM - 1) / NN_GEMM_BM,
                                          (NSUInteger)(a.N + NN_GEMM_BN - 1) / NN_GEMM_BN,
                                          (NSUInteger)(batch * (a.ksplit > 1 ? a.ksplit : 1)))
        threadsPerThreadgroup:MTLSizeMake(NN_GEMM_TG, 1, 1)];
}

/* every split-K tile counter is back at zero */
static int counters_clear(void) {
    const uint32_t *c = g_cnt.contents;
    for (int i = 0; i < NN_GEMM_SPLIT_TGS; i++)
        if (c[i]) return 0;
    return 1;
}

static void fill_w(id<MTLBuffer> w, int64_t rows, int64_t K) { gt_fill_bf16(w.contents, rows * K, 1.0f); }

/* exact pre-epilogue dots and sum |w x| of rows [row0, row0 + N) of one problem for one token */
static void ref_rows(const uint16_t *w, int64_t K, int64_t row0, int64_t N, const float *x, float *v, float *va) {
    nn_ref_gemv_bf16(w + row0 * K, x, N, K, v, va);
}

/* tokens checked against the f64 reference: all for small problems, else tile edges and a stride */
static int checked_token(int64_t t, int64_t T, int64_t work) {
    if (T * work <= (int64_t)1 << 30) return 1;
    return t % 37 == 0 || t % NN_GEMM_BM == 0 || t % NN_GEMM_BM == NN_GEMM_BM - 1 || t == T - 1;
}

/* batch problems over rows [row0, row0 + N) of random [rows, K] matrices; Y at ld N + 3 with a
 * sentinel border. */
static void case_gemm(const char *what,
                      int64_t rows,
                      int64_t K,
                      int64_t row0,
                      int64_t N,
                      int64_t T,
                      int round,
                      float softcap,
                      int batch,
                      int ksplit) {
    const int64_t ldx = K + 16, ldy = N + 3, cb = rows * K * 2, sb = 16;
    id<MTLBuffer> w = gt_buf(NULL, (size_t)(cb * batch)), s = gt_buf(NULL, (size_t)(sb * batch));
    for (int b = 0; b < batch; b++) {
        id<MTLBuffer> wt = gt_buf(NULL, (size_t)cb);
        fill_w(wt, rows, K);
        memcpy((uint8_t *)w.contents + b * cb, wt.contents, (size_t)cb);
    }
    float *x = gt_fill_act(batch * T * ldx, 1.0f);
    id<MTLBuffer> xb = gt_buf(x, (size_t)(batch * T * ldx) * 4);
    const int64_t ny = batch * (T + 1) * ldy;
    id<MTLBuffer> yb = gt_buf(NULL, (size_t)ny * 4);
    float *y = yb.contents;
    for (int64_t i = 0; i < ny; i++) y[i] = SENTINEL;
    nn_gemm_args a = {(int32_t)T,
                      (int32_t)N,
                      (int32_t)K,
                      (int32_t)row0,
                      (int32_t)ldx,
                      (int32_t)ldy,
                      (int32_t)(T * ldx),
                      (int32_t)((T + 1) * ldy),
                      (uint32_t)cb,
                      (uint32_t)sb,
                      softcap,
                      ksplit};
    gt_dispatch_t d = gt_begin(gemm_pipe(round, softcap > 0));
    encode_gemm(d.enc, w, s, xb, yb, a, batch);
    gt_run_encoded(d);

    float *got = malloc((size_t)(batch * T * N) * 4), *v = malloc((size_t)(batch * T * N) * 4);
    float *va = malloc((size_t)(batch * T * N) * 4);
    int64_t n = 0, clean = 1;
    for (int b = 0; b < batch; b++)
        for (int64_t t = 0; t < T; t++) {
            const float *yr = y + b * (T + 1) * ldy + t * ldy;
            for (int64_t i = N; i < ldy; i++) clean &= yr[i] == SENTINEL;
            if (!checked_token(t, T, N * K)) continue;
            ref_rows((const uint16_t *)w.contents + (size_t)b * cb / 2, K, row0, N, x + (b * T + t) * ldx, v + n,
                     va + n);
            memcpy(got + n, yr, (size_t)N * 4);
            n += N;
        }
    for (int b = 0; b < batch; b++)
        for (int64_t i = 0; i < ldy; i++) clean &= y[b * (T + 1) * ldy + T * ldy + i] == SENTINEL;
    char nm[192];
    snprintf(nm, sizeof nm, "gemm_bf16 %s T=%lld N=%lld K=%lld row0=%lld r=%d c=%g b=%d s=%d", what, (long long)T,
             (long long)N, (long long)K, (long long)row0, round, softcap, batch, ksplit);
    gt_check_dot(nm, got, v, va, n, round, softcap, GT_GEMM_TOL);
    snprintf(nm, sizeof nm, "gemm_bf16 %s writes only Y[0..T)[0..N), leaves the split counters zero", what);
    gt_expect(nm, clean && counters_clear());

    free(x);
    free(got);
    free(v);
    free(va);
}

static int suite(int mut) {
    gt_fails = 0;
    g_mut = mut;
    /* Inkling-2-Mini: the fused u_q projection [q | gate | wr | sink], k, wo */
    case_gemm("real fused", 6552, 2304, 0, 6552, 512, 1, 0, 1, 1);
    case_gemm("real fused gate rows", 6552, 2304, 3072, 3072, 64, 1, 0, 1, 1);
    case_gemm("real k f32", 1024, 2304, 0, 1024, 7, 0, 0, 1, 1);
    case_gemm("real fused f32", 6552, 2304, 0, 6552, 64, 0, 0, 1, 1);
    case_gemm("real wo", 2304, 3072, 0, 2304, 512, 1, 0, 1, 1);
    case_gemm("real wo T=1", 2304, 3072, 0, 2304, 1, 1, 0, 1, 1);
    /* tiny model: hidden 256, 6 heads x 32, 2 kv heads, d_rel 16 */
    const int64_t tt[] = {1, 7, 64, 512};
    for (int i = 0; i < 4; i++) case_gemm("tiny fused", 486, 256, 0, 486, tt[i], 1, 0, 1, 1);
    case_gemm("tiny unembed", 2003, 256, 0, 2003, 65, 1, 30.0f, 1, 1);
    case_gemm("tiny softcap f32", 2003, 256, 0, 2003, 7, 0, 30.0f, 1, 1);
    case_gemm("N=1 T=1", 7, 256, 3, 1, 1, 0, 0, 1, 1);
    /* message gates: down [64, 2D] for 3 gates in one launch, and the tiny model's K = R = 16 */
    case_gemm("real msg down x3", 64, 4608, 0, 64, 64, 1, 0, 3, 1);
    case_gemm("tiny msg out K=16", 256, 16, 0, 256, 33, 0, 0, 2, 1);
    /* split K: the router and the message-gate down projections as prefill runs them, splits of
     * unequal depth, and splits past the end of K */
    case_gemm("real router split", 128, 2304, 0, 128, 512, 0, 0, 1, 8);
    case_gemm("real msg down x3 split", 64, 4608, 0, 64, 512, 1, 0, 3, 8);
    case_gemm("uneven split", 75, 1056, 5, 70, 100, 1, 0, 2, 5);
    case_gemm("short split", 64, 160, 0, 64, 70, 0, 0, 1, 8);
    case_gemm("real unembed", 200058, 2304, 0, 200058, 2, 1, 30.0f, 1, 1);
    return gt_fails;
}

#define BENCH_RUNS 10

/* GPU time per launch, best of BENCH_RUNS command buffers after a warmup */
static void bench_gemm(const char *what, int64_t N, int64_t K, int64_t T) {
    const int64_t cb = N * K * 2, sb = 16;
    id<MTLBuffer> w = gt_buf(NULL, (size_t)cb), s = gt_buf(NULL, (size_t)sb);
    fill_w(w, N, K);
    float *x = gt_fill_act(T * K, 1.0f);
    id<MTLBuffer> xb = gt_buf(x, (size_t)(T * K) * 4), yb = gt_buf(NULL, (size_t)(T * N) * 4);
    nn_gemm_args a = {(int32_t)T, (int32_t)N, (int32_t)K, 0, (int32_t)K, (int32_t)N, 0, 0, 0, 0, 0, 0};
    id<MTLComputePipelineState> p = gemm_pipe(1, 0);
    double best = INFINITY;
    for (int it = -3; it < BENCH_RUNS; it++) {
        gt_dispatch_t d = gt_begin(p);
        encode_gemm(d.enc, w, s, xb, yb, a, 1);
        gt_run_encoded(d);
        if (it >= 0) best = fmin(best, d.cb.GPUEndTime - d.cb.GPUStartTime);
    }
    const double flop = 2.0 * (double)T * (double)N * (double)K;
    printf("bench gemm_bf16 %-10s T=%4lld N=%6lld K=%4lld  %8.1f us  %5.2f TFLOP/s  %6.1f GB/s weights\n",
           what, (long long)T, (long long)N, (long long)K, best * 1e6, flop / best / 1e12,
           (double)(cb + sb) / best / 1e9);
    free(x);
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    if (gt_bench) {
        bench_gemm("fused uq", 6552, 2304, 512);
        bench_gemm("k", 1024, 2304, 512);
        bench_gemm("wo", 2304, 3072, 512);
        bench_gemm("router", 128, 2304, 512);
        bench_gemm("msg down", 64, 4608, 512);
        bench_gemm("fused uq", 6552, 2304, 64);
        return 0;
    }
    const int muts[1] = {MUT_BF16};
    const char *const what[1] = {"gemm_bf16"};
    return gt_suites("t_gemm", suite, MUT_NONE, 1, muts, what);
}
