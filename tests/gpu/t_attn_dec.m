#include "gpu/gpu_test.h"
#include "gpu/kv_layout.h"
#include "ref/ref_attn.h"

enum { MUT_NONE, MUT_QK, MUT_PV, MUT_OUT };

typedef struct {
    int H, G, d, X;
    int32_t window;
    int64_t rows;
    id<MTLComputePipelineState> qk, pv, out;
    id<MTLBuffer> q, lrel, sink, gate, logits, stats, part, o;
} attn_t;

static attn_t attn_new(int H, int G, int d, int X, int32_t window, int64_t max_ctx, int mut) {
    attn_t A = { .H = H, .G = G, .d = d, .X = X, .window = window, .rows = nn_kv_rows(window, max_ctx) };
    nn_fc_t f0[1] = { { NN_FC_ATTN_QK_MUTATE, 1, mut == MUT_QK } };
    nn_fc_t f1[1] = { { NN_FC_ATTN_PV_MUTATE, 1, mut == MUT_PV } };
    nn_fc_t f2[1] = { { NN_FC_ATTN_OUT_MUTATE, 1, mut == MUT_OUT } };
    A.qk = gt_pipeline("attn_dec_qk", f0, 1);
    A.pv = gt_pipeline("attn_dec_pv", f1, 1);
    A.out = gt_pipeline("attn_dec_out", f2, 1);
    A.q = gt_buf(NULL, (size_t)H * d * 4);
    A.lrel = gt_buf(NULL, (size_t)H * X * 4);
    A.sink = gt_buf(NULL, (size_t)H * 4);
    A.gate = gt_buf(NULL, (size_t)H * d * 4);
    A.logits = gt_buf(NULL, nn_attn_logits_bytes(H, A.rows));
    A.stats = gt_buf(NULL, nn_attn_stats_bytes(H));
    A.part = gt_buf(NULL, nn_attn_part_bytes(H, d));
    A.o = gt_buf(NULL, (size_t)H * d * 4);
    return A;
}

static nn_attn_args attn_args(const attn_t *A, int32_t t) {
    const int32_t n = t - nn_attn_first_key(t, A->window) + 1;
    nn_attn_args a = { A->H, A->G, A->d, A->X, t, A->window, (int32_t)A->rows, 0, 0, (float)(1.0 / sqrt(A->d)) };
    nn_attn_split(n, &a.chunk, &a.nsplit);
    return a;
}

enum { ST_QK = 1, ST_PV = 2, ST_OUT = 4, ST_ALL = 7 };

static void encode_attn(id<MTLComputeCommandEncoder> enc, const attn_t *A, id<MTLBuffer> kv, nn_attn_args a,
                        int stages) {
    const size_t half = nn_kv_half_bytes(A->G, A->d, A->rows);
    [enc setBuffer:A->q offset:0 atIndex:NN_ATTN_BUF_Q];
    [enc setBuffer:kv offset:0 atIndex:NN_ATTN_BUF_K];
    [enc setBuffer:kv offset:half atIndex:NN_ATTN_BUF_V];
    [enc setBuffer:A->lrel offset:0 atIndex:NN_ATTN_BUF_LREL];
    [enc setBuffer:A->sink offset:0 atIndex:NN_ATTN_BUF_SINK];
    [enc setBuffer:A->gate offset:0 atIndex:NN_ATTN_BUF_GATE];
    [enc setBuffer:A->logits offset:0 atIndex:NN_ATTN_BUF_LOGITS];
    [enc setBuffer:A->stats offset:0 atIndex:NN_ATTN_BUF_STATS];
    [enc setBuffer:A->part offset:0 atIndex:NN_ATTN_BUF_PART];
    [enc setBuffer:A->o offset:0 atIndex:NN_ATTN_BUF_OUT];
    [enc setBytes:&a length:sizeof a atIndex:NN_ATTN_BUF_ARGS];
    const MTLSize grid = MTLSizeMake((NSUInteger)a.nsplit, (NSUInteger)A->G, 1);
    if (stages & ST_QK) {
        [enc setComputePipelineState:A->qk];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(NN_ATTN_TG, 1, 1)];
    }
    if (stages & ST_PV) {
        [enc setComputePipelineState:A->pv];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(NN_ATTN_TG, 1, 1)];
    }
    if (stages & ST_OUT) {
        [enc setComputePipelineState:A->out];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)A->H, 1, 1)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)A->d, 1, 1)];
    }
}

/* Random q (norm ~ theta_qk, as after the clip), unit-RMS values, bias, sink and gate. Rows outside
 * the key window are NaN, so a read past the window poisons the output. */
static id<MTLBuffer> attn_fill(attn_t *A, int32_t t) {
    const int H = A->H, G = A->G, d = A->d;
    const float qs = 22.0f / sqrtf((float)d / 3.0f), ks = 12.0f / sqrtf((float)d / 3.0f);
    float *q = A->q.contents, *lrel = A->lrel.contents, *sink = A->sink.contents, *gate = A->gate.contents;
    for (int i = 0; i < H * d; i++) q[i] = nn_ref_bf16_round(gt_frand() * qs);
    for (int i = 0; i < H * A->X; i++) lrel[i] = nn_ref_bf16_round(gt_frand() * 2.0f);
    for (int h = 0; h < H; h++) sink[h] = nn_ref_bf16_round(2.0f + 4.0f * gt_frand());
    for (int i = 0; i < H * d; i++) gate[i] = nn_ref_bf16_round(gt_frand() * 4.0f);
    const size_t half = nn_kv_half_bytes(G, d, A->rows);
    id<MTLBuffer> kv = gt_buf(NULL, 2 * half);
    uint16_t *c = kv.contents;
    for (int y = 0; y < 2; y++)
        for (int g = 0; g < G; g++)
            for (int64_t r = 0; r < A->rows; r++) {
                const int live = r <= t || (A->window && t >= A->window);
                uint16_t *row = c + y * half / 2 + nn_kv_row_offset(g, r, d, A->rows) / 2;
                for (int i = 0; i < d; i++)
                    row[i] = live ? nn_ref_f32_to_bf16(gt_frand() * (y ? 1.7f : ks)) : 0x7fc0;
            }
    return kv;
}

static double bf16_step(double v) { return v == 0 ? 0 : ldexp(1.0, ilogb(v) - 7); }

/* Logits are bf16(bf16(bf16(q . k) * scale) + bias). An f32-vs-f64 dot that lands on the other side
 * of the first rounding moves the pre-bias term by up to two of its bf16 steps; adding the bias can
 * shrink the result, so that is several steps of the final logit. A dot that cancels to near zero
 * carries an absolute f32 error instead, LOGIT_ABS (1e-5 logits, a 1e-5 relative change of p).
 * Each logit must be within 2 steps of pre + 1 step of itself + LOGIT_ABS, and at most max_frac
 * may differ. */
#define LOGIT_ABS 1e-5
static void check_logits(const char *name, const float *got, const float *want, const float *pre, int64_t n,
                         double max_frac) {
    int64_t diff = 0, bad = 0, unrounded = 0, ulps = 0;
    double worst = 0;
    for (int64_t i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, &got[i], 4);
        if (u & 0xffff) unrounded++;
        const double e = fabs((double)got[i] - (double)want[i]);
        if (got[i] != want[i]) diff++;
        if (!(e <= 2 * bf16_step(pre[i]) + bf16_step(want[i]) + LOGIT_ABS)) bad++;
        if (e > worst || e != e) worst = e != e ? INFINITY : e;
        const int64_t s = gt_bf16_ulps(got[i], want[i]);
        if (s > ulps) ulps = s;
    }
    const int ok = bad == 0 && unrounded == 0 && (double)diff <= max_frac * (double)n;
    printf("%-44s %s  max_abs_err=%.3e max_ulps=%lld differ=%lld/%lld bad=%lld\n", name, ok ? "ok  " : "FAIL", worst,
           (long long)ulps, (long long)diff, (long long)n, (long long)bad);
    if (!ok) gt_fails++;
}

/* As gt_check_bf16 (bf16-valued, <= 1 bf16 step, at most max_frac differ), except that elements
 * within abs_frac * max|want| of want pass at any step count. The softmax denominator is an f32
 * sum here and f64 in the reference, so a p can round to the neighbouring bf16 value: that moves
 * o by one bf16 step of p_s * v_s, which is several steps of an o that cancels toward zero and,
 * at short contexts, shifts all d dims of the head at once. */
static void check_out(const char *name, const float *got, const float *want, int64_t n, double max_frac,
                      double abs_frac) {
    double scale = 1e-30, worst = 0;
    int64_t diff = 0, bad = 0, unrounded = 0, ulps = 0;
    for (int64_t i = 0; i < n; i++)
        if (fabs((double)want[i]) > scale) scale = fabs((double)want[i]);
    for (int64_t i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, &got[i], 4);
        if (u & 0xffff) unrounded++;
        const double e = fabs((double)got[i] - (double)want[i]);
        const int64_t s = gt_bf16_ulps(got[i], want[i]);
        if (got[i] != want[i]) diff++;
        if (!(s <= 1 || e <= abs_frac * scale)) bad++;
        if (e > worst || e != e) worst = e != e ? INFINITY : e;
        if (s > ulps) ulps = s;
    }
    const int ok = bad == 0 && unrounded == 0 && (double)diff <= max_frac * (double)n;
    printf("%-44s %s  max_abs_err=%.3e (rel %.3e) max_ulps=%lld differ=%lld/%lld bad=%lld\n", name, ok ? "ok  " : "FAIL",
           worst, worst / scale, (long long)ulps, (long long)diff, (long long)n, (long long)bad);
    if (!ok) gt_fails++;
}

static void case_attn(const char *what, int H, int G, int d, int X, int32_t window, int64_t max_ctx, int32_t t,
                      int mut) {
    attn_t A = attn_new(H, G, d, X, window, max_ctx, mut);
    id<MTLBuffer> kv = attn_fill(&A, t);
    nn_attn_args a = attn_args(&A, t);
    gt_dispatch_t dp = gt_begin(A.qk);
    encode_attn(dp.enc, &A, kv, a, ST_ALL);
    gt_run_encoded(dp);

    const int32_t n = t - nn_attn_first_key(t, window) + 1;
    const size_t half = nn_kv_half_bytes(G, d, A.rows);
    const uint16_t *kc = kv.contents, *vc = kc + half / 2, *glb = A.logits.contents;
    float *want_l = malloc((size_t)H * n * 4), *got_l = malloc((size_t)H * n * 4), *want = malloc((size_t)H * d * 4);
    float *pre = malloc((size_t)H * n * 4);
    nn_ref_attn_logits(A.q.contents, kc, A.lrel.contents, H, G, d, X, t, window, A.rows, a.scale, want_l, pre);
    for (int64_t i = 0; i < (int64_t)H * n; i++) got_l[i] = gt_bf16_to_f32(glb[i]);
    /* the output stage takes the GPU's logits, so a logit rounding flip (allowed above) cannot leak
     * into the output check */
    nn_ref_attn_out(got_l, vc, A.sink.contents, A.gate.contents, H, G, d, t, window, A.rows, want);
    char nm[128];
    snprintf(nm, sizeof nm, "attn_dec_qk %s t=%d n=%d splits=%d", what, t, n, a.nsplit);
    check_logits(nm, got_l, want_l, pre, (int64_t)H * n, 0.001);
    snprintf(nm, sizeof nm, "attn_dec_pv+out %s t=%d", what, t);
    check_out(nm, A.o.contents, want, (int64_t)H * d, 0.05, 1.0 / 256);
    free(want_l); free(got_l); free(want); free(pre);
}

static int suite(int mut) {
    gt_fails = 0;
    /* Inkling-2-Mini: H 24, G 8, d 128, W = X = 1024 */
    const int32_t lt[] = { 0, 1, 500, 1022, 1023, 1024, 2000, 5000 };
    for (size_t i = 0; i < sizeof lt / sizeof lt[0]; i++) case_attn("real local", 24, 8, 128, 1024, 1024, 0, lt[i], mut);
    const int32_t gtt[] = { 0, 1, 1023, 1024, 1500, 5000, 9000 };
    for (size_t i = 0; i < sizeof gtt / sizeof gtt[0]; i++)
        case_attn("real global", 24, 8, 128, 1024, 0, 9001, gtt[i], mut);
    /* tiny: H 6, G 2, d 32, W = X = 8 */
    for (int32_t t = 0; t <= 20; t += t < 10 ? 1 : 10) case_attn("tiny local", 6, 2, 32, 8, 8, 0, t, mut);
    for (int32_t t = 0; t <= 300; t += t < 10 ? 1 : 290) case_attn("tiny global", 6, 2, 32, 8, 0, 301, t, mut);
    return gt_fails;
}

static int cmp_double(const void *x, const void *y) {
    const double u = *(const double *)x, v = *(const double *)y;
    return u < v ? -1 : u > v;
}

#define BENCH_RUNS 20
#define BENCH_WARM_S 0.2
#define BENCH_FOOTPRINT (512ull << 20)

/* KV regions rotate over enough copies that consecutive runs miss the system-level cache, as a
 * decode step does: its 48 visits each read their own region. */
static void bench_attn(const char *what, int32_t window, int32_t t) {
    attn_t A = attn_new(24, 8, 128, 1024, window, (int64_t)t + 1, MUT_NONE);
    const size_t vb = nn_kv_visit_bytes(8, 128, A.rows);
    int copies = (int)((BENCH_FOOTPRINT + vb - 1) / vb);
    if (copies > 64) copies = 64;
    id<MTLBuffer> kv[64];
    kv[0] = attn_fill(&A, t);
    for (int c = 1; c < copies; c++) kv[c] = gt_buf(kv[0].contents, vb);
    nn_attn_args a = attn_args(&A, t);
    for (double busy = 0; busy < BENCH_WARM_S;) {
        gt_dispatch_t dp = gt_begin(A.qk);
        for (int i = 0; i < 16; i++) encode_attn(dp.enc, &A, kv[i % copies], a, ST_ALL);
        gt_run_encoded(dp);
        busy += dp.cb.GPUEndTime - dp.cb.GPUStartTime;
    }
    id<MTLCommandBuffer> cbs[BENCH_RUNS];
    for (int i = 0; i < BENCH_RUNS; i++) {
        gt_dispatch_t dp = gt_begin(A.qk);
        encode_attn(dp.enc, &A, kv[i % copies], a, ST_ALL);
        [dp.enc endEncoding];
        [dp.cb commit];
        cbs[i] = dp.cb;
    }
    double tm[BENCH_RUNS];
    for (int i = 0; i < BENCH_RUNS; i++) {
        [cbs[i] waitUntilCompleted];
        if (cbs[i].status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "bench: GPU error\n"); exit(1); }
        tm[i] = cbs[i].GPUEndTime - cbs[i].GPUStartTime;
    }
    qsort(tm, BENCH_RUNS, sizeof tm[0], cmp_double);
    const double med = (tm[BENCH_RUNS / 2 - 1] + tm[BENCH_RUNS / 2]) / 2;
    /* the same work, BENCH_RUNS calls in one command buffer; then each stage alone */
    double batched[4];
    const int stage[4] = { ST_ALL, ST_QK, ST_PV, ST_OUT };
    for (int s = 0; s < 4; s++) {
        gt_dispatch_t dp = gt_begin(A.qk);
        for (int i = 0; i < BENCH_RUNS; i++) encode_attn(dp.enc, &A, kv[i % copies], a, stage[s]);
        gt_run_encoded(dp);
        batched[s] = (dp.cb.GPUEndTime - dp.cb.GPUStartTime) / BENCH_RUNS;
    }

    const int32_t n = t - nn_attn_first_key(t, window) + 1;
    const double bytes = (double)n * 8 * 128 * 2 * 2;
    printf("bench attn_dec %-6s t=%6d keys=%6d splits=%3d  KV %6.1f MB  median %7.1f us %6.1f GB/s   batched %7.1f us "
           "%6.1f GB/s  (qk %.1f pv %.1f out %.1f us)\n",
           what, t, n, a.nsplit, bytes / 1e6, med * 1e6, bytes / med / 1e9, batched[0] * 1e6, bytes / batched[0] / 1e9,
           batched[1] * 1e6, batched[2] * 1e6, batched[3] * 1e6);
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    if (gt_bench) {
        bench_attn("local", 1024, 2000);
        bench_attn("global", 0, 2000);
        bench_attn("global", 0, 8000);
        bench_attn("global", 0, 32000);
        return 0;
    }
    if (!gt_mutate) {
        suite(MUT_NONE);
        return gt_finish("t_attn_dec");
    }
    const int qk = suite(MUT_QK), pv = suite(MUT_PV), out = suite(MUT_OUT);
    printf("t_attn_dec --mutate: attn_dec_qk %s, attn_dec_pv %s, attn_dec_out %s\n", qk ? "killed" : "SURVIVED",
           pv ? "killed" : "SURVIVED", out ? "killed" : "SURVIVED");
    return qk && pv && out ? 1 : 0;
}
