/* ubench: gemv_q4 <N> <K> [f32|f16|silu]   and   gemv_q4_nb <N> <K> <B>
 * Weights are quantized once and copied into as many distinct buffers as fit
 * in ~800 MB; calls rotate through the copies so the SLC never serves repeats. */
#include "gpu_test.h"
#include "ubench/ubench.h"

#define UB_BUDGET_BYTES (800ull << 20)
#define UB_MAX_COPIES 28
#define UB_WARMUP_MIN 8
#define UB_WARMUP_MAX 20000
#define UB_WARMUP_SEC 0.1

typedef struct {
    int ncopies;
    id<MTLBuffer> A[UB_MAX_COPIES], B[UB_MAX_COPIES];
    size_t a_bytes, b_bytes;
} ub_weights_t;

static void ub_make_weights(int64_t N, int64_t K, ub_weights_t *w) {
    float *f = gt_fill(N * K);
    w->a_bytes = nn_quant_region_a_bytes(4, N, K);
    w->b_bytes = nn_quant_region_b_bytes(N, K);
    void *ra = malloc(w->a_bytes), *rb = malloc(w->b_bytes);
    if (nn_quant_affine(f, N, K, 4, ra, rb) != 0) { fprintf(stderr, "quant failed\n"); exit(1); }
    free(f);
    int n = (int)(UB_BUDGET_BYTES / (w->a_bytes + w->b_bytes));
    w->ncopies = n < 1 ? 1 : n > UB_MAX_COPIES ? UB_MAX_COPIES : n;
    for (int i = 0; i < w->ncopies; i++) { w->A[i] = gt_buf(ra, w->a_bytes); w->B[i] = gt_buf(rb, w->b_bytes); }
    free(ra); free(rb);
}

static void ub_make_weights_q8(int64_t N, int64_t K, ub_weights_t *w) {
    float *f = gt_fill(N * K);
    w->a_bytes = nn_quant_region_a_bytes(8, N, K);
    w->b_bytes = nn_quant_region_b_bytes(N, K);
    void *ra = malloc(w->a_bytes), *rb = malloc(w->b_bytes);
    if (nn_quant_affine(f, N, K, 8, ra, rb) != 0) { fprintf(stderr, "quant failed\n"); exit(1); }
    free(f);
    int n = (int)(UB_BUDGET_BYTES / (w->a_bytes + w->b_bytes));
    w->ncopies = n < 1 ? 1 : n > UB_MAX_COPIES ? UB_MAX_COPIES : n;
    for (int i = 0; i < w->ncopies; i++) { w->A[i] = gt_buf(ra, w->a_bytes); w->B[i] = gt_buf(rb, w->b_bytes); }
    free(ra); free(rb);
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

typedef struct {
    id<MTLComputePipelineState> p;
    const ub_weights_t *w;
    id<MTLBuffer> x, bias, y;
    nn_gemv_args args;
    NSUInteger tgs;
} ub_call_t;

static id<MTLCommandBuffer> ub_commit(const ub_call_t *c, int i) {
    int k = i % c->w->ncopies;
    gt_dispatch_t d = gt_begin(c->p);
    [d.enc setBuffer:c->w->A[k] offset:0 atIndex:0];
    [d.enc setBuffer:c->w->B[k] offset:0 atIndex:1];
    [d.enc setBuffer:c->x offset:0 atIndex:2];
    [d.enc setBuffer:c->bias offset:0 atIndex:3];
    [d.enc setBuffer:c->y offset:0 atIndex:4];
    [d.enc setBytes:&c->args length:sizeof c->args atIndex:5];
    [d.enc dispatchThreadgroups:MTLSizeMake(c->tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(NN_GEMV_TG, 1, 1)];
    [d.enc endEncoding];
    [d.cb commit];
    return d.cb;
}

static double ub_gpu_time(id<MTLCommandBuffer> cb) {
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String);
        exit(1);
    }
    return cb.GPUEndTime - cb.GPUStartTime;
}

/* One dispatch per command buffer, committed back to back. Warm-up runs until
 * UB_WARMUP_SEC of GPU time has accumulated so the clock is at its working level
 * (as during decode) before the timed calls; each call is timed by its own
 * GPU start/end stamps and the median is reported. */
static double ub_time(id<MTLComputePipelineState> p, const ub_weights_t *w, id<MTLBuffer> x, id<MTLBuffer> bias,
                      id<MTLBuffer> y, nn_gemv_args args, NSUInteger tgs, int reps) {
    ub_call_t c = { p, w, x, bias, y, args, tgs };
    NSMutableArray<id<MTLCommandBuffer>> *warmcbs = [NSMutableArray array];
    double warm = 0;
    int n = 0, done = 0;
    while (n < UB_WARMUP_MAX && (n < UB_WARMUP_MIN || warm < UB_WARMUP_SEC)) {
        [warmcbs addObject:ub_commit(&c, n++)];
        while (done < n && warmcbs[(NSUInteger)done].status == MTLCommandBufferStatusCompleted)
            warm += ub_gpu_time(warmcbs[(NSUInteger)done++]);
    }
    NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:(NSUInteger)reps];
    for (int i = 0; i < reps; i++) [cbs addObject:ub_commit(&c, n + i)];
    [cbs.lastObject waitUntilCompleted];
    double *t = malloc((size_t)reps * sizeof *t);
    for (int i = 0; i < reps; i++) t[i] = ub_gpu_time(cbs[(NSUInteger)i]);
    qsort(t, (size_t)reps, sizeof *t, cmp_double);
    double med = t[reps / 2];
    free(t);
    return med;
}

static int ub_gemv_q4(int argc, char **argv, int reps, nn_ub_result_t *out) {
    if (argc < 2 || argc > 3) return -1;
    int64_t N = atoll(argv[0]), K = atoll(argv[1]);
    int epi = NN_EPI_STORE_F32;
    if (argc == 3) {
        if (strcmp(argv[2], "f16") == 0) epi = NN_EPI_STORE_F16;
        else if (strcmp(argv[2], "silu") == 0) epi = NN_EPI_SILU_MUL;
        else if (strcmp(argv[2], "f32") != 0) return -1;
    }
    if (N < 1 || K < 64 || K % 64 || (epi == NN_EPI_SILU_MUL && N % 128)) return -1;
    if (!gt_gpu) gt_init();

    ub_weights_t w;
    ub_make_weights(N, K, &w);
    uint16_t *xh = gt_fill_f16(K, NULL);
    id<MTLBuffer> x = gt_buf(xh, (size_t)K * 2), bias = gt_buf(NULL, 16);
    id<MTLBuffer> y = gt_buf(NULL, (size_t)N * 4);
    free(xh);
    int64_t nout = epi == NN_EPI_SILU_MUL ? N / 2 : N;
    int per_tg = epi == NN_EPI_SILU_MUL ? NN_GEMV_MUL_OUT_PER_TG : NN_GEMV_ROWS_PER_TG;
    nn_fc_t fcs[2] = { { NN_FC_GEMV_BIAS, 1, 0 }, { NN_FC_GEMV_EPI, 0, epi } };
    nn_gemv_args args = { (int32_t)N, (int32_t)K, 1, (int32_t)K, (int32_t)nout };
    double sec = ub_time(gt_pipeline("gemv_q4", fcs, 2), &w, x, bias, y, args,
                         (NSUInteger)((nout + per_tg - 1) / per_tg), reps);
    out->bytes = (double)(w.a_bytes + w.b_bytes) + (double)K * 2;
    out->us_per_call = sec * 1e6;
    out->gbps = out->bytes / sec * 1e-9;
    return 0;
}

static int ub_gemv_q4_nb(int argc, char **argv, int reps, nn_ub_result_t *out) {
    if (argc != 3) return -1;
    int64_t N = atoll(argv[0]), K = atoll(argv[1]);
    int B = atoi(argv[2]);
    if (N < 1 || K < 64 || K % 64 || B < 1 || B > 8) return -1;
    if (!gt_gpu) gt_init();

    ub_weights_t w;
    ub_make_weights(N, K, &w);
    uint16_t *xh = gt_fill_f16(K * B, NULL);
    id<MTLBuffer> x = gt_buf(xh, (size_t)(K * B) * 2), bias = gt_buf(NULL, 16);
    id<MTLBuffer> y = gt_buf(NULL, (size_t)(N * B) * 4);
    free(xh);
    nn_fc_t fcs[2] = { { NN_FC_GEMV_BIAS, 1, 0 }, { NN_FC_GEMV_EPI, 0, NN_EPI_STORE_F32 } };
    nn_gemv_args args = { (int32_t)N, (int32_t)K, B, (int32_t)K, (int32_t)N };
    double sec = ub_time(gt_pipeline("gemv_q4_nb", fcs, 2), &w, x, bias, y, args,
                         (NSUInteger)((N + NN_GEMV_ROWS_PER_TG - 1) / NN_GEMV_ROWS_PER_TG), reps);
    out->bytes = (double)(w.a_bytes + w.b_bytes) + (double)K * B * 2;
    out->us_per_call = sec * 1e6;
    out->gbps = out->bytes / sec * 1e-9;
    return 0;
}

static int ub_gemv_q8(int argc, char **argv, int reps, nn_ub_result_t *out) {
    if (argc != 2) return -1;
    int64_t N = atoll(argv[0]), K = atoll(argv[1]);
    if (N < 1 || K < 64 || K % 64) return -1;
    if (!gt_gpu) gt_init();
    ub_weights_t w;
    ub_make_weights_q8(N, K, &w);
    uint16_t *xh = gt_fill_f16(K, NULL);
    id<MTLBuffer> x = gt_buf(xh, (size_t)K * 2), bias = gt_buf(NULL, 16);
    id<MTLBuffer> y = gt_buf(NULL, (size_t)N * 4);
    free(xh);
    nn_fc_t fcs[2] = { { NN_FC_GEMV_Q8_BIAS, 1, 0 }, { NN_FC_GEMV_Q8_EPI, 0, NN_EPI_STORE_F32 } };
    nn_gemv_args args = { (int32_t)N, (int32_t)K, 1, (int32_t)K, (int32_t)N };
    double sec = ub_time(gt_pipeline("gemv_q8", fcs, 2), &w, x, bias, y, args,
                         (NSUInteger)((N + NN_GEMV_ROWS_PER_TG - 1) / NN_GEMV_ROWS_PER_TG), reps);
    out->bytes = (double)(w.a_bytes + w.b_bytes) + (double)K * 2;
    out->us_per_call = sec * 1e6;
    out->gbps = out->bytes / sec * 1e-9;
    return 0;
}

NN_UBENCH("gemv_q4", "<N> <K> [f32|f16|silu]", ub_gemv_q4)
NN_UBENCH("gemv_q4_nb", "<N> <K> <B>", ub_gemv_q4_nb)
NN_UBENCH("gemv_q8", "<N> <K>", ub_gemv_q8)
