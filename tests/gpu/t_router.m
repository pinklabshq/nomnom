#include "gpu/gpu_test.h"
#include "ref/ref_quant.h"

/* real dims share the 8.0 route scale of §1.1; ties and the selection gap are checked separately */
typedef struct {
    int E, k;
    int64_t D;
    uint16_t *w;
    float *bias;
} router_t;

static router_t router_rand(int E, int64_t D, int k) {
    router_t r = {E, k, D, malloc((size_t)(E * D) * 2), malloc((size_t)E * 4)};
    gt_fill_bf16(r.w, E * D, 0.05f); /* z ~ N(0, 0.8): sigmoid spans most of (0, 1) */
    for (int e = 0; e < E; e++) r.bias[e] = 0.1f * gt_frand();
    return r;
}

static id<MTLComputePipelineState> router_pipe(void) {
    nn_fc_t fc[1] = {{NN_FC_Q_MUTATE, 1, gt_mutate}};
    return gt_pipeline("router", fc, 1);
}

static void encode_router(id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> w,
                          id<MTLBuffer> bias,
                          id<MTLBuffer> y,
                          NSUInteger yoff,
                          id<MTLBuffer> route,
                          nn_router_args a) {
    [enc setBuffer:w offset:0 atIndex:NN_ROUTER_BUF_W];
    [enc setBuffer:bias offset:0 atIndex:NN_ROUTER_BUF_BIAS];
    [enc setBuffer:y offset:yoff atIndex:NN_ROUTER_BUF_Y];
    [enc setBuffer:route offset:0 atIndex:NN_ROUTER_BUF_ROUTE];
    [enc setBytes:&a length:sizeof a atIndex:NN_ROUTER_BUF_ARGS];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(a.E + NN_ROUTER_ROWS_PER_TG - 1) / NN_ROUTER_ROWS_PER_TG, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(NN_ROUTER_TG, 1, 1)];
}

/* gap between the k-th and (k+1)-th biased score of the f64 reference: below the f32 error of
 * z, a different selection is not a kernel bug */
static double selection_gap(const router_t *r, const float *z) {
    double v[NN_ROUTER_MAX_E];
    for (int e = 0; e < r->E; e++) v[e] = 1.0 / (1.0 + exp(-(double)z[e])) + r->bias[e];
    double kth = INFINITY, next = -INFINITY;
    for (int e = 0; e < r->E; e++) {
        int rank = 0;
        for (int j = 0; j < r->E; j++) rank += v[j] > v[e] || (v[j] == v[e] && j < e);
        if (rank == r->k - 1) kth = v[e];
        if (rank == r->k) next = v[e];
    }
    return r->E > r->k ? kth - next : INFINITY;
}

/* n launches in one command buffer, each on its own y, and each on its own route buffer or (shared)
 * all on one, zeroed once as the executor allocates it. The cross-threadgroup counter must hand over
 * cleanly between back-to-back launches; with a shared buffer only the last launch's route is left. */
static void case_router(const char *what, router_t r, int n, int shared) {
    const nn_router_args a = {r.E, (int32_t)r.D, r.k, 8.0f};
    float *y = gt_fill_act(r.D * n, 1.0f);
    id<MTLBuffer> wb = gt_buf(r.w, (size_t)(r.E * r.D) * 2), bb = gt_buf(r.bias, (size_t)r.E * 4);
    id<MTLBuffer> yb = gt_buf(y, (size_t)(r.D * n) * 4);
    id<MTLBuffer> rb[64];
    gt_dispatch_t d = gt_begin(router_pipe());
    for (int i = 0; i < n; i++) {
        rb[i] = shared && i ? rb[0] : gt_buf(NULL, sizeof(nn_route));
        encode_router(d.enc, wb, bb, yb, (NSUInteger)(i * r.D) * 4, rb[i], a);
    }
    gt_run_encoded(d);

    int ids_ok = 1, near_ties = 0, done_ok = 1;
    float zw[NN_ROUTER_MAX_E], ww[NN_MOE_MAX_K];
    float *zg = malloc((size_t)(n * r.E) * 4), *zr = malloc((size_t)(n * r.E) * 4);
    float *wg = malloc((size_t)(n * r.k) * 4), *wr = malloc((size_t)(n * r.k) * 4);
    const int first = shared ? n - 1 : 0, m = n - first;
    for (int i = first; i < n; i++) {
        const nn_route *rt = rb[i].contents;
        const int o = i - first;
        int32_t ids[NN_MOE_MAX_K];
        nn_ref_router(r.w, r.bias, y + i * r.D, r.E, r.D, r.k, 8.0f, zw, ids, ww);
        memcpy(zg + o * r.E, rt->z, (size_t)r.E * 4);
        memcpy(zr + o * r.E, zw, (size_t)r.E * 4);
        memcpy(wg + o * r.k, rt->w, (size_t)r.k * 4);
        memcpy(wr + o * r.k, ww, (size_t)r.k * 4);
        done_ok &= rt->done == 0;
        if (selection_gap(&r, zw) < 1e-5) {
            near_ties++;
            continue;
        }
        for (int j = 0; j < r.k; j++) ids_ok &= rt->ids[j] == ids[j];
    }
    char nm[128];
    snprintf(nm, sizeof nm, "router %s E=%d D=%lld k=%d x%d: z", what, r.E, (long long)r.D, r.k, n);
    gt_check(nm, zg, zr, m * r.E, 2e-6);
    snprintf(nm, sizeof nm, "router %s: ids ascending = ref (%d near ties skipped)", what, near_ties);
    gt_expect(nm, ids_ok && near_ties < m);
    snprintf(nm, sizeof nm, "router %s: weights", what);
    gt_check(nm, wg, wr, m * r.k, 1e-6);
    snprintf(nm, sizeof nm, "router %s: counter left at zero", what);
    gt_expect(nm, done_ok);
    free(y);
    free(zg);
    free(zr);
    free(wg);
    free(wr);
}

/* rows lo < hi are identical with equal bias, tied for the k-th place behind k-1 clear winners:
 * the lower id must win (torch.topk leaves ties unspecified; nn_route documents lower id) */
static void case_tie(int E, int64_t D, int k, int lo, int hi) {
    router_t r = router_rand(E, D, k);
    for (int e = 0; e < E; e++) r.bias[e] = -2.0f;
    for (int e = 0, n = 0; e < E && n < k - 1; e++)
        if (e != lo && e != hi) r.bias[e] = 2.0f, n++;
    memcpy(r.w + hi * D, r.w + lo * D, (size_t)D * 2);
    r.bias[lo] = r.bias[hi] = 0.0f;
    const nn_router_args a = {r.E, (int32_t)r.D, r.k, 8.0f};
    float *y = gt_fill_act(D, 1.0f);
    id<MTLBuffer> rb = gt_buf(NULL, sizeof(nn_route));
    gt_dispatch_t d = gt_begin(router_pipe());
    encode_router(d.enc, gt_buf(r.w, (size_t)(E * D) * 2), gt_buf(r.bias, (size_t)E * 4), gt_buf(y, (size_t)D * 4), 0,
                  rb, a);
    gt_run_encoded(d);
    const nn_route *rt = rb.contents;
    int32_t ids[NN_MOE_MAX_K];
    float ww[NN_MOE_MAX_K];
    nn_ref_router(r.w, r.bias, y, E, D, k, 8.0f, NULL, ids, ww);
    int ok = rt->z[lo] == rt->z[hi], has_lo = 0, has_hi = 0;
    for (int j = 0; j < k; j++) {
        ok &= rt->ids[j] == ids[j];
        has_lo |= rt->ids[j] == lo;
        has_hi |= rt->ids[j] == hi;
    }
    char nm[128];
    snprintf(nm, sizeof nm, "router tie E=%d k=%d: experts %d = %d, lower id selected", E, k, lo, hi);
    gt_expect(nm, ok && has_lo && !has_hi);
    free(r.w);
    free(r.bias);
    free(y);
}

#define BENCH_RUNS 48
#define BENCH_FOOTPRINT (128ull << 20)

/* GPU time per visit, best of 15 command buffers of BENCH_RUNS visits (other GPU work on the
 * machine only adds time). A visit is the
 * router alone, or (filler) a 2304 x 3072 bf16 gemv before it: between large kernels the GPU keeps
 * its clocks up as in a decode step, which back-to-back tiny launches do not. Router weights rotate
 * over copies so launches miss the system-level cache. */
static double bench_visits(id<MTLComputePipelineState> p,
                           NSArray<id<MTLBuffer>> *w,
                           id<MTLBuffer> bb,
                           id<MTLBuffer> yb,
                           id<MTLBuffer> rb,
                           nn_router_args a,
                           int router,
                           int filler) {
    id<MTLComputePipelineState> gp = gt_pipeline("gemv_bf16", NULL, 0);
    id<MTLBuffer> gw = gt_buf(NULL, 2304ull * 3072 * 2), gx = gt_buf(NULL, 3072 * 4), gy = gt_buf(NULL, 2304 * 4);
    const nn_gemv_args ga = {2304, 3072, 0, 0};
    double best = INFINITY;
    for (int it = -1, c = 0; it < 15; it++) {
        gt_dispatch_t d = gt_begin(p);
        for (int i = 0; i < BENCH_RUNS; i++, c = (c + 1) % (int)w.count) {
            if (filler) {
                [d.enc setComputePipelineState:gp];
                [d.enc setBuffer:gw offset:0 atIndex:NN_GEMV_BUF_W];
                [d.enc setBuffer:gx offset:0 atIndex:NN_GEMV_BUF_X];
                [d.enc setBuffer:gy offset:0 atIndex:NN_GEMV_BUF_Y];
                [d.enc setBytes:&ga length:sizeof ga atIndex:NN_GEMV_BUF_ARGS];
                [d.enc dispatchThreadgroups:MTLSizeMake(2304 / NN_GEMV_ROWS_PER_TG, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(NN_GEMV_TG, 1, 1)];
                [d.enc setComputePipelineState:p];
            }
            if (router) encode_router(d.enc, w[c], bb, yb, 0, rb, a);
        }
        gt_run_encoded(d);
        if (it >= 0) best = fmin(best, (d.cb.GPUEndTime - d.cb.GPUStartTime) / BENCH_RUNS);
    }
    return best;
}

static void bench_router(void) {
    router_t r = router_rand(128, 2304, 8);
    const size_t wbytes = (size_t)(r.E * r.D) * 2;
    NSMutableArray<id<MTLBuffer>> *w = [NSMutableArray array];
    for (size_t c = 0; c < BENCH_FOOTPRINT / wbytes; c++) [w addObject:gt_buf(r.w, wbytes)];
    float *y = gt_fill_act(r.D, 1.0f);
    id<MTLBuffer> yb = gt_buf(y, (size_t)r.D * 4), bb = gt_buf(r.bias, (size_t)r.E * 4);
    id<MTLBuffer> rb = gt_buf(NULL, sizeof(nn_route));
    const nn_router_args a = {r.E, (int32_t)r.D, r.k, 8.0f};
    id<MTLComputePipelineState> p = router_pipe();
    const double alone = bench_visits(p, w, bb, yb, rb, a, 1, 0);
    const double filler = bench_visits(p, w, bb, yb, rb, a, 0, 1), both = bench_visits(p, w, bb, yb, rb, a, 1, 1);
    printf("bench router 128 x 2304  %5.2f MB  alone %6.2f us   between gemvs %6.2f us (%.1f GB/s)\n", wbytes / 1e6,
           alone * 1e6, (both - filler) * 1e6, (double)wbytes / (both - filler) / 1e9);
    free(y);
    free(r.w);
    free(r.bias);
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    if (gt_bench) {
        bench_router();
        return 0;
    }
    router_t real = router_rand(128, 2304, 8), tiny = router_rand(16, 256, 4);
    case_router("real", real, 48, 0);
    case_router("real shared", real, 48, 1);
    case_router("tiny", tiny, 48, 0);
    case_router("tiny shared", tiny, 48, 1);
    case_router("E=40 k=8", router_rand(40, 512, 8), 4, 0);
    case_tie(128, 2304, 8, 20, 90);
    case_tie(16, 256, 4, 3, 4);
    return gt_finish("t_router");
}
