#include "gpu/gpu_test.h"
#include "ref/ref_quant.h"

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

/* n launches in one command buffer, each on its own y, and each on its own route buffer or (shared)
 * all on one, zeroed once as the executor allocates it. The cross-threadgroup counter must hand over
 * cleanly between back-to-back launches; with a shared buffer only the last launch's route is left. */
static void case_router(const char *what, router_t r, int n, int shared) {
    const nn_router_args a = {.E = r.E, .D = (int32_t)r.D, .k = r.k, .route_scale = 8.0f};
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
        if (nn_ref_route_gap(zw, r.bias, r.E, r.k) < 1e-5) {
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

/* C copy of route_keep (kernels/moe.h) in f32 with the kernel's order of operations: tot in slot
 * order, ranks by the largest remaining weight (ties: lower slot), wn the precise division. *ambiguous
 * is set when a rank tie or a decision sits within f32 noise of its threshold, where the reference's
 * f64-to-f32 weights can order or cut differently from the kernel's own wsel. */
static uint32_t ref_keep(const float *w, int k, int keep_k, float min_rel, float min_abs, float mass, int *ambiguous) {
    float tot = 0;
    for (int j = 0; j < k; j++) tot += w[j];
    int amb = 0;
    for (int p = 0; p < k; p++)
        for (int q = p + 1; q < k; q++) {
            const float s = fmaxf(fabsf(w[p]), fabsf(w[q]));
            amb |= fabsf(w[p] - w[q]) <= 1e-6f * s;
        }
    uint32_t kept = 0;
    float have = 0, top = 0;
    for (int r = 0; r < k; r++) {
        int b = -1;
        for (int j = 0; j < k; j++)
            if (!(kept >> j & 1u) && !(b >= 0 && w[j] <= w[b])) b = j;
        const float wn = w[b] / tot;
        if (r == 0) top = wn;
        else {
            if (min_rel > 0) amb |= fabsf(wn - min_rel * top) <= 1e-6f * (min_rel * top);
            if (min_abs > 0) amb |= fabsf(wn - min_abs) <= 1e-6f * min_abs;
            if (mass > 0) amb |= fabsf(have - mass) <= 1e-6f * mass;
            if ((keep_k > 0 && r >= keep_k) || wn < min_rel * top || wn < min_abs || (mass > 0 && have >= mass)) break;
        }
        kept |= 1u << b;
        have += wn;
    }
    *ambiguous = amb;
    return kept;
}

/* NN_FC_ROUTE_PRUNE: the reference route is the unpruned nn_ref_router selection with the keep rule
 * applied to its f32 weights; dropped slots read -1 / 0, kept weights are scaled by tot / kept_total
 * when renorm. Tokens whose keep set can flip between the reference's and the kernel's weight
 * rounding are skipped (near k-th ties, rank or threshold ties). */
static void
case_prune(const char *what, router_t r, int n, int keep_k, float min_rel, float min_abs, float mass, int renorm) {
    const nn_router_args a = {.E = r.E,
                              .D = (int32_t)r.D,
                              .k = r.k,
                              .route_scale = 8.0f,
                              .keep_k = keep_k,
                              .min_rel = min_rel,
                              .min_abs = min_abs,
                              .mass = mass,
                              .renorm = renorm};
    float *y = gt_fill_act(r.D * n, 1.0f);
    id<MTLBuffer> wb = gt_buf(r.w, (size_t)(r.E * r.D) * 2), bb = gt_buf(r.bias, (size_t)r.E * 4);
    id<MTLBuffer> yb = gt_buf(y, (size_t)(r.D * n) * 4);
    id<MTLBuffer> rb[64];
    nn_fc_t fc[2] = {{NN_FC_Q_MUTATE, 1, gt_mutate}, {NN_FC_ROUTE_PRUNE, 1, 1}};
    gt_dispatch_t d = gt_begin(gt_pipeline("router", fc, 2));
    for (int i = 0; i < n; i++) {
        rb[i] = gt_buf(NULL, sizeof(nn_route));
        encode_router(d.enc, wb, bb, yb, (NSUInteger)(i * r.D) * 4, rb[i], a);
    }
    gt_run_encoded(d);

    int ids_ok = 1, counts_ok = 1, done_ok = 1, skipped = 0;
    int64_t kept_total = 0, checked = 0, g = 0;
    float zw[NN_ROUTER_MAX_E], ww[NN_MOE_MAX_K], *wg = malloc((size_t)(n * r.k) * 4),
                                                 *wr = malloc((size_t)(n * r.k) * 4);
    int32_t ids[NN_MOE_MAX_K];
    for (int i = 0; i < n; i++) {
        const nn_route *rt = rb[i].contents;
        done_ok &= rt->done == 0;
        nn_ref_router(r.w, r.bias, y + i * r.D, r.E, r.D, r.k, 8.0f, zw, ids, ww);
        int amb = 0;
        if (nn_ref_route_gap(zw, r.bias, r.E, r.k) < 1e-5) {
            skipped++;
            continue;
        }
        const uint32_t keep = ref_keep(ww, r.k, keep_k, min_rel, min_abs, mass, &amb);
        if (amb) {
            skipped++;
            continue;
        }
        float tot = 0, kt = 0;
        for (int j = 0; j < r.k; j++) tot += ww[j];
        for (int j = 0; j < r.k; j++) kt += keep >> j & 1u ? ww[j] : 0.0f;
        const float sc = renorm ? tot / kt : 1.0f;
        int kept = 0, got_kept = 0;
        for (int j = 0; j < r.k; j++) {
            const int kp = (int)(keep >> j & 1u);
            kept += kp;
            got_kept += rt->ids[j] >= 0;
            ids_ok &= rt->ids[j] == (kp ? ids[j] : -1);
            wg[g] = rt->w[j];
            wr[g++] = kp ? ww[j] * sc : 0.0f;
        }
        counts_ok &= kept == got_kept;
        kept_total += kept;
        checked++;
    }
    char nm[192];
    snprintf(nm, sizeof nm, "router prune %s: ids = ref, -1 for dropped (%d ambiguous skipped)", what, skipped);
    gt_expect(nm, ids_ok && checked * 2 > n);
    snprintf(nm, sizeof nm, "router prune %s: weights (renorm to the selected total)", what);
    gt_check(nm, wg, wr, g, 1e-6);
    snprintf(nm, sizeof nm, "router prune %s: kept count per token = ref", what);
    gt_expect(nm, counts_ok);
    snprintf(nm, sizeof nm, "router prune %s: counter left at zero", what);
    gt_expect(nm, done_ok);
    printf("router prune %s: avg kept %.2f of %d over %lld tokens\n", what,
           checked ? (double)kept_total / (double)checked : 0.0, r.k, (long long)checked);
    free(y);
    free(wg);
    free(wr);
}

/* With every knob neutral the prune path must be the plain path, bit for bit: same ids, same
 * weights (sc = 1 leaves wsel untouched), same zeroed counter. */
static void case_prune_neutral(router_t r, int n) {
    const nn_router_args a = {.E = r.E, .D = (int32_t)r.D, .k = r.k, .route_scale = 8.0f};
    float *y = gt_fill_act(r.D * n, 1.0f);
    id<MTLBuffer> wb = gt_buf(r.w, (size_t)(r.E * r.D) * 2), bb = gt_buf(r.bias, (size_t)r.E * 4);
    id<MTLBuffer> yb = gt_buf(y, (size_t)(r.D * n) * 4);
    id<MTLBuffer> on[64], off[64];
    nn_fc_t fc[2] = {{NN_FC_Q_MUTATE, 1, gt_mutate}, {NN_FC_ROUTE_PRUNE, 1, 1}};
    gt_dispatch_t d = gt_begin(gt_pipeline("router", fc, 2));
    for (int i = 0; i < n; i++) {
        on[i] = gt_buf(NULL, sizeof(nn_route));
        encode_router(d.enc, wb, bb, yb, (NSUInteger)(i * r.D) * 4, on[i], a);
    }
    gt_run_encoded(d);
    d = gt_begin(router_pipe());
    for (int i = 0; i < n; i++) {
        off[i] = gt_buf(NULL, sizeof(nn_route));
        encode_router(d.enc, wb, bb, yb, (NSUInteger)(i * r.D) * 4, off[i], a);
    }
    gt_run_encoded(d);

    int same = 1;
    for (int i = 0; i < n; i++) {
        const nn_route *x = on[i].contents, *z = off[i].contents;
        same &= x->done == 0 && z->done == 0;
        same &= memcmp(x->ids, z->ids, sizeof x->ids) == 0;
        same &= memcmp(x->w, z->w, sizeof x->w) == 0;
    }
    gt_expect("router prune neutral knobs: ids, weights = router without the constant", same);
    free(y);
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
    const nn_router_args a = {.E = r.E, .D = (int32_t)r.D, .k = r.k, .route_scale = 8.0f};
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
    const nn_router_args a = {.E = r.E, .D = (int32_t)r.D, .k = r.k, .route_scale = 8.0f};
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
    /* every case uses §1.1's route scale 8.0 */
    router_t real = router_rand(128, 2304, 8), tiny = router_rand(16, 256, 4);
    case_router("real", real, 48, 0);
    case_router("real shared", real, 48, 1);
    case_router("tiny", tiny, 48, 0);
    case_router("tiny shared", tiny, 48, 1);
    case_router("E=40 k=8", router_rand(40, 512, 8), 4, 0);
    case_prune("real keep_k=6", real, 48, 6, 0, 0, 0, 0);
    case_prune("real keep_k=4 renorm", real, 48, 4, 0, 0, 0, 1);
    case_prune("real min_rel=0.2", real, 48, 0, 0.2f, 0, 0, 0);
    case_prune("real min_abs=0.08", real, 48, 0, 0, 0.08f, 0, 0);
    case_prune("real mass=0.9", real, 48, 0, 0, 0, 0.9f, 0);
    case_prune("real mass=0.9 renorm", real, 48, 0, 0, 0, 0.9f, 1);
    case_prune("real keep_k=6 min_rel=0.1 mass=0.95", real, 48, 6, 0.1f, 0, 0.95f, 0);
    /* the random router's selected weights lie near 1/8 each; these thresholds cut inside that spread */
    case_prune("real min_rel=0.95", real, 48, 0, 0.95f, 0, 0, 0);
    case_prune("real min_abs=0.124 renorm", real, 48, 0, 0, 0.124f, 0, 1);
    case_prune("real mass=0.5", real, 48, 0, 0, 0, 0.5f, 0);
    case_prune_neutral(real, 8);
    case_tie(128, 2304, 8, 20, 90);
    case_tie(16, 256, 4, 3, 4);
    return gt_finish("t_router");
}
