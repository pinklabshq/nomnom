/* t_attn_fused - attn_fused against the references of the five launches it replaces: kv_post's rows
 * and conv states, then qr_post, the logits and the output on the cache the kernel wrote. Each case
 * runs consecutive positions through one visit, so rows written by earlier steps are read later. */
#include "gpu/gpu_test.h"
#include "gpu/kv_layout.h"
#include "ref/ref_attn.h"

#define THETA_QK 22.627416997969522f
#define THETA_REL 8.0f
#define ALPHA 0.1f
#define EPS 1e-6f

static float head_mult(int h) { return 0.4f + 0.7f * (float)(h % 4); }

/* As t_attn_dec's check_out: bf16-valued, within 1 bf16 step or abs_frac of the largest |want|, and
 * at most max_frac differ. The reference here also recomputes q, the bias and the logits, so a
 * rounding flip in any of them can reach the output; the bounds are t_attn_dec's. */
static void
check_out(const char *name, const float *got, const float *want, int64_t n, double max_frac, double abs_frac) {
    double scale = 1e-30, worst = 0;
    int64_t diff = 0, bad = 0, unrounded = 0;
    for (int64_t i = 0; i < n; i++)
        if (fabs((double)want[i]) > scale) scale = fabs((double)want[i]);
    for (int64_t i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, &got[i], 4);
        if (u & 0xffff) unrounded++;
        const double e = fabs((double)got[i] - (double)want[i]);
        if (got[i] != want[i]) diff++;
        if (!(gt_bf16_ulps(got[i], want[i]) <= 1 || e <= abs_frac * scale)) bad++;
        if (e > worst || e != e) worst = e != e ? INFINITY : e;
    }
    const int ok = bad == 0 && unrounded == 0 && (double)diff <= max_frac * (double)n;
    printf("%-44s %s  max_abs_err=%.3e (rel %.3e) differ=%lld/%lld bad=%lld\n", name, ok ? "ok  " : "FAIL", worst,
           worst / scale, (long long)diff, (long long)n, (long long)bad);
    if (!ok) gt_fails++;
}

/* positions t0 .. t0 + steps - 1 of one visit; rows of positions before t0 are random, rows the
 * window has not reached are NaN */
static void case_af(const char *what,
                    int H,
                    int G,
                    int d,
                    int R,
                    int X,
                    int32_t window,
                    int64_t max_ctx,
                    int32_t t0,
                    int steps,
                    float n_floor) {
    const int global = window == 0, C = G * d, nq = 2 * H * d + H * R + H;
    const int64_t rows = nn_kv_rows(window, max_ctx);
    const size_t half = nn_kv_half_bytes(G, d, rows);
    uint16_t *qs = malloc((size_t)H * d * 2), *rs = malloc((size_t)H * R * 2), *proj = malloc((size_t)R * X * 2);
    for (int i = 0; i < H * d; i++) qs[i] = nn_ref_f32_to_bf16(1.0f + 0.5f * gt_frand());
    for (int i = 0; i < H * R; i++) rs[i] = nn_ref_f32_to_bf16(1.0f + 0.5f * gt_frand());
    gt_fill_bf16(proj, (int64_t)R * X, 1.0f);
    uint16_t *w[2];
    for (int y = 0; y < 2; y++) {
        w[y] = malloc((size_t)C * 8);
        gt_fill_bf16(w[y], (int64_t)C * 4, 0.7f);
    }
    id<MTLBuffer> qsb = gt_buf(qs, (size_t)H * d * 2), rsb = gt_buf(rs, (size_t)H * R * 2);
    id<MTLBuffer> pb = gt_buf(proj, (size_t)R * X * 2), qib = gt_buf(NULL, (size_t)nq * 4);
    id<MTLBuffer> wb[2] = {gt_buf(w[0], (size_t)C * 8), gt_buf(w[1], (size_t)C * 8)};
    id<MTLBuffer> xb[2] = {gt_buf(NULL, (size_t)C * 4), gt_buf(NULL, (size_t)C * 4)};
    id<MTLBuffer> db[2] = {gt_buf(NULL, (size_t)G * 16), gt_buf(NULL, (size_t)G * 16)};
    id<MTLBuffer> sb[2] = {gt_buf(NULL, (size_t)C * 12), gt_buf(NULL, (size_t)C * 12)};
    id<MTLBuffer> cache = gt_buf(NULL, 2 * half), ob = gt_buf(NULL, (size_t)H * d * 4);
    float *state[2] = {malloc((size_t)C * 12), malloc((size_t)C * 12)};
    for (int y = 0; y < 2; y++) {
        float *s = sb[y].contents;
        for (int i = 0; i < 3 * C; i++) s[i] = t0 ? nn_ref_bf16_round(gt_frand() * 3.0f) : 0.0f;
        memcpy(state[y], s, (size_t)C * 12);
    }
    uint16_t *cp = cache.contents;
    for (int y = 0; y < 2; y++)
        for (int g = 0; g < G; g++)
            for (int64_t r = 0; r < rows; r++) {
                const int live = r < t0 || (window && t0 >= window);
                uint16_t *row = cp + y * half / 2 + nn_kv_row_offset(g, r, d, rows) / 2;
                for (int i = 0; i < d; i++) row[i] = live ? nn_ref_f32_to_bf16(gt_frand() * (y ? 1.7f : 4.0f)) : 0x7fc0;
            }

    nn_fc_t fc[1] = {{NN_FC_AF_MUTATE, 1, gt_mutate}};
    id<MTLComputePipelineState> p = gt_pipeline("attn_fused", fc, 1);
    float *q = malloc((size_t)H * d * 4), *r = malloc((size_t)H * R * 4), *lrel = malloc((size_t)H * X * 4);
    float *kv = malloc((size_t)C * 4), *got = malloc((size_t)C * 4), *want = malloc((size_t)H * d * 4);
    for (int st = 0; st < steps; st++) {
        const int32_t t = t0 + st;
        const int32_t n = t - nn_attn_first_key(t, window) + 1;
        float *qi = qib.contents;
        for (int h = 0; h < H; h++) {
            for (int i = 0; i < d; i++) qi[h * d + i] = nn_ref_bf16_round(gt_frand() * 3.0f * head_mult(h));
            for (int i = 0; i < d; i++) qi[H * d + h * d + i] = nn_ref_bf16_round(gt_frand() * 4.0f);
            for (int j = 0; j < R; j++)
                qi[2 * H * d + h * R + j] = nn_ref_bf16_round(gt_frand() * 4.0f * head_mult(h + 1));
            qi[2 * H * d + H * R + h] = nn_ref_bf16_round(2.0f + 4.0f * gt_frand());
        }
        for (int y = 0; y < 2; y++) {
            float *x = xb[y].contents, *dl = db[y].contents;
            for (int c = 0; c < C; c++) x[c] = nn_ref_bf16_round(gt_frand() * 4.0f * head_mult(c / d));
            for (int i = 0; i < G * 4; i++) dl[i] = nn_ref_bf16_round(gt_frand() * 0.5f);
        }
        const nn_af_args a = {H,
                              G,
                              d,
                              R,
                              X,
                              t,
                              window,
                              (int32_t)rows,
                              (int32_t)nn_kv_row(t, window),
                              global,
                              THETA_QK,
                              THETA_REL,
                              ALPHA,
                              n_floor,
                              EPS,
                              (float)(1.0 / sqrt((double)d))};
        gt_dispatch_t dp = gt_begin(p);
        [dp.enc setBuffer:qib offset:0 atIndex:NN_AF_BUF_QIN];
        [dp.enc setBuffer:qsb offset:0 atIndex:NN_AF_BUF_QSCALE];
        [dp.enc setBuffer:rsb offset:0 atIndex:NN_AF_BUF_RSCALE];
        [dp.enc setBuffer:pb offset:0 atIndex:NN_AF_BUF_PROJ];
        [dp.enc setBuffer:xb[0] offset:0 atIndex:NN_AF_BUF_XK];
        [dp.enc setBuffer:xb[1] offset:0 atIndex:NN_AF_BUF_XV];
        [dp.enc setBuffer:wb[0] offset:0 atIndex:NN_AF_BUF_WK];
        [dp.enc setBuffer:wb[1] offset:0 atIndex:NN_AF_BUF_WV];
        [dp.enc setBuffer:db[0] offset:0 atIndex:NN_AF_BUF_DK];
        [dp.enc setBuffer:db[1] offset:0 atIndex:NN_AF_BUF_DV];
        [dp.enc setBuffer:sb[0] offset:0 atIndex:NN_AF_BUF_SK];
        [dp.enc setBuffer:sb[1] offset:0 atIndex:NN_AF_BUF_SV];
        [dp.enc setBuffer:cache offset:0 atIndex:NN_AF_BUF_K];
        [dp.enc setBuffer:cache offset:half atIndex:NN_AF_BUF_V];
        [dp.enc setBuffer:ob offset:0 atIndex:NN_AF_BUF_OUT];
        [dp.enc setBytes:&a length:sizeof a atIndex:NN_AF_BUF_ARGS];
        gt_run(dp, (NSUInteger)G, 1, NN_AF_TG);

        char nm[128];
        for (int y = 0; y < 2; y++) {
            nn_ref_kv_post(xb[y].contents, w[y], db[y].contents, state[y], G, d, global, y, THETA_QK, EPS, kv);
            for (int g = 0; g < G; g++) {
                const uint16_t *row = cp + y * half / 2 + nn_kv_row_offset(g, a.row, d, rows) / 2;
                for (int i = 0; i < d; i++) got[g * d + i] = nn_ref_bf16_to_f32(row[i]);
            }
            snprintf(nm, sizeof nm, "attn_fused %s row %s t=%d", what, y ? "v" : "k", t);
            gt_check_bf16(nm, got, kv, C, 0.01);
        }
        memcpy(q, qi, (size_t)H * d * 4);
        memcpy(r, qi + 2 * H * d, (size_t)H * R * 4);
        nn_ref_qr_post(q, r, qs, rs, proj, H, d, R, X, t, global, THETA_QK, THETA_REL, ALPHA, n_floor, lrel);
        float *lg = malloc((size_t)H * n * 4);
        nn_ref_attn_logits(q, cp, lrel, H, G, d, X, t, window, rows, a.scale, lg, NULL);
        nn_ref_attn_out(lg, cp + half / 2, qi + 2 * H * d + H * R, qi + H * d, H, G, d, t, window, rows, want);
        snprintf(nm, sizeof nm, "attn_fused %s out t=%d n=%d", what, t, n);
        check_out(nm, ob.contents, want, (int64_t)H * d, 0.05, 1.0 / 256);
        free(lg);
    }
    int states = 1;
    for (int y = 0; y < 2; y++) states &= memcmp(sb[y].contents, state[y], (size_t)C * 12) == 0;
    char nm[128];
    snprintf(nm, sizeof nm, "attn_fused %s conv states", what);
    gt_expect(nm, states);
    for (int y = 0; y < 2; y++) {
        free(w[y]);
        free(state[y]);
    }
    free(qs);
    free(rs);
    free(proj);
    free(q);
    free(r);
    free(lrel);
    free(kv);
    free(got);
    free(want);
}

/* one launch at position t, repeated in one command buffer; the KV region is small enough to stay
 * cached, so this is the latency of the launch, not of reading the cache */
static void bench_af(const char *what, int32_t window, int32_t t) {
    const int H = 24, G = 8, d = 128, R = 16, X = 1024, C = G * d, nq = 2 * H * d + H * R + H;
    const int64_t rows = nn_kv_rows(window, NN_AF_MAX_KEYS);
    const size_t half = nn_kv_half_bytes(G, d, rows);
    id<MTLBuffer> qib = gt_buf(NULL, (size_t)nq * 4), qsb = gt_buf(NULL, (size_t)H * d * 2);
    id<MTLBuffer> rsb = gt_buf(NULL, (size_t)H * R * 2), pb = gt_buf(NULL, (size_t)R * X * 2);
    id<MTLBuffer> xb = gt_buf(NULL, (size_t)C * 4), wb = gt_buf(NULL, (size_t)C * 8), db = gt_buf(NULL, (size_t)G * 16);
    id<MTLBuffer> sb = gt_buf(NULL, (size_t)C * 12), cache = gt_buf(NULL, 2 * half),
                  ob = gt_buf(NULL, (size_t)H * d * 4);
    const nn_af_args a = {H,
                          G,
                          d,
                          R,
                          X,
                          t,
                          window,
                          (int32_t)rows,
                          (int32_t)nn_kv_row(t, window),
                          !window,
                          THETA_QK,
                          THETA_REL,
                          ALPHA,
                          8192.0f,
                          EPS,
                          (float)(1.0 / sqrt((double)d))};
    id<MTLComputePipelineState> p = gt_pipeline("attn_fused", NULL, 0);
    double best = INFINITY;
    for (int it = 0; it < 5; it++) {
        gt_dispatch_t dp = gt_begin(p);
        for (int i = 0; i < 48; i++) {
            [dp.enc setBuffer:qib offset:0 atIndex:NN_AF_BUF_QIN];
            [dp.enc setBuffer:qsb offset:0 atIndex:NN_AF_BUF_QSCALE];
            [dp.enc setBuffer:rsb offset:0 atIndex:NN_AF_BUF_RSCALE];
            [dp.enc setBuffer:pb offset:0 atIndex:NN_AF_BUF_PROJ];
            [dp.enc setBuffer:xb offset:0 atIndex:NN_AF_BUF_XK];
            [dp.enc setBuffer:xb offset:0 atIndex:NN_AF_BUF_XV];
            [dp.enc setBuffer:wb offset:0 atIndex:NN_AF_BUF_WK];
            [dp.enc setBuffer:wb offset:0 atIndex:NN_AF_BUF_WV];
            [dp.enc setBuffer:db offset:0 atIndex:NN_AF_BUF_DK];
            [dp.enc setBuffer:db offset:0 atIndex:NN_AF_BUF_DV];
            [dp.enc setBuffer:sb offset:0 atIndex:NN_AF_BUF_SK];
            [dp.enc setBuffer:sb offset:0 atIndex:NN_AF_BUF_SV];
            [dp.enc setBuffer:cache offset:0 atIndex:NN_AF_BUF_K];
            [dp.enc setBuffer:cache offset:half atIndex:NN_AF_BUF_V];
            [dp.enc setBuffer:ob offset:0 atIndex:NN_AF_BUF_OUT];
            [dp.enc setBytes:&a length:sizeof a atIndex:NN_AF_BUF_ARGS];
            [dp.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)G, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(NN_AF_TG, 1, 1)];
        }
        gt_run_encoded(dp);
        best = fmin(best, (dp.cb.GPUEndTime - dp.cb.GPUStartTime) / 48);
    }
    printf("bench attn_fused %-6s t=%5d keys=%5d  %7.2f us\n", what, t, t - nn_attn_first_key(t, window) + 1,
           best * 1e6);
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    if (gt_bench) {
        bench_af("local", 1024, 0);
        bench_af("local", 1024, 63);
        bench_af("local", 1024, 255);
        bench_af("local", 1024, 1023);
        bench_af("global", 0, 1023);
        return 0;
    }
    /* Inkling-2-Mini: H 24, G 8, d 128, R 16, X = W = 1024; the local ring wraps, the global case
     * reaches NN_AF_MAX_KEYS keys */
    case_af("real local", 24, 8, 128, 16, 1024, 1024, 0, 0, 3, 8192);
    case_af("real local", 24, 8, 128, 16, 1024, 1024, 0, 500, 2, 8192);
    case_af("real local wrap", 24, 8, 128, 16, 1024, 1024, 0, 1022, 3, 8192);
    case_af("real local far", 24, 8, 128, 16, 1024, 1024, 0, 5000, 2, 8192);
    case_af("real global", 24, 8, 128, 16, 1024, 0, NN_AF_MAX_KEYS, 0, 3, 8192);
    case_af("real global", 24, 8, 128, 16, 1024, 0, NN_AF_MAX_KEYS, 1021, 3, 8192);
    /* tiny: H 6, G 2, d 32, X = W = 8, n_floor 4 so tau > 1 from t = 4 and the global bias stops at
     * distance 8 */
    case_af("tiny local", 6, 2, 32, 16, 8, 8, 0, 0, 12, 4);
    case_af("tiny global", 6, 2, 32, 16, 8, 0, 64, 0, 12, 4);
    case_af("tiny global", 6, 2, 32, 16, 8, 0, 64, 50, 3, 4);
    return gt_finish("t_attn_fused");
}
