#include "../../apps/nomnom/quant.c"

#include "gpu/gpu_test.h"
#include "gpu/kv_layout.h"
#include "ref/ref_attn.h"

enum { MUT_NONE, MUT_QR, MUT_KV };

static void case_qr(const char *what, int H, int d, int R, int X, int32_t t, int log_scale, float n_floor, int mut) {
    float *qin = gt_fill_act((int64_t)H * d, 3.0f), *rin = gt_fill_act((int64_t)H * R, 4.0f);
    for (int h = 0; h < H; h++) {
        for (int i = 0; i < d; i++) qin[h * d + i] = nn_ref_bf16_round(qin[h * d + i] * gt_head_mult(h));
        for (int j = 0; j < R; j++) rin[h * R + j] = nn_ref_bf16_round(rin[h * R + j] * gt_head_mult(h + 1));
    }
    uint16_t *qs = malloc((size_t)H * d * 2), *rs = malloc((size_t)H * R * 2), *proj = malloc((size_t)R * X * 2);
    for (int i = 0; i < H * d; i++) qs[i] = nn_ref_f32_to_bf16(1.0f + 0.5f * gt_frand());
    for (int i = 0; i < H * R; i++) rs[i] = nn_ref_f32_to_bf16(1.0f + 0.5f * gt_frand());
    gt_fill_bf16(proj, (int64_t)R * X, 1.0f);

    id<MTLBuffer> qib = gt_buf(qin, (size_t)H * d * 4), rib = gt_buf(rin, (size_t)H * R * 4);
    id<MTLBuffer> qsb = gt_buf(qs, (size_t)H * d * 2), rsb = gt_buf(rs, (size_t)H * R * 2);
    id<MTLBuffer> pb = gt_buf(proj, (size_t)R * X * 2);
    id<MTLBuffer> qb = gt_buf(NULL, (size_t)H * d * 4), lb = gt_buf(NULL, (size_t)H * X * 4);
    nn_qr_args args = {X, t, log_scale, GT_THETA_QK, GT_THETA_REL, GT_ALPHA, n_floor};
    nn_fc_t fc[3] = {{NN_FC_QR_MUTATE, 1, mut == MUT_QR}, {NN_FC_HEAD_D, 0, d}, {NN_FC_REL_R, 0, R}};
    gt_dispatch_t dp = gt_begin(gt_pipeline("qr_post", fc, 3));
    [dp.enc setBuffer:qib offset:0 atIndex:NN_QR_BUF_QIN];
    [dp.enc setBuffer:rib offset:0 atIndex:NN_QR_BUF_RIN];
    [dp.enc setBuffer:qsb offset:0 atIndex:NN_QR_BUF_QSCALE];
    [dp.enc setBuffer:rsb offset:0 atIndex:NN_QR_BUF_RSCALE];
    [dp.enc setBuffer:pb offset:0 atIndex:NN_QR_BUF_PROJ];
    [dp.enc setBuffer:qb offset:0 atIndex:NN_QR_BUF_Q];
    [dp.enc setBuffer:lb offset:0 atIndex:NN_QR_BUF_LREL];
    [dp.enc setBytes:&args length:sizeof args atIndex:NN_QR_BUF_ARGS];
    gt_run(dp, (NSUInteger)H, 1, NN_QR_TG);

    float *lrel = malloc((size_t)H * X * 4);
    nn_ref_qr_post(qin, rin, qs, rs, proj, H, d, R, X, t, log_scale, GT_THETA_QK, GT_THETA_REL, GT_ALPHA, n_floor,
                   lrel);
    char nm[128];
    snprintf(nm, sizeof nm, "qr_post q %s t=%d tau=%.4f", what, t, log_scale ? nn_ref_tau(t, GT_ALPHA, n_floor) : 1.0f);
    gt_check_bf16(nm, qb.contents, qin, (int64_t)H * d, 0.01);
    snprintf(nm, sizeof nm, "qr_post lrel %s t=%d", what, t);
    gt_check_bf16(nm, lb.contents, lrel, (int64_t)H * X, 0.01);
    free(qin);
    free(rin);
    free(qs);
    free(rs);
    free(proj);
    free(lrel);
}

/* `steps` consecutive tokens from position t0 through one visit; every step's K and V rows are
 * checked, then the conv states (exact copies) and the untouched rows */
static void
case_kv(const char *what, int G, int d, int32_t window, int64_t max_ctx, int32_t t0, int steps, int dynamic, int mut) {
    const int C = G * d;
    const int64_t rows = nn_kv_rows(window, max_ctx);
    const size_t half = nn_kv_half_bytes(G, d, rows);
    uint16_t *w[2];
    for (int y = 0; y < 2; y++) {
        w[y] = malloc((size_t)C * 4 * 2);
        gt_fill_bf16(w[y], (int64_t)C * 4, 0.7f);
    }
    id<MTLBuffer> wb[2] = {gt_buf(w[0], (size_t)C * 8), gt_buf(w[1], (size_t)C * 8)};
    id<MTLBuffer> sb[2] = {gt_buf(NULL, (size_t)C * 12), gt_buf(NULL, (size_t)C * 12)};
    id<MTLBuffer> xb[2] = {gt_buf(NULL, (size_t)C * 4), gt_buf(NULL, (size_t)C * 4)};
    id<MTLBuffer> db[2] = {gt_buf(NULL, (size_t)G * 16), gt_buf(NULL, (size_t)G * 16)};
    id<MTLBuffer> cache = gt_buf(NULL, 2 * half);
    uint16_t *cp = cache.contents;
    for (size_t i = 0; i < half; i++) cp[i] = 0x7fc0; /* NaN: rows nobody wrote */
    float *state[2] = {calloc((size_t)C * 3, 4), calloc((size_t)C * 3, 4)};
    float *want = malloc((size_t)C * 4), *got = malloc((size_t)C * 4);
    nn_fc_t fc[2] = {{NN_FC_KV_MUTATE, 1, mut == MUT_KV}, {NN_FC_HEAD_D, 0, d}};
    id<MTLComputePipelineState> p = gt_pipeline("kv_post", fc, 2);

    for (int st = 0; st < steps; st++) {
        const int32_t t = t0 + st;
        for (int y = 0; y < 2; y++) {
            float *x = xb[y].contents, *dl = db[y].contents;
            for (int c = 0; c < C; c++) x[c] = nn_ref_bf16_round(gt_frand() * 4.0f * gt_head_mult(c / d));
            for (int i = 0; i < G * 4; i++) dl[i] = nn_ref_bf16_round(gt_frand() * 0.5f);
        }
        nn_kv_args args = {G, (int32_t)rows, (int32_t)nn_kv_row(t, window), dynamic, GT_THETA_QK, GT_EPS};
        gt_dispatch_t dp = gt_begin(p);
        [dp.enc setBuffer:xb[0] offset:0 atIndex:NN_KV_BUF_XK];
        [dp.enc setBuffer:xb[1] offset:0 atIndex:NN_KV_BUF_XV];
        [dp.enc setBuffer:wb[0] offset:0 atIndex:NN_KV_BUF_WK];
        [dp.enc setBuffer:wb[1] offset:0 atIndex:NN_KV_BUF_WV];
        [dp.enc setBuffer:db[0] offset:0 atIndex:NN_KV_BUF_DK];
        [dp.enc setBuffer:db[1] offset:0 atIndex:NN_KV_BUF_DV];
        [dp.enc setBuffer:sb[0] offset:0 atIndex:NN_KV_BUF_SK];
        [dp.enc setBuffer:sb[1] offset:0 atIndex:NN_KV_BUF_SV];
        [dp.enc setBuffer:cache offset:0 atIndex:NN_KV_BUF_K];
        [dp.enc setBuffer:cache offset:half atIndex:NN_KV_BUF_V];
        [dp.enc setBytes:&args length:sizeof args atIndex:NN_KV_BUF_ARGS];
        gt_run(dp, (NSUInteger)G, 2, (NSUInteger)d);

        for (int y = 0; y < 2; y++) {
            nn_ref_kv_post(xb[y].contents, w[y], db[y].contents, state[y], G, d, dynamic, y, GT_THETA_QK, GT_EPS, want);
            for (int g = 0; g < G; g++) {
                const uint16_t *row = cp + y * half / 2 + nn_kv_row_offset(g, args.row, d, rows) / 2;
                for (int i = 0; i < d; i++) got[g * d + i] = nn_ref_bf16_to_f32(row[i]);
            }
            char nm[128];
            snprintf(nm, sizeof nm, "kv_post %s %s %s t=%d", y ? "v" : "k", dynamic ? "dyn" : "static", what, t);
            gt_check_bf16(nm, got, want, C, 0.01);
        }
    }
    int states = 1, untouched = 1;
    for (int y = 0; y < 2; y++) states &= memcmp(sb[y].contents, state[y], (size_t)C * 12) == 0;
    for (int64_t r = 0; r < rows; r++) {
        int written = 0;
        for (int st = 0; st < steps; st++) written |= nn_kv_row(t0 + st, window) == r;
        if (written) continue;
        for (int y = 0; y < 2; y++)
            for (int g = 0; g < G; g++)
                for (int i = 0; i < d; i++)
                    untouched &= cp[y * half / 2 + nn_kv_row_offset(g, r, d, rows) / 2 + i] == 0x7fc0;
    }
    char nm[128];
    snprintf(nm, sizeof nm, "kv_post %s conv states", what);
    gt_expect(nm, states);
    snprintf(nm, sizeof nm, "kv_post %s writes only rows of t", what);
    gt_expect(nm, untouched);
    for (int y = 0; y < 2; y++) {
        free(w[y]);
        free(state[y]);
    }
    free(want);
    free(got);
}

/* NN_FC_KV_FP8: the same inputs through kv_post with and without the constant; every element the fp8
 * cache stores must be the e4m3 code nearest the unrounded bf16 element (the converter's encoder) */
static void case_kv_fp8(const char *what, int G, int d, int steps) {
    const int C = G * d, rows = 16;
    const size_t half = nn_kv_half_bytes(G, d, rows);
    uint16_t *w[2];
    id<MTLBuffer> wb[2], sb[2][2], xb[2], db[2], cache[2];
    for (int y = 0; y < 2; y++) {
        w[y] = malloc((size_t)C * 8);
        gt_fill_bf16(w[y], (int64_t)C * 4, 0.7f);
        wb[y] = gt_buf(w[y], (size_t)C * 8);
        xb[y] = gt_buf(NULL, (size_t)C * 4);
        db[y] = gt_buf(NULL, (size_t)G * 16);
        for (int v = 0; v < 2; v++) sb[v][y] = gt_buf(NULL, (size_t)C * 12);
    }
    for (int v = 0; v < 2; v++) cache[v] = gt_buf(NULL, 2 * half);
    id<MTLComputePipelineState> p[2];
    nn_fc_t fc[3] = {{NN_FC_KV_MUTATE, 1, 0}, {NN_FC_HEAD_D, 0, d}, {NN_FC_KV_FP8, 1, 1}};
    p[0] = gt_pipeline("kv_post", fc, 2);
    p[1] = gt_pipeline("kv_post", fc, 3);
    int64_t n = 0, same = 0;
    for (int st = 0; st < steps; st++) {
        for (int y = 0; y < 2; y++) {
            float *x = xb[y].contents, *dl = db[y].contents;
            for (int c = 0; c < C; c++) x[c] = nn_ref_bf16_round(gt_frand() * 4.0f * gt_head_mult(c / d));
            for (int i = 0; i < G * 4; i++) dl[i] = nn_ref_bf16_round(gt_frand() * 0.5f);
        }
        const nn_kv_args args = {G, rows, st % rows, st & 1, GT_THETA_QK, GT_EPS};
        for (int v = 0; v < 2; v++) {
            gt_dispatch_t dp = gt_begin(p[v]);
            [dp.enc setBuffer:xb[0] offset:0 atIndex:NN_KV_BUF_XK];
            [dp.enc setBuffer:xb[1] offset:0 atIndex:NN_KV_BUF_XV];
            [dp.enc setBuffer:wb[0] offset:0 atIndex:NN_KV_BUF_WK];
            [dp.enc setBuffer:wb[1] offset:0 atIndex:NN_KV_BUF_WV];
            [dp.enc setBuffer:db[0] offset:0 atIndex:NN_KV_BUF_DK];
            [dp.enc setBuffer:db[1] offset:0 atIndex:NN_KV_BUF_DV];
            [dp.enc setBuffer:sb[v][0] offset:0 atIndex:NN_KV_BUF_SK];
            [dp.enc setBuffer:sb[v][1] offset:0 atIndex:NN_KV_BUF_SV];
            [dp.enc setBuffer:cache[v] offset:0 atIndex:NN_KV_BUF_K];
            [dp.enc setBuffer:cache[v] offset:half atIndex:NN_KV_BUF_V];
            [dp.enc setBytes:&args length:sizeof args atIndex:NN_KV_BUF_ARGS];
            gt_run(dp, (NSUInteger)G, 2, (NSUInteger)d);
        }
        const uint16_t *c0 = cache[0].contents;
        const uint8_t *c1 = cache[1].contents;
        for (int y = 0; y < 2; y++)
            for (int g = 0; g < G; g++) {
                const size_t o = y * half / 2 + nn_kv_row_offset(g, args.row, d, rows) / 2;
                const size_t o8 = y * half + nn_kv_row_offset(g, args.row, d, rows) / 2;
                for (int i = 0; i < d; i++) {
                    const float plain = nn_ref_bf16_to_f32(c0[o + (size_t)i]);
                    same += c1[o8 + (size_t)i] == nn_e4m3_encode(plain);
                    n++;
                }
            }
    }
    char nm[128];
    snprintf(nm, sizeof nm, "kv_post e4m3 %s: %lld of %lld cache bytes = e4m3(bf16 element)", what, (long long)same,
             (long long)n);
    gt_expect(nm, same == n);
    for (int y = 0; y < 2; y++) free(w[y]);
}

static int suite(int mut) {
    gt_fails = 0;
    /* Inkling-2-Mini: H 24, d 128, R 16, X 1024, n_floor 8192 */
    case_qr("real local", 24, 128, 16, 1024, 100, 0, 8192, mut);
    case_qr("real global", 24, 128, 16, 1024, 5000, 1, 8192, mut);
    case_qr("real global log", 24, 128, 16, 1024, 40000, 1, 8192, mut);
    /* tiny: H 6, d 32, X 8, n_floor 4 */
    case_qr("tiny local", 6, 32, 16, 8, 3, 0, 4, mut);
    case_qr("tiny global", 6, 32, 16, 8, 2, 1, 4, mut);
    case_qr("tiny global log", 6, 32, 16, 8, 50, 1, 4, mut);
    /* G 8 x d 128, window 1024; the local case wraps the ring */
    case_kv("real local", 8, 128, 1024, 8192, 1021, 5, 0, mut);
    case_kv("real global", 8, 128, 0, 64, 0, 5, 1, mut);
    case_kv("tiny local", 2, 32, 8, 64, 0, 12, 0, mut);
    case_kv("tiny global", 2, 32, 0, 16, 0, 6, 1, mut);
    if (mut == MUT_NONE) {
        case_kv_fp8("real", 8, 128, 6);
        case_kv_fp8("tiny", 2, 32, 6);
    }
    return gt_fails;
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    const int muts[2] = {MUT_QR, MUT_KV};
    const char *const what[2] = {"qr_post", "kv_post"};
    return gt_suites("t_qkv_post", suite, MUT_NONE, 2, muts, what);
}
