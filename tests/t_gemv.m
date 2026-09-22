/* t_gemv - gemv_q4 / gemv_q4_nb against nn_ref_gemv_q4.
 *   t_gemv                  all cases, exit 0 when every check passes
 *   t_gemv --mutate nibble  build the kernels with the nibble order swapped; must fail */
#include "gpu_test.h"
#include "ref/ref_kernels.h"

static int mutate;

static const int K_SET[] = { 64, 128, 192, 896, 1536, 8960 };
#define K_SET_N ((int)(sizeof K_SET / sizeof K_SET[0]))

static id<MTLComputePipelineState> pipe_for(const char *fn, int bias, int epi) {
    const int q8 = strcmp(fn, "gemv_q8") == 0;
    nn_fc_t fcs[3] = {
        { q8 ? NN_FC_GEMV_Q8_BIAS : NN_FC_GEMV_BIAS, 1, bias },
        { q8 ? NN_FC_GEMV_Q8_EPI : NN_FC_GEMV_EPI, 0, epi },
        { NN_FC_GEMV_MUTATE, 0, 1 },
    };
    return gt_pipeline(fn, fcs, mutate ? 3 : 2);
}

typedef struct {
    int64_t N, K;
    float *w;
    uint32_t *ra, *rb;
    id<MTLBuffer> A, B;
} weights_t;

/* random weights; every `const_every`-th group is constant so its scale is ~0 */
static weights_t make_weights(int64_t N, int64_t K, int const_every) {
    weights_t t = { N, K, gt_fill(N * K), NULL, NULL, nil, nil };
    if (const_every > 0)
        for (int64_t g = 0; g < N * K / 64; g += const_every)
            for (int i = 1; i < 64; i++) t.w[g * 64 + i] = t.w[g * 64];
    size_t ab = nn_quant_region_a_bytes(4, N, K), bb = nn_quant_region_b_bytes(N, K);
    t.ra = malloc(ab); t.rb = malloc(bb);
    if (nn_quant_affine(t.w, N, K, 4, t.ra, t.rb) != 0) { fprintf(stderr, "quant failed\n"); exit(1); }
    t.A = gt_buf(t.ra, ab); t.B = gt_buf(t.rb, bb);
    return t;
}

static void free_weights(weights_t *t) {
    free(t->w); free(t->ra); free(t->rb);
    t->A = nil; t->B = nil;
}

static void run_gemv(id<MTLComputePipelineState> p, const weights_t *t, id<MTLBuffer> x, id<MTLBuffer> bias,
                     id<MTLBuffer> y, nn_gemv_args args, NSUInteger tgs) {
    gt_dispatch_t d = gt_begin(p);
    [d.enc setBuffer:t->A offset:0 atIndex:0];
    [d.enc setBuffer:t->B offset:0 atIndex:1];
    [d.enc setBuffer:x offset:0 atIndex:2];
    [d.enc setBuffer:bias offset:0 atIndex:3];
    [d.enc setBuffer:y offset:0 atIndex:4];
    [d.enc setBytes:&args length:sizeof args atIndex:5];
    gt_run(d, tgs, 1, NN_GEMV_TG);
}

static void case_store(int idx, int64_t N, int64_t K, int const_every, int with_bias, int epi) {
    weights_t t = make_weights(N, K, const_every);
    float *xf, *bias = gt_fill(N);
    uint16_t *xh = gt_fill_f16(K, &xf);
    id<MTLBuffer> xb = gt_buf(xh, (size_t)K * 2), bb = gt_buf(bias, (size_t)N * 4);
    id<MTLBuffer> yb = gt_buf(NULL, (size_t)N * 4);
    nn_gemv_args args = { (int32_t)N, (int32_t)K, 1, (int32_t)K, (int32_t)N };
    run_gemv(pipe_for("gemv_q4", with_bias, epi), &t, xb, bb, yb, args,
             (NSUInteger)((N + NN_GEMV_ROWS_PER_TG - 1) / NN_GEMV_ROWS_PER_TG));

    float *ref = malloc((size_t)N * 4);
    nn_ref_gemv_q4(t.ra, t.rb, N, K, xf, with_bias ? bias : NULL, ref);
    char name[96];
    snprintf(name, sizeof name, "gemv_q4[%d] N=%lld K=%lld%s%s %s", idx, (long long)N, (long long)K,
             with_bias ? " +bias" : "", const_every ? " cgrp" : "", epi == NN_EPI_STORE_F16 ? "f16" : "f32");
    if (epi == NN_EPI_STORE_F16) {
        float *got = gt_f16_to_f32(yb.contents, N);
        gt_check(name, got, ref, N, 1e-3);
        free(got);
    } else {
        gt_check(name, yb.contents, ref, N, 1e-4);
    }
    free(ref); free(xf); free(xh); free(bias);
    free_weights(&t);
}

static void case_mul(int64_t N, int64_t K, int epi, int with_bias) {
    weights_t t = make_weights(N, K, 0);
    float *xf, *bias = gt_fill(N);
    uint16_t *xh = gt_fill_f16(K, &xf);
    int64_t nout = N / 2;
    id<MTLBuffer> xb = gt_buf(xh, (size_t)K * 2), bb = gt_buf(bias, (size_t)N * 4);
    id<MTLBuffer> yb = gt_buf(NULL, (size_t)nout * 2);
    nn_gemv_args args = { (int32_t)N, (int32_t)K, 1, (int32_t)K, (int32_t)nout };
    run_gemv(pipe_for("gemv_q4", with_bias, epi), &t, xb, bb, yb, args,
             (NSUInteger)((nout + NN_GEMV_MUL_OUT_PER_TG - 1) / NN_GEMV_MUL_OUT_PER_TG));

    float *rows = malloc((size_t)N * 4), *ref = malloc((size_t)nout * 4);
    nn_ref_gemv_q4(t.ra, t.rb, N, K, xf, with_bias ? bias : NULL, rows);
    for (int64_t j = 0; j < N / 128; j++)
        for (int64_t i = 0; i < 64; i++) {
            double g = rows[j * 128 + i], u = rows[j * 128 + 64 + i], a;
            if (epi == NN_EPI_SILU_MUL) a = g / (1.0 + exp(-g));
            else a = 0.5 * g * (1.0 + tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)));
            ref[j * 64 + i] = (float)(a * u);
        }
    float *got = gt_f16_to_f32(yb.contents, nout);
    char name[96];
    snprintf(name, sizeof name, "gemv_q4 %s N=%lld K=%lld%s", epi == NN_EPI_SILU_MUL ? "silu_mul" : "gelu_mul",
             (long long)N, (long long)K, with_bias ? " +bias" : "");
    gt_check(name, got, ref, nout, 2e-3);
    free(got); free(rows); free(ref); free(xf); free(xh); free(bias);
    free_weights(&t);
}

static void case_q8(int idx, int64_t N, int64_t K, int const_every, int with_bias) {
    weights_t t = { N, K, gt_fill(N * K), NULL, NULL, nil, nil };
    if (const_every > 0)
        for (int64_t g = 0; g < N * K / 64; g += const_every)
            for (int i = 1; i < 64; i++) t.w[g * 64 + i] = t.w[g * 64];
    size_t ab = nn_quant_region_a_bytes(8, N, K), bb = nn_quant_region_b_bytes(N, K);
    t.ra = malloc(ab); t.rb = malloc(bb);
    if (nn_quant_affine(t.w, N, K, 8, t.ra, t.rb) != 0) { fprintf(stderr, "quant failed\n"); exit(1); }
    t.A = gt_buf(t.ra, ab); t.B = gt_buf(t.rb, bb);

    float *xf, *bias = gt_fill(N);
    uint16_t *xh = gt_fill_f16(K, &xf);
    id<MTLBuffer> xb = gt_buf(xh, (size_t)K * 2), biasb = gt_buf(bias, (size_t)N * 4);
    id<MTLBuffer> yb = gt_buf(NULL, (size_t)N * 4);
    nn_gemv_args args = { (int32_t)N, (int32_t)K, 1, (int32_t)K, (int32_t)N };
    run_gemv(pipe_for("gemv_q8", with_bias, NN_EPI_STORE_F32), &t, xb, biasb, yb, args,
             (NSUInteger)((N + NN_GEMV_ROWS_PER_TG - 1) / NN_GEMV_ROWS_PER_TG));

    float *ref = malloc((size_t)N * 4);
    nn_ref_gemv_q8((const uint8_t *)t.ra, (const uint32_t *)t.rb, N, K, xf, with_bias ? (const float *)bias : NULL, ref);
    char name[96];
    snprintf(name, sizeof name, "gemv_q8[%d] N=%lld K=%lld%s%s", idx, (long long)N, (long long)K,
             with_bias ? " +bias" : "", const_every ? " cgrp" : "");
    gt_check(name, yb.contents, ref, N, 1e-4);
    free(ref); free(xf); free(xh); free(bias);
    free_weights(&t);
}

static void case_q8_mul(int64_t N, int64_t K, int epi, int with_bias) {
    weights_t t = { N, K, gt_fill(N * K), NULL, NULL, nil, nil };
    size_t ab = nn_quant_region_a_bytes(8, N, K), bb = nn_quant_region_b_bytes(N, K);
    t.ra = malloc(ab); t.rb = malloc(bb);
    if (nn_quant_affine(t.w, N, K, 8, t.ra, t.rb) != 0) { fprintf(stderr, "quant failed\n"); exit(1); }
    t.A = gt_buf(t.ra, ab); t.B = gt_buf(t.rb, bb);

    float *xf, *bias = gt_fill(N);
    uint16_t *xh = gt_fill_f16(K, &xf);
    int64_t nout = N / 2;
    id<MTLBuffer> xb = gt_buf(xh, (size_t)K * 2), biasb = gt_buf(bias, (size_t)N * 4);
    id<MTLBuffer> yb = gt_buf(NULL, (size_t)nout * 2);
    nn_gemv_args args = { (int32_t)N, (int32_t)K, 1, (int32_t)K, (int32_t)nout };
    run_gemv(pipe_for("gemv_q8", with_bias, epi), &t, xb, biasb, yb, args,
             (NSUInteger)((nout + NN_GEMV_MUL_OUT_PER_TG - 1) / NN_GEMV_MUL_OUT_PER_TG));

    float *rows = malloc((size_t)N * 4), *ref = malloc((size_t)nout * 4);
    nn_ref_gemv_q8((const uint8_t *)t.ra, (const uint32_t *)t.rb, N, K, xf, with_bias ? (const float *)bias : NULL, rows);
    for (int64_t j = 0; j < N / 128; j++)
        for (int64_t i = 0; i < 64; i++) {
            double g = rows[j * 128 + i], u = rows[j * 128 + 64 + i], a;
            if (epi == NN_EPI_SILU_MUL) a = g / (1.0 + exp(-g));
            else a = 0.5 * g * (1.0 + tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)));
            ref[j * 64 + i] = (float)(a * u);
        }
    float *got = gt_f16_to_f32(yb.contents, nout);
    char name[96];
    snprintf(name, sizeof name, "gemv_q8 %s N=%lld K=%lld%s", epi == NN_EPI_SILU_MUL ? "silu_mul" : "gelu_mul",
             (long long)N, (long long)K, with_bias ? " +bias" : "");
    gt_check(name, got, ref, nout, 2e-3);
    free(got); free(rows); free(ref); free(xf); free(xh); free(bias);
    free_weights(&t);
}

static void case_nb(int64_t N, int64_t K, int B, int with_bias) {
    weights_t t = make_weights(N, K, 0);
    int64_t ldx = K + 12, ldy = N + 5;
    float *xf, *bias = gt_fill(N);
    uint16_t *xh = gt_fill_f16(ldx * B, &xf);
    id<MTLBuffer> xb = gt_buf(xh, (size_t)(ldx * B) * 2), bb = gt_buf(bias, (size_t)N * 4);
    id<MTLBuffer> yb = gt_buf(NULL, (size_t)(ldy * B) * 4);
    nn_gemv_args args = { (int32_t)N, (int32_t)K, B, (int32_t)ldx, (int32_t)ldy };
    run_gemv(pipe_for("gemv_q4_nb", with_bias, NN_EPI_STORE_F32), &t, xb, bb, yb, args,
             (NSUInteger)((N + NN_GEMV_ROWS_PER_TG - 1) / NN_GEMV_ROWS_PER_TG));

    float *ref = malloc((size_t)N * 4);
    const float *y = yb.contents;
    for (int b = 0; b < B; b++) {
        nn_ref_gemv_q4(t.ra, t.rb, N, K, xf + b * ldx, with_bias ? bias : NULL, ref);
        char name[96];
        snprintf(name, sizeof name, "gemv_q4_nb N=%lld K=%lld B=%d%s row %d", (long long)N, (long long)K, B,
                 with_bias ? " +bias" : "", b);
        gt_check(name, y + b * ldy, ref, N, 1e-4);
    }
    free(ref); free(xf); free(xh); free(bias);
    free_weights(&t);
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--mutate") == 0 && strcmp(argv[2], "nibble") == 0) mutate = 1;
    else if (argc != 1) { fprintf(stderr, "usage: t_gemv [--mutate nibble]\n"); return 2; }
    gt_init();
    gt_seed(0x6E6F6D6E6F6D5F67ull);

    case_store(0, 1, 64, 0, 0, NN_EPI_STORE_F32);
    case_store(1, 1, 64, 0, 1, NN_EPI_STORE_F32);
    case_store(2, 7, 128, 1, 1, NN_EPI_STORE_F32);
    case_store(3, 31, 192, 3, 0, NN_EPI_STORE_F32);
    case_store(4, 33, 896, 2, 1, NN_EPI_STORE_F32);
    case_store(5, 130, 1536, 5, 0, NN_EPI_STORE_F32);
    case_store(6, 2047, 8960, 7, 1, NN_EPI_STORE_F32);
    case_store(7, 64, 64, 1, 0, NN_EPI_STORE_F32);
    for (int i = 8; i < 200; i++) {
        int64_t N = 1 + (int64_t)((gt_frand() + 1.0f) * 0.5f * 2048.0f);
        if (N > 2048) N = 2048;
        int64_t K = K_SET[(int)((gt_frand() + 1.0f) * 0.5f * K_SET_N) % K_SET_N];
        int const_every = (i % 9 == 0) ? 3 + i % 5 : 0;
        case_store(i, N, K, const_every, i & 1, NN_EPI_STORE_F32);
    }
    case_store(200, 1, 64, 0, 1, NN_EPI_STORE_F16);
    case_store(201, 29, 192, 2, 0, NN_EPI_STORE_F16);
    case_store(202, 1000, 896, 0, 1, NN_EPI_STORE_F16);
    case_store(203, 2048, 1536, 4, 1, NN_EPI_STORE_F16);
    case_store(204, 1536, 8960, 0, 0, NN_EPI_STORE_F16);
    for (int i = 205; i < 240; i++) {
        int64_t N = 1 + (int64_t)((gt_frand() + 1.0f) * 0.5f * 2048.0f);
        if (N > 2048) N = 2048;
        int64_t K = K_SET[(int)((gt_frand() + 1.0f) * 0.5f * K_SET_N) % K_SET_N];
        case_store(i, N, K, (i % 7 == 0) ? 4 : 0, i & 1, NN_EPI_STORE_F16);
    }

    static const int64_t MUL_N[] = { 128, 256, 17920 }, MUL_K[] = { 64, 1536 };
    for (int e = NN_EPI_SILU_MUL; e <= NN_EPI_GELU_MUL; e++)
        for (int n = 0; n < 3; n++)
            for (int k = 0; k < 2; k++) case_mul(MUL_N[n], MUL_K[k], e, (n + k) & 1);

    static const int64_t NB_SHAPES[][2] = { { 130, 640 }, { 1536, 8960 }, { 2048, 1536 } };
    static const int NB_B[] = { 1, 2, 5, 8 };
    for (int s = 0; s < 3; s++)
        for (int b = 0; b < 4; b++) case_nb(NB_SHAPES[s][0], NB_SHAPES[s][1], NB_B[b], (s + b) & 1);

    case_q8(0, 1, 64, 0, 0);
    case_q8(1, 7, 128, 1, 1);
    case_q8(2, 33, 896, 2, 0);
    case_q8(3, 130, 1536, 5, 1);
    case_q8(4, 2048, 1536, 0, 0);
    case_q8(5, 1536, 8960, 3, 1);
    case_q8(6, 151936, 1536, 0, 0);
    case_q8_mul(17920, 1536, NN_EPI_SILU_MUL, 0);
    case_q8_mul(17920, 1536, NN_EPI_SILU_MUL, 1);

    return gt_finish(mutate ? "t_gemv (mutated: expected to fail)" : "t_gemv");
}
