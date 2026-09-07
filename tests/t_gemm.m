/* t_gemm - gemm_q4_bf16 (and the gemm_bf16 / gemm_q4_bf16_deq A/B variants) vs the
 * f64 reference. `--mutate guard|group` must fail; `--quick` runs the small shapes only. */
#include "gpu_test.h"
#include "ref/ref_kernels.h"

#include <dispatch/dispatch.h>
#include <time.h>

static int mutate;
static double ref_seconds;
static const char *variant_of_tile[] = { "32x64", "64x128" };

static double now(void) { return (double)clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) * 1e-9; }

static id<MTLComputePipelineState> pipe_for(const char *fn, int bias, int epi, int tile) {
    nn_fc_t fcs[4] = {
        { NN_FC_GEMM_BIAS, 1, bias }, { NN_FC_GEMM_EPI, 0, epi }, { NN_FC_GEMM_TILE, 0, tile },
        { NN_FC_GEMM_MUTATE, 0, mutate },
    };
    return gt_pipeline(fn, fcs, mutate ? 4 : 3);
}

static int is_mul(int epi) { return epi == NN_GEMM_EPI_SILU_MUL || epi == NN_GEMM_EPI_GELU_MUL; }

static void dispatch_gemm(id<MTLComputePipelineState> p, id<MTLBuffer> A, id<MTLBuffer> B, id<MTLBuffer> X,
                          id<MTLBuffer> bias, id<MTLBuffer> Y, nn_gemm_args args, int tile, int epi) {
    const int BM = tile == NN_GEMM_TILE_64x128 ? 64 : 32;
    const int BN = (tile == NN_GEMM_TILE_64x128 || is_mul(epi)) ? 128 : 64;
    const NSUInteger tg = tile == NN_GEMM_TILE_64x128 ? NN_GEMM_TG_64x128 : NN_GEMM_TG_32x64;
    gt_dispatch_t d = gt_begin(p);
    [d.enc setBuffer:A offset:0 atIndex:0];
    [d.enc setBuffer:B offset:0 atIndex:1];
    [d.enc setBuffer:X offset:0 atIndex:2];
    [d.enc setBuffer:bias offset:0 atIndex:3];
    [d.enc setBuffer:Y offset:0 atIndex:4];
    [d.enc setBytes:&args length:sizeof args atIndex:5];
    gt_run(d, (NSUInteger)((args.N + BN - 1) / BN), (NSUInteger)((args.T + BM - 1) / BM), tg);
}

/* max over rows of ||got - want||_2 / ||want||_2 */
static double row_err(const float *got, int ldg, const float *want, int ldw, int T, int cols) {
    double worst = 0;
    for (int t = 0; t < T; t++) {
        double e = 0, n = 0;
        for (int c = 0; c < cols; c++) {
            double d = (double)got[(size_t)t * ldg + c] - (double)want[(size_t)t * ldw + c];
            e += d * d;
            n += (double)want[(size_t)t * ldw + c] * (double)want[(size_t)t * ldw + c];
        }
        double r = n > 0 ? sqrt(e / n) : sqrt(e);
        if (r != r) r = INFINITY;
        if (r > worst) worst = r;
    }
    return worst;
}

static double worst_seen[8];

static void check_rows(const char *name, int epi, const float *got, int ldg, const float *want, int ldw,
                       int T, int cols, double tol) {
    double e = row_err(got, ldg, want, ldw, T, cols);
    int ok = e <= tol;
    if (e > worst_seen[epi]) worst_seen[epi] = e;
    printf("%-52s %s  max_row_err=%.3e (tol %.0e)\n", name, ok ? "ok  " : "FAIL", e, tol);
    if (!ok) gt_fails++;
}

static void ref_gemm(const float *x, int T, const uint32_t *a, const uint32_t *b, int N, int K, float *y) {
    double t0 = now();
    size_t chunks = (size_t)(T < 64 ? T : 64);
    dispatch_apply(chunks, DISPATCH_APPLY_AUTO, ^(size_t c) {
        int r0 = (int)(c * (size_t)T / chunks), r1 = (int)((c + 1) * (size_t)T / chunks);
        if (r1 > r0) nn_ref_gemm_q4(x + (size_t)r0 * K, r1 - r0, a, b, N, K, NULL, y + (size_t)r0 * N);
    });
    ref_seconds += now() - t0;
}

/* f64 GEMM over explicit f32 weights (bf16-exact values for the A/B kernels) */
static void ref_gemm_w(const float *x, int T, const float *w, int N, int K, float *y) {
    size_t chunks = (size_t)(T < 64 ? T : 64);
    dispatch_apply(chunks, DISPATCH_APPLY_AUTO, ^(size_t c) {
        int r0 = (int)(c * (size_t)T / chunks), r1 = (int)((c + 1) * (size_t)T / chunks);
        for (int t = r0; t < r1; t++)
            for (int n = 0; n < N; n++) {
                double acc = 0;
                for (int k = 0; k < K; k++) acc += (double)x[(size_t)t * K + k] * (double)w[(size_t)n * K + k];
                y[(size_t)t * N + n] = (float)acc;
            }
    });
}

typedef struct {
    int T, N, K, ldx, ldy;
    uint16_t *xb;          /* [T][ldx] bf16 */
    float *xf;             /* [T][K] the same values as f32 */
    id<MTLBuffer> X;
} act_t;

static act_t make_act(int T, int K, int ldx) {
    act_t a = { T, 0, K, ldx, 0, NULL, NULL, nil };
    a.xb = malloc((size_t)T * ldx * 2);
    a.xf = malloc((size_t)T * K * 4);
    for (size_t i = 0; i < (size_t)T * ldx; i++) a.xb[i] = gt_f32_to_bf16(gt_frand());
    for (int t = 0; t < T; t++)
        for (int k = 0; k < K; k++) a.xf[(size_t)t * K + k] = gt_bf16_to_f32(a.xb[(size_t)t * ldx + k]);
    a.X = gt_buf(a.xb, (size_t)T * ldx * 2);
    return a;
}

static void free_act(act_t *a) { free(a->xb); free(a->xf); a->X = nil; }

static const float PAD = 12345.0f;

static id<MTLBuffer> out_buf(size_t elems, int elem_bytes) {
    id<MTLBuffer> Y = gt_buf(NULL, (elems + 512) * (size_t)elem_bytes);
    if (elem_bytes == 4) { float *p = Y.contents; for (size_t i = 0; i < elems + 512; i++) p[i] = PAD; }
    else { uint16_t *p = Y.contents; for (size_t i = 0; i < elems + 512; i++) p[i] = gt_f32_to_bf16(PAD); }
    return Y;
}

static float *bf16_out_to_f32(id<MTLBuffer> Y, size_t elems) {
    const uint16_t *p = Y.contents;
    float *f = malloc(elems * 4);
    for (size_t i = 0; i < elems; i++) f[i] = gt_bf16_to_f32(p[i]);
    return f;
}

static int pad_clean(id<MTLBuffer> Y, int T, int N, int ldy) {
    const float *p = Y.contents;
    for (int t = 0; t < T; t++)
        for (int c = N; c < ldy; c++)
            if (p[(size_t)t * ldy + c] != PAD) return 0;
    return 1;
}

/* the full epilogue matrix on one (N, K) weight and one activation set */
static void run_shape(const char *fn, act_t *act, id<MTLBuffer> A, id<MTLBuffer> B, id<MTLBuffer> bias,
                      const float *biasf, const float *yref, int N, int with_mul, int strided) {
    const int T = act->T, K = act->K, ldy = strided ? N + 32 : N;
    char name[128];
    nn_gemm_args args = { T, N, K, act->ldx, ldy };
    float *yref_b = malloc((size_t)T * N * 4);
    for (int t = 0; t < T; t++)
        for (int n = 0; n < N; n++) yref_b[(size_t)t * N + n] = yref[(size_t)t * N + n] + biasf[n];

    for (int tile = 0; tile < 2; tile++) {
        for (int b = 0; b < 2; b++) {
            id<MTLBuffer> Y = out_buf((size_t)T * ldy, 4);
            dispatch_gemm(pipe_for(fn, b, NN_GEMM_EPI_STORE_F32, tile), A, B, act->X, bias, Y, args, tile,
                          NN_GEMM_EPI_STORE_F32);
            snprintf(name, sizeof name, "%s T=%d N=%d K=%d %s f32%s%s", fn, T, N, K, variant_of_tile[tile],
                     b ? " +bias" : "", strided ? " strided" : "");
            check_rows(name, NN_GEMM_EPI_STORE_F32, Y.contents, ldy, b ? yref_b : yref, N, T, N, 1e-3);
            if (strided) {
                snprintf(name, sizeof name, "%s T=%d N=%d %s pad columns untouched", fn, T, N, variant_of_tile[tile]);
                gt_expect(name, pad_clean(Y, T, N, ldy));
            }
        }
        {
            id<MTLBuffer> Y = out_buf((size_t)T * ldy, 2);
            dispatch_gemm(pipe_for(fn, 0, NN_GEMM_EPI_STORE_BF16, tile), A, B, act->X, bias, Y, args, tile,
                          NN_GEMM_EPI_STORE_BF16);
            float *got = bf16_out_to_f32(Y, (size_t)T * ldy);
            snprintf(name, sizeof name, "%s T=%d N=%d K=%d %s bf16", fn, T, N, K, variant_of_tile[tile]);
            check_rows(name, NN_GEMM_EPI_STORE_BF16, got, ldy, yref, N, T, N, 8e-3);
            free(got);
        }
        {
            id<MTLBuffer> Y = out_buf((size_t)T * ldy, 4);
            float *before = malloc((size_t)T * ldy * 4);
            float *yp = Y.contents;
            for (size_t i = 0; i < (size_t)T * ldy; i++) { yp[i] = gt_frand() * 4.0f; before[i] = yp[i]; }
            dispatch_gemm(pipe_for(fn, 1, NN_GEMM_EPI_RESID_F32, tile), A, B, act->X, bias, Y, args, tile,
                          NN_GEMM_EPI_RESID_F32);
            float *delta = malloc((size_t)T * ldy * 4);
            for (size_t i = 0; i < (size_t)T * ldy; i++) delta[i] = yp[i] - before[i];
            snprintf(name, sizeof name, "%s T=%d N=%d K=%d %s resid +bias", fn, T, N, K, variant_of_tile[tile]);
            check_rows(name, NN_GEMM_EPI_RESID_F32, delta, ldy, yref_b, N, T, N, 1e-3);
            free(before); free(delta);
        }
        if (with_mul) {
            const int nout = N / 2;
            float *want = malloc((size_t)T * nout * 4);
            for (int epi = NN_GEMM_EPI_SILU_MUL; epi <= NN_GEMM_EPI_GELU_MUL; epi++) {
                for (int t = 0; t < T; t++)
                    for (int j = 0; j < N / 128; j++)
                        for (int c = 0; c < 64; c++) {
                            double g = yref[(size_t)t * N + 128 * j + c], u = yref[(size_t)t * N + 128 * j + 64 + c];
                            double a = epi == NN_GEMM_EPI_SILU_MUL
                                ? g / (1.0 + exp(-g))
                                : 0.5 * g * (1.0 + tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)));
                            want[(size_t)t * nout + 64 * j + c] = (float)(a * u);
                        }
                id<MTLBuffer> Y = out_buf((size_t)T * nout, 2);
                nn_gemm_args margs = { T, N, K, act->ldx, nout };
                dispatch_gemm(pipe_for(fn, 0, epi, tile), A, B, act->X, bias, Y, margs, tile, epi);
                float *got = bf16_out_to_f32(Y, (size_t)T * nout);
                snprintf(name, sizeof name, "%s T=%d N=%d K=%d %s %s_mul", fn, T, N, K, variant_of_tile[tile],
                         epi == NN_GEMM_EPI_SILU_MUL ? "silu" : "gelu");
                check_rows(name, epi, got, nout, want, nout, T, nout, 1e-2);
                free(got);
            }
            free(want);
        }
    }
    free(yref_b);
}

static void print_pipeline_info(void) {
    for (int tile = 0; tile < 2; tile++) {
        id<MTLComputePipelineState> p = pipe_for("gemm_q4_bf16", 0, NN_GEMM_EPI_STORE_F32, tile);
        id<MTLComputePipelineState> pm = pipe_for("gemm_q4_bf16", 0, NN_GEMM_EPI_SILU_MUL, tile);
        printf("gemm_q4_bf16 %s: tg_mem=%lu B max_threads=%lu | silu_mul: tg_mem=%lu B max_threads=%lu\n",
               variant_of_tile[tile], (unsigned long)p.staticThreadgroupMemoryLength,
               (unsigned long)p.maxTotalThreadsPerThreadgroup, (unsigned long)pm.staticThreadgroupMemoryLength,
               (unsigned long)pm.maxTotalThreadsPerThreadgroup);
    }
}

/* A/B kernels on explicit bf16 weights: gemm_bf16 reads them directly, gemm_q4_bf16_deq
 * rounds the dequantized Q4 values to bf16 in its loader, so both match the bf16-weight f64 GEMM */
static void run_ab(int T, int N, int K) {
    float *w; id<MTLBuffer> A, B;
    gt_quantize(N, K, 4, &w, &A, &B);
    float *wd = malloc((size_t)N * K * 4);
    nn_ref_dequant_q4(A.contents, B.contents, N, K, wd);
    uint16_t *wb = malloc((size_t)N * K * 2);
    for (size_t i = 0; i < (size_t)N * K; i++) { wb[i] = gt_f32_to_bf16(wd[i]); wd[i] = gt_bf16_to_f32(wb[i]); }
    id<MTLBuffer> Wb = gt_buf(wb, (size_t)N * K * 2);
    act_t act = make_act(T, K, K);
    float *want = malloc((size_t)T * N * 4), *want_q4 = malloc((size_t)T * N * 4);
    ref_gemm_w(act.xf, T, wd, N, K, want);
    ref_gemm(act.xf, T, A.contents, B.contents, N, K, want_q4);
    id<MTLBuffer> dummy = gt_buf(NULL, 16);
    nn_gemm_args args = { T, N, K, K, N };
    char name[128];
    for (int tile = 0; tile < 2; tile++) {
        id<MTLBuffer> Y = out_buf((size_t)T * N, 4);
        dispatch_gemm(pipe_for("gemm_bf16", 0, NN_GEMM_EPI_STORE_F32, tile), Wb, dummy, act.X, dummy, Y, args, tile,
                      NN_GEMM_EPI_STORE_F32);
        snprintf(name, sizeof name, "gemm_bf16 T=%d N=%d K=%d %s f32 (bf16 W ref)", T, N, K, variant_of_tile[tile]);
        check_rows(name, NN_GEMM_EPI_STORE_F32, Y.contents, N, want, N, T, N, 1e-3);

        id<MTLBuffer> Y2 = out_buf((size_t)T * N, 4);
        dispatch_gemm(pipe_for("gemm_q4_bf16_deq", 0, NN_GEMM_EPI_STORE_F32, tile), A, B, act.X, dummy, Y2, args,
                      tile, NN_GEMM_EPI_STORE_F32);
        snprintf(name, sizeof name, "gemm_q4_bf16_deq T=%d N=%d K=%d %s f32 (bf16 W ref)", T, N, K,
                 variant_of_tile[tile]);
        check_rows(name, NN_GEMM_EPI_STORE_F32, Y2.contents, N, want, N, T, N, 1e-3);
        printf("  info: gemm_q4_bf16_deq vs f32-weight reference: max_row_err=%.3e (bf16 weight rounding)\n",
               row_err(Y2.contents, N, want_q4, N, T, N));
    }
    free(w); free(wd); free(wb); free(want); free(want_q4);
    free_act(&act);
}

int main(int argc, char **argv) {
    int quick = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--quick") == 0) quick = 1;
        else if (strcmp(argv[i], "--mutate") == 0 && i + 1 < argc) {
            i++;
            if (strcmp(argv[i], "guard") == 0) mutate = 1;
            else if (strcmp(argv[i], "group") == 0) mutate = 2;
            else { fprintf(stderr, "unknown mutation %s\n", argv[i]); return 2; }
        } else { fprintf(stderr, "usage: t_gemm [--quick] [--mutate guard|group]\n"); return 2; }
    }
    gt_init();
    gt_seed(0x5EED5EEDu);
    print_pipeline_info();

    const int shapes[][2] = { { 100, 128 }, { 1536, 1536 }, { 2048, 1536 }, { 1536, 8960 }, { 896, 4864 } };
    const int Ts[] = { 1, 7, 64, 100, 512 };
    const int nshapes = quick ? 2 : 5, nT = quick ? 3 : 5;
    double t_start = now();

    for (int s = 0; s < nshapes; s++) {
        const int N = shapes[s][0], K = shapes[s][1];
        float *w; id<MTLBuffer> A, B;
        gt_quantize(N, K, 4, &w, &A, &B);
        float *biasf = gt_fill(N);
        id<MTLBuffer> bias = gt_buf(biasf, (size_t)N * 4);
        for (int ti = 0; ti < nT; ti++) {
            const int T = Ts[ti];
            const int strided = (s == 0 && T == 7) || (s == 1 && T == 100);
            act_t act = make_act(T, K, strided ? K + 64 : K);
            float *yref = malloc((size_t)T * N * 4);
            ref_gemm(act.xf, T, A.contents, B.contents, N, K, yref);
            run_shape("gemm_q4_bf16", &act, A, B, bias, biasf, yref, N, 0, strided);
            free(yref);
            free_act(&act);
        }
        free(w); free(biasf);
    }
    if (!quick) {
        const int N = 17920, K = 1536;
        float *w; id<MTLBuffer> A, B;
        gt_quantize(N, K, 4, &w, &A, &B);
        float *biasf = gt_fill(N);
        id<MTLBuffer> bias = gt_buf(biasf, (size_t)N * 4);
        const int Tbig[] = { 7, 64 };
        for (int ti = 0; ti < 2; ti++) {
            act_t act = make_act(Tbig[ti], K, K);
            float *yref = malloc((size_t)Tbig[ti] * N * 4);
            ref_gemm(act.xf, Tbig[ti], A.contents, B.contents, N, K, yref);
            run_shape("gemm_q4_bf16", &act, A, B, bias, biasf, yref, N, Tbig[ti] == 7, 0);
            free(yref);
            free_act(&act);
        }
        free(w); free(biasf);
    }
    run_ab(7, 100, 128);
    if (!quick) run_ab(64, 1536, 1536);

    printf("reference time %.1f s (parallel f64), total %.1f s\n", ref_seconds, now() - t_start);
    printf("worst row error: f32 %.3e | bf16 %.3e | resid %.3e | silu %.3e | gelu %.3e\n",
           worst_seen[NN_GEMM_EPI_STORE_F32], worst_seen[NN_GEMM_EPI_STORE_BF16], worst_seen[NN_GEMM_EPI_RESID_F32],
           worst_seen[NN_GEMM_EPI_SILU_MUL], worst_seen[NN_GEMM_EPI_GELU_MUL]);
    return gt_finish(mutate ? "t_gemm (mutated)" : "t_gemm");
}
