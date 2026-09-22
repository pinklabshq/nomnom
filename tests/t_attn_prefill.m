/* t_attn_prefill - flash prefill attention against the f64 reference (ctx 4096).
 *   t_attn_prefill                   all fixtures
 *   t_attn_prefill --mutate causal   kernel includes key pos0+t+1; must fail */
#include "gpu_test.h"
#include "ref/ref_attn.h"
#include "ref/ref_kernels.h"

#define CTX 4096

static int g_mutate;

static id<MTLComputePipelineState> pf_pipe(int D) {
    nn_fc_t fc[3] = { { NN_FC_ATTN_D, 0, D }, { NN_FC_ATTN_SOFTCAP, 1, 0 }, { NN_FC_ATTN_MUTATE, 0, g_mutate } };
    return gt_pipeline("attn_prefill", fc, g_mutate ? 3 : 2);
}

static void run_pf(id<MTLBuffer> q, id<MTLBuffer> K, id<MTLBuffer> V, id<MTLBuffer> att, nn_attn_prefill_args a) {
    gt_dispatch_t d = gt_begin(pf_pipe(a.D));
    [d.enc setBuffer:q offset:0 atIndex:0];
    [d.enc setBuffer:K offset:0 atIndex:1];
    [d.enc setBuffer:V offset:0 atIndex:2];
    [d.enc setBuffer:att offset:0 atIndex:3];
    [d.enc setBytes:&a length:sizeof a atIndex:4];
    gt_run(d, (NSUInteger)((a.T + 31) / 32), (NSUInteger)a.n_heads, 128);
}

static double bf16_half_ulp(float w) {
    if (w == 0) return 0;
    int e;
    frexp(fabs((double)w), &e);
    return ldexp(1.0, e - 9);
}

/* |got - want| - half a bf16 ulp of |want| must be <= tol */
static void check_bf16(const char *name, const uint16_t *got, const float *want, int64_t n, double tol, int64_t row_len) {
    double worst = -1, worst_raw = 0;
    int64_t wi = 0;
    /* per-row-block (32 query rows = one threadgroup) worst error, for
     * debugging multi-threadgroup failures (issue #60) */
    const int nblk = (int)((n / row_len + 31) / 32);
    double bw[64] = {0}; int64_t bworst[64] = {0};
    for (int64_t i = 0; i < n; i++) {
        const double g = gt_bf16_to_f32(got[i]);
        double d = fabs(g - (double)want[i]);
        if (d != d) d = INFINITY;
        const int blk = (int)((i / row_len) / 32);
        if (blk < 64 && d > bw[blk]) { bw[blk] = d; bworst[blk] = i; }
        const double x = d - bf16_half_ulp(want[i]);
        if (x > worst) { worst = x; worst_raw = d; wi = i; }
    }
    const int ok = worst <= tol;
    printf("%-52s %s  max(|err|-ulp/2)=%.3e  |err|=%.3e at %lld  got=%g want=%g\n", name, ok ? "ok  " : "FAIL",
           worst, worst_raw, (long long)wi, (double)gt_bf16_to_f32(got[wi]), (double)want[wi]);
    if (!ok)
        for (int b = 0; b < nblk && b < 64; b++)
            if (bw[b] > tol)
                printf("  block %d (rows %d..%d): worst |err|=%.3e at row %lld\n",
                       b, b * 32, b * 32 + 31, bw[b], (long long)(bworst[b] / row_len));
    if (!ok) gt_fails++;
}

static void case_pf(int T, int pos0, int D, int n_heads, int n_kv, int window, int poison_future) {
    const int64_t slab = (int64_t)n_kv * CTX * D, nq = (int64_t)T * n_heads * D;
    uint16_t *K = gt_fill_f16(slab, NULL), *V = gt_fill_f16(slab, NULL);
    uint16_t *qb = malloc((size_t)nq * 2);
    float *qf = malloc((size_t)nq * 4);
    for (int64_t i = 0; i < nq; i++) { qb[i] = gt_f32_to_bf16(gt_frand()); qf[i] = gt_bf16_to_f32(qb[i]); }
    const float scale = 1.0f / sqrtf((float)D);
    float *want = malloc((size_t)nq * 4);
    if (window > 0) nn_ref_attn(qf, T, pos0, K, V, n_heads, n_kv, D, CTX, window, scale, 0.0f, want);
    else nn_ref_attn_prefill(qf, K, V, T, n_heads, n_kv, D, pos0, want);

    id<MTLBuffer> bq = gt_buf(qb, (size_t)nq * 2), bK = gt_buf(K, (size_t)slab * 2), bV = gt_buf(V, (size_t)slab * 2);
    id<MTLBuffer> batt = gt_buf(NULL, (size_t)nq * 2);
    memset(batt.contents, 0x7f, (size_t)nq * 2);
    nn_attn_prefill_args a = { T, pos0, n_heads, n_kv, D, CTX, window, scale, 0.0f };
    run_pf(bq, bK, bV, batt, a);
    char nm[96];
    snprintf(nm, sizeof nm, "attn_prefill T=%d pos0=%d D=%d H=%d KV=%d win=%d", T, pos0, D, n_heads, n_kv, window);
    check_bf16(nm, batt.contents, want, nq, 2e-3, (int64_t)n_heads * D);

    if (poison_future) {
        uint16_t *clean = malloc((size_t)nq * 2);
        memcpy(clean, batt.contents, (size_t)nq * 2);
        const uint16_t big = nn_f32_to_f16(1e4f);
        uint16_t *Kp = bK.contents, *Vp = bV.contents;
        for (int g = 0; g < n_kv; g++)
            for (int p = pos0 + T; p < CTX; p++)
                for (int d = 0; d < D; d++) {
                    Kp[((int64_t)g * CTX + p) * D + d] = big;
                    Vp[((int64_t)g * CTX + p) * D + d] = big;
                }
        run_pf(bq, bK, bV, batt, a);
        char n2[128];
        snprintf(n2, sizeof n2, "%s future keys poisoned: identical", nm);
        gt_expect(n2, memcmp(clean, batt.contents, (size_t)nq * 2) == 0);
        free(clean);
    }
    free(K); free(V); free(qb); free(qf); free(want);
}

static void case_ref_agreement(void) {
    const int T = 40, pos0 = 9, D = 128, H = 12, KV = 2;
    const int64_t slab = (int64_t)KV * CTX * D, nq = (int64_t)T * H * D;
    uint16_t *K = gt_fill_f16(slab, NULL), *V = gt_fill_f16(slab, NULL);
    float *q = gt_fill(nq), *a = malloc((size_t)nq * 4), *b = malloc((size_t)nq * 4);
    nn_ref_attn_prefill(q, K, V, T, H, KV, D, pos0, a);
    nn_ref_attn(q, T, pos0, K, V, H, KV, D, CTX, 0, 1.0f / sqrtf((float)D), 0.0f, b);
    gt_check("nn_ref_attn vs nn_ref_attn_prefill", b, a, nq, 1e-6);
    free(K); free(V); free(q); free(a); free(b);
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--mutate") == 0 && strcmp(argv[2], "causal") == 0) g_mutate = 1;
    else if (argc != 1) { fprintf(stderr, "usage: t_attn_prefill [--mutate causal]\n"); return 2; }
    gt_init();
    case_ref_agreement();
    const int Ts[6] = { 1, 31, 32, 33, 100, 512 };
    const int p0s[3] = { 0, 5, 700 };
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 3; j++) case_pf(Ts[i], p0s[j], 128, 12, 2, 0, Ts[i] == 100);
    case_pf(100, 5, 64, 2, 2, 0, 1);
    case_pf(100, 5, 256, 2, 2, 0, 1);
    case_pf(70, 3, 96, 4, 2, 0, 0);
    case_pf(100, 700, 128, 12, 2, 64, 0);
    return gt_finish(g_mutate ? "t_attn_prefill (mutated: expected to fail)" : "t_attn_prefill");
}
