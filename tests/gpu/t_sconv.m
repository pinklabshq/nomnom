#include "gpu/gpu_test.h"
#include "ref/ref_attn.h"

/* f32 outputs (r = base + a'): a' is bf16, so a rounding flip of the conv sum moves r by one bf16
 * step of a' = want - base; at most max_frac of the elements may differ */
static void check_r(const char *name, const float *got, const float *want, const float *base, int64_t n,
                    double max_frac) {
    int64_t diff = 0, bad = 0;
    double worst = 0;
    for (int64_t i = 0; i < n; i++) {
        const double e = fabs((double)got[i] - (double)want[i]);
        const double a = (double)want[i] - (base ? (double)base[i] : 0.0);
        const double step = a == 0 ? 0 : ldexp(1.0, ilogb(a) - 7);
        if (got[i] != want[i]) diff++;
        if (!(e <= step)) bad++;
        if (e > worst || e != e) worst = e != e ? INFINITY : e;
    }
    const int ok = bad == 0 && (double)diff <= max_frac * (double)n;
    printf("%-44s %s  max_abs_err=%.3e differ=%lld/%lld bad=%lld\n", name, ok ? "ok  " : "FAIL", worst,
           (long long)diff, (long long)n, (long long)bad);
    if (!ok) gt_fails++;
}

/* `steps` tokens through one conv; mode attn (base h or none at a block boundary, f32 out) or mlp
 * (base r, bf16 out). The state starts at zero, as at sequence start. */
static void case_sconv(const char *what, int64_t C, int has_base, int round, int steps) {
    uint16_t *w = malloc((size_t)C * 8);
    gt_fill_bf16(w, C * 4, 0.7f);
    id<MTLBuffer> wb = gt_buf(w, (size_t)C * 8), sb = gt_buf(NULL, (size_t)C * 12);
    id<MTLBuffer> xb = gt_buf(NULL, (size_t)C * 4), bb = gt_buf(NULL, (size_t)C * 4), ob = gt_buf(NULL, (size_t)C * 4);
    float *state = calloc((size_t)C * 3, 4), *want = malloc((size_t)C * 4);
    nn_fc_t fc[1] = { { NN_FC_SCONV_MUTATE, 1, gt_mutate } };
    id<MTLComputePipelineState> p = gt_pipeline("sconv_res", fc, 1);
    nn_sconv_args args = { (int32_t)C, has_base, round };
    for (int st = 0; st < steps; st++) {
        float *x = xb.contents, *b = bb.contents;
        for (int64_t c = 0; c < C; c++) {
            x[c] = nn_ref_bf16_round(gt_frand() * 3.0f);
            b[c] = round ? gt_frand() * 5.0f : nn_ref_bf16_round(gt_frand() * 5.0f);
        }
        gt_dispatch_t d = gt_begin(p);
        [d.enc setBuffer:xb offset:0 atIndex:NN_SCONV_BUF_X];
        [d.enc setBuffer:wb offset:0 atIndex:NN_SCONV_BUF_W];
        [d.enc setBuffer:sb offset:0 atIndex:NN_SCONV_BUF_STATE];
        [d.enc setBuffer:bb offset:0 atIndex:NN_SCONV_BUF_BASE];
        [d.enc setBuffer:ob offset:0 atIndex:NN_SCONV_BUF_OUT];
        [d.enc setBytes:&args length:sizeof args atIndex:NN_SCONV_BUF_ARGS];
        gt_run(d, (NSUInteger)((C + NN_SCONV_TG - 1) / NN_SCONV_TG), 1, NN_SCONV_TG);

        nn_ref_sconv_res(x, w, state, has_base ? b : NULL, C, round, want);
        char nm[128];
        snprintf(nm, sizeof nm, "sconv_res %s C=%lld step %d", what, (long long)C, st);
        if (round) gt_check_bf16(nm, ob.contents, want, C, 0.01);
        else check_r(nm, ob.contents, want, has_base ? b : NULL, C, 0.01);
    }
    char nm[128];
    snprintf(nm, sizeof nm, "sconv_res %s conv state", what);
    gt_expect(nm, memcmp(sb.contents, state, (size_t)C * 12) == 0);
    free(w); free(state); free(want);
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    /* Inkling-2-Mini D 2304; tiny D 256 */
    case_sconv("real attn", 2304, 1, 0, 5);
    case_sconv("real attn boundary", 2304, 0, 0, 5);
    case_sconv("real mlp", 2304, 1, 1, 5);
    case_sconv("tiny attn", 256, 1, 0, 5);
    case_sconv("tiny attn boundary", 256, 0, 0, 5);
    case_sconv("tiny mlp", 256, 1, 1, 5);
    return gt_finish("t_sconv");
}
