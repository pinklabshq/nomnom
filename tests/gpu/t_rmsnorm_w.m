#include "gpu/gpu_test.h"

/* n vectors of D; per_gamma gives each vector its own gamma (gamma_stride = D) */
static void case_rmsw(const char *what, int64_t D, int n, int per_gamma, float xscale) {
    const float eps = 1e-6f;
    const int ng = per_gamma ? n : 1;
    float *x = gt_fill_act(n * D, xscale);
    uint16_t *gamma = malloc((size_t)(ng * D) * 2);
    gt_fill_bf16(gamma, ng * D, 2.0f);
    id<MTLBuffer> xb = gt_buf(x, (size_t)(n * D) * 4), gb = gt_buf(gamma, (size_t)(ng * D) * 2);
    id<MTLBuffer> ob = gt_buf(NULL, (size_t)(n * D) * 4);
    nn_rmsw_args args = { (int32_t)D, n, per_gamma ? (int32_t)D : 0, eps };
    nn_fc_t fc[1] = { { NN_FC_RMSW_MUTATE, 1, gt_mutate } };
    gt_dispatch_t d = gt_begin(gt_pipeline("rmsnorm_w", fc, 1));
    [d.enc setBuffer:xb offset:0 atIndex:NN_RMSW_BUF_X];
    [d.enc setBuffer:gb offset:0 atIndex:NN_RMSW_BUF_GAMMA];
    [d.enc setBuffer:ob offset:0 atIndex:NN_RMSW_BUF_OUT];
    [d.enc setBytes:&args length:sizeof args atIndex:NN_RMSW_BUF_ARGS];
    gt_run(d, (NSUInteger)n, 1, NN_RMSW_TG);

    float *want = malloc((size_t)(n * D) * 4);
    for (int b = 0; b < n; b++)
        nn_ref_rmsnorm_w(x + b * D, gamma + (per_gamma ? b * D : 0), D, eps, want + b * D);
    char nm[128];
    snprintf(nm, sizeof nm, "rmsnorm_w %s D=%lld n=%d pg=%d xs=%g", what, (long long)D, n, per_gamma, xscale);
    gt_check_bf16(nm, ob.contents, want, n * D, 0.01);
    free(x); free(gamma); free(want);
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    case_rmsw("real", 2304, 1, 0, 1.0f);
    case_rmsw("real q/k/v norms", 2304, 3, 1, 1.0f);
    case_rmsw("real shared gamma", 2304, 3, 0, 1.0f);
    case_rmsw("real large", 2304, 1, 0, 300.0f);
    case_rmsw("real small", 2304, 1, 0, 1e-3f);
    case_rmsw("tiny", 256, 1, 0, 1.0f);
    case_rmsw("tiny q/k/v norms", 256, 3, 1, 1.0f);
    case_rmsw("D=4", 4, 2, 0, 1.0f);
    return gt_finish("t_rmsnorm_w");
}
