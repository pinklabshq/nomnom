#include "gpu/gpu_test.h"

/* sources get per-source scales so the RMS normalization matters; qscale sets softmax sharpness */
static void case_attn_res(const char *what, int64_t D, int n, int nq, float qscale) {
    const float eps = 1e-6f;
    const float scales[NN_ATTN_RES_MAX_SRC] = { 1.0f, 30.0f, 0.02f, 4.0f, 200.0f };
    float *src = gt_fill_act(n * D, 1.0f), *q = gt_fill_act(nq * D, qscale);
    for (int i = 0; i < n; i++)
        for (int64_t k = 0; k < D; k++) src[i * D + k] = nn_ref_bf16_round(src[i * D + k] * scales[i]);
    id<MTLBuffer> sb = gt_buf(src, (size_t)(n * D) * 4), qb = gt_buf(q, (size_t)(nq * D) * 4);
    id<MTLBuffer> ob = gt_buf(NULL, (size_t)(nq * D) * 4);
    nn_attn_res_args args = { (int32_t)D, n, eps };
    nn_fc_t fc[1] = { { NN_FC_ATTN_RES_MUTATE, 1, gt_mutate } };
    gt_dispatch_t d = gt_begin(gt_pipeline("attn_res", fc, 1));
    [d.enc setBuffer:sb offset:0 atIndex:NN_ATTN_RES_BUF_SRC];
    [d.enc setBuffer:qb offset:0 atIndex:NN_ATTN_RES_BUF_Q];
    [d.enc setBuffer:ob offset:0 atIndex:NN_ATTN_RES_BUF_OUT];
    [d.enc setBytes:&args length:sizeof args atIndex:NN_ATTN_RES_BUF_ARGS];
    gt_run(d, (NSUInteger)nq, 1, NN_ATTN_RES_TG);

    float *want = malloc((size_t)(nq * D) * 4);
    nn_ref_attn_res(src, n, q, nq, D, eps, want);
    char nm[128];
    snprintf(nm, sizeof nm, "attn_res %s D=%lld n=%d nq=%d qs=%g", what, (long long)D, n, nq, qscale);
    gt_check(nm, ob.contents, want, nq * D, 5e-6);
    free(src); free(q); free(want);
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    /* Inkling-2-Mini: 1 query per local layer, 3 per global, 4 messages, 48 per pass at once */
    case_attn_res("real layer 0 mlp", 2304, 2, 1, 1.0f);
    case_attn_res("real local", 2304, 5, 1, 1.0f);
    case_attn_res("real global", 2304, 4, 3, 1.0f);
    case_attn_res("real final", 2304, 5, 1, 4.0f);
    case_attn_res("real messages", 2304, 2, 48, 8.0f);
    case_attn_res("real max sources", 2304, NN_ATTN_RES_MAX_SRC, 4, 2.0f);
    case_attn_res("real one source", 2304, 1, 2, 1.0f);
    case_attn_res("tiny local", 256, 5, 1, 1.0f);
    case_attn_res("tiny global", 256, 3, 3, 4.0f);
    case_attn_res("tiny messages", 256, 2, 48, 8.0f);
    return gt_finish("t_attn_res");
}
