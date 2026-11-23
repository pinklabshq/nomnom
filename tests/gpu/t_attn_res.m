#include "gpu/gpu_test.h"

/* sources get per-source scales so the RMS normalization matters; qscale sets softmax sharpness */
static void case_attn_res(const char *what, int64_t D, int n, int nq, float qscale) {
    const float eps = 1e-6f;
    const float scales[NN_ATTN_RES_MAX_SRC] = {1.0f, 30.0f, 0.02f, 4.0f, 200.0f};
    float *src = gt_fill_act(n * D, 1.0f), *q = gt_fill_act(nq * D, qscale);
    for (int i = 0; i < n; i++)
        for (int64_t k = 0; k < D; k++) src[i * D + k] = nn_ref_bf16_round(src[i * D + k] * scales[i]);
    id<MTLBuffer> sb = gt_buf(src, (size_t)(n * D) * 4), qb = gt_buf(q, (size_t)(nq * D) * 4);
    id<MTLBuffer> ob = gt_buf(NULL, (size_t)(nq * D) * 4);
    nn_attn_res_args args = {(int32_t)D, n, eps};
    nn_fc_t fc[1] = {{NN_FC_ATTN_RES_MUTATE, 1, gt_mutate}};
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
    free(src);
    free(q);
    free(want);
}

/* The norm mode must equal attn_res followed by rmsnorm_w bit for bit (same sums in the same order),
 * with query j normalized by gamma j. */
static void case_norm(const char *what, int64_t D, int n, int nq) {
    const float eps = 1e-6f, neps = 1e-5f;
    float *src = gt_fill_act(n * D, 3.0f), *q = gt_fill_act(nq * D, 1.0f);
    uint16_t *gam = malloc((size_t)(nq * D) * 2);
    gt_fill_bf16(gam, nq * D, 2.0f);
    id<MTLBuffer> sb = gt_buf(src, (size_t)(n * D) * 4), qb = gt_buf(q, (size_t)(nq * D) * 4);
    id<MTLBuffer> gb = gt_buf(gam, (size_t)(nq * D) * 2);
    id<MTLBuffer> raw = gt_buf(NULL, (size_t)(nq * D) * 4), two = gt_buf(NULL, (size_t)(nq * D) * 4);
    id<MTLBuffer> one = gt_buf(NULL, (size_t)(nq * D) * 4);
    const nn_attn_res_args args = {(int32_t)D, n, eps};
    const nn_attn_res_norm_args na = {neps};
    const nn_rmsw_args ra = {(int32_t)D, 0, neps};
    nn_fc_t fp[1] = {{NN_FC_ATTN_RES_MUTATE, 1, gt_mutate}};
    nn_fc_t fn[2] = {{NN_FC_ATTN_RES_MUTATE, 1, 0}, {NN_FC_ATTN_RES_NORM, 1, 1}};
    gt_dispatch_t d = gt_begin(gt_pipeline("attn_res", fp, 1));
    [d.enc setBuffer:sb offset:0 atIndex:NN_ATTN_RES_BUF_SRC];
    [d.enc setBuffer:qb offset:0 atIndex:NN_ATTN_RES_BUF_Q];
    [d.enc setBuffer:raw offset:0 atIndex:NN_ATTN_RES_BUF_OUT];
    [d.enc setBytes:&args length:sizeof args atIndex:NN_ATTN_RES_BUF_ARGS];
    [d.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nq, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(NN_ATTN_RES_TG, 1, 1)];
    [d.enc setComputePipelineState:gt_pipeline("rmsnorm_w", NULL, 0)];
    for (int j = 0; j < nq; j++) {
        [d.enc setBuffer:raw offset:(NSUInteger)(j * D) * 4 atIndex:NN_RMSW_BUF_X];
        [d.enc setBuffer:gb offset:(NSUInteger)(j * D) * 2 atIndex:NN_RMSW_BUF_GAMMA];
        [d.enc setBuffer:two offset:(NSUInteger)(j * D) * 4 atIndex:NN_RMSW_BUF_OUT];
        [d.enc setBytes:&ra length:sizeof ra atIndex:NN_RMSW_BUF_ARGS];
        [d.enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(NN_RMSW_TG, 1, 1)];
    }
    [d.enc setComputePipelineState:gt_pipeline("attn_res", fn, 2)];
    [d.enc setBuffer:sb offset:0 atIndex:NN_ATTN_RES_BUF_SRC];
    [d.enc setBuffer:qb offset:0 atIndex:NN_ATTN_RES_BUF_Q];
    [d.enc setBuffer:one offset:0 atIndex:NN_ATTN_RES_BUF_OUT];
    [d.enc setBytes:&args length:sizeof args atIndex:NN_ATTN_RES_BUF_ARGS];
    [d.enc setBytes:&na length:sizeof na atIndex:NN_ATTN_RES_BUF_NORM];
    for (int j = 0; j < 3; j++)
        [d.enc setBuffer:gb
                  offset:(NSUInteger)((j < nq ? j : 0) * D) * 2
                 atIndex:NN_ATTN_RES_BUF_GAMMA + (NSUInteger)j];
    gt_run(d, (NSUInteger)nq, 1, NN_ATTN_RES_TG);
    char nm[128];
    snprintf(nm, sizeof nm, "attn_res norm %s D=%lld n=%d nq=%d", what, (long long)D, n, nq);
    gt_expect(nm, memcmp(one.contents, two.contents, (size_t)(nq * D) * 4) == 0);
    free(src);
    free(q);
    free(gam);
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
    case_norm("real local", 2304, 5, 1);
    case_norm("real global", 2304, 4, 3);
    case_norm("tiny global", 256, 3, 3);
    return gt_finish("t_attn_res");
}
