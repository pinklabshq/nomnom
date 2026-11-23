#include "gpu/gpu_test.h"

enum { MUT_NONE, MUT_DOWN, MUT_OUT };

/* ng gates in one launch; shared_x passes x_stride = 0 (the local-layer q/k/v case) */
static void case_msg_gate(const char *what, int64_t D, int64_t R, int ng, int shared_x, int mut) {
    const float eps = 1e-6f;
    const int nx = shared_x ? 1 : ng;
    const int64_t nd = R * 2 * D, nf = D * R;
    float *x = gt_fill_act(nx * D, 2.0f), *m = gt_fill_act(ng * D, 0.3f);
    uint16_t *down = malloc((size_t)(ng * nd) * 2), *f = malloc((size_t)(ng * nf) * 2),
             *gn = malloc((size_t)(ng * nf) * 2);
    /* scaled so z and the gate pre-activations land around 1 and tanh is not saturated */
    gt_fill_bf16(down, ng * nd, 1.7f / sqrtf((float)(2 * D)));
    gt_fill_bf16(f, ng * nf, 1.7f / sqrtf((float)R));
    gt_fill_bf16(gn, ng * nf, 1.7f / sqrtf((float)R));
    id<MTLBuffer> xb = gt_buf(x, (size_t)(nx * D) * 4), mb = gt_buf(m, (size_t)(ng * D) * 4);
    id<MTLBuffer> db = gt_buf(down, (size_t)(ng * nd) * 2), fb = gt_buf(f, (size_t)(ng * nf) * 2);
    id<MTLBuffer> gb = gt_buf(gn, (size_t)(ng * nf) * 2), zb = gt_buf(NULL, (size_t)(ng * R) * 4);
    id<MTLBuffer> ob = gt_buf(NULL, (size_t)(ng * D) * 4);
    nn_msg_args args = {(int32_t)D, (int32_t)R, shared_x ? 0 : (int32_t)D, (int32_t)nd, (int32_t)nf, eps};

    nn_fc_t fd[1] = {{NN_FC_MSG_DOWN_MUTATE, 1, mut == MUT_DOWN}};
    gt_dispatch_t d = gt_begin(gt_pipeline("msg_gate_down", fd, 1));
    [d.enc setBuffer:xb offset:0 atIndex:NN_MSG_BUF_X];
    [d.enc setBuffer:mb offset:0 atIndex:NN_MSG_BUF_M];
    [d.enc setBuffer:db offset:0 atIndex:NN_MSG_BUF_DOWN];
    [d.enc setBuffer:zb offset:0 atIndex:NN_MSG_BUF_Z];
    [d.enc setBytes:&args length:sizeof args atIndex:NN_MSG_BUF_ARGS];
    [d.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(R / NN_MSG_DOWN_ROWS_PER_TG), (NSUInteger)ng, 1)
          threadsPerThreadgroup:MTLSizeMake(NN_MSG_TG, 1, 1)];
    nn_fc_t fo[1] = {{NN_FC_MSG_OUT_MUTATE, 1, mut == MUT_OUT}};
    [d.enc setComputePipelineState:gt_pipeline("msg_gate_out", fo, 1)];
    [d.enc setBuffer:fb offset:0 atIndex:NN_MSG_BUF_F];
    [d.enc setBuffer:gb offset:0 atIndex:NN_MSG_BUF_GN];
    [d.enc setBuffer:ob offset:0 atIndex:NN_MSG_BUF_OUT];
    [d.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(D / NN_MSG_OUT_ROWS_PER_TG), (NSUInteger)ng, 1)
          threadsPerThreadgroup:MTLSizeMake(NN_MSG_TG, 1, 1)];
    gt_run_encoded(d);

    /* each stage against its reference; the out stage takes the GPU's z, so a z rounding flip
     * (allowed by the bf16 check) cannot leak into the out tolerance */
    const float *gz = zb.contents;
    float *wz = malloc((size_t)(ng * R) * 4), *wo = malloc((size_t)(ng * D) * 4);
    for (int g = 0; g < ng; g++) {
        const float *xg = x + (shared_x ? 0 : g * D);
        nn_ref_msg_gate_down(xg, m + g * D, down + g * nd, D, R, eps, wz + g * R);
        nn_ref_msg_gate_out(xg, m + g * D, f + g * nf, gn + g * nf, gz + g * R, D, R, wo + g * D);
    }
    char nm[128];
    snprintf(nm, sizeof nm, "msg_gate_down %s D=%lld R=%lld ng=%d", what, (long long)D, (long long)R, ng);
    gt_check_bf16(nm, zb.contents, wz, ng * R, 0.02);
    snprintf(nm, sizeof nm, "msg_gate_out %s D=%lld R=%lld ng=%d", what, (long long)D, (long long)R, ng);
    gt_check(nm, ob.contents, wo, ng * D, 5e-6);
    free(x);
    free(m);
    free(down);
    free(f);
    free(gn);
    free(wz);
    free(wo);
}

static int suite(int mut) {
    gt_fails = 0;
    case_msg_gate("real q", 2304, 64, 1, 0, mut);
    case_msg_gate("real q/k/v local", 2304, 64, 3, 1, mut);
    case_msg_gate("real q/k/v/mlp", 2304, 64, 4, 0, mut);
    case_msg_gate("tiny q", 256, 16, 1, 0, mut);
    case_msg_gate("tiny q/k/v local", 256, 16, 3, 1, mut);
    return gt_fails;
}

/* --mutate plants each kernel's bug in turn; the binary fails only if both are caught */
int main(int argc, char **argv) {
    gt_init(argc, argv);
    if (!gt_mutate) {
        suite(MUT_NONE);
        return gt_finish("t_msg_gate");
    }
    const int down = suite(MUT_DOWN), out = suite(MUT_OUT);
    printf("t_msg_gate --mutate: msg_gate_down %s, msg_gate_out %s\n", down ? "killed" : "SURVIVED",
           out ? "killed" : "SURVIVED");
    return down && out ? 1 : 0;
}
