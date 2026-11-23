#include "gpu/quant_test.h"
#include "ref/ref_msgq.h"

static void fill_q(id<MTLBuffer> *codes, id<MTLBuffer> *scales, int64_t n_el) {
    *codes = gt_buf(NULL, (size_t)(n_el / 2));
    *scales = gt_buf(NULL, (size_t)(n_el / 16));
    gq_fill_codes(NN_QFMT_NVFP4, (*codes).contents, n_el / 2);
    gq_fill_scales(NN_QFMT_NVFP4, (*scales).contents, n_el / 16);
}

static nn_ref_qmat qmat(id<MTLBuffer> codes, id<MTLBuffer> scales, int g, int64_t N, int64_t K, float f) {
    return (nn_ref_qmat){NN_QFMT_NVFP4,
                         N,
                         K,
                         (const uint8_t *)codes.contents + g * N * K / 2,
                         (const uint8_t *)scales.contents + g * N * K / 16,
                         f};
}

/* ng gates in one launch, as t_msg_gate; factors scale rms(w) near 1 / sqrt(K) so z and the gate
 * pre-activations land around 1 */
static void case_msg_gate_q(const char *what, int64_t D, int64_t R, int ng, int shared_x) {
    const float eps = 1e-6f;
    const int nx = shared_x ? 1 : ng;
    const int64_t nd = R * 2 * D, nf = D * R;
    float *x = gt_fill_act(nx * D, 2.0f), *m = gt_fill_act(ng * D, 0.3f);
    id<MTLBuffer> dc, ds, fc, fs, gc, gs;
    fill_q(&dc, &ds, ng * nd);
    fill_q(&fc, &fs, ng * nf);
    fill_q(&gc, &gs, ng * nf);
    nn_msgq_args args = {
        (int32_t)D, (int32_t)R, shared_x ? 0 : (int32_t)D, (uint32_t)(nd / 2), (uint32_t)(nd / 16), eps, {0}, {0}};
    for (int g = 0; g < ng; g++) args.f[g] = (0.8f + 0.1f * (float)g) / (13.0f * sqrtf((float)(2 * D)));
    id<MTLBuffer> xb = gt_buf(x, (size_t)(nx * D) * 4), mb = gt_buf(m, (size_t)(ng * D) * 4);
    id<MTLBuffer> zb = gt_buf(NULL, (size_t)(ng * R) * 4), ob = gt_buf(NULL, (size_t)(ng * D) * 4);

    nn_fc_t fcm[1] = {{NN_FC_MSGQ_MUTATE, 1, gt_mutate}};
    gt_dispatch_t d = gt_begin(gt_pipeline("msg_gate_down_q", fcm, 1));
    [d.enc setBuffer:xb offset:0 atIndex:NN_MSGQ_BUF_X];
    [d.enc setBuffer:mb offset:0 atIndex:NN_MSGQ_BUF_M];
    [d.enc setBuffer:dc offset:0 atIndex:NN_MSGQ_BUF_W];
    [d.enc setBuffer:ds offset:0 atIndex:NN_MSGQ_BUF_S];
    [d.enc setBuffer:zb offset:0 atIndex:NN_MSGQ_BUF_Z];
    [d.enc setBytes:&args length:sizeof args atIndex:NN_MSGQ_BUF_ARGS];
    [d.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(R / NN_MSG_DOWN_ROWS_PER_TG), (NSUInteger)ng, 1)
          threadsPerThreadgroup:MTLSizeMake(NN_MSG_TG, 1, 1)];
    nn_msgq_args oargs = args;
    oargs.w_stride = (uint32_t)(nf / 2);
    oargs.s_stride = (uint32_t)(nf / 16);
    for (int g = 0; g < ng; g++) {
        oargs.f[g] = (0.9f + 0.1f * (float)g) / (13.0f * sqrtf((float)R));
        oargs.f2[g] = (1.1f - 0.1f * (float)g) / (13.0f * sqrtf((float)R));
    }
    [d.enc setComputePipelineState:gt_pipeline("msg_gate_out_q", fcm, 1)];
    [d.enc setBuffer:fc offset:0 atIndex:NN_MSGQ_BUF_W];
    [d.enc setBuffer:fs offset:0 atIndex:NN_MSGQ_BUF_S];
    [d.enc setBuffer:gc offset:0 atIndex:NN_MSGQ_BUF_W2];
    [d.enc setBuffer:gs offset:0 atIndex:NN_MSGQ_BUF_S2];
    [d.enc setBuffer:ob offset:0 atIndex:NN_MSGQ_BUF_OUT];
    [d.enc setBytes:&oargs length:sizeof oargs atIndex:NN_MSGQ_BUF_ARGS];
    [d.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(D / NN_MSG_OUT_ROWS_PER_TG), (NSUInteger)ng, 1)
          threadsPerThreadgroup:MTLSizeMake(NN_MSG_TG, 1, 1)];
    gt_run_encoded(d);

    /* the out stage's reference takes the GPU's z, so a z rounding flip cannot leak into it */
    const float *gz = zb.contents;
    float *wz = malloc((size_t)(ng * R) * 4), *wo = malloc((size_t)(ng * D) * 4);
    for (int g = 0; g < ng; g++) {
        const float *xg = x + (shared_x ? 0 : g * D);
        const nn_ref_qmat dm = qmat(dc, ds, g, R, 2 * D, args.f[g]);
        const nn_ref_qmat fm = qmat(fc, fs, g, D, R, oargs.f[g]), gm = qmat(gc, gs, g, D, R, oargs.f2[g]);
        nn_ref_msg_gate_down_q(xg, m + g * D, &dm, D, eps, wz + g * R);
        nn_ref_msg_gate_out_q(xg, m + g * D, &fm, &gm, gz + g * R, wo + g * D);
    }
    char nm[128];
    snprintf(nm, sizeof nm, "msg_gate_down_q %s D=%lld R=%lld ng=%d", what, (long long)D, (long long)R, ng);
    gt_check_bf16(nm, zb.contents, wz, ng * R, 0.02);
    snprintf(nm, sizeof nm, "msg_gate_out_q %s D=%lld R=%lld ng=%d", what, (long long)D, (long long)R, ng);
    gt_check(nm, ob.contents, wo, ng * D, 5e-6);
    free(x);
    free(m);
    free(wz);
    free(wo);
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    case_msg_gate_q("real q", 2304, 64, 1, 0);
    case_msg_gate_q("real q/k/v local", 2304, 64, 3, 1);
    case_msg_gate_q("real q/k/v global", 2304, 64, 3, 0);
    case_msg_gate_q("tiny q", 256, 16, 1, 0);
    case_msg_gate_q("tiny q/k/v local", 256, 16, 3, 1);
    return gt_finish("t_msg_gate_q");
}
