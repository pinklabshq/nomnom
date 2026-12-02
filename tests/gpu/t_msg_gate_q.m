#include "gpu/quant_test.h"
#include "ref/ref_msgq.h"

/* the kernel whose bug --mutate plants */
enum { MUT_NONE, MUT_DOWN, MUT_OUT };
static int g_mut;

/* ng gates in one launch, as t_msg_gate; factors scale rms(w) near 1 / sqrt(K) so z and the gate
 * pre-activations land around 1 */
static void case_msg_gate_q(const char *what, int64_t D, int64_t R, int ng, int shared_x) {
    const float eps = 1e-6f;
    const int nx = shared_x ? 1 : ng;
    const int64_t nd = R * 2 * D, nf = D * R;
    float *x = gt_fill_act(nx * D, 2.0f), *m = gt_fill_act(ng * D, 0.3f);
    id<MTLBuffer> dc, ds, fc, fs, gc, gs;
    gq_new_nvfp4(&dc, &ds, ng * nd);
    gq_new_nvfp4(&fc, &fs, ng * nf);
    gq_new_nvfp4(&gc, &gs, ng * nf);
    nn_msgq_args args = {
        (int32_t)D, (int32_t)R, shared_x ? 0 : (int32_t)D, (uint32_t)(nd / 2), (uint32_t)(nd / 16), eps, {0}, {0}};
    for (int g = 0; g < ng; g++) args.f[g] = (0.8f + 0.1f * (float)g) / (13.0f * sqrtf((float)(2 * D)));
    id<MTLBuffer> xb = gt_buf(x, (size_t)(nx * D) * 4), mb = gt_buf(m, (size_t)(ng * D) * 4);
    id<MTLBuffer> zb = gt_buf(NULL, (size_t)(ng * R) * 4), ob = gt_buf(NULL, (size_t)(ng * D) * 4);

    nn_fc_t fdm[1] = {{NN_FC_MSGQ_MUTATE, 1, g_mut == MUT_DOWN}}, fom[1] = {{NN_FC_MSGQ_MUTATE, 1, g_mut == MUT_OUT}};
    gt_dispatch_t d = gt_begin(gt_pipeline("msg_gate_down_q", fdm, 1));
    [d.enc setBuffer:xb offset:0 atIndex:NN_MSGQ_BUF_X];
    [d.enc setBuffer:mb offset:0 atIndex:NN_MSGQ_BUF_M];
    [d.enc setBuffer:dc offset:0 atIndex:NN_MSGQ_BUF_W];
    [d.enc setBuffer:ds offset:0 atIndex:NN_MSGQ_BUF_S];
    [d.enc setBuffer:zb offset:0 atIndex:NN_MSGQ_BUF_Z];
    [d.enc setBytes:&args length:sizeof args atIndex:NN_MSGQ_BUF_ARGS];
    [d.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(R / NN_MSG_DOWN_ROWS_PER_TG), (NSUInteger)ng, 1)
          threadsPerThreadgroup:MTLSizeMake(NN_MSG_DOWN_TG, 1, 1)];
    nn_msgq_args oargs = args;
    oargs.w_stride = (uint32_t)(nf / 2);
    oargs.s_stride = (uint32_t)(nf / 16);
    for (int g = 0; g < ng; g++) {
        oargs.f[g] = (0.9f + 0.1f * (float)g) / (13.0f * sqrtf((float)R));
        oargs.f2[g] = (1.1f - 0.1f * (float)g) / (13.0f * sqrtf((float)R));
    }
    [d.enc setComputePipelineState:gt_pipeline("msg_gate_out_q", fom, 1)];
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
        const nn_ref_qmat dm = gq_nvfp4_mat(dc, ds, g, R, 2 * D, args.f[g]);
        const nn_ref_qmat fm = gq_nvfp4_mat(fc, fs, g, D, R, oargs.f[g]),
                          gm = gq_nvfp4_mat(gc, gs, g, D, R, oargs.f2[g]);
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

/* NN_FC_MSG_ROWS: nrow rows of ng gates in one launch, laid out as the multi-row step does (x and the
 * messages gate-major [gate][row][D], z [row][4][R]); each row must equal the one-row launch on it, and
 * the reference */
static void case_msg_gate_q_rows(const char *what, int64_t D, int64_t R, int ng, int shared_x, int nrow) {
    const float eps = 1e-6f;
    const int nx = shared_x ? 1 : ng;
    const int64_t nd = R * 2 * D, nf = D * R, gs = nrow * D;
    float *x = gt_fill_act(nx * gs, 2.0f), *m = gt_fill_act(ng * gs, 0.3f);
    id<MTLBuffer> dc, ds, fc, fs, gc, gsc;
    gq_new_nvfp4(&dc, &ds, ng * nd);
    gq_new_nvfp4(&fc, &fs, ng * nf);
    gq_new_nvfp4(&gc, &gsc, ng * nf);
    nn_msgq_args args = {
        (int32_t)D, (int32_t)R, shared_x ? 0 : (int32_t)gs, (uint32_t)(nd / 2), (uint32_t)(nd / 16), eps, {0}, {0}};
    for (int g = 0; g < ng; g++) args.f[g] = (0.8f + 0.1f * (float)g) / (13.0f * sqrtf((float)(2 * D)));
    nn_msgq_args oargs = args;
    oargs.w_stride = (uint32_t)(nf / 2);
    oargs.s_stride = (uint32_t)(nf / 16);
    for (int g = 0; g < ng; g++) {
        oargs.f[g] = (0.9f + 0.1f * (float)g) / (13.0f * sqrtf((float)R));
        oargs.f2[g] = (1.1f - 0.1f * (float)g) / (13.0f * sqrtf((float)R));
    }
    const nn_msgr_args ra = {(int32_t)gs, (int32_t)D, 4 * (int32_t)R, 0};
    id<MTLBuffer> xb = gt_buf(x, (size_t)(nx * gs) * 4), mb = gt_buf(m, (size_t)(ng * gs) * 4);
    id<MTLBuffer> zb = gt_buf(NULL, (size_t)(nrow * 4 * R) * 4), ob = gt_buf(NULL, (size_t)(ng * gs) * 4);
    id<MTLBuffer> z1 = gt_buf(NULL, (size_t)(ng * R) * 4), o1 = gt_buf(NULL, (size_t)(ng * D) * 4);
    id<MTLBuffer> x1 = gt_buf(NULL, (size_t)(nx * D) * 4), m1 = gt_buf(NULL, (size_t)(ng * D) * 4);

    nn_fc_t fdm[2] = {{NN_FC_MSGQ_MUTATE, 1, g_mut == MUT_DOWN}, {NN_FC_MSG_ROWS, 1, 1}};
    nn_fc_t fom[2] = {{NN_FC_MSGQ_MUTATE, 1, g_mut == MUT_OUT}, {NN_FC_MSG_ROWS, 1, 1}};
    gt_dispatch_t d = gt_begin(gt_pipeline("msg_gate_down_q", fdm, 2));
    [d.enc setBuffer:xb offset:0 atIndex:NN_MSGQ_BUF_X];
    [d.enc setBuffer:mb offset:0 atIndex:NN_MSGQ_BUF_M];
    [d.enc setBuffer:dc offset:0 atIndex:NN_MSGQ_BUF_W];
    [d.enc setBuffer:ds offset:0 atIndex:NN_MSGQ_BUF_S];
    [d.enc setBuffer:zb offset:0 atIndex:NN_MSGQ_BUF_Z];
    [d.enc setBytes:&args length:sizeof args atIndex:NN_MSGQ_BUF_ARGS];
    [d.enc setBytes:&ra length:sizeof ra atIndex:NN_MSGQ_BUF_ROWS];
    [d.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(R / NN_MSG_DOWN_ROWS_PER_TG), (NSUInteger)ng, (NSUInteger)nrow)
          threadsPerThreadgroup:MTLSizeMake(NN_MSG_DOWN_TG, 1, 1)];
    [d.enc setComputePipelineState:gt_pipeline("msg_gate_out_q", fom, 2)];
    [d.enc setBuffer:fc offset:0 atIndex:NN_MSGQ_BUF_W];
    [d.enc setBuffer:fs offset:0 atIndex:NN_MSGQ_BUF_S];
    [d.enc setBuffer:gc offset:0 atIndex:NN_MSGQ_BUF_W2];
    [d.enc setBuffer:gsc offset:0 atIndex:NN_MSGQ_BUF_S2];
    [d.enc setBuffer:ob offset:0 atIndex:NN_MSGQ_BUF_OUT];
    [d.enc setBytes:&oargs length:sizeof oargs atIndex:NN_MSGQ_BUF_ARGS];
    [d.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(D / NN_MSG_OUT_ROWS_PER_TG), (NSUInteger)ng, (NSUInteger)nrow)
          threadsPerThreadgroup:MTLSizeMake(NN_MSG_TG, 1, 1)];
    gt_run_encoded(d);

    float *wz = malloc((size_t)R * 4), *wo = malloc((size_t)D * 4);
    int same = 1;
    for (int r = 0; r < nrow; r++) {
        /* the one-row launch on row r */
        for (int i = 0; i < nx; i++) memcpy((float *)x1.contents + i * D, x + i * gs + r * D, (size_t)D * 4);
        for (int g = 0; g < ng; g++) memcpy((float *)m1.contents + g * D, m + g * gs + r * D, (size_t)D * 4);
        nn_msgq_args a1 = args, o1a = oargs;
        a1.x_stride = o1a.x_stride = shared_x ? 0 : (int32_t)D;
        nn_fc_t f1d[1] = {fdm[0]}, f1o[1] = {fom[0]};
        d = gt_begin(gt_pipeline("msg_gate_down_q", f1d, 1));
        [d.enc setBuffer:x1 offset:0 atIndex:NN_MSGQ_BUF_X];
        [d.enc setBuffer:m1 offset:0 atIndex:NN_MSGQ_BUF_M];
        [d.enc setBuffer:dc offset:0 atIndex:NN_MSGQ_BUF_W];
        [d.enc setBuffer:ds offset:0 atIndex:NN_MSGQ_BUF_S];
        [d.enc setBuffer:z1 offset:0 atIndex:NN_MSGQ_BUF_Z];
        [d.enc setBytes:&a1 length:sizeof a1 atIndex:NN_MSGQ_BUF_ARGS];
        [d.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(R / NN_MSG_DOWN_ROWS_PER_TG), (NSUInteger)ng, 1)
              threadsPerThreadgroup:MTLSizeMake(NN_MSG_DOWN_TG, 1, 1)];
        [d.enc setComputePipelineState:gt_pipeline("msg_gate_out_q", f1o, 1)];
        [d.enc setBuffer:fc offset:0 atIndex:NN_MSGQ_BUF_W];
        [d.enc setBuffer:fs offset:0 atIndex:NN_MSGQ_BUF_S];
        [d.enc setBuffer:gc offset:0 atIndex:NN_MSGQ_BUF_W2];
        [d.enc setBuffer:gsc offset:0 atIndex:NN_MSGQ_BUF_S2];
        [d.enc setBuffer:o1 offset:0 atIndex:NN_MSGQ_BUF_OUT];
        [d.enc setBytes:&o1a length:sizeof o1a atIndex:NN_MSGQ_BUF_ARGS];
        [d.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(D / NN_MSG_OUT_ROWS_PER_TG), (NSUInteger)ng, 1)
              threadsPerThreadgroup:MTLSizeMake(NN_MSG_TG, 1, 1)];
        gt_run_encoded(d);
        same &= !memcmp((float *)zb.contents + r * 4 * R, z1.contents, (size_t)(ng * R) * 4);
        for (int g = 0; g < ng; g++)
            same &= !memcmp((float *)ob.contents + g * gs + r * D, (float *)o1.contents + g * D, (size_t)D * 4);
        for (int g = 0; g < ng; g++) {
            const float *xg = x + (shared_x ? 0 : g * gs) + r * D, *mg = m + g * gs + r * D;
            const nn_ref_qmat dm = gq_nvfp4_mat(dc, ds, g, R, 2 * D, args.f[g]);
            const nn_ref_qmat fm = gq_nvfp4_mat(fc, fs, g, D, R, oargs.f[g]),
                              gm = gq_nvfp4_mat(gc, gsc, g, D, R, oargs.f2[g]);
            nn_ref_msg_gate_down_q(xg, mg, &dm, D, eps, wz);
            nn_ref_msg_gate_out_q(xg, mg, &fm, &gm, (float *)zb.contents + r * 4 * R + g * R, wo);
            char nm[128];
            snprintf(nm, sizeof nm, "msg_gate_down_q rows %s row %d gate %d", what, r, g);
            gt_check_bf16(nm, (float *)zb.contents + r * 4 * R + g * R, wz, R, 0.05);
            snprintf(nm, sizeof nm, "msg_gate_out_q rows %s row %d gate %d", what, r, g);
            gt_check(nm, (float *)ob.contents + g * gs + r * D, wo, D, 5e-6);
        }
    }
    char nm[128];
    snprintf(nm, sizeof nm, "msg gates rows %s: each row as the one-row launch", what);
    gt_expect(nm, same);
    free(x);
    free(m);
    free(wz);
    free(wo);
}

static int suite(int mut) {
    gt_fails = 0;
    g_mut = mut;
    case_msg_gate_q("real q", 2304, 64, 1, 0);
    case_msg_gate_q("real q/k/v local", 2304, 64, 3, 1);
    case_msg_gate_q("real q/k/v global", 2304, 64, 3, 0);
    case_msg_gate_q("tiny q", 256, 16, 1, 0);
    case_msg_gate_q("tiny q/k/v local", 256, 16, 3, 1);
    case_msg_gate_q_rows("real q/k/v global", 2304, 64, 3, 0, 5);
    case_msg_gate_q_rows("real mlp", 2304, 64, 1, 0, 3);
    case_msg_gate_q_rows("tiny q/k/v local", 256, 16, 3, 1, 16);
    return gt_fails;
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    const int muts[2] = {MUT_DOWN, MUT_OUT};
    const char *const what[2] = {"msg_gate_down_q", "msg_gate_out_q"};
    return gt_suites("t_msg_gate_q", suite, MUT_NONE, 2, muts, what);
}
