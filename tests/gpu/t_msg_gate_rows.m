#include "gpu/gpu_test.h"

/* the kernel whose bug --mutate plants */
enum { MUT_NONE, MUT_DOWN, MUT_OUT };
static int g_mut;

static id<MTLComputePipelineState> rows_pipeline(const char *fn, int which, int nrow) {
    const nn_fc_t fc[2] = {{NN_FC_ROWS, 0, nrow}, {NN_FC_ROWS_MUTATE, 1, g_mut == which}};
    return gt_pipeline(fn, fc, 2);
}

/* nrow rows of ng gates in one launch, in the multi-row step's layout: x, m and out gate-major
 * [gate][row][D], z [row][4][R]. Every row must bitwise equal the one-row BF16 launch on it. */
static void case_msg_gate_rows(const char *what, int64_t D, int64_t R, int ng, int shared_x, int nrow) {
    const float eps = 1e-6f;
    const int nx = shared_x ? 1 : ng;
    const int64_t nd = R * 2 * D, nf = D * R, gs = nrow * D;
    float *x = gt_fill_act(nx * gs, 2.0f), *m = gt_fill_act(ng * gs, 0.3f);
    uint16_t *down = malloc((size_t)(ng * nd) * 2), *f = malloc((size_t)(ng * nf) * 2),
             *gn = malloc((size_t)(ng * nf) * 2);
    gt_fill_bf16(down, ng * nd, 1.7f / sqrtf((float)(2 * D)));
    gt_fill_bf16(f, ng * nf, 1.7f / sqrtf((float)R));
    gt_fill_bf16(gn, ng * nf, 1.7f / sqrtf((float)R));
    id<MTLBuffer> xb = gt_buf(x, (size_t)(nx * gs) * 4), mb = gt_buf(m, (size_t)(ng * gs) * 4);
    id<MTLBuffer> db = gt_buf(down, (size_t)(ng * nd) * 2), fb = gt_buf(f, (size_t)(ng * nf) * 2);
    id<MTLBuffer> gb = gt_buf(gn, (size_t)(ng * nf) * 2), zb = gt_buf(NULL, (size_t)((nrow + 1) * 4 * R) * 4);
    id<MTLBuffer> ob = gt_buf(NULL, (size_t)(ng * gs + D) * 4);
    for (int64_t i = 0; i < 4 * R; i++) ((float *)zb.contents)[nrow * 4 * R + i] = 12345.0f;
    for (int64_t i = 0; i < D; i++) ((float *)ob.contents)[ng * gs + i] = 12345.0f;
    nn_msg_args args = {(int32_t)D, (int32_t)R, shared_x ? 0 : (int32_t)gs, (int32_t)nd, (int32_t)nf, eps};
    const nn_msgr_args ra = {(int32_t)gs, (int32_t)D, 4 * (int32_t)R, 0};

    gt_dispatch_t d = gt_begin(rows_pipeline("msg_gate_down_rows", MUT_DOWN, nrow));
    [d.enc setBuffer:xb offset:0 atIndex:NN_MSG_BUF_X];
    [d.enc setBuffer:mb offset:0 atIndex:NN_MSG_BUF_M];
    [d.enc setBuffer:db offset:0 atIndex:NN_MSG_BUF_DOWN];
    [d.enc setBuffer:zb offset:0 atIndex:NN_MSG_BUF_Z];
    [d.enc setBytes:&args length:sizeof args atIndex:NN_MSG_BUF_ARGS];
    [d.enc setBytes:&ra length:sizeof ra atIndex:NN_MSG_BUF_ROWS];
    [d.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(R / NN_MSG_DOWN_ROWS_PER_TG), (NSUInteger)ng, 1)
          threadsPerThreadgroup:MTLSizeMake(NN_MSG_DOWN_TG, 1, 1)];
    [d.enc setComputePipelineState:rows_pipeline("msg_gate_out_rows", MUT_OUT, nrow)];
    [d.enc setBuffer:fb offset:0 atIndex:NN_MSG_BUF_F];
    [d.enc setBuffer:gb offset:0 atIndex:NN_MSG_BUF_GN];
    [d.enc setBuffer:ob offset:0 atIndex:NN_MSG_BUF_OUT];
    [d.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(D / NN_MSG_OUT_ROWS_PER_TG), (NSUInteger)ng, 1)
          threadsPerThreadgroup:MTLSizeMake(NN_MSG_TG, 1, 1)];
    gt_run_encoded(d);

    id<MTLBuffer> x1 = gt_buf(NULL, (size_t)(nx * D) * 4), m1 = gt_buf(NULL, (size_t)(ng * D) * 4);
    id<MTLBuffer> z1 = gt_buf(NULL, (size_t)(ng * R) * 4), o1 = gt_buf(NULL, (size_t)(ng * D) * 4);
    float *wzc = malloc((size_t)(nrow * ng * R) * 4), *gzc = malloc((size_t)(nrow * ng * R) * 4);
    float *wo = malloc((size_t)(ng * gs) * 4);
    int same = 1;
    for (int r = 0; r < nrow; r++) {
        for (int i = 0; i < nx; i++) memcpy((float *)x1.contents + i * D, x + i * gs + r * D, (size_t)D * 4);
        for (int g = 0; g < ng; g++) memcpy((float *)m1.contents + g * D, m + g * gs + r * D, (size_t)D * 4);
        nn_msg_args a1 = args;
        a1.x_stride = shared_x ? 0 : (int32_t)D;
        d = gt_begin(gt_pipeline("msg_gate_down", NULL, 0));
        [d.enc setBuffer:x1 offset:0 atIndex:NN_MSG_BUF_X];
        [d.enc setBuffer:m1 offset:0 atIndex:NN_MSG_BUF_M];
        [d.enc setBuffer:db offset:0 atIndex:NN_MSG_BUF_DOWN];
        [d.enc setBuffer:z1 offset:0 atIndex:NN_MSG_BUF_Z];
        [d.enc setBytes:&a1 length:sizeof a1 atIndex:NN_MSG_BUF_ARGS];
        [d.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(R / NN_MSG_DOWN_ROWS_PER_TG), (NSUInteger)ng, 1)
              threadsPerThreadgroup:MTLSizeMake(NN_MSG_DOWN_TG, 1, 1)];
        [d.enc setComputePipelineState:gt_pipeline("msg_gate_out", NULL, 0)];
        [d.enc setBuffer:fb offset:0 atIndex:NN_MSG_BUF_F];
        [d.enc setBuffer:gb offset:0 atIndex:NN_MSG_BUF_GN];
        [d.enc setBuffer:o1 offset:0 atIndex:NN_MSG_BUF_OUT];
        [d.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(D / NN_MSG_OUT_ROWS_PER_TG), (NSUInteger)ng, 1)
              threadsPerThreadgroup:MTLSizeMake(NN_MSG_TG, 1, 1)];
        gt_run_encoded(d);
        same &= !memcmp((float *)zb.contents + r * 4 * R, z1.contents, (size_t)(ng * R) * 4);
        for (int g = 0; g < ng; g++)
            same &= !memcmp((float *)ob.contents + g * gs + r * D, (float *)o1.contents + g * D, (size_t)D * 4);
        for (int g = 0; g < ng; g++) {
            const float *xg = x + (shared_x ? 0 : g * gs) + r * D, *mg = m + g * gs + r * D;
            nn_ref_msg_gate_down(xg, mg, down + g * nd, D, R, eps, wzc + (r * ng + g) * R);
            nn_ref_msg_gate_out(xg, mg, f + g * nf, gn + g * nf, (float *)zb.contents + r * 4 * R + g * R, D, R,
                                wo + g * gs + r * D);
            memcpy(gzc + (r * ng + g) * R, (float *)zb.contents + r * 4 * R + g * R, (size_t)R * 4);
        }
    }
    char nm[160];
    snprintf(nm, sizeof nm, "msg_gate_down_rows %s D=%lld R=%lld ng=%d rows=%d", what, (long long)D, (long long)R, ng,
             nrow);
    gt_check_bf16(nm, gzc, wzc, nrow * ng * R, 0.02);
    snprintf(nm, sizeof nm, "msg_gate_out_rows %s D=%lld R=%lld ng=%d rows=%d", what, (long long)D, (long long)R, ng,
             nrow);
    gt_check(nm, ob.contents, wo, ng * gs, 5e-6);
    snprintf(nm, sizeof nm, "msg gates rows %s rows=%d: each row as the one-row launch", what, nrow);
    gt_expect(nm, same);
    int guard = 1;
    for (int64_t i = 0; i < 4 * R; i++) guard &= ((float *)zb.contents)[nrow * 4 * R + i] == 12345.0f;
    for (int64_t i = 0; i < D; i++) guard &= ((float *)ob.contents)[ng * gs + i] == 12345.0f;
    snprintf(nm, sizeof nm, "msg gates rows %s rows=%d: sentinels past the last row intact", what, nrow);
    gt_expect(nm, guard);
    free(x);
    free(m);
    free(down);
    free(f);
    free(gn);
    free(wzc);
    free(gzc);
    free(wo);
}

static int suite(int mut) {
    gt_fails = 0;
    g_mut = mut;
    for (int nrow = 1; nrow <= NN_ROWS_MAX; nrow++) {
        const int ng = 1 + (nrow - 1) % 4;
        case_msg_gate_rows("real", 2304, 64, ng, ng == 3 && nrow % 2, nrow);
    }
    case_msg_gate_rows("tiny shared", 256, 16, 3, 1, NN_ROWS_MAX);
    case_msg_gate_rows("tiny global", 256, 16, 4, 0, 7);
    return gt_fails;
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    const int muts[2] = {MUT_DOWN, MUT_OUT};
    const char *const what[2] = {"msg_gate_down_rows", "msg_gate_out_rows"};
    return gt_suites("t_msg_gate_rows", suite, MUT_NONE, 2, muts, what);
}
