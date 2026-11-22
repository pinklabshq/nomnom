#include "gpu_test.h"
#include "ref/ref_kernels.h"

static int g_mutate;

static id<MTLComputePipelineState> rms_pipe(int skip, int gp1, int out) {
    nn_fc_t fc[4] = {
        { NN_FC_RMS_SKIP_RESID, 1, skip }, { NN_FC_RMS_GAMMA_PLUS_ONE, 1, gp1 },
        { NN_FC_RMS_OUT, 0, out }, { NN_FC_RMS_MUTATE, 0, g_mutate } };
    return gt_pipeline("resid_rms", fc, g_mutate ? 4 : 3);
}

static float g_xscale = 1.0f;

static void case_rms(int64_t H, int64_t T, int skip, int gp1, int out) {
    const float eps = 1e-6f;
    const int64_t ld = H + 64;
    float *y = gt_fill(T * ld), *x = gt_fill(T * ld), *gamma = gt_fill(H);
    for (int64_t i = 0; i < T * ld; i++) { x[i] *= g_xscale; y[i] *= g_xscale; }
    float *xr = malloc((size_t)T * ld * 4), *want = malloc((size_t)T * ld * 4);
    memcpy(xr, x, (size_t)T * ld * 4);
    for (int64_t t = 0; t < T; t++)
        nn_ref_resid_rms(y + t * ld, xr + t * ld, gamma, H, eps, gp1, skip, want + t * ld);
    id<MTLBuffer> yb = gt_buf(y, (size_t)T * ld * 4), xb = gt_buf(x, (size_t)T * ld * 4);
    id<MTLBuffer> gb = gt_buf(gamma, (size_t)H * 4), nb = gt_buf(NULL, (size_t)T * ld * 4);
    memset(nb.contents, 0x7f, (size_t)T * ld * 4);
    nn_rms_args args = { (int32_t)H, (int32_t)T, (int32_t)ld, eps };
    gt_dispatch_t d = gt_begin(rms_pipe(skip, gp1, out));
    [d.enc setBuffer:yb offset:0 atIndex:0];
    [d.enc setBuffer:xb offset:0 atIndex:1];
    [d.enc setBuffer:gb offset:0 atIndex:2];
    [d.enc setBuffer:nb offset:0 atIndex:3];
    [d.enc setBytes:&args length:sizeof args atIndex:4];
    gt_run(d, (NSUInteger)T, 1, NN_RMS_TG);

    char nm[96];
    snprintf(nm, sizeof nm, "rms H=%lld T=%lld skip=%d gp1=%d out=%d x", (long long)H, (long long)T, skip, gp1, out);
    gt_check(nm, xb.contents, xr, T * ld, 1e-6);
    float *got = malloc((size_t)T * ld * 4);
    double tol = out == NN_RMS_OUT_F32 ? 1e-5 : (out == NN_RMS_OUT_F16 ? 1e-3 : 8e-3);
    for (int64_t t = 0; t < T; t++)
        for (int64_t k = 0; k < H; k++) {
            int64_t o = t * ld + k;
            if (out == NN_RMS_OUT_F16) got[o] = gt_f16_to_f32(((uint16_t *)nb.contents)[o]);
            else if (out == NN_RMS_OUT_BF16) got[o] = gt_bf16_to_f32(((uint16_t *)nb.contents)[o]);
            else got[o] = ((float *)nb.contents)[o];
            if (k >= H) got[o] = want[o];
        }
    for (int64_t t = 0; t < T; t++) {
        snprintf(nm, sizeof nm, "rms H=%lld T=%lld skip=%d gp1=%d out=%d xn[%lld]", (long long)H, (long long)T, skip, gp1, out, (long long)t);
        gt_check(nm, got + t * ld, want + t * ld, H, tol);
    }
    int pad_clean = 1;
    for (int64_t t = 0; t < T; t++)
        for (int64_t k = H; k < ld; k++) {
            const uint8_t *p = (const uint8_t *)nb.contents + (t * ld + k) * 4;
            if (out == NN_RMS_OUT_F32 && (p[0] != 0x7f || p[3] != 0x7f)) pad_clean = 0;
        }
    if (out == NN_RMS_OUT_F32) gt_expect("rms row padding untouched", pad_clean);
    free(y); free(x); free(gamma); free(xr); free(want); free(got);
}

int main(int argc, char **argv) {
    if (argc > 2 && strcmp(argv[1], "--mutate") == 0 && strcmp(argv[2], "eps") == 0) g_mutate = 1;
    gt_init();
    const int64_t hs[] = { 896, 1536, 2048, 2304, 3072, 4096, 8192 };
    for (size_t i = 0; i < sizeof hs / sizeof hs[0]; i++) case_rms(hs[i], 1, 0, 0, NN_RMS_OUT_F16);
    case_rms(1536, 5, 0, 0, NN_RMS_OUT_F16);
    case_rms(1536, 3, 1, 0, NN_RMS_OUT_BF16);
    case_rms(2304, 2, 0, 1, NN_RMS_OUT_F32);
    case_rms(1536, 1, 1, 0, NN_RMS_OUT_F32);
    g_xscale = 1e-4f;
    case_rms(1536, 1, 0, 0, NN_RMS_OUT_F32);
    return gt_finish("t_rms");
}
