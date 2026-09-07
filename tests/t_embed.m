#include "gpu_test.h"
#include "ref/ref_kernels.h"

static int g_mutate;

static void case_embed(int cls, int64_t T, int out) {
    const int64_t V = 37, H = 1536;
    const float eps = 1e-6f, scale = cls == 2 ? 2.5f : 1.0f;
    float *w; id<MTLBuffer> A, B;
    float *deq = malloc((size_t)V * H * 4);
    if (cls == 2) {
        w = gt_fill(V * H);
        uint16_t *bf = malloc((size_t)V * H * 2);
        for (int64_t i = 0; i < V * H; i++) { bf[i] = gt_f32_to_bf16(w[i]); deq[i] = gt_bf16_to_f32(bf[i]); }
        A = gt_buf(bf, (size_t)V * H * 2); B = gt_buf(NULL, 16);
        free(bf);
    } else {
        gt_quantize(V, H, cls == 1 ? 8 : 4, &w, &A, &B);
        if (cls == 1) nn_ref_dequant_q8(A.contents, B.contents, V, H, deq);
        else nn_ref_dequant_q4(A.contents, B.contents, V, H, deq);
    }
    int32_t toks[16] = { 5, 3, 36, 0, 12, 7, 1, 2, 9, 9, 4, 30, 8, 6, 11, 13 };
    const int off = 2;
    float *gamma = gt_fill(H), *xw = malloc((size_t)T * H * 4), *nw = malloc((size_t)T * H * 4);
    for (int64_t t = 0; t < T; t++) {
        for (int64_t k = 0; k < H; k++) xw[t * H + k] = deq[toks[off + t] * H + k] * scale;
        nn_ref_resid_rms(NULL, xw + t * H, gamma, H, eps, 0, 1, nw + t * H);
    }
    id<MTLBuffer> tb = gt_buf(toks, sizeof toks), xb = gt_buf(NULL, (size_t)T * H * 4);
    id<MTLBuffer> gb = gt_buf(gamma, (size_t)H * 4), nb = gt_buf(NULL, (size_t)T * H * 4);
    nn_embed_args args = { (int32_t)H, (int32_t)V, off, (int32_t)T, eps, scale };
    nn_fc_t fc[4] = { { NN_FC_EMBED_CLASS, 0, cls }, { NN_FC_EMBED_GAMMA_PLUS_ONE, 1, 0 },
                      { NN_FC_EMBED_OUT, 0, out }, { NN_FC_EMBED_MUTATE, 0, g_mutate } };
    gt_dispatch_t d = gt_begin(gt_pipeline("embed_gather", fc, g_mutate ? 4 : 3));
    [d.enc setBuffer:A offset:0 atIndex:0];
    [d.enc setBuffer:B offset:0 atIndex:1];
    [d.enc setBuffer:tb offset:0 atIndex:2];
    [d.enc setBuffer:xb offset:0 atIndex:3];
    [d.enc setBuffer:gb offset:0 atIndex:4];
    [d.enc setBuffer:nb offset:0 atIndex:5];
    [d.enc setBytes:&args length:sizeof args atIndex:6];
    gt_run(d, (NSUInteger)T, 1, NN_RMS_TG);
    char nm[96];
    snprintf(nm, sizeof nm, "embed class=%d T=%lld x", cls, (long long)T);
    gt_check(nm, xb.contents, xw, T * H, 1e-6);
    float *got = malloc((size_t)T * H * 4);
    for (int64_t i = 0; i < T * H; i++) {
        if (out == NN_RMS_OUT_F16) got[i] = nn_f16_to_f32(((uint16_t *)nb.contents)[i]);
        else if (out == NN_RMS_OUT_BF16) got[i] = gt_bf16_to_f32(((uint16_t *)nb.contents)[i]);
        else got[i] = ((float *)nb.contents)[i];
    }
    snprintf(nm, sizeof nm, "embed class=%d T=%lld xn", cls, (long long)T);
    gt_check(nm, got, nw, T * H, out == NN_RMS_OUT_F16 ? 1e-3 : (out == NN_RMS_OUT_BF16 ? 8e-3 : 1e-5));
    free(w); free(deq); free(gamma); free(xw); free(nw); free(got);
}

int main(int argc, char **argv) {
    if (argc > 2 && strcmp(argv[1], "--mutate") == 0 && strcmp(argv[2], "nibble") == 0) g_mutate = 1;
    gt_init();
    case_embed(0, 1, NN_RMS_OUT_F16);
    case_embed(0, 4, NN_RMS_OUT_BF16);
    case_embed(1, 2, NN_RMS_OUT_F16);
    case_embed(2, 3, NN_RMS_OUT_F32);
    return gt_finish("t_embed");
}
