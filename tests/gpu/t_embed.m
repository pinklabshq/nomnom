#include "gpu/quant_test.h"
#include "ref/ref_embed.h"

#define SENTINEL 12345.0f

/* one gather of row from table w (and scales s); the output must match the reference bit for bit
 * (a bf16 widening, or one rounding of an exact NVFP4 product) and stay in [0, D) */
static void gather(int nvfp4, id<MTLBuffer> wb, id<MTLBuffer> sb, float factor, int64_t V, int64_t D, int64_t row) {
    id<MTLBuffer> ob = gt_buf(NULL, (size_t)(D + 64) * 4);
    float *out = ob.contents;
    for (int64_t i = 0; i < D + 64; i++) out[i] = SENTINEL;

    nn_fc_t fc[2] = {{NN_FC_EMBED_FMT, 0, nvfp4 ? NN_EMBED_NVFP4 : NN_EMBED_BF16}, {NN_FC_EMBED_MUTATE, 1, gt_mutate}};
    nn_embed_args args = {(int32_t)D, (int32_t)row, nvfp4 ? factor : 1.0f};
    gt_dispatch_t d = gt_begin(gt_pipeline("embed_gather", fc, 2));
    [d.enc setBuffer:wb offset:0 atIndex:NN_EMBED_BUF_W];
    [d.enc setBuffer:sb offset:0 atIndex:NN_EMBED_BUF_S];
    [d.enc setBuffer:ob offset:0 atIndex:NN_EMBED_BUF_OUT];
    [d.enc setBytes:&args length:sizeof args atIndex:NN_EMBED_BUF_ARGS];
    gt_run(d, (NSUInteger)((D + NN_EMBED_TG - 1) / NN_EMBED_TG), 1, NN_EMBED_TG);

    float *want = malloc((size_t)D * 4);
    nn_ref_embed_gather(nvfp4, wb.contents, sb.contents, factor, D, row, want);
    int64_t differ = 0;
    for (int64_t i = 0; i < D; i++) differ += memcmp(&out[i], &want[i], 4) != 0;
    int clean = 1;
    for (int64_t i = D; i < D + 64; i++) clean &= out[i] == SENTINEL;
    char nm[128];
    snprintf(nm, sizeof nm, "embed_gather %s V=%lld D=%lld row=%lld", nvfp4 ? "nvfp4" : "bf16", (long long)V,
             (long long)D, (long long)row);
    printf("%-44s %s  differ=%lld/%lld\n", nm, differ ? "FAIL" : "ok  ", (long long)differ, (long long)D);
    if (differ) gt_fails++;
    snprintf(nm, sizeof nm, "embed_gather %s row=%lld writes only out[0..D)", nvfp4 ? "nvfp4" : "bf16", (long long)row);
    gt_expect(nm, clean);
    free(want);
}

/* rows 0, V - 1 and two random rows of a random [V, D] table */
static void case_embed(int nvfp4, int64_t V, int64_t D) {
    const float factor = 3.1e-4f;
    const int64_t wbytes = nvfp4 ? V * D / 2 : V * D * 2, sbytes = nvfp4 ? V * D / 16 : 16;
    id<MTLBuffer> wb = gt_buf(NULL, (size_t)wbytes), sb = gt_buf(NULL, (size_t)sbytes);
    if (nvfp4) {
        gq_fill_codes(NN_QFMT_NVFP4, wb.contents, wbytes);
        gq_fill_scales(NN_QFMT_NVFP4, sb.contents, sbytes);
    } else {
        gt_fill_bf16(wb.contents, V * D, 3.0f);
    }
    const int64_t rows[4] = {0, V - 1, (int64_t)((gt_frand() + 1.0f) * 0.5f * (float)V) % V,
                             (int64_t)((gt_frand() + 1.0f) * 0.5f * (float)V) % V};
    for (int i = 0; i < 4; i++) gather(nvfp4, wb, sb, factor, V, D, rows[i]);
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    for (int nv = 0; nv < 2; nv++) {
        case_embed(nv, 64, 2304);
        case_embed(nv, 512, 256);
        case_embed(nv, 8, 16);
    }
    return gt_finish("t_embed");
}
