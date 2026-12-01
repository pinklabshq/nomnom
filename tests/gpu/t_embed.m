/* embed_gather: BF16 rows bit for bit, including the row-id form. --mutate flips one element's
 * pairing and must change the gathered row. */
#include "gpu/gpu_test.h"
#include "ref/ref_embed.h"

#define SENTINEL 12345.0f

static id<MTLComputePipelineState> epipe(int byid, int mut) {
    nn_fc_t fc[2] = {{NN_FC_EMBED_ID, 1, byid}, {NN_FC_EMBED_MUTATE, 1, mut}};
    return gt_pipeline("embed_gather", fc, 2);
}

static void one(int64_t V, int64_t D, int64_t row, int byid, int mut) {
    uint16_t *w = malloc((size_t)(V * D) * 2);
    gt_fill_bf16(w, V * D, 1.0f);
    id<MTLBuffer> wb = gt_buf(w, (size_t)(V * D) * 2), sb = gt_buf(NULL, 16);
    id<MTLBuffer> out = gt_buf(NULL, (size_t)(D + 64) * 4), idb = gt_buf(NULL, 4);
    float *got = out.contents;
    for (int64_t i = 0; i < D + 64; i++) got[i] = SENTINEL;
    *(int32_t *)idb.contents = (int32_t)row;
    const nn_embed_args a = {(int32_t)D, byid ? 0 : (int32_t)row};
    gt_dispatch_t d = gt_begin(epipe(byid, mut));
    [d.enc setBuffer:wb offset:0 atIndex:NN_EMBED_BUF_W];
    [d.enc setBuffer:sb offset:0 atIndex:NN_EMBED_BUF_S];
    [d.enc setBuffer:out offset:0 atIndex:NN_EMBED_BUF_OUT];
    [d.enc setBytes:&a length:sizeof a atIndex:NN_EMBED_BUF_ARGS];
    if (byid) [d.enc setBuffer:idb offset:0 atIndex:NN_EMBED_BUF_ID];
    [d.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((D + NN_EMBED_TG - 1) / NN_EMBED_TG), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(NN_EMBED_TG, 1, 1)];
    gt_run_encoded(d);

    float *want = malloc((size_t)D * 4);
    nn_ref_embed_gather(w, D, row, want);
    int64_t bad = 0, clean = 1;
    for (int64_t c = 0; c < D; c++) bad += got[c] != want[c];
    for (int64_t c = D; c < D + 64; c++) clean &= got[c] == SENTINEL;
    char nm[128];
    snprintf(nm, sizeof nm, "embed_gather bf16 D=%lld row=%lld%s bit for bit", (long long)D, (long long)row,
             byid ? " id" : "");
    gt_expect(nm, bad == 0);
    snprintf(nm, sizeof nm, "embed_gather bf16 D=%lld row=%lld%s writes only out[0..D)", (long long)D,
             (long long)row, byid ? " id" : "");
    gt_expect(nm, clean);
    free(want);
    free(w);
}

static int suite(int mut) {
    one(8, 16, 7, 0, mut);
    one(1, 256, 0, 0, mut);
    one(18, 256, 17, 0, mut);
    one(104, 2304, 103, 0, mut);
    one(32, 4096, 31, 1, mut);
    return gt_fails;
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    return gt_suites("t_embed", suite, 0, 1, (int[]){1}, (const char *[]){"embed_gather"});
}
