#include "gpu/quant_test.h"

enum { MUT_NONE, MUT_UPROXY };
static int g_mut;

static id<MTLComputePipelineState> upipe(const char *name) {
    const nn_fc_t fc = {NN_FC_UPROXY_MUTATE, 1, g_mut == MUT_UPROXY};
    return gt_pipeline(name, &fc, 1);
}

static uint16_t f32_to_half_bits(float x) {
    const _Float16 h = (_Float16)x;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static void case_proxy_x(int64_t D) {
    float *x = gt_fill_act(D, 20.0f);
    id<MTLBuffer> xb = gt_buf(x, (size_t)D * 4), yb = gt_buf(NULL, (size_t)D * 2);
    nn_upx_args a = {(int32_t)D, {0}};
    gt_dispatch_t d = gt_begin(upipe("unembed_proxy_x"));
    [d.enc setBuffer:xb offset:0 atIndex:NN_UPX_BUF_X];
    [d.enc setBuffer:yb offset:0 atIndex:NN_UPX_BUF_Y];
    [d.enc setBytes:&a length:sizeof a atIndex:NN_UPX_BUF_ARGS];
    gt_run(d, (NSUInteger)((D + NN_UPX_TG - 1) / NN_UPX_TG), 1, NN_UPX_TG);
    const uint16_t *got = yb.contents;
    int ok = 1;
    for (int64_t i = 0; i < D; i++) ok &= got[i] == f32_to_half_bits(x[i]);
    char nm[96];
    snprintf(nm, sizeof nm, "unembed_proxy_x f32 to half D=%lld exact", (long long)D);
    gt_expect(nm, ok);
    free(x);
}

static double u2h_weight(const uint8_t *codes, const uint8_t *scales, int64_t K, int64_t r, int64_t c) {
    const int64_t ch = c / 32, within = c % 32, blk = within / 16, j = (within % 16) / 2;
    const uint8_t *p = codes + r * (K / 4) + ch * 8 + blk * 4;
    const int bit = 2 * (int)j + 16 * (int)(within % 2);
    const int code = (p[(bit / 8)] >> (bit % 8)) & 3;
    static const double lev[4] = {-1.5, -0.5, 0.5, 1.5};
    return lev[code] * nn_ref_e4m3(scales[r * (K / 16) + c / 16]);
}

/* Scalar reference of the layout and values. The kernel deliberately sums in half, so this is a
 * tolerance check of that arithmetic, not a bit rule. */
static void case_proxy_gemv(int64_t N, int64_t K) {
    id<MTLBuffer> cb = gt_buf(NULL, (size_t)(N * K / 4)), sb = gt_buf(NULL, (size_t)(N * K / 16));
    uint8_t *codes = cb.contents, *scales = sb.contents;
    for (int64_t i = 0; i < N * K / 4; i++) codes[i] = (uint8_t)gq_bits();
    for (int64_t i = 0; i < N * K / 16; i++) scales[i] = 0x38; /* 1.0 */
    float *x = gt_fill_act(K, 1.0f);
    uint16_t *xh = malloc((size_t)K * 2);
    for (int64_t i = 0; i < K; i++) xh[i] = f32_to_half_bits(x[i]);
    id<MTLBuffer> xb = gt_buf(xh, (size_t)K * 2), yb = gt_buf(NULL, (size_t)N * 4);
    nn_uproxy_args a = {(int32_t)N, (int32_t)K, {0}};
    gt_dispatch_t d = gt_begin(upipe("unembed_proxy"));
    [d.enc setBuffer:cb offset:0 atIndex:NN_UPROXY_BUF_CODES];
    [d.enc setBuffer:sb offset:0 atIndex:NN_UPROXY_BUF_SCALES];
    [d.enc setBuffer:xb offset:0 atIndex:NN_UPROXY_BUF_X];
    [d.enc setBuffer:yb offset:0 atIndex:NN_UPROXY_BUF_Y];
    [d.enc setBytes:&a length:sizeof a atIndex:NN_UPROXY_BUF_ARGS];
    gt_run(d, (NSUInteger)((N + NN_UPROXY_ROWS_PER_TG - 1) / NN_UPROXY_ROWS_PER_TG), 1, NN_UPROXY_TG);

    float *want = malloc((size_t)N * 4);
    for (int64_t r = 0; r < N; r++) {
        double acc = 0;
        for (int64_t c = 0; c < K; c++) {
            _Float16 h;
            memcpy(&h, &xh[c], 2);
            acc += u2h_weight(codes, scales, K, r, c) * (double)(float)h;
        }
        want[r] = (float)acc;
    }
    char nm[96];
    snprintf(nm, sizeof nm, "unembed_proxy u2h decode N=%lld K=%lld", (long long)N, (long long)K);
    gt_check(nm, yb.contents, want, N, 4e-3);
    free(x);
    free(xh);
    free(want);
}

typedef struct {
    float v;
    uint32_t id;
} cpair_t;

static int cpair_cmp(const void *aa, const void *bb) {
    const cpair_t *a = aa, *b = bb;
    if (a->v != b->v) return a->v > b->v ? -1 : 1;
    return (a->id > b->id) - (a->id < b->id);
}

static int64_t pow2ceil64(int64_t x) {
    int64_t p = 1;
    while (p < x) p <<= 1;
    return p;
}

static void encode_topk(id<MTLComputeCommandEncoder> e,
                        id<MTLBuffer> logits,
                        id<MTLBuffer> vals,
                        id<MTLBuffer> ids,
                        nn_utopk_args a,
                        int64_t nslices) {
    [e setBuffer:logits offset:0 atIndex:NN_UTOPK_BUF_LOGITS];
    [e setBuffer:vals offset:0 atIndex:NN_UTOPK_BUF_VALS];
    [e setBuffer:ids offset:0 atIndex:NN_UTOPK_BUF_IDS];
    [e setBytes:&a length:sizeof a atIndex:NN_UTOPK_BUF_ARGS];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)nslices, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(NN_UTOPK_TG, 1, 1)];
}

static void encode_merge(id<MTLComputeCommandEncoder> e,
                         id<MTLBuffer> vals,
                         id<MTLBuffer> ids,
                         id<MTLBuffer> outv,
                         id<MTLBuffer> outi,
                         nn_utopk_args a) {
    [e setBuffer:vals offset:0 atIndex:NN_UTOPK_BUF_VALS];
    [e setBuffer:ids offset:0 atIndex:NN_UTOPK_BUF_IDS];
    [e setBuffer:outv offset:0 atIndex:NN_UTOPK_BUF_OUTV];
    [e setBuffer:outi offset:0 atIndex:NN_UTOPK_BUF_OUTI];
    [e setBytes:&a length:sizeof a atIndex:NN_UTOPK_BUF_ARGS];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(NN_UTOPK_TG, 1, 1)];
}

static void case_topk(int64_t V, int K) {
    float *l = gt_fill(V);
    if (V > 100) {
        l[17] = 8.0f;
        l[V - 31] = 8.0f;
        l[V / 2] = 8.0f;
    }
    const int64_t nslices = (V + NN_UTOPK_TG * NN_UTOPK_LOCAL - 1) / (NN_UTOPK_TG * NN_UTOPK_LOCAL);
    const int64_t width = pow2ceil64(nslices);
    id<MTLBuffer> lb = gt_buf(l, (size_t)V * 4);
    id<MTLBuffer> vb = gt_buf(NULL, (size_t)(width * NN_UTOPK_MAX_K) * 4);
    id<MTLBuffer> ib = gt_buf(NULL, (size_t)(width * NN_UTOPK_MAX_K) * 4);
    id<MTLBuffer> ov = gt_buf(NULL, NN_UTOPK_MAX_K * 4), oi = gt_buf(NULL, NN_UTOPK_MAX_K * 4);
    nn_utopk_args a = {(int32_t)V, K, (int32_t)nslices, 0};

    id<MTLCommandBuffer> cmd = [gt_gpu->queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    [e setComputePipelineState:upipe("unembed_topk")];
    encode_topk(e, lb, vb, ib, a, nslices);
    [e setComputePipelineState:upipe("unembed_topk_merge")];
    encode_merge(e, vb, ib, ov, oi, a);
    [e endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "GPU error: %s\n", cmd.error.localizedDescription.UTF8String);
        exit(1);
    }

    cpair_t *all = malloc((size_t)V * sizeof *all);
    for (int64_t i = 0; i < V; i++) all[i] = (cpair_t){l[i], (uint32_t)i};
    qsort(all, (size_t)V, sizeof *all, cpair_cmp);
    const uint32_t *got = oi.contents;
    int ok = 1;
    for (int i = 0; i < K; i++) ok &= got[i] == all[i].id;
    char nm[128];
    snprintf(nm, sizeof nm, "unembed_topk V=%lld K=%d order and ties", (long long)V, K);
    gt_expect(nm, ok);
    free(l);
    free(all);
}

static void encode_rerank(id<MTLComputeCommandEncoder> e,
                          id<MTLBuffer> w,
                          id<MTLBuffer> s,
                          id<MTLBuffer> x,
                          id<MTLBuffer> cids,
                          id<MTLBuffer> exact,
                          id<MTLBuffer> ring,
                          id<MTLBuffer> snap,
                          nn_urerank_args a) {
    [e setBuffer:w offset:0 atIndex:NN_URERANK_BUF_W];
    [e setBuffer:s offset:0 atIndex:NN_URERANK_BUF_S];
    [e setBuffer:x offset:0 atIndex:NN_URERANK_BUF_X];
    [e setBuffer:cids offset:0 atIndex:NN_URERANK_BUF_CIDS];
    [e setBuffer:exact offset:0 atIndex:NN_URERANK_BUF_EXACT];
    [e setBuffer:ring offset:0 atIndex:NN_URERANK_BUF_RING];
    [e setBuffer:snap offset:0 atIndex:NN_URERANK_BUF_SNAP];
    [e setBytes:&a length:sizeof a atIndex:NN_URERANK_BUF_ARGS];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(NN_GEMVQ_TG, 1, 1)];
}

static void encode_full_gemv(id<MTLComputeCommandEncoder> e,
                             id<MTLBuffer> w,
                             id<MTLBuffer> s,
                             id<MTLBuffer> x,
                             id<MTLBuffer> y,
                             nn_gemvq_args a) {
    [e setBuffer:w offset:0 atIndex:NN_GEMVQ_BUF_W];
    [e setBuffer:s offset:0 atIndex:NN_GEMVQ_BUF_S];
    [e setBuffer:x offset:0 atIndex:NN_GEMVQ_BUF_X];
    [e setBuffer:y offset:0 atIndex:NN_GEMVQ_BUF_Y];
    [e setBytes:&a length:sizeof a atIndex:NN_GEMVQ_BUF_ARGS];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((a.N + NN_GEMVQ_ROWS_PER_TG - 1) / NN_GEMVQ_ROWS_PER_TG), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(NN_GEMVQ_TG, 1, 1)];
}

static void case_rerank(int64_t N, int64_t D, int K, int zero) {
    id<MTLBuffer> wb = gt_buf(NULL, (size_t)(N * D / 2)), sb = gt_buf(NULL, (size_t)(N * D / 16));
    if (zero) {
        memset(wb.contents, 0, (size_t)(N * D / 2));
        memset(sb.contents, 0x38, (size_t)(N * D / 16));
    } else {
        gq_fill_codes(NN_QFMT_NVFP4, wb.contents, N * D / 2);
        gq_fill_scales(NN_QFMT_NVFP4, sb.contents, N * D / 16);
    }
    float *x = gt_fill_act(D, 1.0f);
    uint32_t ids[NN_UTOPK_MAX_K] = {0};
    for (int i = 0; i < K; i++) ids[i] = zero ? (uint32_t)(K - 1 - i) : (uint32_t)((i * 37 + 11) % N);
    id<MTLBuffer> xb = gt_buf(x, (size_t)D * 4), full = gt_buf(NULL, (size_t)N * 4);
    id<MTLBuffer> cb = gt_buf(ids, sizeof ids), exact = gt_buf(NULL, NN_UTOPK_MAX_K * 4);
    id<MTLBuffer> snapbuf = gt_buf(NULL, (size_t)D * 4);
    int32_t ring_init[4] = {-9, -9, -9, -9};
    id<MTLBuffer> ring = gt_buf(ring_init, sizeof ring_init);
    const float factor = 3.1e-4f, softcap = 30.0f;

    id<MTLCommandBuffer> cmd = [gt_gpu->queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    nn_fc_t fc[2] = {{NN_FC_GEMVQ_ROUND, 1, 1}, {NN_FC_GEMVQ_SOFTCAP, 1, 1}};
    [e setComputePipelineState:gt_pipeline("gemv_nvfp4", fc, 2)];
    encode_full_gemv(e, wb, sb, xb, full, (nn_gemvq_args){(int32_t)N, (int32_t)D, 0, softcap, factor});
    [e setComputePipelineState:upipe("unembed_rerank")];
    encode_rerank(e, wb, sb, xb, cb, exact, ring, snapbuf, (nn_urerank_args){K, (int32_t)D, 2, 0, factor, softcap});
    [e endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "GPU error: %s\n", cmd.error.localizedDescription.UTF8String);
        exit(1);
    }

    const float *fv = full.contents, *ev = exact.contents;
    int bit = 1;
    for (int i = 0; i < K; i++) bit &= memcmp(&ev[i], &fv[ids[i]], 4) == 0;
    char nm[160];
    snprintf(nm, sizeof nm, "unembed_rerank exact logits bit-identical N=%lld D=%lld K=%d", (long long)N, (long long)D,
             K);
    gt_expect(nm, bit);
    snprintf(nm, sizeof nm, "unembed_rerank saves the exact f32 state");
    gt_expect(nm, memcmp(snapbuf.contents, x, (size_t)D * 4) == 0);
    uint32_t want = zero ? 0 : ids[0];
    if (!zero) {
        float best = -INFINITY;
        want = 0;
        for (int i = 0; i < K; i++)
            if (fv[ids[i]] > best || (fv[ids[i]] == best && ids[i] < want)) {
                best = fv[ids[i]];
                want = ids[i];
            }
    }
    const int32_t *rr = ring.contents;
    snprintf(nm, sizeof nm, "unembed_rerank argmax %s lowest-id tie", zero ? "uses" : "order");
    gt_expect(nm, rr[2] == (int32_t)want && rr[0] == -9 && rr[1] == -9 && rr[3] == -9);
    free(x);
}

static int suite(int mut) {
    gt_fails = 0;
    g_mut = mut;
    case_proxy_x(256);
    case_proxy_x(2304);
    case_proxy_gemv(130, 256);
    case_proxy_gemv(655, 512);
    case_topk(500, 16);
    case_topk(10007, 64);
    case_topk(200058, 16);
    case_rerank(97, 256, 16, 0);
    case_rerank(97, 256, 64, 0);
    case_rerank(97, 2304, 64, 0);
    case_rerank(97, 256, 16, 1);
    return gt_fails;
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    if (gt_bench) return 0;
    const int muts[1] = {MUT_UPROXY};
    const char *const what[1] = {"unembed proxy path"};
    return gt_suites("t_unembed_proxy", suite, MUT_NONE, 1, muts, what);
}
