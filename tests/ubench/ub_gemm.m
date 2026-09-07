/* ubench: gemm_q4 <T> <K> <N> [tile] [epi]   (tile 32x64|64x128, epi f32|bf16|silu|resid)
 * gemm_q4_deq and gemm_bf16 take the same arguments and time the A/B kernels. */
#include "gpu_test.h"
#include "ubench.h"

#define NW 4

static int inited;

static int parse_tile(const char *s, int N) {
    if (!s) return N >= 4096 ? NN_GEMM_TILE_64x128 : NN_GEMM_TILE_32x64;
    if (strcmp(s, "32x64") == 0) return NN_GEMM_TILE_32x64;
    if (strcmp(s, "64x128") == 0) return NN_GEMM_TILE_64x128;
    return -1;
}

static int parse_epi(const char *s) {
    if (!s || strcmp(s, "f32") == 0) return NN_GEMM_EPI_STORE_F32;
    if (strcmp(s, "bf16") == 0) return NN_GEMM_EPI_STORE_BF16;
    if (strcmp(s, "silu") == 0) return NN_GEMM_EPI_SILU_MUL;
    if (strcmp(s, "resid") == 0) return NN_GEMM_EPI_RESID_F32;
    return -1;
}

static void fill_words(uint32_t *p, size_t n) {
    uint64_t s = 0x1234567ull;
    for (size_t i = 0; i < n; i++) { s = s * 6364136223846793005ull + 1442695040888963407ull; p[i] = (uint32_t)(s >> 32); }
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static int run(const char *fn, int argc, char **argv, int reps, nn_ub_result_t *out) {
    if (argc < 3 || argc > 5) { fprintf(stderr, "usage: %s <T> <K> <N> [tile] [epi]\n", fn); return -1; }
    const int T = atoi(argv[0]), K = atoi(argv[1]), N = atoi(argv[2]);
    const int tile = parse_tile(argc > 3 ? argv[3] : NULL, N);
    const int epi = parse_epi(argc > 4 ? argv[4] : NULL);
    if (T < 1 || K < 64 || K % 64 || N < 1 || tile < 0 || epi < 0) { fprintf(stderr, "%s: bad args\n", fn); return -1; }
    const int mul = epi == NN_GEMM_EPI_SILU_MUL;
    if (mul && N % 128) { fprintf(stderr, "%s: silu needs N %% 128 == 0\n", fn); return -1; }
    const int bf16w = strcmp(fn, "gemm_bf16") == 0;
    const int nw = bf16w ? 2 : NW;
    if (!inited) { gt_init(); inited = 1; }

    const size_t abytes = bf16w ? (size_t)N * K * 2 : nn_quant_region_a_bytes(4, N, K);
    const size_t bbytes = nn_quant_region_b_bytes(N, K);
    id<MTLBuffer> A[NW], B[NW];
    uint32_t *tmp = malloc(abytes);
    for (int i = 0; i < nw; i++) {
        fill_words(tmp, abytes / 4);
        if (bf16w) {
            uint16_t *h = (uint16_t *)tmp;
            for (size_t j = 0; j < abytes / 2; j++) h[j] = (uint16_t)(0x3C00 | (h[j] & 0x807F));
        }
        A[i] = gt_buf(tmp, abytes);
        uint32_t *bw = malloc(bbytes);
        for (size_t j = 0; j < bbytes / 4; j++) bw[j] = 0xB8002C00u;
        B[i] = gt_buf(bw, bbytes);
        free(bw);
    }
    free(tmp);
    uint16_t *xb = malloc((size_t)T * K * 2);
    for (size_t i = 0; i < (size_t)T * K; i++) xb[i] = gt_f32_to_bf16(gt_frand());
    id<MTLBuffer> X = gt_buf(xb, (size_t)T * K * 2);
    free(xb);
    const int ldy = mul ? N / 2 : N;
    const size_t ybytes = (size_t)T * ldy * (epi == NN_GEMM_EPI_STORE_F32 || epi == NN_GEMM_EPI_RESID_F32 ? 4 : 2);
    id<MTLBuffer> Y = gt_buf(NULL, ybytes + 4096);
    id<MTLBuffer> dummy = gt_buf(NULL, 16);

    nn_fc_t fcs[3] = { { NN_FC_GEMM_BIAS, 1, 0 }, { NN_FC_GEMM_EPI, 0, epi }, { NN_FC_GEMM_TILE, 0, tile } };
    id<MTLComputePipelineState> p = gt_pipeline(fn, fcs, 3);
    const int BM = tile == NN_GEMM_TILE_64x128 ? 64 : 32;
    const int BN = (tile == NN_GEMM_TILE_64x128 || mul) ? 128 : 64;
    const NSUInteger tg = tile == NN_GEMM_TILE_64x128 ? NN_GEMM_TG_64x128 : NN_GEMM_TG_32x64;
    nn_gemm_args args = { T, N, K, K, ldy };
    printf("  %s %s: tg_mem=%lu B, max_threads/tg=%lu, grid %dx%d\n", fn, tile ? "64x128" : "32x64",
           (unsigned long)p.staticThreadgroupMemoryLength, (unsigned long)p.maxTotalThreadsPerThreadgroup,
           (N + BN - 1) / BN, (T + BM - 1) / BM);

    double *times = malloc((size_t)reps * sizeof(double));
    double warm = 0;
    int r = -3;
    while (r < reps) {
        const int w = (r + 3) % nw;
        gt_dispatch_t d = gt_begin(p);
        [d.enc setBuffer:A[w] offset:0 atIndex:0];
        [d.enc setBuffer:bf16w ? dummy : B[w] offset:0 atIndex:1];
        [d.enc setBuffer:X offset:0 atIndex:2];
        [d.enc setBuffer:dummy offset:0 atIndex:3];
        [d.enc setBuffer:Y offset:0 atIndex:4];
        [d.enc setBytes:&args length:sizeof args atIndex:5];
        double s = gt_run(d, (NSUInteger)((N + BN - 1) / BN), (NSUInteger)((T + BM - 1) / BM), tg);
        if (r >= 0) times[r] = s;
        else warm += s;
        if (r == -1 && warm < 0.05) continue;
        r++;
    }
    qsort(times, (size_t)reps, sizeof(double), cmp_double);
    const double med = times[reps / 2];
    free(times);
    out->us_per_call = med * 1e6;
    out->tflops = 2.0 * T * (double)N * K / med / 1e12;
    out->bytes = (double)(abytes + (bf16w ? 0 : bbytes)) + (double)T * K * 2 + (double)ybytes;
    out->gbps = out->bytes / med / 1e9;
    return 0;
}

static int ub_gemm_q4(int argc, char **argv, int reps, nn_ub_result_t *out) { return run("gemm_q4_bf16", argc, argv, reps, out); }
static int ub_gemm_q4_deq(int argc, char **argv, int reps, nn_ub_result_t *out) { return run("gemm_q4_bf16_deq", argc, argv, reps, out); }
static int ub_gemm_bf16(int argc, char **argv, int reps, nn_ub_result_t *out) { return run("gemm_bf16", argc, argv, reps, out); }

NN_UBENCH("gemm_q4", "<T> <K> <N> [32x64|64x128] [f32|bf16|silu|resid]", ub_gemm_q4)
NN_UBENCH("gemm_q4_deq", "<T> <K> <N> [32x64|64x128] [f32|bf16|silu|resid]   (bf16 dequant in the loader)", ub_gemm_q4_deq)
NN_UBENCH("gemm_bf16", "<T> <K> <N> [32x64|64x128] [f32|bf16|silu|resid]   (pre-dequantized bf16 weights)", ub_gemm_bf16)
