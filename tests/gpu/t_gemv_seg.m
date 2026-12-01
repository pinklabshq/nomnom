/* t_gemv_seg - gemv_seg_bf16: several GEMVs with their own weights and
 * inputs in one launch, each against the f64 reference, with sentinels around every output; and the
 * sconv_res epilogue against nn_ref_sconv_res fed with the kernel's own projection. */
#include "gpu/quant_test.h"
#include "ref/ref_attn.h"

#define PAD 16
#define SENTINEL 12345.0f

/* the kernel whose bug --mutate plants */
enum { MUT_NONE, MUT_BF16 };
static int g_mut;

typedef struct {
    int64_t N;
    int xi; /* which input vector */
    id<MTLBuffer> w, s;
} seg_t;

static id<MTLComputePipelineState> seg_pipe(int sconv) {
    nn_fc_t fc[2] = {{NN_FC_SEG_MUTATE, 1, g_mut == MUT_BF16}, {NN_FC_SEG_SCONV, 1, sconv}};
    return gt_pipeline("gemv_seg_bf16", fc, 2);
}

static void seg_fill(seg_t *s, int64_t K) {
    s->w = gt_buf(NULL, (size_t)(s->N * K * 2));
    gt_fill_bf16(s->w.contents, s->N * K, 0.05f);
    s->s = s->w;
}

/* exact pre-rounding values and sum |w x| of segment s */
static void seg_ref(const seg_t *s, const float *x, int64_t K, float *v, float *va) {
    nn_ref_gemv_bf16(s->w.contents, x, s->N, K, v, va);
}

/* binds the segments and the epilogue buffers (unused ones get the X buffer) and dispatches */
static void seg_encode(id<MTLComputeCommandEncoder> enc,
                       const seg_t *sg,
                       int n,
                       id<MTLBuffer> X,
                       id<MTLBuffer> Y,
                       nn_seg_args *a,
                       id<MTLBuffer> cw,
                       id<MTLBuffer> st,
                       id<MTLBuffer> base) {
    int tiles = 0;
    for (int i = 0; i < NN_SEG_MAX; i++) {
        const seg_t *s = &sg[i < n ? i : 0];
        if (i < n) {
            tiles += (int)((s->N + NN_SEG_BF16_ROWS_PER_TG - 1) / NN_SEG_BF16_ROWS_PER_TG);
            a->s[i].tiles = tiles;
        }
        [enc setBuffer:s->w offset:0 atIndex:NN_SEG_BUF_W + (NSUInteger)i];
        [enc setBuffer:s->s offset:0 atIndex:NN_SEG_BUF_S + (NSUInteger)i];
    }
    [enc setBuffer:X offset:0 atIndex:NN_SEG_BUF_X];
    [enc setBuffer:Y offset:0 atIndex:NN_SEG_BUF_Y];
    [enc setBytes:a length:sizeof *a atIndex:NN_SEG_BUF_ARGS];
    [enc setBuffer:cw ? cw : X offset:0 atIndex:NN_SEG_BUF_CW];
    [enc setBuffer:st ? st : X offset:0 atIndex:NN_SEG_BUF_CSTATE];
    [enc setBuffer:base ? base : X offset:0 atIndex:NN_SEG_BUF_CBASE];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(NN_SEG_TG, 1, 1)];
}

/* n segments of K columns reading nx distinct inputs; outputs packed with PAD sentinels between */
static void case_seg(const char *what, int64_t K, const int64_t *N, const int *xi, int n) {
    seg_t sg[NN_SEG_MAX];
    nn_seg_args a = {(int32_t)K, n, 0, 0, {{0}}};
    int64_t yo = 0, nx = 0;
    for (int i = 0; i < n; i++) {
        sg[i] = (seg_t){.N = N[i], .xi = xi[i]};
        seg_fill(&sg[i], K);
        a.s[i] = (nn_seg){0, (int32_t)N[i], (int32_t)(xi[i] * K), (int32_t)(yo + PAD), {0}};
        yo += PAD + N[i];
        if (xi[i] + 1 > nx) nx = xi[i] + 1;
    }
    float *x = gt_fill_act(nx * K, 1.0f);
    id<MTLBuffer> X = gt_buf(x, (size_t)(nx * K) * 4), Y = gt_buf(NULL, (size_t)(yo + PAD) * 4);
    float *y = Y.contents;
    for (int64_t i = 0; i < yo + PAD; i++) y[i] = SENTINEL;
    gt_dispatch_t d = gt_begin(seg_pipe(0));
    seg_encode(d.enc, sg, n, X, Y, &a, nil, nil, nil);
    gt_run_encoded(d);

    int clean = 1;
    for (int i = 0; i < n; i++) {
        float *v = malloc((size_t)N[i] * 4), *va = malloc((size_t)N[i] * 4);
        seg_ref(&sg[i], x + xi[i] * K, K, v, va);
        char nm[160];
        snprintf(nm, sizeof nm, "gemv_seg_%s %s seg %d N=%lld K=%lld", "bf16", what, i, (long long)N[i], (long long)K);
        gt_check_dot(nm, y + a.s[i].y, v, va, N[i], 1, 0, GT_GEMV_TOL);
        for (int64_t k = a.s[i].y - PAD; k < a.s[i].y; k++) clean &= y[k] == SENTINEL;
        free(v);
        free(va);
    }
    for (int64_t k = yo; k < yo + PAD; k++) clean &= y[k] == SENTINEL;
    char nm[160];
    snprintf(nm, sizeof nm, "gemv_seg_%s %s writes only the segments", "bf16", what);
    gt_expect(nm, clean);
    free(x);
}

/* `steps` tokens through the wo projection and the attention-side conv (L4-L6) */
static void case_sconv(const char *what, int64_t N, int64_t K, int has_base, int steps) {
    seg_t s = {.N = N, .xi = 0};
    seg_fill(&s, K);
    uint16_t *cw = malloc((size_t)N * 8);
    gt_fill_bf16(cw, N * 4, 0.7f);
    id<MTLBuffer> cwb = gt_buf(cw, (size_t)N * 8), stb = gt_buf(NULL, (size_t)N * 12);
    id<MTLBuffer> X = gt_buf(NULL, (size_t)K * 4), Y = gt_buf(NULL, (size_t)N * 4), A = gt_buf(NULL, (size_t)N * 4);
    id<MTLBuffer> B = gt_buf(NULL, (size_t)N * 4);
    float *state = calloc((size_t)N * 3, 4), *want = malloc((size_t)N * 4);
    nn_seg_args a = {(int32_t)K, 1, has_base, 0, {{0, (int32_t)N, 0, 0, {0}}}};
    for (int st = 0; st < steps; st++) {
        float *x = X.contents, *b = B.contents;
        for (int64_t k = 0; k < K; k++) x[k] = nn_ref_bf16_round(gt_frand());
        for (int64_t c = 0; c < N; c++) b[c] = nn_ref_bf16_round(gt_frand() * 5.0f);
        /* the same projection without the epilogue, then with it */
        gt_dispatch_t d = gt_begin(seg_pipe(0));
        seg_encode(d.enc, &s, 1, X, A, &a, nil, nil, nil);
        [d.enc setComputePipelineState:seg_pipe(1)];
        seg_encode(d.enc, &s, 1, X, Y, &a, cwb, stb, B);
        gt_run_encoded(d);
        nn_ref_sconv_res(A.contents, cw, state, has_base ? b : NULL, N, 0, want);
        char nm[160];
        snprintf(nm, sizeof nm, "gemv_seg_%s sconv %s step %d", "bf16", what, st);
        gt_check_r(nm, Y.contents, want, has_base ? b : NULL, N, 1.0);
    }
    char nm[160];
    snprintf(nm, sizeof nm, "gemv_seg_%s sconv %s conv state", "bf16", what);
    gt_expect(nm, memcmp(stb.contents, state, (size_t)N * 12) == 0);
    free(cw);
    free(state);
    free(want);
}

static int suite(int mut) {
    gt_fails = 0;
    g_mut = mut;
    /* Inkling-2-Mini: uq_fused, wk, wv over u_q, u_k, u_v, the global k_dyn, v_dyn rows; wo + conv.
     * tiny: D 256, Dq 192 */
    const int64_t real_n[5] = {6552, 1024, 1024, 32, 32}, tiny_n[5] = {486, 64, 64, 8, 8};
    const int local_x[5] = {0, 0, 0, 0, 0}, global_x[5] = {0, 1, 2, 1, 2};
    case_seg("real local", 2304, real_n, local_x, 3);
    case_seg("real global", 2304, real_n, global_x, 5);
    case_seg("tiny global", 256, tiny_n, global_x, 5);
    case_seg("one segment", 3072, real_n + 1, local_x, 1);
    case_sconv("real", 2304, 3072, 1, 3);
    case_sconv("real boundary", 2304, 3072, 0, 2);
    case_sconv("tiny", 256, 192, 1, 3);
    return gt_fails;
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    const int muts[1] = {MUT_BF16};
    const char *const what[1] = {"gemv_seg_bf16"};
    return gt_suites("t_gemv_seg", suite, MUT_NONE, 1, muts, what);
}
