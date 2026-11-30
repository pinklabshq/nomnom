/* t_rows - the multi-row decode kernels (docs/multirow.md) against the C references, and the attention
 * ones bit for bit against attn_fused run row by row:
 *   gemv_rows        nn_ref_gemv_q per row (GEMM tolerance); the conv epilogue against nn_ref_sconv_res
 *                    over each run of rows, from the kernel's own projections
 *   router_rows      nn_ref_gemv_bf16 per row, and the router kernel's logits bit for bit
 *   moe_group_rows   the entry lists and size-class tiles computed in C
 *   moe_w13_rows     the expert dots and activation (gq_act_ok) for every tile class
 *   moe_w2_rows      nn_ref_q_dot of the kernel's activations
 *   moe_sum_rows     the weighted sum, MLP conv and residual over each run, in f64
 *   kv_rows, attn_rows, kv_commit_rows
 *                    attn_fused on each row in order (outputs, cache, conv states bit for bit), and the
 *                    outputs against nn_ref_kv_post, nn_ref_qr_post and the attention references
 *   qr_rows, attn_dec_qk_rows, attn_dec_pv_rows, attn_dec_out_rows
 *                    the decode split path row by row, bit for bit
 * Rows form runs (consecutive positions of one context, conv history passing from row to row) over
 * several contexts, each with its own buffers. --mutate plants each kernel's bug in turn. */
#include "gpu/kv_layout.h"
#include "gpu/quant_test.h"
#include "ref/ref_attn.h"

enum { M_NONE, M_PACK, M_GEMV, M_ROUTER, M_GROUP, M_W13, M_W2, M_SUM, M_KV, M_ATTN, M_COMMIT, M_RING, M_COUNT };

static int mut;

/* fn with constants fcs and the rows mutation switch, on when fn is the kernel under mutation */
static id<MTLComputePipelineState> rows_pipe(const char *fn, int which, const nn_fc_t *fcs, int n) {
    nn_fc_t fc[8];
    memcpy(fc, fcs, (size_t)n * sizeof *fc);
    fc[n] = (nn_fc_t){NN_FC_ROWS_MUTATE, 1, mut == which};
    fc[n + 1] = (nn_fc_t){NN_FC_Q_CHECK_NAN, 1, 1};
    return gt_pipeline(fn, fc, n + 2);
}

/* R rows in runs of the given lengths; run i is context i at position t0[i] */
typedef struct {
    int R, nrun, run_of[NN_ROWS_MAX];
    nn_row rows[NN_ROWS_MAX];
} runs_t;

static runs_t runs_new(const int *len, int nrun, const int32_t *t0) {
    runs_t s = {0};
    s.nrun = nrun;
    for (int i = 0; i < nrun; i++)
        for (int j = 0; j < len[i]; j++, s.R++) {
            s.run_of[s.R] = i;
            s.rows[s.R] = (nn_row){0, 0, t0[i] + j, s.R - j, {0}};
        }
    return s;
}

/* ---- rows_pack, gemv_rows ----------------------------------------------------------------------- */

/* nb [R, K] blocks of x as rows_pack's bf16 row pairs, ceil(R / 2) K words per block */
static uint32_t *pairs_of(const float *x, int R, int64_t K, int nb) {
    const int64_t pr = (R + 1) / 2;
    uint32_t *p = calloc((size_t)(nb * pr * K), 4);
    for (int b = 0; b < nb; b++)
        for (int r = 0; r < R; r++)
            for (int64_t k = 0; k < K; k++) {
                uint32_t u;
                memcpy(&u, &x[(b * R + r) * K + k], 4);
                p[(b * pr + r / 2) * K + k] |= r % 2 ? u & 0xffff0000u : u >> 16;
            }
    return p;
}

/* nb blocks of R rows, the blocks xs words apart in X and ps apart in XP, against pairs_of bit for bit */
static void case_pack(int R, int64_t K, int nb) {
    const int64_t pr = (R + 1) / 2, xs = R * K + 4, ps = pr * K + 8;
    float *x = gt_fill_act(nb * xs, 3.0f), *xc = malloc((size_t)(nb * R * K) * 4);
    for (int b = 0; b < nb; b++) memcpy(xc + b * R * K, x + b * xs, (size_t)(R * K) * 4);
    id<MTLBuffer> xb = gt_buf(x, (size_t)(nb * xs) * 4), pb = gt_buf(NULL, (size_t)(nb * ps) * 4);
    uint32_t *got = pb.contents;
    for (int64_t i = 0; i < nb * ps; i++) got[i] = 0xdeadbeefu;
    const nn_packr_args a = {(int32_t)K, R, (uint32_t)xs, (uint32_t)ps};
    const nn_fc_t none[1] = {{0, 0, 0}};
    gt_dispatch_t d = gt_begin(rows_pipe("rows_pack", M_PACK, none, 0));
    [d.enc setBuffer:xb offset:0 atIndex:NN_PACKR_BUF_X];
    [d.enc setBuffer:pb offset:0 atIndex:NN_PACKR_BUF_XP];
    [d.enc setBytes:&a length:sizeof a atIndex:NN_PACKR_BUF_ARGS];
    [d.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(K / 4 + NN_PACKR_TG - 1) / NN_PACKR_TG, (NSUInteger)pr,
                                            (NSUInteger)nb)
          threadsPerThreadgroup:MTLSizeMake(NN_PACKR_TG, 1, 1)];
    gt_run_encoded(d);
    uint32_t *want = pairs_of(xc, R, K, nb);
    int same = 1, clean = 1;
    for (int b = 0; b < nb; b++) {
        same &= !memcmp(got + b * ps, want + b * pr * K, (size_t)(pr * K) * 4);
        for (int64_t i = pr * K; i < ps; i++) clean &= got[b * ps + i] == 0xdeadbeefu;
    }
    char nm[96];
    snprintf(nm, sizeof nm, "rows_pack R=%d K=%lld blocks=%d bit for bit", R, (long long)K, nb);
    gt_expect(nm, same);
    snprintf(nm, sizeof nm, "rows_pack R=%d K=%lld writes only its pairs", R, (long long)K);
    gt_expect(nm, clean);
    free(want);
    free(xc);
    free(x);
}

typedef struct {
    int64_t N;
    id<MTLBuffer> codes, scales;
    float f;
} gmat_t;

static const char *gmat_fmt_name(int fmt) {
    return fmt == NN_QFMT_NVFP4 ? "nvfp4" : fmt == NN_QFMT_MXFP8 ? "mxfp8" : "bf16";
}

static int64_t gmat_code_bytes(int fmt, int64_t N, int64_t K) {
    return fmt == NN_QFMT_BF16 ? N * K * 2 : gq_code_bytes(fmt, N, K);
}

static gmat_t gmat_new(int fmt, int64_t N, int64_t K) {
    gmat_t m = {N, gt_buf(NULL, (size_t)gmat_code_bytes(fmt, N, K)), fmt == NN_QFMT_BF16 ? gt_buf(NULL, 16) : gt_buf(NULL, (size_t)gq_scale_bytes(fmt, N, K)),
                fmt == NN_QFMT_NVFP4 ? (3.0f + gt_frand()) / 2688.0f : 1.0f};
    if (fmt == NN_QFMT_BF16) {
        gt_fill_bf16(m.codes.contents, N * K, 1.0f);
    } else {
        gq_fill_codes(fmt, m.codes.contents, gq_code_bytes(fmt, N, K));
        gq_fill_scales(fmt, m.scales.contents, gq_scale_bytes(fmt, N, K));
    }
    return m;
}

static nn_ref_qmat gmat_ref(const gmat_t *m, int fmt, int64_t K) {
    return (nn_ref_qmat){fmt, m->N, K, m->codes.contents, m->scales.contents, m->f};
}

/* one gemv_rows launch; with cw, the conv epilogue's bindings */
static void gemv_launch(id<MTLComputePipelineState> p,
                        const gmat_t *m,
                        int nseg,
                        id<MTLBuffer> xb,
                        id<MTLBuffer> out,
                        const nn_gemvr_args *a,
                        int64_t tiles,
                        id<MTLBuffer> cw,
                        const runs_t *rs,
                        id<MTLBuffer> base,
                        const id<MTLBuffer> *st,
                        int nst) {
    gt_dispatch_t d = gt_begin(p);
    for (int i = 0; i < NN_SEG_MAX; i++) {
        [d.enc setBuffer:m[i < nseg ? i : 0].codes offset:0 atIndex:NN_GEMVR_BUF_W + (NSUInteger)i];
        [d.enc setBuffer:m[i < nseg ? i : 0].scales offset:0 atIndex:NN_GEMVR_BUF_S + (NSUInteger)i];
    }
    [d.enc setBuffer:xb offset:0 atIndex:NN_GEMVR_BUF_X];
    [d.enc setBuffer:out offset:0 atIndex:NN_GEMVR_BUF_Y];
    [d.enc setBuffer:xb offset:0 atIndex:NN_GEMVR_BUF_CAP];
    [d.enc setBytes:a length:sizeof *a atIndex:NN_GEMVR_BUF_ARGS];
    if (cw) {
        [d.enc setBuffer:cw offset:0 atIndex:NN_GEMVR_BUF_CW];
        [d.enc setBytes:rs->rows length:(NSUInteger)rs->R * sizeof(nn_row) atIndex:NN_GEMVR_BUF_ROWS];
        [d.enc setBuffer:base offset:0 atIndex:NN_GEMVR_BUF_BASE];
        for (int i = 0; i < nst; i++) [d.enc useResource:st[i] usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    }
    gt_run(d, (NSUInteger)tiles, 1, NN_GEMVR_TG);
}

/* gemv_rows over nseg matrices of K columns for R rows: each segment's own rows of x, its rows of y.
 * With conv (one segment), also the attention conv epilogue over runs. */
static void case_gemv(int fmt, int R, int64_t K, const int64_t *Ns, int nseg, float softcap, int conv) {
    gmat_t m[NN_SEG_MAX];
    nn_gemvr_args a = {.K = (int32_t)K, .nseg = nseg, .softcap = softcap};
    int64_t xo = 0, yo = 0, tiles = 0;
    for (int s = 0; s < nseg; s++) {
        m[s] = gmat_new(fmt, Ns[s], K);
        tiles += (Ns[s] + NN_GEMVR_ROWS_PER_TG - 1) / NN_GEMVR_ROWS_PER_TG;
        a.s[s] = (nn_seg){(int32_t)tiles, (int32_t)Ns[s], (int32_t)xo, (int32_t)yo, m[s].f, {0}};
        xo += R * K;
        yo += R * Ns[s] + 4;
    }
    float *x = gt_fill_act(xo, 2.0f);
    const int64_t pr = (R + 1) / 2;
    uint32_t *xp = pairs_of(x, R, K, nseg);
    for (int s = 0; s < nseg; s++) a.s[s].x = (int32_t)(s * pr * K);
    id<MTLBuffer> xb = gt_buf(xp, (size_t)(nseg * pr * K) * 4), yb = gt_buf(NULL, (size_t)yo * 4);
    free(xp);
    for (int64_t i = 0; i < yo; i++) ((float *)yb.contents)[i] = 12345.0f;
    nn_fc_t fc[4] = {
        {NN_FC_ROWS, 0, R}, {NN_FC_ROWS_FMT, 0, fmt}, {NN_FC_ROWS_SOFTCAP, 1, softcap > 0}, {NN_FC_ROWS_SCONV, 1, 0}};
    gemv_launch(rows_pipe("gemv_rows", M_GEMV, fc, 4), m, nseg, xb, yb, &a, tiles, nil, NULL, nil, NULL, 0);

    float *v = malloc((size_t)Ns[0] * 4), *vabs = malloc((size_t)Ns[0] * 4);
    for (int s = 0; s < nseg; s++) {
        float *vs = realloc(v, (size_t)Ns[s] * 4), *va = realloc(vabs, (size_t)Ns[s] * 4);
        v = vs;
        vabs = va;
        for (int t = 0; t < R; t++) {
            if (fmt == NN_QFMT_BF16)
                nn_ref_gemv_bf16((const uint16_t *)m[s].codes.contents, x + (s * R + t) * K, Ns[s], K, v, vabs);
            else {
                const nn_ref_qmat q = gmat_ref(&m[s], fmt, K);
                nn_ref_gemv_q(&q, x + (s * R + t) * K, v, vabs);
            }
            char nm[128];
            snprintf(nm, sizeof nm, "gemv_rows %s R=%d K=%lld seg %d row %d%s", gmat_fmt_name(fmt), R, (long long)K, s,
                     t, softcap > 0 ? " softcap" : "");
            gt_check_dot(nm, (float *)yb.contents + a.s[s].y + t * Ns[s], v, vabs, Ns[s], 1, softcap, GT_GEMM_TOL);
        }
        gt_expect("gemv_rows sentinel after segment", ((float *)yb.contents)[a.s[s].y + R * Ns[s]] == 12345.0f);
    }
    free(v);
    free(vabs);
    if (!conv) return;

    /* the conv epilogue from the kernel's own projections: runs of 1, R - 3 and 2 rows */
    const int64_t C = Ns[0];
    const int len[3] = {1, R - 3, 2};
    const int32_t t0[3] = {0, 9, 40};
    runs_t rs = runs_new(len, 3, t0);
    id<MTLBuffer> st[3], base = gt_buf(NULL, (size_t)(R * C) * 4), rb = gt_buf(NULL, (size_t)(R * C) * 4);
    uint16_t *cw = malloc((size_t)C * 8);
    gt_fill_bf16(cw, C * 4, 0.7f);
    id<MTLBuffer> cwb = gt_buf(cw, (size_t)C * 8);
    float *state[3], *bv = base.contents;
    for (int i = 0; i < R * C; i++) bv[i] = gt_frand() * 3.0f;
    for (int i = 0; i < 3; i++) {
        st[i] = gt_buf(NULL, 64 + (size_t)C * 12);
        float *sp = (float *)((uint8_t *)st[i].contents + 64);
        for (int j = 0; j < 3 * C; j++) sp[j] = t0[i] ? nn_ref_bf16_round(gt_frand() * 2.0f) : 0.0f;
        state[i] = malloc((size_t)C * 12);
        memcpy(state[i], sp, (size_t)C * 12);
    }
    for (int r = 0; r < R; r++) rs.rows[r].conv = st[rs.run_of[r]].gpuAddress;
    a.has_base = 1;
    a.conv_off = 64;
    fc[3].value = 1;
    gemv_launch(rows_pipe("gemv_rows", M_GEMV, fc, 4), m, nseg, xb, rb, &a, tiles, cwb, &rs, base, st, 3);
    float *want = malloc((size_t)C * 4);
    for (int r = 0; r < R; r++) {
        nn_ref_sconv_res((float *)yb.contents + r * C, cw, state[rs.run_of[r]], bv + r * C, C, 0, want);
        char nm[128];
        snprintf(nm, sizeof nm, "gemv_rows conv epilogue R=%d row %d (run %d)", R, r, rs.run_of[r]);
        gt_check_r(nm, (float *)rb.contents + r * C, want, bv + r * C, C, 0.01);
    }
    int same = 1;
    for (int i = 0; i < 3; i++) same &= !memcmp((uint8_t *)st[i].contents + 64, state[i], (size_t)C * 12);
    gt_expect("gemv_rows conv epilogue: each run's conv state", same);
    for (int i = 0; i < 3; i++) free(state[i]);
    free(want);
    free(cw);
    free(x);
}

static void case_gemv_head_bf16(void) {
    const int R = 16;
    const int64_t N = 200058, K = 2304;
    gmat_t m = {N, gt_buf(NULL, (size_t)(N * K * 2)), gt_buf(NULL, 16), 1.0f};
    int64_t rows[72];
    const int64_t edge[] = {0,  1,  7,    8,    15,   16,   23,   24,   31,     32,     33,     63,
                            64, 65, 1023, 1024, 1025, 6551, 6552, 6553, 200031, 200032, 200033, 200057};
    int nr = 0;
    for (int i = 0; i < (int)(sizeof edge / sizeof edge[0]); i++) rows[nr++] = edge[i];
    for (int i = 0; nr < 72; i++) {
        const int64_t r = (i * 7919 + 12345) % (N - 64) + 16;
        int dup = 0;
        for (int j = 0; j < nr; j++) dup |= rows[j] == r;
        if (!dup) rows[nr++] = r;
    }
    uint16_t *w = m.codes.contents;
    for (int i = 0; i < nr; i++) gt_fill_bf16(w + rows[i] * K, K, 1.0f);

    float *x = gt_fill_act(R * K, 2.0f);
    uint32_t *xp = pairs_of(x, R, K, 1);
    id<MTLBuffer> xb = gt_buf(xp, (size_t)((R + 1) / 2 * K) * 4), yb = gt_buf(NULL, (size_t)(R * N + 1) * 4);
    free(xp);
    for (int64_t i = 0; i < R * N + 1; i++) ((float *)yb.contents)[i] = 12345.0f;
    nn_gemvr_args a = {.K = (int32_t)K, .nseg = 1, .softcap = 30.0f};
    a.s[0] = (nn_seg){(int32_t)((N + NN_GEMVR_ROWS_PER_TG - 1) / NN_GEMVR_ROWS_PER_TG), (int32_t)N, 0, 0, 1.0f, {0}};
    const nn_fc_t fc[4] = {
        {NN_FC_ROWS, 0, R}, {NN_FC_ROWS_FMT, 0, NN_QFMT_BF16}, {NN_FC_ROWS_SOFTCAP, 1, 1}, {NN_FC_ROWS_SCONV, 1, 0}};
    gemv_launch(rows_pipe("gemv_rows", M_GEMV, fc, 4), &m, 1, xb, yb, &a, a.s[0].tiles, nil, NULL, nil, NULL, 0);

    float *got = malloc((size_t)nr * 4), *v = malloc((size_t)nr * 4), *va = malloc((size_t)nr * 4);
    const float *y = yb.contents;
    for (int t = 0; t < R; t++) {
        for (int i = 0; i < nr; i++) {
            nn_ref_gemv_bf16(w + rows[i] * K, x + t * K, 1, K, v + i, va + i);
            got[i] = y[t * N + rows[i]];
        }
        char nm[128];
        snprintf(nm, sizeof nm, "gemv_rows bf16 real unembed row %d", t);
        gt_check_dot(nm, got, v, va, nr, 1, 30.0f, GT_GEMM_TOL);
    }
    gt_expect("gemv_rows bf16 real unembed sentinel", y[R * N] == 12345.0f);
    free(got);
    free(v);
    free(va);
    free(x);
}

/* kv_ring_rows copy and restore over rows crossing the tiny ring's wrap; restore rows 1..R-2 only */
static void case_ring(void) {
    const int R = 6, G = 2, d = 32, window = 8, crows = 8;
    const size_t half = (size_t)G * crows * d * 2, bytes = 2 * half, elems = bytes / 2;
    id<MTLBuffer> kv = gt_buf(NULL, bytes), snap = gt_buf(NULL, (size_t)R * 2 * G * d * 2);
    uint16_t *orig = malloc(bytes), *junk = malloc(bytes), *want = malloc(bytes);
    gt_fill_bf16(kv.contents, (int64_t)elems, 3.0f);
    memcpy(orig, kv.contents, bytes);
    for (size_t i = 0; i < elems; i++) junk[i] = nn_ref_f32_to_bf16(9.0f + (float)(i % 17));

    nn_row rows[NN_ROWS_MAX] = {0};
    for (int r = 0; r < R; r++) rows[r] = (nn_row){kv.gpuAddress, 0, 3 + r, 0, {0}};
    nn_attnr_args a = {0};
    a.R = R;
    a.G = G;
    a.window = window;
    a.crows = crows;
    a.v_off = (uint32_t)half;
    nn_fc_t fd[1] = {{NN_FC_HEAD_D, 0, d}};
    id<MTLComputePipelineState> pipe = rows_pipe("kv_ring_rows", M_RING, fd, 1);
    for (int restore = 0; restore < 2; restore++) {
        const nn_ringr_args z = {restore, restore ? R - 2 : R, restore, 0};
        id<MTLCommandBuffer> cb = [gt_gpu->queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e useResource:kv usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [e setComputePipelineState:pipe];
        [e setBuffer:snap offset:0 atIndex:NN_KVR_BUF_ST];
        [e setBytes:&a length:sizeof a atIndex:NN_KVR_BUF_ARGS];
        [e setBytes:rows length:(NSUInteger)R * sizeof(nn_row) atIndex:NN_KVR_BUF_ROWS];
        [e setBytes:&z length:sizeof z atIndex:NN_KVR_BUF_RING];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(G * d / 8 + NN_KVCR_TG - 1) / NN_KVCR_TG, 2, (NSUInteger)R)
            threadsPerThreadgroup:MTLSizeMake(NN_KVCR_TG, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        gt_expect("kv_ring_rows command buffer", cb.status == MTLCommandBufferStatusCompleted);
        if (!restore) memcpy(kv.contents, junk, bytes);
    }

    const uint16_t *sp = snap.contents;
    int ok = 1;
    for (int r = 0; r < R; r++)
        for (int y = 0; y < 2; y++)
            for (int g = 0; g < G; g++) {
                const size_t row = (size_t)nn_kv_row(3 + r, window);
                const uint16_t *cp = orig + y * half / 2 + ((size_t)g * crows + row) * d;
                const uint16_t *rp = sp + (((size_t)r * 2 + y) * G + g) * d;
                ok &= !memcmp(cp, rp, (size_t)d * 2);
            }
    gt_expect("kv_ring_rows saves each overwritten ring row", ok);

    memcpy(want, junk, bytes);
    for (int r = 1; r < R - 1; r++)
        for (int y = 0; y < 2; y++)
            for (int g = 0; g < G; g++) {
                const size_t row = (size_t)nn_kv_row(3 + r, window);
                uint16_t *cp = want + y * half / 2 + ((size_t)g * crows + row) * d;
                const uint16_t *rp = orig + y * half / 2 + ((size_t)g * crows + row) * d;
                memcpy(cp, rp, (size_t)d * 2);
            }
    gt_expect("kv_ring_rows restores exactly the rejected rows", !memcmp(kv.contents, want, bytes));
    free(orig);
    free(junk);
    free(want);
}

/* gemv_rows' NVFP4 decode, exhaustively: row r holds code r % 16 in column 0 (zeros elsewhere) under
 * scale r / 16, and x is one in column 0 and zero elsewhere, so each output is exactly the decoded
 * weight (bf16 holds every e2m1 * e4m3) and a misplaced code reads a zero */
static void case_decoders(void) {
    const int64_t K = 32, N = 256 * 16;
    const int R = 2;
    gmat_t m = {N, gt_buf(NULL, (size_t)gq_code_bytes(NN_QFMT_NVFP4, N, K)),
                gt_buf(NULL, (size_t)gq_scale_bytes(NN_QFMT_NVFP4, N, K)), 1.0f};
    uint8_t *w = m.codes.contents, *sc = m.scales.contents;
    for (int64_t r = 0; r < N; r++) {
        w[r * K / 2] = (uint8_t)(r % 16);
        sc[r * 2] = (uint8_t)(r / 16);
        sc[r * 2 + 1] = 0x38;
    }
    uint32_t xp[32] = {0x3f803f80u};
    id<MTLBuffer> xb = gt_buf(xp, sizeof xp), yb = gt_buf(NULL, (size_t)(R * N) * 4);
    nn_gemvr_args a = {.K = (int32_t)K, .nseg = 1};
    a.s[0] = (nn_seg){(int32_t)(N / NN_GEMVR_ROWS_PER_TG), (int32_t)N, 0, 0, 1.0f, {0}};
    const nn_fc_t fc[4] = {
        {NN_FC_ROWS, 0, R}, {NN_FC_ROWS_FMT, 0, NN_QFMT_NVFP4}, {NN_FC_ROWS_SOFTCAP, 1, 0}, {NN_FC_ROWS_SCONV, 1, 0}};
    gemv_launch(rows_pipe("gemv_rows", M_GEMV, fc, 4), &m, 1, xb, yb, &a, N / NN_GEMVR_ROWS_PER_TG, nil, NULL, nil,
                NULL, 0);
    const float *y = yb.contents;
    int64_t bad = 0;
    for (int t = 0; t < R; t++)
        for (int64_t r = 0; r < N; r++) {
            const float want = nn_ref_e2m1((uint8_t)(r % 16)) * nn_ref_e4m3((uint8_t)(r / 16)), got = y[t * N + r];
            if (!gt_same(got, want) && !(want == 0 && got == 0) && bad++ < 4)
                printf("  row %d scale 0x%02llx code %lld: got %g want %g\n", t, r / 16, r % 16, got, want);
        }
    gt_expect("decode gemv_rows nvfp4: 16 codes x 256 e4m3 scales exact, NaN scales NaN", bad == 0);
}

/* ---- router_rows -------------------------------------------------------------------------------- */

static void case_router(int R, int E, int64_t D) {
    uint16_t *w = malloc((size_t)(E * D) * 2);
    gt_fill_bf16(w, E * D, 0.05f);
    float *y = gt_fill_act(R * D, 2.0f);
    id<MTLBuffer> wb = gt_buf(w, (size_t)(E * D) * 2), yb = gt_buf(y, (size_t)(R * D) * 4);
    id<MTLBuffer> zb = gt_buf(NULL, (size_t)(R * E) * 4), route = gt_buf(NULL, sizeof(nn_route));
    const nn_routerr_args a = {E, (int32_t)D};
    nn_fc_t fc[1] = {{NN_FC_ROWS, 0, R}};
    gt_dispatch_t d = gt_begin(rows_pipe("router_rows", M_ROUTER, fc, 1));
    [d.enc setBuffer:wb offset:0 atIndex:NN_ROUTERR_BUF_W];
    [d.enc setBuffer:yb offset:0 atIndex:NN_ROUTERR_BUF_Y];
    [d.enc setBuffer:zb offset:0 atIndex:NN_ROUTERR_BUF_Z];
    [d.enc setBytes:&a length:sizeof a atIndex:NN_ROUTERR_BUF_ARGS];
    gt_run(d, (NSUInteger)(E + NN_ROUTER_ROWS_PER_TG - 1) / NN_ROUTER_ROWS_PER_TG, 1, NN_ROUTER_TG);

    float *z = malloc((size_t)E * 4), *za = malloc((size_t)E * 4), bias[NN_ROUTER_MAX_E] = {0};
    id<MTLBuffer> bb = gt_buf(bias, sizeof bias);
    int same = 1;
    for (int t = 0; t < R; t++) {
        char nm[96];
        nn_ref_gemv_bf16(w, y + t * D, E, D, z, za);
        snprintf(nm, sizeof nm, "router_rows R=%d E=%d D=%lld row %d", R, E, (long long)D, t);
        gt_check_dot(nm, (float *)zb.contents + t * E, z, za, E, 0, 0, GT_GEMV_TOL);
        const nn_router_args ra = {.E = E, .D = (int32_t)D, .k = 1, .route_scale = 1.0f};
        d = gt_begin(gt_pipeline("router", NULL, 0));
        [d.enc setBuffer:wb offset:0 atIndex:NN_ROUTER_BUF_W];
        [d.enc setBuffer:bb offset:0 atIndex:NN_ROUTER_BUF_BIAS];
        [d.enc setBuffer:yb offset:(NSUInteger)(t * D) * 4 atIndex:NN_ROUTER_BUF_Y];
        [d.enc setBuffer:route offset:0 atIndex:NN_ROUTER_BUF_ROUTE];
        [d.enc setBytes:&ra length:sizeof ra atIndex:NN_ROUTER_BUF_ARGS];
        gt_run(d, (NSUInteger)(E + NN_ROUTER_ROWS_PER_TG - 1) / NN_ROUTER_ROWS_PER_TG, 1, NN_ROUTER_TG);
        same &= !memcmp(((nn_route *)route.contents)->z, (float *)zb.contents + t * E, (size_t)E * 4);
    }
    char nm[96];
    snprintf(nm, sizeof nm, "router_rows R=%d E=%d: the router's logits bit for bit", R, E);
    gt_expect(nm, same);
    free(w);
    free(y);
    free(z);
    free(za);
}

/* ---- moe_group_rows, moe_w13_rows, moe_w2_rows, moe_sum_rows ---------------------------------------- */

/* R rows' k ascending experts of E: half of each row's from a hot set of k + 2, so some experts get
 * many rows and every tile class fills */
static void route_rows(int R, int E, int k, int32_t *ids, float *w) {
    for (int r = 0; r < R; r++) {
        unsigned char pick[NN_ROUTER_MAX_E] = {0};
        for (int j = 0; j < k;) {
            const int e = j < k / 2 ? (int)(gq_bits() % (uint64_t)(k + 2)) : (int)(gq_bits() % (uint64_t)E);
            if (!pick[e]) pick[e] = 1, j++;
        }
        float sum = 0;
        for (int e = 0, j = 0; e < E; e++)
            if (pick[e]) {
                ids[r * k + j] = e;
                w[r * k + j] = 0.2f + 0.8f * fabsf(gt_frand());
                sum += w[r * k + j++];
            }
        for (int j = 0; j < k; j++) w[r * k + j] *= 2.5f / sum;
    }
}

static int tile_class(int n) { return n <= 4 ? 0 : n <= 8 ? 1 : 2; }

static int cmp_int4(const void *a, const void *b) { return ((const int32_t *)a)[0] - ((const int32_t *)b)[0]; }

static void case_moe(int fmt, const char *what, int64_t D, int64_t I, int E, int k, int R, const int32_t *fix) {
    gq_layer_t L = gq_layer_new(fmt, D, I, E, k);
    int32_t ids[NN_ROWS_MAX * NN_MOE_MAX_K];
    float rw[NN_ROWS_MAX * NN_MOE_MAX_K];
    route_rows(R, E, k, ids, rw);
    const int nk = R * k;
    if (fix) memcpy(ids, fix, (size_t)nk * 4);
    float *y = gt_fill_act(R * D, 2.0f);
    uint16_t *y16 = malloc((size_t)(R * D) * 2);
    for (int64_t i = 0; i < R * D; i++) {
        y[i] = nn_ref_bf16_round(y[i]);
        uint32_t u;
        memcpy(&u, &y[i], 4);
        y16[i] = (uint16_t)(u >> 16);
    }
    id<MTLBuffer> idb = gt_buf(ids, (size_t)nk * 4), rwb = gt_buf(rw, (size_t)nk * 4),
                  yb = gt_buf(y, (size_t)(R * D) * 4), ybh = gt_buf(y16, (size_t)(R * D) * 2);
    free(y16);
    id<MTLBuffer> hdr = gt_buf(NULL, sizeof(nn_moer_hdr)), list = gt_buf(NULL, (size_t)nk * 4);
    id<MTLBuffer> tiles = gt_buf(NULL, (size_t)NN_MOE_CLASSES * NN_ROUTER_MAX_E * 16);
    id<MTLBuffer> act = gt_buf(NULL, (size_t)(nk * I) * 4), dout = gt_buf(NULL, (size_t)(nk * D) * 4);
    const nn_moer_args ma = {(int32_t)D,
                             (int32_t)I,
                             k,
                             L.args.w13_off,
                             L.args.w13_stride,
                             L.args.w13_scale_off,
                             L.args.w13_scale_stride,
                             L.args.w2_off,
                             L.args.w2_stride,
                             L.args.w2_scale_off,
                             L.args.w2_scale_stride,
                             64,
                             R,
                             E,
                             (int32_t)(2 * I / NN_MOE_W13_ROWS_PER_TG),
                             (int32_t)(D / NN_MOEW2R_ROWS_PER_TG),
                             0};
    {
        const uint32_t n4 = (uint32_t)(R * D / 4);
        id<MTLBuffer> packed = gt_buf(NULL, (size_t)(R * D) * 2);
        gt_dispatch_t c = gt_begin(rows_pipe("moe_ybf_rows", M_NONE, NULL, 0));
        [c.enc setBuffer:yb offset:0 atIndex:NN_MOER_BUF_X];
        [c.enc setBuffer:packed offset:0 atIndex:NN_MOER_BUF_OUT];
        [c.enc setBytes:&n4 length:sizeof n4 atIndex:NN_MOER_BUF_ARGS];
        gt_run(c, (n4 + 255) / 256, 1, 256);
        char cn[160];
        snprintf(cn, sizeof cn, "moe_ybf_rows %s R=%d: bf16-exact y packs bit for bit", what, R);
        gt_expect(cn, !memcmp(packed.contents, ybh.contents, (size_t)(R * D) * 2));
    }
    gt_dispatch_t d = gt_begin(rows_pipe("moe_group_rows", M_GROUP, NULL, 0));
    [d.enc setBuffer:idb offset:0 atIndex:NN_MOER_BUF_IDS];
    [d.enc setBuffer:hdr offset:0 atIndex:NN_MOER_BUF_HDR];
    [d.enc setBuffer:list offset:0 atIndex:NN_MOER_BUF_LIST];
    [d.enc setBuffer:tiles offset:0 atIndex:NN_MOER_BUF_TILES];
    [d.enc setBytes:&ma length:sizeof ma atIndex:NN_MOER_BUF_ARGS];
    gt_run(d, 1, 1, NN_ROUTER_MAX_E);

    /* the lists and tiles in C */
    int off[NN_ROUTER_MAX_E + 1] = {0}, cnt[NN_MOE_CLASSES] = {0}, want_list[NN_ROWS_MAX * NN_MOE_MAX_K];
    int32_t want_tiles[NN_MOE_CLASSES][NN_ROUTER_MAX_E][4];
    for (int e = 0, at = 0; e < E; e++) {
        off[e] = at;
        for (int p = 0; p < nk; p++)
            if (ids[p] == e) want_list[at++] = p;
        const int n = at - off[e];
        if (n) {
            int32_t *tl = want_tiles[tile_class(n)][cnt[tile_class(n)]++];
            tl[0] = e, tl[1] = off[e], tl[2] = n, tl[3] = 0;
        }
    }
    off[E] = nk;
    const nn_moer_hdr *h = hdr.contents;
    int ok = !memcmp(list.contents, want_list, (size_t)nk * 4);
    int classes = 0;
    for (int c = 0; c < NN_MOE_CLASSES; c++) {
        int32_t got[NN_ROUTER_MAX_E][4];
        memcpy(got, (int32_t *)tiles.contents + c * NN_ROUTER_MAX_E * 4, (size_t)cnt[c] * 16);
        qsort(got, (size_t)cnt[c], 16, cmp_int4);
        ok &= (int)h->grid13[c][1] == cnt[c] && (int)h->grid2[c][1] == cnt[c] &&
              !memcmp(got, want_tiles[c], (size_t)cnt[c] * 16);
        ok &= h->grid13[c][0] == (uint32_t)ma.ncol13 && h->grid2[c][0] == (uint32_t)ma.ncol2 && h->grid13[c][2] == 1;
        classes += cnt[c] > 0;
    }
    char nm[160];
    snprintf(nm, sizeof nm, "moe_group_rows %s R=%d: lists, tiles of %d classes, grids", what, R, classes);
    gt_expect(nm, ok);

    /* w13 and w2, one launch per class */
    for (int s = 0; s < 2; s++) {
        gt_dispatch_t e = gt_begin(rows_pipe(s ? "moe_w2_rows" : "moe_w13_rows", s ? M_W2 : M_W13,
                                             (nn_fc_t[]){{NN_FC_ROWS, 0, 2}, {NN_FC_ROWS_FMT, 0, fmt}}, 2));
        for (int c = 0; c < NN_MOE_CLASSES; c++) {
            const nn_fc_t fc[2] = {{NN_FC_ROWS, 0, 4 << c}, {NN_FC_ROWS_FMT, 0, fmt}};
            [e.enc setComputePipelineState:rows_pipe(s ? "moe_w2_rows" : "moe_w13_rows", s ? M_W2 : M_W13, fc, 2)];
            [e.enc setBuffer:L.blk offset:0 atIndex:NN_MOER_BUF_W];
            [e.enc setBuffer:s ? L.f2 : L.f13 offset:0 atIndex:NN_MOER_BUF_FACTOR];
            [e.enc setBuffer:list offset:0 atIndex:NN_MOER_BUF_LIST];
            [e.enc setBuffer:tiles offset:(NSUInteger)c * NN_ROUTER_MAX_E * 16 atIndex:NN_MOER_BUF_TILES];
            [e.enc setBuffer:s ? act : yb offset:0 atIndex:NN_MOER_BUF_X];
            [e.enc setBuffer:ybh offset:0 atIndex:NN_MOER_BUF_XB];
            [e.enc setBuffer:s ? dout : act offset:0 atIndex:NN_MOER_BUF_OUT];
            [e.enc setBytes:&ma length:sizeof ma atIndex:NN_MOER_BUF_ARGS];
            [e.enc dispatchThreadgroupsWithIndirectBuffer:hdr
                                     indirectBufferOffset:s ? offsetof(nn_moer_hdr, grid2[c])
                                                            : offsetof(nn_moer_hdr, grid13[c])
                                    threadsPerThreadgroup:MTLSizeMake(NN_MOE_TG, 1, 1)];
        }
        gt_run_encoded(e);
    }
    int64_t bad13 = 0, n13 = 0;
    float *v = malloc((size_t)D * 4), *va = malloc((size_t)D * 4), *ap = malloc((size_t)I * 4);
    for (int q = 0; q < nk; q++) {
        /* entry p at list position q, entry t of its expert's tile of n */
        const int p = want_list[q], t = q - off[ids[p]];
        const nn_ref_qmat w13 = gq_expert(&L, ids[p], 0), w2 = gq_expert(&L, ids[p], 1);
        const float *yr = y + (p / k) * D;
        for (int64_t i = 0; i < I; i++) {
            const uint32_t *aw = (const uint32_t *)act.contents + (off[ids[p]] + t / 2) * I + i;
            const uint32_t b = t % 2 ? *aw & 0xffff0000u : *aw << 16;
            memcpy(&ap[i], &b, 4);
        }
        for (int64_t i = 0; i < I; i++, n13++) {
            double ag, au;
            const double g = nn_ref_q_dot(&w13, 2 * i, yr, &ag), u = nn_ref_q_dot(&w13, 2 * i + 1, yr, &au);
            bad13 += !gq_act_ok(ap[i], g, u, GT_GEMM_TOL * ag, GT_GEMM_TOL * au);
        }
        nn_ref_gemv_q(&w2, ap, v, va);
        snprintf(nm, sizeof nm, "moe_w2_rows %s R=%d entry %d (expert %d)", what, R, p, ids[p]);
        gt_check_dot(nm, (float *)dout.contents + p * D, v, va, D, 1, 0, GT_GEMM_TOL);
    }
    snprintf(nm, sizeof nm, "moe_w13_rows %s R=%d: %lld activations, %lld bad", what, R, (long long)n13,
             (long long)bad13);
    gt_expect(nm, bad13 == 0);
    free(ap);

    /* the sum and MLP conv over runs of 2, R - 3 and 1 rows */
    const int len[3] = {2, R - 3, 1};
    const int32_t t0[3] = {5, 0, 30};
    runs_t rs = runs_new(len, 3, t0);
    uint16_t *cw = malloc((size_t)D * 8);
    gt_fill_bf16(cw, D * 4, 0.7f);
    id<MTLBuffer> cwb = gt_buf(cw, (size_t)D * 8), hb = gt_buf(NULL, (size_t)(R * D) * 4), st[3];
    float *base = gt_fill_act(R * D, 3.0f), *state[3];
    memcpy(hb.contents, base, (size_t)(R * D) * 4);
    for (int i = 0; i < 3; i++) {
        st[i] = gt_buf(NULL, 64 + (size_t)D * 12);
        float *sp = (float *)((uint8_t *)st[i].contents + 64);
        for (int j = 0; j < 3 * D; j++) sp[j] = t0[i] ? nn_ref_bf16_round(gt_frand()) : 0.0f;
        state[i] = malloc((size_t)D * 12);
        memcpy(state[i], sp, (size_t)D * 12);
    }
    for (int r = 0; r < R; r++) rs.rows[r].conv = st[rs.run_of[r]].gpuAddress;
    d = gt_begin(rows_pipe("moe_sum_rows", M_SUM, NULL, 0));
    [d.enc setBuffer:dout offset:0 atIndex:NN_MOER_BUF_X];
    [d.enc setBuffer:rwb offset:0 atIndex:NN_MOER_BUF_RW];
    [d.enc setBuffer:idb offset:0 atIndex:NN_MOER_BUF_IDS];
    [d.enc setBuffer:cwb offset:0 atIndex:NN_MOER_BUF_CW];
    [d.enc setBytes:rs.rows length:(NSUInteger)R * sizeof(nn_row) atIndex:NN_MOER_BUF_ROWS];
    [d.enc setBuffer:hb offset:0 atIndex:NN_MOER_BUF_OUT];
    [d.enc setBytes:&ma length:sizeof ma atIndex:NN_MOER_BUF_ARGS];
    for (int i = 0; i < 3; i++) [d.enc useResource:st[i] usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    gt_run(d, (NSUInteger)(D + NN_MOESR_TG - 1) / NN_MOESR_TG, 1, NN_MOESR_TG);
    float *m = malloc((size_t)D * 4), *want = malloc((size_t)D * 4);
    for (int r = 0; r < R; r++) {
        for (int64_t c = 0; c < D; c++) {
            double o = 0;
            for (int j = 0; j < k; j++) o += (double)rw[r * k + j] * ((float *)dout.contents)[(r * k + j) * D + c];
            m[c] = nn_ref_bf16_round((float)o);
        }
        nn_ref_sconv_res(m, cw, state[rs.run_of[r]], base + r * D, D, 1, want);
        snprintf(nm, sizeof nm, "moe_sum_rows %s R=%d row %d (run %d)", what, R, r, rs.run_of[r]);
        gt_check_bf16(nm, (float *)hb.contents + r * D, want, D, 0.01);
    }
    for (int i = 0; i < 3; i++) {
        snprintf(nm, sizeof nm, "moe_sum_rows %s R=%d conv state of run %d", what, R, i);
        gt_check_bf16(nm, (float *)((uint8_t *)st[i].contents + 64), state[i], 3 * D, 0.01);
        free(state[i]);
    }
    free(m);
    free(want);
    free(base);
    free(cw);
    free(v);
    free(va);
    free(y);
}

/* expert 0 in n rows, the rest singleton: tile size n exactly */
static void case_moe_tile(int fmt, int n) {
    int32_t ids[NN_ROWS_MAX];
    for (int r = 0; r < NN_ROWS_MAX; r++) ids[r] = r < n ? 0 : 1 + (r - n) % 15;
    char what[32];
    snprintf(what, sizeof what, "tile n=%d", n);
    case_moe(fmt, what, 256, 64, 16, 1, NN_ROWS_MAX, ids);
}

/* tiles of 4, 7 and 12 entries plus singleton fillers: every size class in one step */
static void case_moe_mixed(int fmt) {
    int32_t ids[NN_ROWS_MAX * 4];
    int e = 3;
    for (int r = 0; r < NN_ROWS_MAX; r++) {
        int j = 0;
        if (r < 4) ids[r * 4 + j++] = 0;
        if (r < 7) ids[r * 4 + j++] = 1;
        if (r < 12) ids[r * 4 + j++] = 2;
        while (j < 4) ids[r * 4 + j++] = e++;
    }
    case_moe(fmt, "mixed classes", 256, 64, 64, 4, NN_ROWS_MAX, ids);
}

/* ---- kv_rows, attn_rows, kv_commit_rows --------------------------------------------------------- */

typedef struct {
    id<MTLBuffer> kv, conv; /* [K | V] halves; k state then v state */
} actx_t;

/* One visit for rows in runs (len[i] rows of context i from position t0[i]). Rows below tmax run
 * attn_fused / attn_rows; rows past it run the decode split kernels one row at a time against the
 * batched rows split kernels. Contexts hold positions before their run: random cache rows, NaN where
 * the window never reached. */
static void case_attn(const char *what,
                      int H,
                      int G,
                      int d,
                      int Rr,
                      int X,
                      int32_t window,
                      int64_t ctx,
                      const int *len,
                      const int32_t *t0,
                      int nrun,
                      int32_t tmax,
                      int cap,
                      int fp8) {
    const int global = window == 0, C = G * d, nq = 2 * H * d + H * Rr + H;
    const int64_t crows = nn_kv_rows(window, ctx);
    const size_t half = nn_kv_half_bytes_e(G, d, crows, fp8 ? 1 : 2), cbytes = (size_t)C * 12;
    runs_t rs = runs_new(len, nrun, t0);
    const int R = rs.R;
    uint16_t *qs = malloc((size_t)H * d * 2), *rsc = malloc((size_t)H * Rr * 2), *proj = malloc((size_t)Rr * X * 2);
    for (int i = 0; i < H * d; i++) qs[i] = nn_ref_f32_to_bf16(1.0f + 0.5f * gt_frand());
    for (int i = 0; i < H * Rr; i++) rsc[i] = nn_ref_f32_to_bf16(1.0f + 0.5f * gt_frand());
    gt_fill_bf16(proj, (int64_t)Rr * X, 1.0f);
    uint16_t *w[2];
    for (int y = 0; y < 2; y++) {
        w[y] = malloc((size_t)C * 8);
        gt_fill_bf16(w[y], (int64_t)C * 4, 0.7f);
    }
    float *qg = malloc((size_t)(R * nq) * 4), *xk = malloc((size_t)(R * C) * 4), *xv = malloc((size_t)(R * C) * 4);
    float *dk = malloc((size_t)(R * G * 4) * 4), *dv = malloc((size_t)(R * G * 4) * 4);
    for (int r = 0; r < R; r++) {
        float *qi = qg + r * nq;
        for (int h = 0; h < H; h++) {
            for (int i = 0; i < d; i++) qi[h * d + i] = nn_ref_bf16_round(gt_frand() * 3.0f * gt_head_mult(h));
            for (int i = 0; i < d; i++) qi[H * d + h * d + i] = nn_ref_bf16_round(gt_frand() * 4.0f);
            for (int j = 0; j < Rr; j++)
                qi[2 * H * d + h * Rr + j] = nn_ref_bf16_round(gt_frand() * 4.0f * gt_head_mult(h + 1));
            qi[2 * H * d + H * Rr + h] = nn_ref_bf16_round(2.0f + 4.0f * gt_frand());
        }
        for (int c = 0; c < C; c++) {
            xk[r * C + c] = nn_ref_bf16_round(gt_frand() * 4.0f * gt_head_mult(c / d));
            xv[r * C + c] = nn_ref_bf16_round(gt_frand() * 4.0f * gt_head_mult(c / d + 1));
        }
        for (int i = 0; i < G * 4; i++) dk[r * G * 4 + i] = nn_ref_bf16_round(gt_frand() * 0.5f);
        for (int i = 0; i < G * 4; i++) dv[r * G * 4 + i] = nn_ref_bf16_round(gt_frand() * 0.5f);
    }
    /* each context twice: A for attn_fused row by row, B for the rows kernels */
    actx_t A[NN_ROWS_MAX], B[NN_ROWS_MAX];
    for (int i = 0; i < nrun; i++) {
        A[i] = (actx_t){gt_buf(NULL, 2 * half), gt_buf(NULL, 2 * cbytes)};
        if (fp8) {
            uint8_t *cp = A[i].kv.contents;
            for (int y = 0; y < 2; y++)
                for (int g = 0; g < G; g++)
                    for (int64_t r = 0; r < crows; r++) {
                        const int live = r < t0[i] || (window && t0[i] >= window);
                        uint8_t *row = cp + y * half + ((size_t)g * crows + r) * d;
                        for (int c = 0; c < d; c++) {
                            const uint8_t v = live ? (uint8_t)((gt_frand() + 1.0f) * 127.5f) : 0x7f;
                            row[c] = (v & 0x7f) == 0x7f ? (uint8_t)(v ^ 1) : v;
                        }
                    }
        } else {
            uint16_t *cp = A[i].kv.contents;
            for (int y = 0; y < 2; y++)
                for (int g = 0; g < G; g++)
                    for (int64_t r = 0; r < crows; r++) {
                        const int live = r < t0[i] || (window && t0[i] >= window);
                        uint16_t *row = cp + y * half / 2 + nn_kv_row_offset(g, r, d, crows) / 2;
                        for (int c = 0; c < d; c++)
                            row[c] = live ? nn_ref_f32_to_bf16(gt_frand() * (y ? 1.7f : 4.0f)) : 0x7fc0;
                    }
        }
        float *s = A[i].conv.contents;
        for (int j = 0; j < 6 * C; j++) s[j] = t0[i] ? nn_ref_bf16_round(gt_frand() * 3.0f) : 0.0f;
        B[i] = (actx_t){gt_buf(A[i].kv.contents, 2 * half), gt_buf(A[i].conv.contents, 2 * cbytes)};
    }
    void *kv0[NN_ROWS_MAX], *conv0[NN_ROWS_MAX];
    for (int i = 0; i < nrun; i++) {
        kv0[i] = malloc(2 * half);
        conv0[i] = malloc(2 * cbytes);
        memcpy(kv0[i], A[i].kv.contents, 2 * half);
        memcpy(conv0[i], A[i].conv.contents, 2 * cbytes);
    }
    id<MTLBuffer> qsb = gt_buf(qs, (size_t)H * d * 2), rsb = gt_buf(rsc, (size_t)H * Rr * 2),
                  pb = gt_buf(proj, (size_t)Rr * X * 2);
    id<MTLBuffer> wb[2] = {gt_buf(w[0], (size_t)C * 8), gt_buf(w[1], (size_t)C * 8)};
    id<MTLBuffer> qgb = gt_buf(qg, (size_t)(R * nq) * 4),
                  xb[2] = {gt_buf(xk, (size_t)(R * C) * 4), gt_buf(xv, (size_t)(R * C) * 4)};
    id<MTLBuffer> db[2] = {gt_buf(dk, (size_t)(R * G * 4) * 4), gt_buf(dv, (size_t)(R * G * 4) * 4)};
    id<MTLBuffer> outA = gt_buf(NULL, (size_t)(R * H * d) * 4), outB = gt_buf(NULL, (size_t)(R * H * d) * 4);
    id<MTLBuffer> stg = gt_buf(NULL, (size_t)(2 * R * C) * 2);
    for (int i = 0; i < R * H * d; i++) ((float *)outA.contents)[i] = ((float *)outB.contents)[i] = 777.0f;
    const float scale = (float)(1.0 / sqrt((double)d)), n_floor = X >= 1024 ? 8192.0f : 4.0f;

    /* A: attn_fused on each live row in order */
    nn_fc_t fd[2] = {{NN_FC_HEAD_D, 0, d}, {NN_FC_REL_R, 0, Rr}};
    nn_fc_t fk[3] = {{NN_FC_HEAD_D, 0, d}, {NN_FC_KV_FP8, 1, fp8}, {NN_FC_REL_R, 0, Rr}};
    id<MTLComputePipelineState> af = gt_pipeline("attn_fused", fk, 3);
    id<MTLComputePipelineState> qr1 = gt_pipeline("qr_post", fd, 2), kv1 = gt_pipeline("kv_post", fk, 3);
    id<MTLComputePipelineState> qk1 = gt_pipeline("attn_dec_qk", fk, 3);
    id<MTLComputePipelineState> pv1 = gt_pipeline("attn_dec_pv", fk, 3);
    id<MTLComputePipelineState> out1 = gt_pipeline("attn_dec_out", fd, 2);
    id<MTLBuffer> q1 = gt_buf(NULL, (size_t)(R * H * d) * 4), lrel1 = gt_buf(NULL, (size_t)(R * H * X) * 4);
    id<MTLBuffer> logits1 = gt_buf(NULL, (size_t)R * nn_attn_logits_bytes(H, crows));
    id<MTLBuffer> stats1 = gt_buf(NULL, (size_t)R * nn_attn_stats_bytes(H));
    id<MTLBuffer> part1 = gt_buf(NULL, (size_t)R * nn_attn_part_bytes(H, d));
    for (int r = 0; r < R; r++) {
        const int32_t t = rs.rows[r].t;
        const int i = rs.run_of[r];
        if (t >= tmax) {
            const NSUInteger qro = (NSUInteger)(r * nq) * 4;
            id<MTLCommandBuffer> c1 = [gt_gpu->queue commandBuffer];
            id<MTLComputeCommandEncoder> e1 = [c1 computeCommandEncoder];
            [e1 setComputePipelineState:qr1];
            const nn_qr_args qa = {X, t, 1, GT_THETA_QK, GT_THETA_REL, GT_ALPHA, n_floor};
            [e1 setBuffer:qgb offset:qro atIndex:NN_QR_BUF_QIN];
            [e1 setBuffer:qgb offset:qro + (NSUInteger)(2 * H * d) * 4 atIndex:NN_QR_BUF_RIN];
            [e1 setBuffer:qsb offset:0 atIndex:NN_QR_BUF_QSCALE];
            [e1 setBuffer:rsb offset:0 atIndex:NN_QR_BUF_RSCALE];
            [e1 setBuffer:pb offset:0 atIndex:NN_QR_BUF_PROJ];
            [e1 setBuffer:q1 offset:(NSUInteger)(r * H * d) * 4 atIndex:NN_QR_BUF_Q];
            [e1 setBuffer:lrel1 offset:(NSUInteger)(r * H * X) * 4 atIndex:NN_QR_BUF_LREL];
            [e1 setBytes:&qa length:sizeof qa atIndex:NN_QR_BUF_ARGS];
            [e1 dispatchThreadgroups:MTLSizeMake((NSUInteger)H, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(NN_QR_TG, 1, 1)];

            [e1 setComputePipelineState:kv1];
            const nn_kv_args ka = {G, (int32_t)crows, (int32_t)nn_kv_row(t, window), global, GT_THETA_QK, GT_EPS};
            [e1 setBuffer:xb[0] offset:(NSUInteger)(r * C) * 4 atIndex:NN_KV_BUF_XK];
            [e1 setBuffer:xb[1] offset:(NSUInteger)(r * C) * 4 atIndex:NN_KV_BUF_XV];
            [e1 setBuffer:wb[0] offset:0 atIndex:NN_KV_BUF_WK];
            [e1 setBuffer:wb[1] offset:0 atIndex:NN_KV_BUF_WV];
            [e1 setBuffer:db[0] offset:(NSUInteger)(r * G * 4) * 4 atIndex:NN_KV_BUF_DK];
            [e1 setBuffer:db[1] offset:(NSUInteger)(r * G * 4) * 4 atIndex:NN_KV_BUF_DV];
            [e1 setBuffer:A[i].conv offset:0 atIndex:NN_KV_BUF_SK];
            [e1 setBuffer:A[i].conv offset:cbytes atIndex:NN_KV_BUF_SV];
            [e1 setBuffer:A[i].kv offset:0 atIndex:NN_KV_BUF_K];
            [e1 setBuffer:A[i].kv offset:half atIndex:NN_KV_BUF_V];
            [e1 setBytes:&ka length:sizeof ka atIndex:NN_KV_BUF_ARGS];
            [e1 dispatchThreadgroups:MTLSizeMake((NSUInteger)G, 2, 1)
                threadsPerThreadgroup:MTLSizeMake((NSUInteger)d, 1, 1)];

            nn_attn_args sa = {H, X, t, window, (int32_t)crows, 0, 0, scale};
            nn_attn_split(t - nn_attn_first_key(t, window) + 1, &sa.chunk, &sa.nsplit);
            [e1 setBuffer:q1 offset:(NSUInteger)(r * H * d) * 4 atIndex:NN_ATTN_BUF_Q];
            [e1 setBuffer:A[i].kv offset:0 atIndex:NN_ATTN_BUF_K];
            [e1 setBuffer:A[i].kv offset:half atIndex:NN_ATTN_BUF_V];
            [e1 setBuffer:lrel1 offset:(NSUInteger)(r * H * X) * 4 atIndex:NN_ATTN_BUF_LREL];
            [e1 setBuffer:qgb offset:qro + (NSUInteger)(2 * H * d + H * Rr) * 4 atIndex:NN_ATTN_BUF_SINK];
            [e1 setBuffer:qgb offset:qro + (NSUInteger)(H * d) * 4 atIndex:NN_ATTN_BUF_GATE];
            [e1 setBuffer:logits1 offset:(size_t)r * nn_attn_logits_bytes(H, crows) atIndex:NN_ATTN_BUF_LOGITS];
            [e1 setBuffer:stats1 offset:(size_t)r * nn_attn_stats_bytes(H) atIndex:NN_ATTN_BUF_STATS];
            [e1 setBuffer:part1 offset:(size_t)r * nn_attn_part_bytes(H, d) atIndex:NN_ATTN_BUF_PART];
            [e1 setBuffer:outA offset:(NSUInteger)(r * H * d) * 4 atIndex:NN_ATTN_BUF_OUT];
            [e1 setBytes:&sa length:sizeof sa atIndex:NN_ATTN_BUF_ARGS];
            const MTLSize grid = MTLSizeMake((NSUInteger)sa.nsplit, (NSUInteger)G, 1);
            [e1 setComputePipelineState:qk1];
            [e1 dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(NN_ATTN_TG, 1, 1)];
            [e1 setComputePipelineState:pv1];
            [e1 dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(NN_ATTN_TG, 1, 1)];
            [e1 setComputePipelineState:out1];
            [e1 dispatchThreadgroups:MTLSizeMake((NSUInteger)H, 1, 1)
                threadsPerThreadgroup:MTLSizeMake((NSUInteger)d, 1, 1)];
            [e1 endEncoding];
            [c1 commit];
            [c1 waitUntilCompleted];
            gt_expect("split row command buffer", c1.status == MTLCommandBufferStatusCompleted);
            continue;
        }
        const nn_af_args a = {H,
                              G,
                              X,
                              t,
                              window,
                              (int32_t)crows,
                              (int32_t)nn_kv_row(t, window),
                              global,
                              GT_THETA_QK,
                              GT_THETA_REL,
                              GT_ALPHA,
                              n_floor,
                              GT_EPS,
                              scale};
        gt_dispatch_t dp = gt_begin(af);
        [dp.enc setBuffer:qgb offset:(NSUInteger)(r * nq) * 4 atIndex:NN_AF_BUF_QIN];
        [dp.enc setBuffer:qsb offset:0 atIndex:NN_AF_BUF_QSCALE];
        [dp.enc setBuffer:rsb offset:0 atIndex:NN_AF_BUF_RSCALE];
        [dp.enc setBuffer:pb offset:0 atIndex:NN_AF_BUF_PROJ];
        [dp.enc setBuffer:xb[0] offset:(NSUInteger)(r * C) * 4 atIndex:NN_AF_BUF_XK];
        [dp.enc setBuffer:xb[1] offset:(NSUInteger)(r * C) * 4 atIndex:NN_AF_BUF_XV];
        [dp.enc setBuffer:wb[0] offset:0 atIndex:NN_AF_BUF_WK];
        [dp.enc setBuffer:wb[1] offset:0 atIndex:NN_AF_BUF_WV];
        [dp.enc setBuffer:db[0] offset:(NSUInteger)(r * G * 4) * 4 atIndex:NN_AF_BUF_DK];
        [dp.enc setBuffer:db[1] offset:(NSUInteger)(r * G * 4) * 4 atIndex:NN_AF_BUF_DV];
        [dp.enc setBuffer:A[i].conv offset:0 atIndex:NN_AF_BUF_SK];
        [dp.enc setBuffer:A[i].conv offset:cbytes atIndex:NN_AF_BUF_SV];
        [dp.enc setBuffer:A[i].kv offset:0 atIndex:NN_AF_BUF_K];
        [dp.enc setBuffer:A[i].kv offset:half atIndex:NN_AF_BUF_V];
        [dp.enc setBuffer:outA offset:(NSUInteger)(r * H * d) * 4 atIndex:NN_AF_BUF_OUT];
        [dp.enc setBytes:&a length:sizeof a atIndex:NN_AF_BUF_ARGS];
        gt_run(dp, (NSUInteger)G, 1, NN_AF_TG);
    }

    /* B: kv_rows, attn_rows, kv_commit_rows in one command buffer */
    for (int r = 0; r < R; r++) {
        rs.rows[r].kv = B[rs.run_of[r]].kv.gpuAddress;
        rs.rows[r].conv = B[rs.run_of[r]].conv.gpuAddress;
    }
    const nn_attnr_args aa = {R,
                              H,
                              G,
                              X,
                              window,
                              (int32_t)crows,
                              global,
                              !global,
                              tmax,
                              nq,
                              0,
                              (uint32_t)half,
                              {0, (uint32_t)cbytes},
                              GT_THETA_QK,
                              GT_THETA_REL,
                              GT_ALPHA,
                              n_floor,
                              GT_EPS,
                              scale,
                              cap,
                              {0}};
    id<MTLBuffer> qrb = gt_buf(NULL, (size_t)(R * H * d) * 4), lrelb = gt_buf(NULL, (size_t)(R * H * X) * 4);
    id<MTLBuffer> logitsb = gt_buf(NULL, (size_t)R * nn_attn_logits_bytes(H, crows));
    id<MTLBuffer> statsb = gt_buf(NULL, (size_t)R * nn_attn_stats_bytes(H));
    id<MTLBuffer> partb = gt_buf(NULL, (size_t)R * nn_attn_part_bytes(H, d));
    id<MTLBuffer> capk = gt_buf(NULL, (size_t)(R * C) * 2), capv = gt_buf(NULL, (size_t)(R * C) * 2);
    for (int i = 0; i < R * C; i++) ((uint16_t *)capk.contents)[i] = ((uint16_t *)capv.contents)[i] = 0xaaaa;
    int nsmax = 0;
    for (int r = 0; r < R; r++)
        if (rs.rows[r].t >= tmax) {
            int32_t chunk, ns;
            nn_attn_split(rs.rows[r].t - nn_attn_first_key(rs.rows[r].t, window) + 1, &chunk, &ns);
            if (ns > nsmax) nsmax = ns;
        }
    id<MTLCommandBuffer> cb = [gt_gpu->queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    for (int i = 0; i < nrun; i++) {
        [e useResource:B[i].kv usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [e useResource:B[i].conv usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    }
    [e setComputePipelineState:rows_pipe("kv_rows", M_KV, fk, 3)];
    [e setBuffer:xb[0] offset:0 atIndex:NN_KVR_BUF_XK];
    [e setBuffer:xb[1] offset:0 atIndex:NN_KVR_BUF_XV];
    [e setBuffer:wb[0] offset:0 atIndex:NN_KVR_BUF_WK];
    [e setBuffer:wb[1] offset:0 atIndex:NN_KVR_BUF_WV];
    [e setBuffer:db[0] offset:0 atIndex:NN_KVR_BUF_DK];
    [e setBuffer:db[1] offset:0 atIndex:NN_KVR_BUF_DV];
    [e setBuffer:stg offset:0 atIndex:NN_KVR_BUF_ST];
    [e setBuffer:capk offset:0 atIndex:NN_KVR_BUF_CAPK];
    [e setBuffer:capv offset:0 atIndex:NN_KVR_BUF_CAPV];
    [e setBytes:&aa length:sizeof aa atIndex:NN_KVR_BUF_ARGS];
    [e setBytes:rs.rows length:(NSUInteger)R * sizeof(nn_row) atIndex:NN_KVR_BUF_ROWS];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)G, 2, (NSUInteger)R)
        threadsPerThreadgroup:MTLSizeMake((NSUInteger)d, 1, 1)];
    if (nsmax) {
        [e setComputePipelineState:rows_pipe("qr_rows", M_NONE, fd, 2)];
        [e setBuffer:qgb offset:0 atIndex:NN_QR_BUF_QIN];
        [e setBuffer:qgb offset:(NSUInteger)(2 * H * d) * 4 atIndex:NN_QR_BUF_RIN];
        [e setBuffer:qsb offset:0 atIndex:NN_QR_BUF_QSCALE];
        [e setBuffer:rsb offset:0 atIndex:NN_QR_BUF_RSCALE];
        [e setBuffer:pb offset:0 atIndex:NN_QR_BUF_PROJ];
        [e setBuffer:qrb offset:0 atIndex:NN_QR_BUF_Q];
        [e setBuffer:lrelb offset:0 atIndex:NN_QR_BUF_LREL];
        [e setBytes:&aa length:sizeof aa atIndex:NN_QR_BUF_ARGS];
        [e setBytes:rs.rows length:(NSUInteger)R * sizeof(nn_row) atIndex:NN_QR_BUF_ROWS];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)H, 1, (NSUInteger)R)
            threadsPerThreadgroup:MTLSizeMake(NN_QR_TG, 1, 1)];

        [e setBuffer:qrb offset:0 atIndex:NN_ATTN_BUF_Q];
        [e setBuffer:lrelb offset:0 atIndex:NN_ATTN_BUF_LREL];
        [e setBuffer:qgb offset:(NSUInteger)(2 * H * d + H * Rr) * 4 atIndex:NN_ATTN_BUF_SINK];
        [e setBuffer:qgb offset:(NSUInteger)(H * d) * 4 atIndex:NN_ATTN_BUF_GATE];
        [e setBuffer:logitsb offset:0 atIndex:NN_ATTN_BUF_LOGITS];
        [e setBuffer:statsb offset:0 atIndex:NN_ATTN_BUF_STATS];
        [e setBuffer:partb offset:0 atIndex:NN_ATTN_BUF_PART];
        [e setBuffer:outB offset:0 atIndex:NN_ATTN_BUF_OUT];
        [e setBytes:&aa length:sizeof aa atIndex:NN_ATTN_BUF_ARGS];
        [e setBytes:rs.rows length:(NSUInteger)R * sizeof(nn_row) atIndex:NN_ATTN_BUF_ROWS];
        const MTLSize grid = MTLSizeMake((NSUInteger)nsmax, (NSUInteger)G, (NSUInteger)R);
        [e setComputePipelineState:rows_pipe("attn_dec_qk_rows", M_NONE, fk, 3)];
        [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(NN_ATTN_TG, 1, 1)];
        [e setComputePipelineState:rows_pipe("attn_dec_pv_rows", M_NONE, fk, 3)];
        [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(NN_ATTN_TG, 1, 1)];
        [e setComputePipelineState:rows_pipe("attn_dec_out_rows", M_NONE, fd, 2)];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)H, 1, (NSUInteger)R)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)d, 1, 1)];
    }
    [e setComputePipelineState:rows_pipe("attn_rows", M_ATTN, fk, 3)];
    [e setBuffer:qgb offset:0 atIndex:NN_AR_BUF_QIN];
    [e setBuffer:qsb offset:0 atIndex:NN_AR_BUF_QSCALE];
    [e setBuffer:rsb offset:0 atIndex:NN_AR_BUF_RSCALE];
    [e setBuffer:pb offset:0 atIndex:NN_AR_BUF_PROJ];
    [e setBuffer:stg offset:0 atIndex:NN_AR_BUF_ST];
    [e setBuffer:outB offset:0 atIndex:NN_AR_BUF_OUT];
    [e setBytes:&aa length:sizeof aa atIndex:NN_AR_BUF_ARGS];
    [e setBytes:rs.rows length:(NSUInteger)R * sizeof(nn_row) atIndex:NN_AR_BUF_ROWS];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)G, (NSUInteger)R, 1)
        threadsPerThreadgroup:MTLSizeMake(NN_AF_TG, 1, 1)];
    if (!global) {
        [e setComputePipelineState:rows_pipe("kv_commit_rows", M_COMMIT, fd, 1)];
        [e setBuffer:stg offset:0 atIndex:NN_KVR_BUF_ST];
        [e setBytes:&aa length:sizeof aa atIndex:NN_KVR_BUF_ARGS];
        [e setBytes:rs.rows length:(NSUInteger)R * sizeof(nn_row) atIndex:NN_KVR_BUF_ROWS];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(G * d / 8 + NN_KVCR_TG - 1) / NN_KVCR_TG, 2, (NSUInteger)R)
            threadsPerThreadgroup:MTLSizeMake(NN_KVCR_TG, 1, 1)];
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    gt_expect("attn rows command buffer", cb.status == MTLCommandBufferStatusCompleted);

    uint16_t *wantcapk = malloc((size_t)(R * C) * 2), *wantcapv = malloc((size_t)(R * C) * 2);
    for (int r = 0; r < R; r++)
        for (int c = 0; c < C; c++) {
            wantcapk[r * C + c] = cap ? nn_ref_f32_to_bf16(xk[r * C + c]) : 0xaaaa;
            wantcapv[r * C + c] = cap ? nn_ref_f32_to_bf16(xv[r * C + c]) : 0xaaaa;
        }
    const int capok = !memcmp(capk.contents, wantcapk, (size_t)(R * C) * 2) &&
                      !memcmp(capv.contents, wantcapv, (size_t)(R * C) * 2);

    char nm[160];
    int same_kv = 1, same_conv = 1;
    for (int i = 0; i < nrun; i++) {
        same_kv &= !memcmp(A[i].kv.contents, B[i].kv.contents, 2 * half);
        same_conv &= !memcmp(A[i].conv.contents, B[i].conv.contents, 2 * cbytes);
    }
    snprintf(nm, sizeof nm, "attn rows %s: outputs as attn_fused row by row", what);
    gt_expect(nm, !memcmp(outA.contents, outB.contents, (size_t)(R * H * d) * 4));
    snprintf(nm, sizeof nm, "attn rows %s: caches as attn_fused leaves them", what);
    gt_expect(nm, same_kv);
    snprintf(nm, sizeof nm, "attn rows %s: conv states as attn_fused leaves them", what);
    gt_expect(nm, same_conv);
    snprintf(nm, sizeof nm, "kv_rows %s: rollback capture", what);
    gt_expect(nm, capok);
    snprintf(nm, sizeof nm, "qr_rows %s: q and lrel bit for bit", what);
    gt_expect(nm, !memcmp(q1.contents, qrb.contents, (size_t)(R * H * d) * 4) &&
                      !memcmp(lrel1.contents, lrelb.contents, (size_t)(R * H * X) * 4));
    snprintf(nm, sizeof nm, "attn_dec_qk_rows %s: logits bit for bit", what);
    gt_expect(nm, !memcmp(logits1.contents, logitsb.contents, (size_t)R * nn_attn_logits_bytes(H, crows)));
    snprintf(nm, sizeof nm, "attn_dec_qk_rows %s: stats bit for bit", what);
    gt_expect(nm, !memcmp(stats1.contents, statsb.contents, (size_t)R * nn_attn_stats_bytes(H)));
    snprintf(nm, sizeof nm, "attn_dec_pv_rows %s: partials bit for bit", what);
    gt_expect(nm, !memcmp(part1.contents, partb.contents, (size_t)R * nn_attn_part_bytes(H, d)));

    /* the references, row by row from each context's initial state */
    float *q = malloc((size_t)H * d * 4), *rr = malloc((size_t)H * Rr * 4), *lrel = malloc((size_t)H * X * 4);
    float *kvo = malloc((size_t)C * 4), *want = malloc((size_t)H * d * 4);
    for (int r = 0; r < R; r++) {
        const int32_t t = rs.rows[r].t, n = t - nn_attn_first_key(t, window) + 1;
        const int i = rs.run_of[r];
        if (fp8) continue;
        uint16_t *cp = kv0[i];
        for (int y = 0; y < 2; y++) {
            nn_ref_kv_post((y ? xv : xk) + r * C, w[y], (y ? dv : dk) + r * G * 4, (float *)conv0[i] + y * 3 * C, G, d,
                           global, y, GT_THETA_QK, GT_EPS, kvo);
            for (int g = 0; g < G; g++) {
                uint16_t *row = cp + y * half / 2 + nn_kv_row_offset(g, nn_kv_row(t, window), d, crows) / 2;
                for (int c = 0; c < d; c++) row[c] = nn_ref_f32_to_bf16(kvo[g * d + c]);
            }
        }
        memcpy(q, qg + r * nq, (size_t)H * d * 4);
        memcpy(rr, qg + r * nq + 2 * H * d, (size_t)H * Rr * 4);
        nn_ref_qr_post(q, rr, qs, rsc, proj, H, d, Rr, X, t, global, GT_THETA_QK, GT_THETA_REL, GT_ALPHA, n_floor,
                       lrel);
        float *lg = malloc((size_t)H * n * 4);
        nn_ref_attn_logits(q, cp, lrel, H, G, d, X, t, window, crows, scale, lg, NULL);
        nn_ref_attn_out(lg, cp + half / 2, qg + r * nq + 2 * H * d + H * Rr, qg + r * nq + H * d, H, G, d, t, window,
                        crows, want);
        free(lg);
        snprintf(nm, sizeof nm, "attn_rows %s row %d t=%d n=%d", what, r, t, n);
        gt_check_out(nm, (float *)outB.contents + r * H * d, want, (int64_t)H * d, 0.05, 1.0 / 256);
    }
    /* the committed rows against the reference's: every row a later row of its run does not replace */
    float *got = malloc((size_t)C * 4), *ref = malloc((size_t)C * 4);

    for (int r = 0; r < R; r++) {
        const int32_t t = rs.rows[r].t, last = rs.rows[r].run + len[rs.run_of[r]] - 1;
        if (fp8 || rs.rows[last].t - t >= crows) continue;
        for (int y = 0; y < 2; y++) {
            const uint16_t *gp = B[rs.run_of[r]].kv.contents, *wp = kv0[rs.run_of[r]];
            for (int g = 0; g < G; g++) {
                const size_t o = y * half / 2 + nn_kv_row_offset(g, nn_kv_row(t, window), d, crows) / 2;
                for (int c = 0; c < d; c++) {
                    got[g * d + c] = nn_ref_bf16_to_f32(gp[o + c]);
                    ref[g * d + c] = nn_ref_bf16_to_f32(wp[o + c]);
                }
            }
            snprintf(nm, sizeof nm, "kv_rows / kv_commit_rows %s row %d %s against nn_ref_kv_post", what, r,
                     y ? "v" : "k");
            gt_check_bf16(nm, got, ref, C, 0.02);
        }
    }
    free(got);
    free(ref);
    free(wantcapk);
    free(wantcapv);
    for (int i = 0; i < nrun; i++) {
        free(kv0[i]);
        free(conv0[i]);
    }
    for (int y = 0; y < 2; y++) free(w[y]);
    free(q), free(rr), free(lrel), free(kvo), free(want), free(qs), free(rsc), free(proj);
    free(qg), free(xk), free(xv), free(dk), free(dv);
}

static int suite(int m) {
    gt_fails = 0;
    mut = m;
    const int64_t real3[3] = {6552, 1024, 1024}, odd[2] = {100, 37}, one[1] = {2304}, tiny[1] = {256};
    for (int fmt = NN_QFMT_NVFP4; fmt <= NN_QFMT_MXFP8; fmt++) {
        static const int Rs[] = {2, 3, 8, 9, 16};
        for (int i = 0; i < 5; i++) case_gemv(fmt, Rs[i], 2304, real3, 3, 0, 0);
        case_gemv(fmt, 5, 224, odd, 2, 0, 0);
        case_gemv(fmt, 12, 192, tiny, 1, 0, 0);
        case_gemv(fmt, 4, 2304, (int64_t[]){500}, 1, 30.0f, 0);
    }
    case_gemv(NN_QFMT_NVFP4, 7, 3072, one, 1, 0, 1);
    case_gemv(NN_QFMT_NVFP4, 16, 192, tiny, 1, 0, 1);
    case_router(3, 128, 2304);
    case_router(16, 20, 288);
    for (int fmt = NN_QFMT_NVFP4; fmt <= NN_QFMT_MXFP8; fmt++) {
        case_moe(fmt, "real", 2304, 1152, 128, 8, 16, NULL);
        case_moe(fmt, "real", 2304, 1152, 128, 8, 5, NULL);
        case_moe(fmt, "tiny", 256, 64, 16, 4, 16, NULL);
        case_moe(fmt, "tiny", 256, 64, 16, 4, 7, NULL);
        for (int n = 1; n <= NN_ROWS_MAX; n++) case_moe_tile(fmt, n);
        case_moe_mixed(fmt);
    }
    /* Inkling-2-Mini (H 24, G 8, d 128, R 16, X = W = 1024) and the tiny model (H 6, G 2, d 32, X = W = 8):
     * runs across the ring's wrap, a run longer than the tiny ring, global visits with a row left to the
     * split path */
    case_attn("real local", 24, 8, 128, 16, 1024, 1024, 8192, (int[]){1, 4, 3}, (int32_t[]){5, 1021, 3000}, 3,
              INT32_MAX, 0, 0);
    case_attn("real global", 24, 8, 128, 16, 1024, 0, 2048, (int[]){3, 2}, (int32_t[]){0, 1023}, 2, NN_AF_MAX_KEYS,
              0, 0);
    case_attn("real global fp8", 24, 8, 128, 16, 1024, 0, 2048, (int[]){3, 2}, (int32_t[]){0, 1023}, 2,
              NN_AF_MAX_KEYS, 0, 1);
    case_attn("tiny local", 6, 2, 32, 16, 8, 8, 64, (int[]){12, 1, 3}, (int32_t[]){3, 0, 30}, 3, INT32_MAX, 0, 0);
    case_attn("tiny global", 6, 2, 32, 16, 8, 0, 64, (int[]){2, 5}, (int32_t[]){7, 40}, 2, INT32_MAX, 0, 0);
    case_attn("tiny global fp8", 6, 2, 32, 16, 8, 0, 64, (int[]){2, 5}, (int32_t[]){7, 40}, 2, INT32_MAX, 0, 1);
    for (int cap = 0; cap <= 1; cap++) {
        case_attn("split R2", 24, 8, 128, 16, 1024, 0, 2048, (int[]){2}, (int32_t[]){1023}, 1, NN_AF_MAX_KEYS, cap,
                  0);
        case_attn("split R16", 24, 8, 128, 16, 1024, 0, 2048, (int[]){16}, (int32_t[]){1016}, 1, NN_AF_MAX_KEYS,
                  cap, 0);
        case_attn("split R2 fp8", 24, 8, 128, 16, 1024, 0, 2048, (int[]){2}, (int32_t[]){1023}, 1, NN_AF_MAX_KEYS,
                  cap, 1);
        case_attn("split R16 fp8", 24, 8, 128, 16, 1024, 0, 2048, (int[]){16}, (int32_t[]){1016}, 1, NN_AF_MAX_KEYS,
                  cap, 1);
    }
    case_attn("split R4", 24, 8, 128, 16, 1024, 0, 2048, (int[]){4}, (int32_t[]){1022}, 1, NN_AF_MAX_KEYS, 1, 0);
    case_attn("split R4 fp8", 24, 8, 128, 16, 1024, 0, 2048, (int[]){4}, (int32_t[]){1022}, 1, NN_AF_MAX_KEYS, 1, 1);
    case_attn("split runs", 24, 8, 128, 16, 1024, 0, 2048, (int[]){2, 2}, (int32_t[]){1023, 1024}, 2,
              NN_AF_MAX_KEYS, 1, 0);
    case_attn("split runs fp8", 24, 8, 128, 16, 1024, 0, 2048, (int[]){2, 2}, (int32_t[]){1023, 1024}, 2,
              NN_AF_MAX_KEYS, 1, 1);
    case_attn("split R8", 24, 8, 128, 16, 1024, 0, 2048, (int[]){8}, (int32_t[]){1020}, 1, NN_AF_MAX_KEYS, 1, 0);
    case_attn("split R8 fp8", 24, 8, 128, 16, 1024, 0, 2048, (int[]){8}, (int32_t[]){1020}, 1, NN_AF_MAX_KEYS, 1, 1);
    case_attn("split large", 6, 2, 32, 16, 1024, 0, 8300, (int[]){16}, (int32_t[]){8188}, 1, NN_AF_MAX_KEYS, 1, 0);
    case_attn("split large fp8", 6, 2, 32, 16, 1024, 0, 8300, (int[]){16}, (int32_t[]){8188}, 1, NN_AF_MAX_KEYS, 1,
              1);
    case_pack(16, 2304, 3);
    case_pack(7, 3072, 1);
    case_pack(1, 192, 2);
    case_ring();
    case_decoders();
    for (int R = 1; R <= NN_ROWS_MAX; R++) case_gemv(NN_QFMT_BF16, R, 224, tiny, 1, 0, 0);
    static const int Rbf[] = {1, 8, 16};
    for (int i = 0; i < 3; i++) case_gemv(NN_QFMT_BF16, Rbf[i], 2304, real3, 3, 0, 0);
    case_gemv(NN_QFMT_BF16, 5, 224, odd, 2, 0, 0);
    case_gemv(NN_QFMT_BF16, 4, 2304, (int64_t[]){500}, 1, 30.0f, 0);
    case_gemv(NN_QFMT_BF16, 7, 3072, one, 1, 0, 1);
    if (m == M_NONE) case_gemv_head_bf16();
    return gt_fails;
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    const int muts[M_COUNT - 1] = {M_PACK, M_GEMV, M_ROUTER, M_GROUP,  M_W13, M_W2,
                                   M_SUM,  M_KV,   M_ATTN,   M_COMMIT, M_RING};
    const char *const what[M_COUNT - 1] = {"rows_pack",    "gemv_rows",      "router_rows",  "moe_group_rows",
                                           "moe_w13_rows", "moe_w2_rows",    "moe_sum_rows", "kv_rows",
                                           "attn_rows",    "kv_commit_rows", "kv_ring_rows"};
    return gt_suites("t_rows", suite, M_NONE, M_COUNT - 1, muts, what);
}
