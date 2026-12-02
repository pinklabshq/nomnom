#include "gpu/quant_test.h"
#include "ref/ref_attn.h"
#include "ref/ref_embed.h"
#include "ref/ref_msgq.h"

static id<MTLComputePipelineState> pf_pipe(const char *fn, int mut) {
    nn_fc_t fc[1] = {{NN_FC_PF_MUTATE, 0, mut}};
    return gt_pipeline(fn, fc, 1);
}

static int pf_mut;

/* T tokens through one conv from a random (t0 > 0) or zero state; mlp mode writes out over base */
static void case_sconv(const char *what, int64_t C, int has_base, int round, int64_t T, int zero_state) {
    const int64_t ld = C + 4;
    uint16_t *w = malloc((size_t)C * 8);
    gt_fill_bf16(w, C * 4, 0.7f);
    float *st = calloc((size_t)C * 3, 4), *x = malloc((size_t)(T * ld) * 4), *base = malloc((size_t)(T * ld) * 4);
    if (!zero_state)
        for (int64_t i = 0; i < 3 * C; i++) st[i] = nn_ref_bf16_round(3.0f * gt_frand());
    for (int64_t i = 0; i < T * ld; i++) {
        x[i] = nn_ref_bf16_round(gt_frand() * 3.0f);
        base[i] = round ? gt_frand() * 5.0f : nn_ref_bf16_round(gt_frand() * 5.0f);
    }
    id<MTLBuffer> wb = gt_buf(w, (size_t)C * 8), sb = gt_buf(st, (size_t)C * 12), xb = gt_buf(x, (size_t)(T * ld) * 4);
    id<MTLBuffer> bb = gt_buf(base, (size_t)(T * ld) * 4), ob = round ? bb : gt_buf(NULL, (size_t)(T * ld) * 4);
    const nn_sconvt_args a = {(int32_t)C, has_base, round, (int32_t)T, (int32_t)ld};
    gt_dispatch_t d = gt_begin(pf_pipe("sconv_res_T", pf_mut));
    [d.enc setBuffer:xb offset:0 atIndex:NN_SCONV_BUF_X];
    [d.enc setBuffer:wb offset:0 atIndex:NN_SCONV_BUF_W];
    [d.enc setBuffer:sb offset:0 atIndex:NN_SCONV_BUF_STATE];
    [d.enc setBuffer:bb offset:0 atIndex:NN_SCONV_BUF_BASE];
    [d.enc setBuffer:ob offset:0 atIndex:NN_SCONV_BUF_OUT];
    [d.enc setBytes:&a length:sizeof a atIndex:NN_SCONV_BUF_ARGS];
    gt_run(d, (NSUInteger)((C + NN_SCONV_TG - 1) / NN_SCONV_TG), (NSUInteger)((T + NN_SCONVT_TOK - 1) / NN_SCONVT_TOK),
           NN_SCONV_TG);

    /* sconv_res's reference token by token */
    float *want = malloc((size_t)(T * C) * 4), *got = malloc((size_t)(T * C) * 4), *bs = malloc((size_t)(T * C) * 4);
    const float *o = ob.contents;
    for (int64_t t = 0; t < T; t++) {
        nn_ref_sconv_res(x + t * ld, w, st, has_base ? base + t * ld : NULL, C, round, want + t * C);
        memcpy(got + t * C, o + t * ld, (size_t)C * 4);
        memcpy(bs + t * C, base + t * ld, (size_t)C * 4);
    }
    char nm[128];
    snprintf(nm, sizeof nm, "sconv_res_T %s C=%lld T=%lld", what, (long long)C, (long long)T);
    if (round) gt_check_bf16(nm, got, want, T * C, 0.01);
    else gt_check_r(nm, got, want, has_base ? bs : NULL, T * C, 0.01);
    snprintf(nm, sizeof nm, "sconv_res_T %s conv state", what);
    gt_expect(nm, !memcmp(sb.contents, st, (size_t)C * 12));
    free(w);
    free(st);
    free(x);
    free(base);
    free(want);
    free(got);
    free(bs);
}

static void case_attn_res(const char *what, int64_t D, int n, int nq, int64_t T, float qscale) {
    const float eps = 1e-6f, scales[NN_ATTN_RES_MAX_SRC] = {1.0f, 30.0f, 0.02f, 4.0f, 200.0f};
    float *src = gt_fill_act(n * T * D, 1.0f), *q = gt_fill_act(nq * D, qscale);
    for (int i = 0; i < n; i++)
        for (int64_t k = 0; k < T * D; k++) src[i * T * D + k] = nn_ref_bf16_round(src[i * T * D + k] * scales[i]);
    id<MTLBuffer> sb = gt_buf(src, (size_t)(n * T * D) * 4), qb = gt_buf(q, (size_t)(nq * D) * 4);
    id<MTLBuffer> ob = gt_buf(NULL, (size_t)(nq * T * D) * 4);
    const nn_attn_rest_args a = {(int32_t)D, n, (int32_t)(T * D), (int32_t)(T * D), eps};
    gt_dispatch_t d = gt_begin(pf_pipe("attn_res_T", pf_mut));
    [d.enc setBuffer:sb offset:0 atIndex:NN_ATTN_RES_BUF_SRC];
    [d.enc setBuffer:qb offset:0 atIndex:NN_ATTN_RES_BUF_Q];
    [d.enc setBuffer:ob offset:0 atIndex:NN_ATTN_RES_BUF_OUT];
    [d.enc setBytes:&a length:sizeof a atIndex:NN_ATTN_RES_BUF_ARGS];
    gt_run(d, (NSUInteger)nq, (NSUInteger)T, NN_ATTN_RES_TG);

    float *s1 = malloc((size_t)(n * D) * 4), *w1 = malloc((size_t)(nq * D) * 4);
    float *want = malloc((size_t)(nq * T * D) * 4);
    for (int64_t t = 0; t < T; t++) {
        for (int i = 0; i < n; i++) memcpy(s1 + i * D, src + i * T * D + t * D, (size_t)D * 4);
        nn_ref_attn_res(s1, n, q, nq, D, eps, w1);
        for (int j = 0; j < nq; j++) memcpy(want + j * T * D + t * D, w1 + j * D, (size_t)D * 4);
    }
    char nm[128];
    snprintf(nm, sizeof nm, "attn_res_T %s D=%lld n=%d nq=%d T=%lld", what, (long long)D, n, nq, (long long)T);
    gt_check(nm, ob.contents, want, nq * T * D, 5e-6);
    free(src);
    free(q);
    free(s1);
    free(w1);
    free(want);
}

/* attn_res_T with NN_FC_ATTN_RES_NORM: each token and query as the decode attn_res with the norm, bit
 * for bit, and the references (nn_ref_attn_res, then nn_ref_rmsnorm_w with query j's gamma) */
static void case_attn_res_norm(int64_t D, int n, int nq, int64_t T) {
    const float eps = 1e-6f;
    float *src = gt_fill_act(n * T * D, 2.0f), *q = gt_fill(nq * D);
    uint16_t *gm = malloc((size_t)(3 * D) * 2);
    gt_fill_bf16(gm, 3 * D, 1.5f);
    id<MTLBuffer> sb = gt_buf(src, (size_t)(n * T * D) * 4), qb = gt_buf(q, (size_t)(nq * D) * 4);
    id<MTLBuffer> gb = gt_buf(gm, (size_t)(3 * D) * 2), ob = gt_buf(NULL, (size_t)(nq * T * D) * 4);
    id<MTLBuffer> s1 = gt_buf(NULL, (size_t)(n * D) * 4), o1 = gt_buf(NULL, (size_t)(nq * D) * 4);
    const nn_attn_rest_args a = {(int32_t)D, n, (int32_t)(T * D), (int32_t)(T * D), eps};
    const nn_attn_res_norm_args na = {1e-5f};
    nn_fc_t fc[2] = {{NN_FC_PF_MUTATE, 0, pf_mut}, {NN_FC_ATTN_RES_NORM, 1, 1}};
    gt_dispatch_t d = gt_begin(gt_pipeline("attn_res_T", fc, 2));
    [d.enc setBuffer:sb offset:0 atIndex:NN_ATTN_RES_BUF_SRC];
    [d.enc setBuffer:qb offset:0 atIndex:NN_ATTN_RES_BUF_Q];
    [d.enc setBuffer:ob offset:0 atIndex:NN_ATTN_RES_BUF_OUT];
    [d.enc setBytes:&a length:sizeof a atIndex:NN_ATTN_RES_BUF_ARGS];
    [d.enc setBytes:&na length:sizeof na atIndex:NN_ATTN_RES_BUF_NORM];
    for (int j = 0; j < 3; j++) [d.enc setBuffer:gb offset:(NSUInteger)(j * D) * 2 atIndex:NN_ATTN_RES_BUF_GAMMA + j];
    gt_run(d, (NSUInteger)nq, (NSUInteger)T, NN_ATTN_RES_TG);

    nn_fc_t fd[1] = {{NN_FC_ATTN_RES_NORM, 1, 1}};
    float *w1 = malloc((size_t)(nq * D) * 4), *want = malloc((size_t)D * 4), *sh = malloc((size_t)(n * D) * 4);
    int same = 1;
    for (int64_t t = 0; t < T; t++) {
        for (int i = 0; i < n; i++) memcpy((float *)s1.contents + i * D, src + i * T * D + t * D, (size_t)D * 4);
        const nn_attn_res_args a1 = {(int32_t)D, n, eps};
        d = gt_begin(gt_pipeline("attn_res", fd, 1));
        [d.enc setBuffer:s1 offset:0 atIndex:NN_ATTN_RES_BUF_SRC];
        [d.enc setBuffer:qb offset:0 atIndex:NN_ATTN_RES_BUF_Q];
        [d.enc setBuffer:o1 offset:0 atIndex:NN_ATTN_RES_BUF_OUT];
        [d.enc setBytes:&a1 length:sizeof a1 atIndex:NN_ATTN_RES_BUF_ARGS];
        [d.enc setBytes:&na length:sizeof na atIndex:NN_ATTN_RES_BUF_NORM];
        for (int j = 0; j < 3; j++)
            [d.enc setBuffer:gb offset:(NSUInteger)(j * D) * 2 atIndex:NN_ATTN_RES_BUF_GAMMA + j];
        gt_run(d, (NSUInteger)nq, 1, NN_ATTN_RES_TG);
        memcpy(sh, s1.contents, (size_t)(n * D) * 4);
        nn_ref_attn_res(sh, n, q, nq, D, eps, w1);
        for (int j = 0; j < nq; j++) {
            const float *got = (float *)ob.contents + j * T * D + t * D;
            same &= !memcmp(got, (float *)o1.contents + j * D, (size_t)D * 4);
            nn_ref_rmsnorm_w(w1 + j * D, gm + j * D, D, na.eps, want);
            char nm[128];
            snprintf(nm, sizeof nm, "attn_res_T norm D=%lld n=%d token %lld query %d", (long long)D, n, (long long)t,
                     j);
            gt_check_bf16(nm, got, want, D, 0.01);
        }
    }
    char nm[128];
    snprintf(nm, sizeof nm, "attn_res_T norm D=%lld n=%d nq=%d: as attn_res norm per token", (long long)D, n, nq);
    gt_expect(nm, same);
    free(src);
    free(q);
    free(gm);
    free(w1);
    free(want);
    free(sh);
}

/* rows of a random [V, D] table for T ids (repeats, the first and last row); bit-exact */
static void case_embed(int nvfp4, int64_t V, int64_t D, int64_t T) {
    const float factor = 3.1e-4f;
    const int64_t wbytes = nvfp4 ? V * D / 2 : V * D * 2, sbytes = nvfp4 ? V * D / 16 : 16;
    id<MTLBuffer> wb = gt_buf(NULL, (size_t)wbytes), sb = gt_buf(NULL, (size_t)sbytes);
    if (nvfp4) {
        gq_fill_codes(NN_QFMT_NVFP4, wb.contents, wbytes);
        gq_fill_scales(NN_QFMT_NVFP4, sb.contents, sbytes);
    } else {
        gt_fill_bf16(wb.contents, V * D, 3.0f);
    }
    int32_t *ids = malloc((size_t)T * 4);
    for (int64_t t = 0; t < T; t++)
        ids[t] = t == 0 ? 0 : t == 1 ? (int32_t)(V - 1) : (int32_t)(gq_bits() % (uint64_t)V);
    id<MTLBuffer> ib = gt_buf(ids, (size_t)T * 4), ob = gt_buf(NULL, (size_t)(T * D) * 4);
    nn_fc_t fc[2] = {{NN_FC_PF_EMBED_FMT, 0, nvfp4 ? NN_EMBED_NVFP4 : NN_EMBED_BF16}, {NN_FC_PF_MUTATE, 0, pf_mut}};
    const nn_embedt_args a = {(int32_t)D, nvfp4 ? factor : 1.0f};
    gt_dispatch_t d = gt_begin(gt_pipeline("embed_gather_T", fc, 2));
    [d.enc setBuffer:wb offset:0 atIndex:NN_EMBEDT_BUF_W];
    [d.enc setBuffer:sb offset:0 atIndex:NN_EMBEDT_BUF_S];
    [d.enc setBuffer:ob offset:0 atIndex:NN_EMBEDT_BUF_OUT];
    [d.enc setBuffer:ib offset:0 atIndex:NN_EMBEDT_BUF_IDS];
    [d.enc setBytes:&a length:sizeof a atIndex:NN_EMBEDT_BUF_ARGS];
    gt_run(d, (NSUInteger)((D + NN_EMBED_TG - 1) / NN_EMBED_TG), (NSUInteger)T, NN_EMBED_TG);
    float *want = malloc((size_t)D * 4);
    const float *o = ob.contents;
    int64_t differ = 0;
    for (int64_t t = 0; t < T; t++) {
        nn_ref_embed_gather(nvfp4, wb.contents, sb.contents, factor, D, ids[t], want);
        for (int64_t i = 0; i < D; i++) differ += memcmp(&o[t * D + i], &want[i], 4) != 0;
    }
    char nm[128];
    snprintf(nm, sizeof nm, "embed_gather_T %s V=%lld D=%lld T=%lld", nvfp4 ? "nvfp4" : "bf16", (long long)V,
             (long long)D, (long long)T);
    printf("%-52s %s  differ=%lld/%lld\n", nm, differ ? "FAIL" : "ok  ", (long long)differ, (long long)(T * D));
    if (differ) gt_fails++;
    free(ids);
    free(want);
}

/* z = bf16(Down u): within one bf16 step, or for a z that cancels toward zero within the f32
 * accumulation error, about GT_GEMM_TOL sum |w u| ~ 1e-4 max |z| at K = 2D */
static void check_z(const char *name, const float *got, const float *want, int64_t n) {
    double scale = 1e-30;
    int64_t diff = 0, bad = 0, unrounded = 0;
    for (int64_t i = 0; i < n; i++) scale = fmax(scale, fabs((double)want[i]));
    for (int64_t i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, &got[i], 4);
        unrounded += (u & 0xffff) != 0;
        diff += got[i] != want[i];
        bad += !(gt_bf16_ulps(got[i], want[i]) <= 1 || fabs((double)got[i] - want[i]) <= 1e-4 * scale);
    }
    const int ok = bad == 0 && unrounded == 0 && diff * 50 <= n;
    printf("%-52s %s  differ=%lld/%lld bad=%lld\n", name, ok ? "ok  " : "FAIL", (long long)diff, (long long)n,
           (long long)bad);
    if (!ok) gt_fails++;
}

/* one GEMM launch over ng gates (grid z) */
static void encode_gemm(id<MTLComputeCommandEncoder> enc,
                        int q4,
                        id<MTLBuffer> w,
                        id<MTLBuffer> s,
                        id<MTLBuffer> x,
                        id<MTLBuffer> y,
                        nn_gemm_args a,
                        int ng,
                        int round) {
    nn_fc_t fc[2] = {{NN_FC_GEMM_ROUND, 1, round}, {NN_FC_GEMM_SOFTCAP, 1, 0}};
    [enc setComputePipelineState:gt_pipeline(q4 ? "gemm_nvfp4" : "gemm_bf16", fc, 2)];
    [enc setBuffer:w offset:0 atIndex:NN_GEMM_BUF_W];
    [enc setBuffer:s offset:0 atIndex:NN_GEMM_BUF_S];
    [enc setBuffer:x offset:0 atIndex:NN_GEMM_BUF_X];
    [enc setBuffer:y offset:0 atIndex:NN_GEMM_BUF_Y];
    [enc setBytes:&a length:sizeof a atIndex:NN_GEMM_BUF_ARGS];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(a.T + NN_GEMM_BM - 1) / NN_GEMM_BM,
                                          (NSUInteger)(a.N + NN_GEMM_BN - 1) / NN_GEMM_BN, (NSUInteger)ng)
        threadsPerThreadgroup:MTLSizeMake(NN_GEMM_TG, 1, 1)];
}

typedef struct {
    int64_t D, R, T;
    int ng, shared_x, q4;
    float *x, *m;
    id<MTLBuffer> xb, mb, ub, zb, ob, down[2], f[2], gn[2];
    float fd[4], ff[4], fg[4];
} msg_t;

static void fill_mat(int q4, __strong id<MTLBuffer> *codes, __strong id<MTLBuffer> *scales, int64_t n_el, float scale) {
    if (q4) {
        gq_new_nvfp4(codes, scales, n_el);
    } else {
        *codes = gt_buf(NULL, (size_t)n_el * 2);
        *scales = gt_buf(NULL, 16);
        gt_fill_bf16((*codes).contents, n_el, scale);
    }
}

/* the whole gate: msg_norm, the down GEMM (rounded), msg_gate_out(_q)_T */
static void encode_msg(id<MTLComputeCommandEncoder> enc, msg_t *g) {
    const int64_t D = g->D, R = g->R, T = g->T;
    const nn_msgt_args ma = {(int32_t)D,       (int32_t)T,       g->shared_x ? 0 : (int32_t)(T * D),
                             (int32_t)D,       (int32_t)(T * D), (int32_t)D,
                             (int32_t)(T * D), (int32_t)D,       1e-6f};
    [enc setComputePipelineState:pf_pipe("msg_norm", pf_mut)];
    [enc setBuffer:g->xb offset:0 atIndex:NN_MSGT_BUF_X];
    [enc setBuffer:g->mb offset:0 atIndex:NN_MSGT_BUF_M];
    [enc setBuffer:g->ub offset:0 atIndex:NN_MSGT_BUF_U];
    [enc setBytes:&ma length:sizeof ma atIndex:NN_MSGT_BUF_ARGS];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T, (NSUInteger)g->ng, 1)
        threadsPerThreadgroup:MTLSizeMake(NN_MSG_TG, 1, 1)];
    const int64_t nd = R * 2 * D, nf = D * R;
    nn_gemm_args a = {(int32_t)T,
                      (int32_t)R,
                      (int32_t)(2 * D),
                      0,
                      (int32_t)(2 * D),
                      (int32_t)R,
                      (int32_t)(T * 2 * D),
                      (int32_t)(T * R),
                      (uint32_t)(g->q4 ? nd / 2 : nd * 2),
                      (uint32_t)(g->q4 ? nd / 16 : 0),
                      0,
                      0,
                      {0}};
    memcpy(a.factor, g->fd, sizeof a.factor);
    encode_gemm(enc, g->q4, g->down[0], g->down[1], g->ub, g->zb, a, g->ng, 1);
    const nn_msgot_args oa = {(int32_t)D,
                              (int32_t)R,
                              (int32_t)T,
                              (int32_t)(T * R),
                              g->shared_x ? 0 : (int32_t)(T * D),
                              (int32_t)D,
                              (int32_t)(T * D),
                              (int32_t)D,
                              (int32_t)(T * D),
                              (int32_t)D,
                              (uint32_t)(g->q4 ? nf / 2 : nf * 2),
                              (uint32_t)(g->q4 ? nf / 16 : 0),
                              {g->ff[0], g->ff[1], g->ff[2], g->ff[3]},
                              {g->fg[0], g->fg[1], g->fg[2], g->fg[3]}};
    [enc setComputePipelineState:pf_pipe(g->q4 ? "msg_gate_out_q_T" : "msg_gate_out_T", pf_mut)];
    [enc setBuffer:g->f[0] offset:0 atIndex:NN_MSGOT_BUF_F];
    [enc setBuffer:g->f[1] offset:0 atIndex:NN_MSGOT_BUF_FS];
    [enc setBuffer:g->gn[0] offset:0 atIndex:NN_MSGOT_BUF_G];
    [enc setBuffer:g->gn[1] offset:0 atIndex:NN_MSGOT_BUF_GS];
    [enc setBuffer:g->zb offset:0 atIndex:NN_MSGOT_BUF_Z];
    [enc setBuffer:g->xb offset:0 atIndex:NN_MSGOT_BUF_X];
    [enc setBuffer:g->mb offset:0 atIndex:NN_MSGOT_BUF_M];
    [enc setBuffer:g->ob offset:0 atIndex:NN_MSGOT_BUF_OUT];
    [enc setBytes:&oa length:sizeof oa atIndex:NN_MSGOT_BUF_ARGS];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((T + NN_GEMM_BM - 1) / NN_GEMM_BM),
                                          (NSUInteger)((2 * D + NN_GEMM_BN - 1) / NN_GEMM_BN), (NSUInteger)g->ng)
        threadsPerThreadgroup:MTLSizeMake(NN_GEMM_TG, 1, 1)];
}

static msg_t msg_new(int q4, int64_t D, int64_t R, int ng, int shared_x, int64_t T) {
    msg_t g = {.D = D, .R = R, .T = T, .ng = ng, .shared_x = shared_x, .q4 = q4};
    const int nx = shared_x ? 1 : ng;
    g.x = gt_fill_act(nx * T * D, 2.0f);
    g.m = gt_fill_act(ng * T * D, 0.3f);
    g.xb = gt_buf(g.x, (size_t)(nx * T * D) * 4);
    g.mb = gt_buf(g.m, (size_t)(ng * T * D) * 4);
    g.ub = gt_buf(NULL, (size_t)(ng * T * 2 * D) * 4);
    g.zb = gt_buf(NULL, (size_t)(ng * T * R) * 4);
    g.ob = gt_buf(NULL, (size_t)(ng * T * D) * 4);
    /* scaled so z and the gate pre-activations land around 1 (t_msg_gate, t_msg_gate_q) */
    fill_mat(q4, &g.down[0], &g.down[1], ng * R * 2 * D, 1.7f / sqrtf((float)(2 * D)));
    fill_mat(q4, &g.f[0], &g.f[1], ng * D * R, 1.7f / sqrtf((float)R));
    fill_mat(q4, &g.gn[0], &g.gn[1], ng * D * R, 1.7f / sqrtf((float)R));
    for (int i = 0; i < 4; i++) {
        g.fd[i] = q4 ? (0.8f + 0.1f * (float)i) / (13.0f * sqrtf((float)(2 * D))) : 1.0f;
        g.ff[i] = q4 ? (0.9f + 0.1f * (float)i) / (13.0f * sqrtf((float)R)) : 1.0f;
        g.fg[i] = q4 ? (1.1f - 0.1f * (float)i) / (13.0f * sqrtf((float)R)) : 1.0f;
    }
    return g;
}

static void case_msg(const char *what, int q4, int64_t D, int64_t R, int ng, int shared_x, int64_t T) {
    msg_t g = msg_new(q4, D, R, ng, shared_x, T);
    gt_dispatch_t d = gt_begin(pf_pipe("msg_norm", 0));
    encode_msg(d.enc, &g);
    gt_run_encoded(d);
    const float *gz = g.zb.contents;
    float *wz = malloc((size_t)(ng * T * R) * 4), *wo = malloc((size_t)(ng * T * D) * 4);
    for (int k = 0; k < ng; k++)
        for (int64_t t = 0; t < T; t++) {
            const float *xg = g.x + ((shared_x ? 0 : k) * T + t) * D, *mg = g.m + (k * T + t) * D;
            const float *z = gz + (k * T + t) * R;
            float *zo = wz + (k * T + t) * R, *oo = wo + (k * T + t) * D;
            if (q4) {
                const nn_ref_qmat dm = gq_nvfp4_mat(g.down[0], g.down[1], k, R, 2 * D, g.fd[k]);
                const nn_ref_qmat fm = gq_nvfp4_mat(g.f[0], g.f[1], k, D, R, g.ff[k]),
                                  gm = gq_nvfp4_mat(g.gn[0], g.gn[1], k, D, R, g.fg[k]);
                nn_ref_msg_gate_down_q(xg, mg, &dm, D, 1e-6f, zo);
                nn_ref_msg_gate_out_q(xg, mg, &fm, &gm, z, oo);
            } else {
                const uint16_t *dn = (const uint16_t *)g.down[0].contents + k * R * 2 * D;
                const uint16_t *f = (const uint16_t *)g.f[0].contents + k * D * R,
                               *gn = (const uint16_t *)g.gn[0].contents + k * D * R;
                nn_ref_msg_gate_down(xg, mg, dn, D, R, 1e-6f, zo);
                nn_ref_msg_gate_out(xg, mg, f, gn, z, D, R, oo);
            }
        }
    /* each stage against its reference; the out stage takes the GPU's z (t_msg_gate) */
    char nm[160];
    snprintf(nm, sizeof nm, "msg_norm + gemm down %s %s D=%lld R=%lld ng=%d T=%lld", q4 ? "nvfp4" : "bf16", what,
             (long long)D, (long long)R, ng, (long long)T);
    check_z(nm, gz, wz, ng * T * R);
    snprintf(nm, sizeof nm, "msg_gate_out%s_T %s", q4 ? "_q" : "", what);
    gt_check(nm, g.ob.contents, wo, ng * T * D, 5e-6);
    free(g.x);
    free(g.m);
    free(wz);
    free(wo);
}

static int suite(int mut) {
    gt_fails = 0;
    pf_mut = mut;
    const int64_t tt[] = {1, 2, 7, 64, 512};
    for (int i = 0; i < 5; i++) {
        case_sconv("real attn", 2304, 1, 0, tt[i], i == 0);
        case_sconv("real attn boundary", 2304, 0, 0, tt[i], 0);
        case_sconv("real mlp", 2304, 1, 1, tt[i], 0);
        case_sconv("tiny mlp", 256, 1, 1, tt[i], 1);
    }
    /* Inkling-2-Mini: 1 query per local layer, 3 per global, 4 messages per loop layer, 48 per pass */
    const int64_t ta[] = {1, 7, 64};
    for (int i = 0; i < 3; i++) {
        case_attn_res("real local", 2304, 5, 1, ta[i], 1.0f);
        case_attn_res("real global", 2304, 4, 3, ta[i], 1.0f);
        case_attn_res("real messages", 2304, 2, 48, ta[i], 8.0f);
        case_attn_res("real one source", 2304, 1, 2, ta[i], 1.0f);
        case_attn_res("tiny global", 256, 3, 3, ta[i], 4.0f);
    }
    case_attn_res_norm(2304, 5, 1, 4);
    case_attn_res_norm(2304, 4, 3, 7);
    case_attn_res_norm(256, 3, 3, 16);
    for (int nv = 0; nv < 2; nv++) {
        case_embed(nv, 64, 2304, 7);
        case_embed(nv, 512, 256, 512);
        case_embed(nv, 8, 16, 1);
    }
    for (int q4 = 0; q4 < 2; q4++)
        for (int i = 0; i < 3; i++) {
            case_msg("real q", q4, 2304, 64, 1, 0, ta[i]);
            case_msg("real q/k/v local", q4, 2304, 64, 3, 1, ta[i]);
            case_msg("real q/k/v/mlp", q4, 2304, 64, 4, 0, ta[i]);
            case_msg("tiny q/k/v local", q4, 256, 16, 3, 1, ta[i]);
        }
    case_msg("real q/k/v local, several token tiles", 0, 2304, 64, 3, 1, 150);
    return gt_fails;
}

#define BENCH_RUNS 5

static double bench_cb(void (^enc)(id<MTLComputeCommandEncoder>)) {
    double best = INFINITY;
    for (int it = -2; it < BENCH_RUNS; it++) {
        gt_dispatch_t d = gt_begin(pf_pipe("msg_norm", 0));
        for (int r = 0; r < 10; r++) enc(d.enc);
        gt_run_encoded(d);
        if (it >= 0) best = fmin(best, (d.cb.GPUEndTime - d.cb.GPUStartTime) / 10);
    }
    return best;
}

static void bench(void) {
    const int64_t T = 512, D = 2304;
    id<MTLBuffer> x = gt_buf(NULL, (size_t)(5 * T * D) * 4), w = gt_buf(NULL, (size_t)D * 8),
                  st = gt_buf(NULL, (size_t)D * 12);
    id<MTLBuffer> o = gt_buf(NULL, (size_t)(48 * T * D) * 4), q = gt_buf(NULL, (size_t)(48 * D) * 4);
    const nn_sconvt_args sa = {(int32_t)D, 1, 1, (int32_t)T, (int32_t)D};
    const double ts = bench_cb(^(id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:pf_pipe("sconv_res_T", 0)];
        [e setBuffer:x offset:0 atIndex:NN_SCONV_BUF_X];
        [e setBuffer:w offset:0 atIndex:NN_SCONV_BUF_W];
        [e setBuffer:st offset:0 atIndex:NN_SCONV_BUF_STATE];
        [e setBuffer:o offset:0 atIndex:NN_SCONV_BUF_BASE];
        [e setBuffer:o offset:0 atIndex:NN_SCONV_BUF_OUT];
        [e setBytes:&sa length:sizeof sa atIndex:NN_SCONV_BUF_ARGS];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(D / NN_SCONV_TG), (NSUInteger)(T / NN_SCONVT_TOK), 1)
            threadsPerThreadgroup:MTLSizeMake(NN_SCONV_TG, 1, 1)];
    });
    double tr[2];
    const int nq[2] = {1, 48}, ns[2] = {5, 2};
    for (int i = 0; i < 2; i++) {
        const nn_attn_rest_args aa = {(int32_t)D, ns[i], (int32_t)(T * D), (int32_t)(T * D), 1e-6f};
        const int n = nq[i];
        tr[i] = bench_cb(^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:pf_pipe("attn_res_T", 0)];
            [e setBuffer:x offset:0 atIndex:NN_ATTN_RES_BUF_SRC];
            [e setBuffer:q offset:0 atIndex:NN_ATTN_RES_BUF_Q];
            [e setBuffer:o offset:0 atIndex:NN_ATTN_RES_BUF_OUT];
            [e setBytes:&aa length:sizeof aa atIndex:NN_ATTN_RES_BUF_ARGS];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)n, (NSUInteger)T, 1)
                threadsPerThreadgroup:MTLSizeMake(NN_ATTN_RES_TG, 1, 1)];
        });
    }
    double tm[2];
    for (int q4 = 0; q4 < 2; q4++) {
        __block msg_t g = msg_new(q4, D, 64, 4, 0, T);
        tm[q4] = bench_cb(^(id<MTLComputeCommandEncoder> e) { encode_msg(e, &g); });
    }
    printf("bench prefill misc T=512: sconv_res_T %.1f us, attn_res_T 5 src x1 %.1f us, 2 src x48 %.1f us, msg gate x4 "
           "bf16 %.1f us nvfp4 %.1f us\n",
           ts * 1e6, tr[0] * 1e6, tr[1] * 1e6, tm[0] * 1e6, tm[1] * 1e6);
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    if (gt_bench) {
        bench();
        return 0;
    }
    const int muts[5] = {NN_PFM_SCONV, NN_PFM_ATTN_RES, NN_PFM_EMBED, NN_PFM_MSG_NORM, NN_PFM_MSG_OUT};
    const char *const what[5] = {"sconv_res_T", "attn_res_T", "embed_gather_T", "msg_norm", "msg_gate_out_T"};
    return gt_suites("t_prefill_misc", suite, NN_PFM_NONE, 5, muts, what);
}
