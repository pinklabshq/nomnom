#include "model/graph.h"

#include <math.h>
#include <stdio.h>

#include "gpu/abi.h"
#include "gpu/kv_layout.h"
#include "model/enc.h"
#include "model/prof.h"
#include "nomnom/nomnom.h"

int nn_pipes_init(nn_pipes_t *p, nn_gpu_t *g, const nn_dims_t *dm, const nn_exp_t *x, char *err, size_t errlen) {
    const int prune = nn_exp_prunes(x);
    p->route_prune = prune;
    p->route = (nn_router_args){(int32_t)dm->E, (int32_t)dm->D, (int32_t)dm->k, dm->route_scale, 0, 0, 0, 0, 0, {0}};
    if (prune)
        p->route = (nn_router_args){(int32_t)dm->E, (int32_t)dm->D,  (int32_t)dm->k, dm->route_scale, x->topk,
                                    x->topk_min_w,  x->topk_min_abs, x->topk_mass,   x->topk_renorm,  {0}};
    static const char *const gemv_fn[3] = {"gemv_bf16", "gemv_nvfp4", "gemv_mxfp8"};
    static const char *const seg_fn[2] = {"gemv_seg_bf16", "gemv_seg_nvfp4"};
    const char *bad = NULL;
#define PIPE(dst, fn, fcs, n)                                                                                          \
    do {                                                                                                               \
        dst = nn_gpu_pipeline_fc(g, fn, fcs, n);                                                                       \
        if (!dst && !bad) bad = fn;                                                                                    \
    } while (0)
    for (int f = 0; f < 3; f++)
        for (int cap = 0; cap < 2; cap++) {
            nn_fc_t fc[2] = {{f ? NN_FC_GEMVQ_ROUND : NN_FC_GEMV_ROUND, 1, 1},
                             {f ? NN_FC_GEMVQ_SOFTCAP : NN_FC_GEMV_SOFTCAP, 1, cap}};
            PIPE(p->gemv[f][cap], gemv_fn[f], fc, 2);
        }
    for (int f = 0; f < 2; f++) {
        for (int epi = 0; epi < 2; epi++) {
            nn_fc_t fs[1] = {{NN_FC_SEG_SCONV, 1, epi}};
            PIPE(p->seg[f][epi], seg_fn[f], fs, 1);
        }
        for (int byid = 0; byid < 2; byid++) {
            nn_fc_t fe[2] = {{NN_FC_EMBED_FMT, 0, f}, {NN_FC_EMBED_ID, 1, byid}};
            PIPE(p->embed[f][byid], "embed_gather", fe, 2);
        }
        nn_fc_t fq[3] = {{NN_FC_QFMT, 0, f}, {NN_FC_ROUTE_PRUNE, 1, 1}, {NN_FC_MOE_SCONV, 1, 1}};
        nn_fc_t fq2[2] = {{NN_FC_QFMT, 0, f}, {NN_FC_MOE_SCONV, 1, 1}};
        PIPE(p->w13[f], "moe_w13_act", fq, prune ? 2 : 1);
        if (prune) PIPE(p->w2[f], "moe_w2_acc", fq, 3);
        else PIPE(p->w2[f], "moe_w2_acc", fq2, 2);
    }
    nn_fc_t fn[1] = {{NN_FC_ATTN_RES_NORM, 1, 1}};
    PIPE(p->rmsw, "rmsnorm_w", NULL, 0);
    PIPE(p->attn_res, "attn_res", NULL, 0);
    PIPE(p->attn_res_norm, "attn_res", fn, 1);
    PIPE(p->msg_down, "msg_gate_down", NULL, 0);
    PIPE(p->msg_out, "msg_gate_out", NULL, 0);
    PIPE(p->msg_down_q, "msg_gate_down_q", NULL, 0);
    PIPE(p->msg_out_q, "msg_gate_out_q", NULL, 0);
    nn_fc_t fd[2] = {{NN_FC_HEAD_D, 0, (int32_t)dm->d}, {NN_FC_REL_R, 0, (int32_t)dm->R}};
    PIPE(p->qr, "qr_post", fd, 2);
    nn_fc_t fk[3] = {{NN_FC_HEAD_D, 0, (int32_t)dm->d}, {NN_FC_KV_FP8, 1, 1}, {NN_FC_REL_R, 0, (int32_t)dm->R}};
    const int kv8 = x && x->kv_fp8;
    if (kv8) PIPE(p->kv, "kv_post", fk, 2);
    else PIPE(p->kv, "kv_post", fd, 1);
    PIPE(p->qk, "attn_dec_qk", fk, kv8 ? 2 : 1);
    PIPE(p->pv, "attn_dec_pv", fk, kv8 ? 2 : 1);
    PIPE(p->out, "attn_dec_out", fd, 1);
    nn_fc_t fa[3] = {{NN_FC_HEAD_D, 0, (int32_t)dm->d}, {NN_FC_REL_R, 0, (int32_t)dm->R}, {NN_FC_KV_FP8, 1, 1}};
    PIPE(p->attn_fused[0], "attn_fused", fa, 2);
    PIPE(p->attn_fused[1], "attn_fused", fa, kv8 ? 3 : 2);
    p->attn_coop_slices = x ? x->attn_coop : 0;
    if (p->attn_coop_slices) {
        PIPE(p->attn_coop[0], "attn_coop_qk", fa, 2);
        PIPE(p->attn_coop[1], "attn_coop_pv", fa, 2);
    }
    nn_fc_t fr[1] = {{NN_FC_ROUTE_PRUNE, 1, 1}};
    PIPE(p->router, "router", fr, prune);
    PIPE(p->argmax, "argmax", NULL, 0);
    p->unembed_proxy = x ? x->unembed_proxy : 0;
    if (p->unembed_proxy) {
        PIPE(p->upx, "unembed_proxy_x", NULL, 0);
        PIPE(p->uproxy, "unembed_proxy", NULL, 0);
        PIPE(p->utopk, "unembed_topk", NULL, 0);
        PIPE(p->utopk_merge, "unembed_topk_merge", NULL, 0);
        PIPE(p->urerank, "unembed_rerank", NULL, 0);
    }

    static const char *const gemm_fn[3] = {"gemm_bf16", "gemm_nvfp4", "gemm_mxfp8"};
    nn_pf_pipes_t *pf = &p->pf;
    for (int f = 0; f < 3; f++)
        for (int round = 0; round < 2; round++)
            for (int cap = 0; cap < 2; cap++) {
                nn_fc_t fc[2] = {{NN_FC_GEMM_ROUND, 1, round}, {NN_FC_GEMM_SOFTCAP, 1, cap}};
                PIPE(pf->gemm[f][round][cap], gemm_fn[f], fc, 2);
            }
    for (int f = 0; f < 2; f++) {
        nn_fc_t fq[1] = {{NN_FC_PF_QFMT, 0, f}};
        PIPE(pf->w13[f], "moe_w13_T", fq, 1);
        PIPE(pf->w2[f], "moe_w2_T", fq, 1);
        nn_fc_t fe[1] = {{NN_FC_PF_EMBED_FMT, 0, f}};
        PIPE(pf->embed[f], "embed_gather_T", fe, 1);
    }
    PIPE(pf->route, "route_T", fr, prune);
    PIPE(pf->group, "moe_group", fr, prune);
    PIPE(pf->sum, "moe_sum", fr, prune);
    PIPE(pf->qr, "qr_post_T", NULL, 0);
    PIPE(pf->lrel, "lrel_T", NULL, 0);
    nn_fc_t fk8[1] = {{NN_FC_KV_FP8, 1, 1}};
    PIPE(pf->kv[0], "kv_post_T", NULL, 0);
    PIPE(pf->kv[1], "kv_post_T", fk8, kv8);
    for (int st = 0; st < 2; st++) {
        nn_fc_t fs[2] = {{NN_FC_APF_STORE, 1, st}, {NN_FC_KV_FP8, 1, 1}};
        PIPE(pf->attn[st], "attn_prefill", fs, kv8 && !st ? 2 : 1);
    }
    PIPE(pf->commit[0], "kv_commit", NULL, 0);
    PIPE(pf->commit[1], "kv_commit", fk8, kv8);
    PIPE(pf->sconv, "sconv_res_T", NULL, 0);
    PIPE(pf->attn_res, "attn_res_T", NULL, 0);
    PIPE(pf->msg_norm, "msg_norm", NULL, 0);
    PIPE(pf->msg_out[0], "msg_gate_out_T", NULL, 0);
    PIPE(pf->msg_out[1], "msg_gate_out_q_T", NULL, 0);
#undef PIPE
    if (bad) {
        snprintf(err, errlen, "Metal kernel %s is missing or failed to build", bad);
        nn_pipes_free(p);
        return NN_E_GPU;
    }
    return NN_OK;
}

void nn_pipes_free(nn_pipes_t *p) { *p = (nn_pipes_t){0}; }

/* One token's encoding state. Every dispatch goes to one serial compute encoder, so each sees the
 * previous one's writes without explicit barriers. */
typedef struct {
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> e;
    const nn_pipes_t *p;
    const nn_weights_t *w;
    nn_ctx_bufs_t *c;
    const nn_dims_t *m;
    const nn_arena_t *ar;
    id<MTLBuffer> A;
    int nb; /* |B|; h lives at S[nb] */
    int32_t t;
} gx_t;

#define PROF(x, g) NN_PROF((x)->cb, (x)->e, g)

static size_t S(const gx_t *x, int i) { return x->ar->S + (size_t)i * (size_t)x->m->D * 4; }

static void arg_a(gx_t *x, size_t off, NSUInteger i) { nn_set_buf(x->e, x->A, off, i); }

static void arg_w(gx_t *x, const nn_wt_t *t, NSUInteger i) { nn_set_buf(x->e, t->buf, t->off, i); }

/* One gemv_seg launch per weight format among the n projections: t[i] reads the arena at xo[i] and
 * writes at yo[i] (bytes). epi 0: no epilogue; 1, 2: one projection with the conv epilogue, whose
 * bindings the caller set, without (block boundary) or with the residual base. */
typedef struct {
    const nn_wt_t *t;
    size_t xo, yo;
} seg_in_t;

static void segs(gx_t *x, const seg_in_t *in, int n, int epi) {
    for (int f = 0; f < 2; f++) {
        const int fmt = f ? NNQ_NVFP4 : NNQ_BF16, rpt = f ? NN_SEG_NVFP4_ROWS_PER_TG : NN_SEG_BF16_ROWS_PER_TG;
        nn_seg_args a = {0};
        const nn_wt_t *first = NULL;
        int tiles = 0;
        for (int i = 0; i < n; i++) {
            const nn_wt_t *t = in[i].t;
            if (t->fmt != fmt) continue;
            if (!first) first = t;
            tiles += (int)nn_cdiv(t->rows, rpt);
            a.K = (int32_t)t->cols;
            a.s[a.nseg] = (nn_seg){
                tiles, (int32_t)t->rows, (int32_t)(in[i].xo / 4), (int32_t)(in[i].yo / 4), f ? t->factor : 1.0f, {0}};
            arg_w(x, t, NN_SEG_BUF_W + (NSUInteger)a.nseg);
            if (f) nn_set_buf(x->e, t->sbuf, t->soff, NN_SEG_BUF_S + (NSUInteger)a.nseg);
            a.nseg++;
        }
        if (!first) continue;
        /* the kernel declares every slot; unused ones get a valid binding */
        for (int i = a.nseg; i < NN_SEG_MAX; i++) {
            arg_w(x, first, NN_SEG_BUF_W + (NSUInteger)i);
            if (f) nn_set_buf(x->e, first->sbuf, first->soff, NN_SEG_BUF_S + (NSUInteger)i);
        }
        if (!epi) {
            arg_a(x, 0, NN_SEG_BUF_CW);
            arg_a(x, 0, NN_SEG_BUF_CSTATE);
            arg_a(x, 0, NN_SEG_BUF_CBASE);
        }
        arg_a(x, 0, NN_SEG_BUF_X);
        arg_a(x, 0, NN_SEG_BUF_Y);
        a.has_base = epi > 1;
        nn_set_bytes(x->e, &a, sizeof a, NN_SEG_BUF_ARGS);
        nn_dispatch(x->e, x->p->seg[f][epi != 0], (NSUInteger)tiles, 1, 1, NN_SEG_TG);
    }
}

/* n rows of D at xo, one shared gamma */
static void rmsw(gx_t *x, size_t xo, const nn_wt_t *gamma, size_t out, int n) {
    const nn_rmsw_args a = {(int32_t)x->m->D, 0, x->m->eps};
    arg_a(x, xo, NN_RMSW_BUF_X);
    arg_w(x, gamma, NN_RMSW_BUF_GAMMA);
    arg_a(x, out, NN_RMSW_BUF_OUT);
    nn_set_bytes(x->e, &a, sizeof a, NN_RMSW_BUF_ARGS);
    nn_dispatch(x->e, x->p->rmsw, (NSUInteger)n, 1, 1, NN_RMSW_TG);
}

/* P6 over the n sources at S[first..first+n); with gamma, output j is also rmsw'd by gamma[j] */
static void
attn_res(gx_t *x, int first, int n, id<MTLBuffer> qb, uint64_t qo, int nq, size_t out, const nn_wt_t *gamma) {
    /* ambiguity 25: the class-default eps, not rms_norm_eps */
    const nn_attn_res_args a = {(int32_t)x->m->D, n, 1e-6f};
    arg_a(x, S(x, first), NN_ATTN_RES_BUF_SRC);
    nn_set_buf(x->e, qb, qo, NN_ATTN_RES_BUF_Q);
    arg_a(x, out, NN_ATTN_RES_BUF_OUT);
    nn_set_bytes(x->e, &a, sizeof a, NN_ATTN_RES_BUF_ARGS);
    if (gamma) {
        const nn_attn_res_norm_args na = {x->m->eps};
        nn_set_bytes(x->e, &na, sizeof na, NN_ATTN_RES_BUF_NORM);
        for (int j = 0; j < 3; j++) arg_w(x, &gamma[j < nq ? j : 0], NN_ATTN_RES_BUF_GAMMA + (NSUInteger)j);
    }
    nn_dispatch(x->e, gamma ? x->p->attn_res_norm : x->p->attn_res, (NSUInteger)nq, 1, 1, NN_ATTN_RES_TG);
}

/* P9 for controllers c0..c0+ng-1 of L: gate g reads x + g * x_stride (elements) and the message at
 * mo + g * D, writes out + g * D. The controllers of a layer sit at the fixed strides weights.m
 * checks and are all bf16 or all NVFP4 (q4). */
static void
msg_gate(gx_t *x, size_t xo, int32_t x_stride, size_t mo, const nn_layer_wt_t *L, int c0, int ng, size_t out) {
    const nn_wt_t *dn = &L->ctl_down[c0], *fg = &L->ctl_forget[c0], *gn = &L->ctl_gain[c0];
    const int64_t D = x->m->D;
    const uint32_t dd = L->ctl_stride[0], ds = L->ctl_sstride[0], fd = L->ctl_stride[1], fs = L->ctl_sstride[1];
    const NSUInteger down_tg = (NSUInteger)(x->m->rank / NN_MSG_DOWN_ROWS_PER_TG);
    const NSUInteger out_tg = (NSUInteger)(D / NN_MSG_OUT_ROWS_PER_TG);
    if (dn->fmt == NNQ_BF16) {
        const nn_msg_args a = {(int32_t)D,        (int32_t)x->m->rank, x_stride,
                               (int32_t)(dd / 2), (int32_t)(fd / 2),   x->m->eps};
        arg_a(x, xo, NN_MSG_BUF_X);
        arg_a(x, mo, NN_MSG_BUF_M);
        arg_w(x, dn, NN_MSG_BUF_DOWN);
        arg_a(x, x->ar->z, NN_MSG_BUF_Z);
        nn_set_bytes(x->e, &a, sizeof a, NN_MSG_BUF_ARGS);
        nn_dispatch(x->e, x->p->msg_down, down_tg, (NSUInteger)ng, 1, NN_MSG_DOWN_TG);
        arg_w(x, fg, NN_MSG_BUF_F);
        arg_w(x, gn, NN_MSG_BUF_GN);
        arg_a(x, out, NN_MSG_BUF_OUT);
        nn_dispatch(x->e, x->p->msg_out, out_tg, (NSUInteger)ng, 1, NN_MSG_TG);
        return;
    }
    nn_msgq_args a = {(int32_t)D, (int32_t)x->m->rank, x_stride, dd, ds, x->m->eps, {0}, {0}};
    for (int g = 0; g < ng; g++) a.f[g] = dn[g].factor;
    arg_a(x, xo, NN_MSGQ_BUF_X);
    arg_a(x, mo, NN_MSGQ_BUF_M);
    arg_w(x, dn, NN_MSGQ_BUF_W);
    nn_set_buf(x->e, dn->sbuf, dn->soff, NN_MSGQ_BUF_S);
    arg_a(x, x->ar->z, NN_MSGQ_BUF_Z);
    nn_set_bytes(x->e, &a, sizeof a, NN_MSGQ_BUF_ARGS);
    nn_dispatch(x->e, x->p->msg_down_q, down_tg, (NSUInteger)ng, 1, NN_MSG_DOWN_TG);
    a.w_stride = fd;
    a.s_stride = fs;
    for (int g = 0; g < ng; g++) {
        a.f[g] = fg[g].factor;
        a.f2[g] = gn[g].factor;
    }
    arg_w(x, fg, NN_MSGQ_BUF_W);
    nn_set_buf(x->e, fg->sbuf, fg->soff, NN_MSGQ_BUF_S);
    arg_w(x, gn, NN_MSGQ_BUF_W2);
    nn_set_buf(x->e, gn->sbuf, gn->soff, NN_MSGQ_BUF_S2);
    arg_a(x, out, NN_MSGQ_BUF_OUT);
    nn_set_bytes(x->e, &a, sizeof a, NN_MSGQ_BUF_ARGS);
    nn_dispatch(x->e, x->p->msg_out_q, out_tg, (NSUInteger)ng, 1, NN_MSG_TG);
}

/* The KV geometry attention_fused and attention_split share for visit v at token x->t. */
typedef struct {
    int32_t window, n; /* n: keys the token attends */
    int64_t rows;
    size_t kv, half; /* the visit's K half at kv, its V half at kv + half */
    float scale;
} attn_geo_t;

static attn_geo_t attn_geo(const gx_t *x, const nn_layer_wt_t *L, int v) {
    const nn_dims_t *m = x->m;
    attn_geo_t a = {.window = L->global ? 0 : (int32_t)m->W, .rows = nn_visit_kv_rows(m, v, x->c->ctx)};
    a.kv = x->c->kv_off[v];
    a.half = nn_kv_half_bytes_e((int32_t)m->G, (int32_t)m->d, a.rows, nn_visit_kv_esize(m, v));
    a.n = x->t - nn_attn_first_key(x->t, a.window) + 1;
    a.scale = (float)(1.0 / sqrt((double)m->d));
    return a;
}

/* A1-A8 in one attn_fused launch while the keys fit its threadgroup */
static void attention_fused(gx_t *x, const nn_layer_wt_t *L, int v, const attn_geo_t *g) {
    const nn_dims_t *m = x->m;
    const nn_arena_t *ar = x->ar;
    const nn_af_args a = {(int32_t)m->H,
                          (int32_t)m->G,
                          (int32_t)m->X,
                          x->t,
                          g->window,
                          (int32_t)g->rows,
                          (int32_t)nn_kv_row(x->t, g->window),
                          L->global,
                          m->th_qk,
                          m->th_rel,
                          m->alpha,
                          (float)m->n0,
                          m->eps,
                          g->scale};
    arg_a(x, ar->qg, NN_AF_BUF_QIN);
    arg_w(x, &L->q_scale, NN_AF_BUF_QSCALE);
    arg_w(x, &L->rel_scale, NN_AF_BUF_RSCALE);
    arg_w(x, &L->rel_proj, NN_AF_BUF_PROJ);
    arg_a(x, ar->k0, NN_AF_BUF_XK);
    arg_a(x, ar->v0, NN_AF_BUF_XV);
    arg_w(x, &L->k_conv, NN_AF_BUF_WK);
    arg_w(x, &L->v_conv, NN_AF_BUF_WV);
    arg_a(x, ar->dk, NN_AF_BUF_DK);
    arg_a(x, ar->dv, NN_AF_BUF_DV);
    nn_set_buf(x->e, x->c->conv, x->c->conv_off[v][NN_CONV_K], NN_AF_BUF_SK);
    nn_set_buf(x->e, x->c->conv, x->c->conv_off[v][NN_CONV_V], NN_AF_BUF_SV);
    nn_set_buf(x->e, x->c->kv, g->kv, NN_AF_BUF_K);
    nn_set_buf(x->e, x->c->kv, g->kv + g->half, NN_AF_BUF_V);
    arg_a(x, ar->o, NN_AF_BUF_OUT);
    nn_set_bytes(x->e, &a, sizeof a, NN_AF_BUF_ARGS);
    nn_dispatch(x->e, x->p->attn_fused[L->global], (NSUInteger)m->G, 1, 1, NN_AF_TG);
}

static void attention_coop(gx_t *x, const nn_layer_wt_t *L, int v, const attn_geo_t *g) {
    const nn_dims_t *m = x->m;
    const nn_arena_t *ar = x->ar;
    const int S = x->p->attn_coop_slices;
    const nn_afc_args a = {.af = {(int32_t)m->H,
                                  (int32_t)m->G,
                                  (int32_t)m->X,
                                  x->t,
                                  g->window,
                                  (int32_t)g->rows,
                                  (int32_t)nn_kv_row(x->t, g->window),
                                  L->global,
                                  m->th_qk,
                                  m->th_rel,
                                  m->alpha,
                                  (float)m->n0,
                                  m->eps,
                                  g->scale},
                           .nslices = S};
    size_t cstats, cpart, cdone;
    nn_attn_coop_layout((int32_t)m->H, (int32_t)m->d, S, &cstats, &cpart, &cdone);
    arg_a(x, ar->qg, NN_AF_BUF_QIN);
    arg_w(x, &L->q_scale, NN_AF_BUF_QSCALE);
    arg_w(x, &L->rel_scale, NN_AF_BUF_RSCALE);
    arg_w(x, &L->rel_proj, NN_AF_BUF_PROJ);
    arg_a(x, ar->k0, NN_AF_BUF_XK);
    arg_a(x, ar->v0, NN_AF_BUF_XV);
    arg_w(x, &L->k_conv, NN_AF_BUF_WK);
    arg_w(x, &L->v_conv, NN_AF_BUF_WV);
    nn_set_buf(x->e, x->c->conv, x->c->conv_off[v][NN_CONV_K], NN_AF_BUF_SK);
    nn_set_buf(x->e, x->c->conv, x->c->conv_off[v][NN_CONV_V], NN_AF_BUF_SV);
    nn_set_buf(x->e, x->c->kv, g->kv, NN_AF_BUF_K);
    nn_set_buf(x->e, x->c->kv, g->kv + g->half, NN_AF_BUF_V);
    arg_a(x, ar->o, NN_AF_BUF_OUT);
    nn_set_buf(x->e, x->A, ar->att_coop + cstats, NN_AF_BUF_COOP_STATS);
    nn_set_buf(x->e, x->A, ar->att_coop + cpart, NN_AF_BUF_COOP_PART);
    nn_set_buf(x->e, x->A, ar->att_coop + cdone, NN_AF_BUF_COOP_DONE);
    arg_a(x, ar->att_logits, NN_AF_BUF_COOP_LOGITS);
    nn_set_bytes(x->e, &a, sizeof a, NN_AF_BUF_ARGS);
    nn_dispatch(x->e, x->p->attn_coop[0], (NSUInteger)(S * m->G), 1, 1, NN_AF_TG);
    nn_dispatch(x->e, x->p->attn_coop[1], (NSUInteger)(S * m->G), 1, 1, NN_AF_TG);
}

/* A1-A8 in five launches for keys beyond attn_fused's threadgroup: qr_post, kv_post, then the
 * split-K attention */
static void attention_split(gx_t *x, const nn_layer_wt_t *L, int v, const attn_geo_t *g) {
    const nn_dims_t *m = x->m;
    const nn_arena_t *ar = x->ar;
    const size_t Dq = (size_t)(m->H * m->d);
    const size_t o_gate = ar->qg + Dq * 4, o_r = ar->qg + 2 * Dq * 4, o_sink = o_r + (size_t)(m->H * m->R) * 4;
    const nn_qr_args qa = {(int32_t)m->X, x->t, L->global, m->th_qk, m->th_rel, m->alpha, (float)m->n0};
    arg_a(x, ar->qg, NN_QR_BUF_QIN);
    arg_a(x, o_r, NN_QR_BUF_RIN);
    arg_w(x, &L->q_scale, NN_QR_BUF_QSCALE);
    arg_w(x, &L->rel_scale, NN_QR_BUF_RSCALE);
    arg_w(x, &L->rel_proj, NN_QR_BUF_PROJ);
    arg_a(x, ar->q, NN_QR_BUF_Q);
    arg_a(x, ar->lrel, NN_QR_BUF_LREL);
    nn_set_bytes(x->e, &qa, sizeof qa, NN_QR_BUF_ARGS);
    nn_dispatch(x->e, x->p->qr, (NSUInteger)m->H, 1, 1, NN_QR_TG);

    const nn_kv_args ka = {(int32_t)m->G, (int32_t)g->rows, (int32_t)nn_kv_row(x->t, g->window),
                           L->global,     m->th_qk,         m->eps};
    arg_a(x, ar->k0, NN_KV_BUF_XK);
    arg_a(x, ar->v0, NN_KV_BUF_XV);
    arg_w(x, &L->k_conv, NN_KV_BUF_WK);
    arg_w(x, &L->v_conv, NN_KV_BUF_WV);
    arg_a(x, ar->dk, NN_KV_BUF_DK);
    arg_a(x, ar->dv, NN_KV_BUF_DV);
    nn_set_buf(x->e, x->c->conv, x->c->conv_off[v][NN_CONV_K], NN_KV_BUF_SK);
    nn_set_buf(x->e, x->c->conv, x->c->conv_off[v][NN_CONV_V], NN_KV_BUF_SV);
    nn_set_buf(x->e, x->c->kv, g->kv, NN_KV_BUF_K);
    nn_set_buf(x->e, x->c->kv, g->kv + g->half, NN_KV_BUF_V);
    nn_set_bytes(x->e, &ka, sizeof ka, NN_KV_BUF_ARGS);
    nn_dispatch(x->e, x->p->kv, (NSUInteger)m->G, 2, 1, (NSUInteger)m->d);

    nn_attn_args aa = {(int32_t)m->H, (int32_t)m->X, x->t, g->window, (int32_t)g->rows, 0, 0, g->scale};
    nn_attn_split(g->n, &aa.chunk, &aa.nsplit);
    arg_a(x, ar->q, NN_ATTN_BUF_Q);
    nn_set_buf(x->e, x->c->kv, g->kv, NN_ATTN_BUF_K);
    nn_set_buf(x->e, x->c->kv, g->kv + g->half, NN_ATTN_BUF_V);
    arg_a(x, ar->lrel, NN_ATTN_BUF_LREL);
    arg_a(x, o_sink, NN_ATTN_BUF_SINK);
    arg_a(x, o_gate, NN_ATTN_BUF_GATE);
    arg_a(x, ar->att_logits, NN_ATTN_BUF_LOGITS);
    arg_a(x, ar->att_stats, NN_ATTN_BUF_STATS);
    arg_a(x, ar->att_part, NN_ATTN_BUF_PART);
    arg_a(x, ar->o, NN_ATTN_BUF_OUT);
    nn_set_bytes(x->e, &aa, sizeof aa, NN_ATTN_BUF_ARGS);
    nn_dispatch(x->e, x->p->qk, (NSUInteger)aa.nsplit, (NSUInteger)m->G, 1, NN_ATTN_TG);
    nn_dispatch(x->e, x->p->pv, (NSUInteger)aa.nsplit, (NSUInteger)m->G, 1, NN_ATTN_TG);
    nn_dispatch(x->e, x->p->out, (NSUInteger)m->H, 1, 1, (NSUInteger)m->d);
}

/* §3.3 A1-A8 and L5-L6 for visit v: the projections of u_q, u_k, u_v, attention, then wo with the
 * attention conv writing r to S[nb] (nb already advanced at a block boundary) */
static void attention(gx_t *x, const nn_layer_wt_t *L, int v, const size_t u[3], int bd) {
    const nn_arena_t *ar = x->ar;
    const seg_in_t in[5] = {{&L->uq, u[0], ar->qg},
                            {&L->wk, u[1], ar->k0},
                            {&L->wv, u[2], ar->v0},
                            {&L->k_dyn, u[1], ar->dk},
                            {&L->v_dyn, u[2], ar->dv}};
    PROF(x, NN_PG_PROJ);
    segs(x, in, L->global ? 5 : 3, 0);
    /* A1-A8 up to o = bf16(attn * sigmoid(gate)) at ar->o */
    const attn_geo_t g = attn_geo(x, L, v);
    PROF(x, g.n <= NN_AF_MAX_KEYS ? NN_PG_ATTN : NN_PG_ATTN_SPLIT);
    if (g.n <= NN_AF_MAX_KEYS) {
        if (!L->global && x->p->attn_coop_slices && g.n >= NN_AF_COOP_MIN_KEYS) attention_coop(x, L, v, &g);
        else attention_fused(x, L, v, &g);
    } else {
        attention_split(x, L, v, &g);
    }

    const seg_in_t wo = {&L->wo, ar->o, S(x, x->nb)};
    PROF(x, NN_PG_WO);
    arg_w(x, &L->attn_sconv, NN_SEG_BUF_CW);
    nn_set_buf(x->e, x->c->conv, x->c->conv_off[v][NN_CONV_ATTN], NN_SEG_BUF_CSTATE);
    arg_a(x, S(x, x->nb), NN_SEG_BUF_CBASE);
    segs(x, &wo, 1, bd ? 1 : 2);
}

/* §3.4 and L10-L11: router, then the selected experts; the ids stay in the route buffer on the
 * GPU. moe_w2_acc's epilogue runs the MLP conv and writes h_out = bf16(r + m') over r at S[nb]. */
static void moe(gx_t *x, const nn_layer_wt_t *L, int v) {
    const nn_dims_t *m = x->m;
    const nn_arena_t *ar = x->ar;
    const nn_router_args ra = x->p->route;
    PROF(x, NN_PG_ROUTER);
    arg_w(x, &L->router_w, NN_ROUTER_BUF_W);
    arg_w(x, &L->router_b, NN_ROUTER_BUF_BIAS);
    arg_a(x, ar->y, NN_ROUTER_BUF_Y);
    arg_a(x, ar->route, NN_ROUTER_BUF_ROUTE);
    nn_set_bytes(x->e, &ra, sizeof ra, NN_ROUTER_BUF_ARGS);
    nn_dispatch(x->e, x->p->router, nn_cdiv(m->E, NN_ROUTER_ROWS_PER_TG), 1, 1, NN_ROUTER_TG);

    const nn_moe_args ma = {(int32_t)m->D,  (int32_t)m->I, (int32_t)m->k, L->w13_stride,
                            L->w13_sstride, L->w2_stride,  L->w2_sstride};
    const int nv = L->xfmt == NN_QFMT_NVFP4;
    PROF(x, NN_PG_W13);
    nn_set_buf(x->e, L->w13.buf, L->w13.off, NN_MOE_BUF_W);
    nn_set_buf(x->e, L->w13.sbuf, L->w13.soff, NN_MOE_BUF_S);
    /* MXFP8 reads no factor; any buffer satisfies the binding */
    if (nv) arg_w(x, &L->factors, NN_MOE_BUF_FACTOR);
    else arg_a(x, ar->route, NN_MOE_BUF_FACTOR);
    arg_a(x, ar->route, NN_MOE_BUF_ROUTE);
    arg_a(x, ar->y, NN_MOE_BUF_X);
    arg_a(x, ar->act, NN_MOE_BUF_OUT);
    nn_set_bytes(x->e, &ma, sizeof ma, NN_MOE_BUF_ARGS);
    const int pr = x->p->route_prune;
    nn_dispatch(x->e, x->p->w13[L->xfmt], nn_cdiv(2 * m->I, pr ? NN_MOE_W13_PRUNE_ROWS_PER_TG : NN_MOE_W13_ROWS_PER_TG),
                (NSUInteger)m->k, 1, pr ? NN_MOE_PRUNE_TG : NN_MOE_TG);
#ifdef NN_PROFILE
    /* w2 reuses w13's other bindings, which a new encoder does not have */
    PROF(x, NN_PG_W2);
    arg_a(x, ar->route, NN_MOE_BUF_FACTOR);
    arg_a(x, ar->route, NN_MOE_BUF_ROUTE);
    nn_set_bytes(x->e, &ma, sizeof ma, NN_MOE_BUF_ARGS);
#endif
    nn_set_buf(x->e, L->w2.buf, L->w2.off, NN_MOE_BUF_W);
    nn_set_buf(x->e, L->w2.sbuf, L->w2.soff, NN_MOE_BUF_S);
    if (nv) nn_set_buf(x->e, L->factors.buf, L->factors.off + (uint64_t)m->E * 4, NN_MOE_BUF_FACTOR);
    arg_a(x, ar->act, NN_MOE_BUF_X);
    arg_a(x, S(x, x->nb), NN_MOE_BUF_OUT);
    arg_w(x, &L->mlp_sconv, NN_MOE_BUF_CW);
    nn_set_buf(x->e, x->c->conv, x->c->conv_off[v][NN_CONV_MLP], NN_MOE_BUF_CSTATE);
    arg_a(x, S(x, x->nb), NN_MOE_BUF_CBASE);
    nn_dispatch(x->e, x->p->w2[L->xfmt], nn_cdiv(m->D, NN_MOE_W2_ROWS_PER_TG), 1, 1, NN_MOE_W2_TG);
}

/* §3.2 L1-L11. j is the loop-layer index whose messages gate the inputs (passes 2 and 3), or -1. */
static void layer(gx_t *x, int l, int v, int j) {
    const nn_layer_wt_t *L = &x->w->layer[l];
    const nn_arena_t *ar = x->ar;
    const size_t row = (size_t)x->m->D * 4;
    const int nq = L->global ? 3 : 1;
    size_t u[3];
    for (int i = 0; i < 3; i++) u[i] = ar->u + (L->global ? (size_t)i * row : 0);
    const size_t mo = j >= 0 ? ar->msgs + (size_t)j * 4 * row : 0;
    PROF(x, NN_PG_ATTN_RES);
    if (l == 0) {
        rmsw(x, S(x, x->nb), &L->in_norm[0], ar->u, 1);
    } else if (j < 0) {
        attn_res(x, 0, x->nb + 1, L->attn_query.buf, L->attn_query.off, nq, ar->u, L->in_norm);
    } else {
        attn_res(x, 0, x->nb + 1, L->attn_query.buf, L->attn_query.off, nq, ar->xa, NULL);
        /* L2: controllers attn, k, v gate q, k, v (ambiguity 12); local inputs share one x */
        PROF(x, NN_PG_MSG);
        msg_gate(x, ar->xa, L->global ? (int32_t)x->m->D : 0, mo, L, 0, 3, ar->xg);
        PROF(x, NN_PG_ATTN_RES);
        if (L->global) {
            for (int i = 0; i < 3; i++) rmsw(x, ar->xg + (size_t)i * row, &L->in_norm[i], u[i], 1);
        } else {
            /* ambiguity 16: one attn_norm over three differently gated inputs */
            rmsw(x, ar->xg, &L->in_norm[0], ar->u, 3);
            for (int i = 0; i < 3; i++) u[i] = ar->u + (size_t)i * row;
        }
    }

    /* L6, ambiguity 14: at a block boundary h joins B and the residual restarts at a' */
    const int bd = l % NN_BLOCK == 0;
    if (bd) x->nb++;
    attention(x, L, v, u, bd);

    PROF(x, NN_PG_ATTN_RES);
    if (j < 0) {
        attn_res(x, 0, x->nb + 1, L->mlp_query.buf, L->mlp_query.off, 1, ar->y, &L->mlp_norm);
    } else {
        attn_res(x, 0, x->nb + 1, L->mlp_query.buf, L->mlp_query.off, 1, ar->x2, NULL);
        PROF(x, NN_PG_MSG);
        msg_gate(x, ar->x2, 0, mo + 3 * row, L, 3, 1, ar->x2g);
        PROF(x, NN_PG_ATTN_RES);
        rmsw(x, ar->x2g, &L->mlp_norm, ar->y, 1);
    }
    moe(x, L, v);
}

static void trace(gx_t *x, int v) {
    const size_t row = (size_t)x->m->D * 4;
    [x->e endEncoding];
    id<MTLBlitCommandEncoder> b = [x->cb blitCommandEncoder];
    [b copyFromBuffer:x->A sourceOffset:S(x, x->nb) toBuffer:x->c->trace_h destinationOffset:(size_t)v * row size:row];
    [b copyFromBuffer:x->A
             sourceOffset:x->ar->route
                 toBuffer:x->c->trace_route
        destinationOffset:(size_t)v * sizeof(nn_route)
                     size:sizeof(nn_route)];
    [b endEncoding];
    x->e = [x->cb computeCommandEncoder];
}

static void proxy_pick(gx_t *x, size_t slot) {
    const nn_arena_t *ar = x->ar;
    const nn_dims_t *m = x->m;
    const nn_wt_t *pw = &x->w->unembed_proxy;
    const int32_t K = x->p->unembed_proxy;

    nn_upx_args xa = {(int32_t)m->D, {0}};
    arg_a(x, ar->yf, NN_UPX_BUF_X);
    arg_a(x, ar->xh, NN_UPX_BUF_Y);
    nn_set_bytes(x->e, &xa, sizeof xa, NN_UPX_BUF_ARGS);
    nn_dispatch(x->e, x->p->upx, nn_cdiv(m->D, NN_UPX_TG), 1, 1, NN_UPX_TG);

    nn_uproxy_args pa = {(int32_t)m->Vu, (int32_t)m->D, {0}};
    nn_set_buf(x->e, pw->buf, pw->off, NN_UPROXY_BUF_CODES);
    nn_set_buf(x->e, pw->sbuf, pw->soff, NN_UPROXY_BUF_SCALES);
    arg_a(x, ar->xh, NN_UPROXY_BUF_X);
    arg_a(x, ar->proxy_logits, NN_UPROXY_BUF_Y);
    nn_set_bytes(x->e, &pa, sizeof pa, NN_UPROXY_BUF_ARGS);
    nn_dispatch(x->e, x->p->uproxy, nn_cdiv(m->Vu, NN_UPROXY_ROWS_PER_TG), 1, 1, NN_UPROXY_TG);

    const int32_t nslices = (int32_t)nn_cdiv(m->Vu, NN_UTOPK_TG * NN_UTOPK_LOCAL);
    nn_utopk_args ta = {(int32_t)m->Vu, K, nslices, 0};
    arg_a(x, ar->proxy_logits, NN_UTOPK_BUF_LOGITS);
    arg_a(x, ar->topk_vals, NN_UTOPK_BUF_VALS);
    arg_a(x, ar->topk_ids, NN_UTOPK_BUF_IDS);
    nn_set_bytes(x->e, &ta, sizeof ta, NN_UTOPK_BUF_ARGS);
    nn_dispatch(x->e, x->p->utopk, (NSUInteger)nslices, 1, 1, NN_UTOPK_TG);

    arg_a(x, ar->topk_vals, NN_UTOPK_BUF_VALS);
    arg_a(x, ar->topk_ids, NN_UTOPK_BUF_IDS);
    arg_a(x, ar->cand_vals, NN_UTOPK_BUF_OUTV);
    arg_a(x, ar->cand_ids, NN_UTOPK_BUF_OUTI);
    nn_set_bytes(x->e, &ta, sizeof ta, NN_UTOPK_BUF_ARGS);
    nn_dispatch(x->e, x->p->utopk_merge, 1, 1, 1, NN_UTOPK_TG);

    nn_urerank_args ra = {K, (int32_t)m->D, (int32_t)slot, 0, x->w->unembed.factor, m->softcap};
    arg_w(x, &x->w->unembed, NN_URERANK_BUF_W);
    nn_set_buf(x->e, x->w->unembed.sbuf, x->w->unembed.soff, NN_URERANK_BUF_S);
    arg_a(x, ar->yf, NN_URERANK_BUF_X);
    arg_a(x, ar->cand_ids, NN_URERANK_BUF_CIDS);
    arg_a(x, ar->cand_exact, NN_URERANK_BUF_EXACT);
    arg_a(x, ar->ids, NN_URERANK_BUF_RING);
    arg_a(x, ar->yfsnap + slot * (size_t)m->D * 4, NN_URERANK_BUF_SNAP);
    nn_set_bytes(x->e, &ra, sizeof ra, NN_URERANK_BUF_ARGS);
    nn_dispatch(x->e, x->p->urerank, 1, 1, 1, NN_GEMVQ_TG);
}

void nn_graph_encode(
    id<MTLCommandBuffer> cb, const nn_pipes_t *p, const nn_weights_t *w, nn_ctx_bufs_t *c, int32_t id, int flags) {
    gx_t x = {.cb = cb, .p = p, .w = w, .c = c, .m = &w->dm, .ar = &c->ar, .A = c->arena, .t = (int32_t)c->pos};
    const nn_arena_t *ar = &c->ar;
    const size_t slot = (size_t)(c->pos % 2), prev = 1 - slot;
    x.e = [cb computeCommandEncoder];

    /* T1 */
    const nn_embed_args ea = {(int32_t)w->dm.D, id < 0 ? 0 : id, w->embed.factor};
    PROF(&x, NN_PG_EMBED);
    arg_w(&x, &w->embed, NN_EMBED_BUF_W);
    nn_set_buf(x.e, w->embed.sbuf, w->embed.soff, NN_EMBED_BUF_S);
    arg_a(&x, ar->emb, NN_EMBED_BUF_OUT);
    nn_set_bytes(x.e, &ea, sizeof ea, NN_EMBED_BUF_ARGS);
    if (id < 0) arg_a(&x, ar->ids + prev * 4, NN_EMBED_BUF_ID);
    nn_dispatch(x.e, p->embed[w->embed.fmt == NNQ_NVFP4 ? NN_EMBED_NVFP4 : NN_EMBED_BF16][id < 0],
                nn_cdiv(w->dm.D, NN_EMBED_TG), 1, 1, NN_EMBED_TG);
    rmsw(&x, ar->emb, &w->embed_norm, S(&x, 0), 1);

    for (int v = 0; v < NN_VISITS; v++) {
        const int j = nn_visit_loop_index(v);
        if (j == 0) {
            /* T5: the 4 messages of every loop layer attend over S_prev = B[2:] ++ [h] = [P2, P3] of the
             * previous pass (ambiguity 13), computed before (h, B) restart from (h_pre, B_pre), which
             * still sit untouched in S[0..1] */
            PROF(&x, NN_PG_ATTN_RES);
            attn_res(&x, 2, x.nb - 1, w->msgq, 0, 4 * NN_LOOP_LAYERS, ar->msgs, NULL);
            x.nb = 1;
        }
        layer(&x, nn_visit_layer(v), v, j);
        if (c->trace) trace(&x, v);
    }

    if (flags & (NN_GRAPH_LOGITS | NN_GRAPH_PICK)) {
        /* T7, T8 */
        const size_t logits = ar->logits + slot * (size_t)w->dm.Vu * 4;
        PROF(&x, NN_PG_ATTN_RES);
        attn_res(&x, 0, x.nb + 1, w->out_query.buf, w->out_query.off, 1, ar->yf, &w->norm);
        PROF(&x, NN_PG_UNEMBED);
        const int use_proxy = (flags & NN_GRAPH_PICK) && !(flags & NN_GRAPH_LOGITS) && p->unembed_proxy &&
                              w->has_unembed_proxy && w->unembed.fmt == NNQ_NVFP4;
        if (use_proxy) {
            proxy_pick(&x, slot);
        } else {
            nn_gemv(x.e, p, &w->unembed, c->arena, ar->yf, logits, w->dm.softcap, 1);
            if (flags & NN_GRAPH_PICK) {
                const nn_argmax_args aa = {(int32_t)w->dm.Vu, (int32_t)slot};
                PROF(&x, NN_PG_ARGMAX);
                arg_a(&x, logits, NN_ARGMAX_BUF_LOGITS);
                arg_a(&x, ar->ids, NN_ARGMAX_BUF_RING);
                arg_a(&x, ar->amax, NN_ARGMAX_BUF_PART);
                nn_set_bytes(x.e, &aa, sizeof aa, NN_ARGMAX_BUF_ARGS);
                nn_dispatch(x.e, p->argmax, NN_ARGMAX_TGS, 1, 1, NN_ARGMAX_TG);
            }
        }
    }
    [x.e endEncoding];
    c->pos++;
}

void nn_graph_encode_unembed(
    id<MTLCommandBuffer> cb, const nn_pipes_t *p, const nn_weights_t *w, nn_ctx_bufs_t *c, int slot) {
    const size_t row = (size_t)w->dm.D * 4;
    const size_t src = c->ar.yfsnap + (size_t)slot * row;
    const size_t dst = c->ar.logits + (size_t)slot * (size_t)w->dm.Vu * 4;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    nn_gemv(e, p, &w->unembed, c->arena, src, dst, w->dm.softcap, 1);
    [e endEncoding];
}
