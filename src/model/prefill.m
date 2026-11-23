#include "model/prefill.h"

#include <math.h>
#include <stddef.h>

#include "gpu/abi.h"
#include "gpu/kv_layout.h"
#include "nomnom/nomnom.h"

static size_t take(size_t *top, size_t n) {
    const size_t at = *top;
    *top = (at + n + 255) / 256 * 256;
    return at;
}

/* columns of the fused u_q projection: [q (H d) | gate (H d) | r (H R) | sink (H)] */
static size_t nq_cols(const nn_dims_t *m) { return (size_t)(2 * m->H * m->d + m->H * m->R + m->H); }

nn_pf_layout_t nn_pf_layout(const nn_dims_t *m, int T) {
    const size_t t = (size_t)T, D = (size_t)m->D, Dq = (size_t)(m->H * m->d), Dkv = (size_t)(m->G * m->d);
    const size_t tk = t * (size_t)m->k;
    nn_pf_layout_t a = {0};
    size_t top = 0;
    a.S = take(&top, NN_ATTN_RES_MAX_SRC * t * D * 4);
    a.sprev = take(&top, 2 * t * D * 4);
    a.msgs = take(&top, 4 * t * D * 4);
    a.xa = take(&top, 3 * t * D * 4);
    a.xg = take(&top, 3 * t * D * 4);
    a.u = take(&top, 3 * t * D * 4);
    a.qg = take(&top, t * nq_cols(m) * 4);
    a.k0 = take(&top, t * Dkv * 4);
    a.v0 = take(&top, t * Dkv * 4);
    a.dk = take(&top, t * (size_t)m->G * 4 * 4);
    a.dv = take(&top, t * (size_t)m->G * 4 * 4);
    a.q = take(&top, t * Dq * 4);
    a.r = take(&top, t * (size_t)(m->H * m->R) * 4);
    a.kc = take(&top, t * Dkv * 2);
    a.vc = take(&top, t * Dkv * 2);
    a.o = take(&top, t * Dq * 4);
    a.umsg = take(&top, 3 * t * 2 * D * 4);
    a.z = take(&top, 3 * t * (size_t)m->rank * 4);
    a.fz = take(&top, 3 * t * D * 4);
    a.gz = take(&top, 3 * t * D * 4);
    a.zr = take(&top, t * (size_t)m->E * 4);
    a.rids = take(&top, tk * 4);
    a.rw = take(&top, tk * 4);
    a.hdr = take(&top, sizeof(nn_moe_group_hdr));
    a.off = take(&top, (size_t)(m->E + 1) * 4);
    a.list = take(&top, tk * 4);
    a.tiles = take(&top, (size_t)nn_moe_max_tiles(T, (int32_t)m->k, (int32_t)m->E) * 16);
    a.act = take(&top, tk * (size_t)m->I * 2);
    a.dout = take(&top, tk * D * 2);
    a.total = top;
    return a;
}

/* One chunk's encoding state; one serial compute encoder orders every dispatch after the previous. */
typedef struct {
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> e;
    const nn_pipes_t *p;
    const nn_pf_pipes_t *pp;
    const nn_weights_t *w;
    nn_ctx_bufs_t *c;
    const nn_dims_t *m;
    nn_pf_layout_t L;
    id<MTLBuffer> X;
    int T, nb; /* |B|; h lives at S[nb] */
    int32_t t0;
} px_t;

static NSUInteger cdiv(int64_t a, int64_t b) { return (NSUInteger)((a + b - 1) / b); }

/* bytes of one [T, D] slot */
static size_t slot(const px_t *x) { return (size_t)x->T * (size_t)x->m->D * 4; }
static size_t S(const px_t *x, int i) { return x->L.S + (size_t)i * slot(x); }

static void sbuf(px_t *x, id<MTLBuffer> b, NSUInteger off, NSUInteger i) { [x->e setBuffer:b offset:off atIndex:i]; }
static void sx(px_t *x, size_t off, NSUInteger i) { sbuf(x, x->X, off, i); }
static void sw(px_t *x, const nn_wt_t *t, NSUInteger i) { sbuf(x, t->buf, t->off, i); }
static void sbytes(px_t *x, const void *p, NSUInteger n, NSUInteger i) { [x->e setBytes:p length:n atIndex:i]; }

static void run(px_t *x, id<MTLComputePipelineState> ps, NSUInteger gx, NSUInteger gy, NSUInteger gz, NSUInteger tg) {
    [x->e setComputePipelineState:ps];
    [x->e dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

static int fmt_index(int fmt) { return fmt == NNQ_BF16 ? 0 : fmt == NNQ_NVFP4 ? 1 : 2; }

/* Y[t] = epilogue(t's X row . W rows) for n tokens; batch problems at the given strides */
typedef struct {
    const nn_wt_t *t;
    id<MTLBuffer> xb, yb;
    size_t xo, yo;
    int n, ldx, ldy, round, cap;
    int batch, x_bs, y_bs;
    uint32_t w_bs, s_bs;
    float factor[NN_GEMM_MAX_BATCH];
} gemm_in_t;

static void gemm_run(px_t *x, const gemm_in_t *g) {
    const nn_wt_t *t = g->t;
    nn_gemm_args a = {g->n,    (int32_t)t->rows, (int32_t)t->cols, 0, g->ldx, g->ldy, g->x_bs, g->y_bs,
                      g->w_bs, g->s_bs,          x->m->softcap,    0, {0}};
    const int batch = g->batch ? g->batch : 1;
    for (int b = 0; b < NN_GEMM_MAX_BATCH; b++) a.factor[b] = g->batch ? g->factor[b] : t->factor;
    sw(x, t, NN_GEMM_BUF_W);
    sbuf(x, t->sbuf, t->soff, NN_GEMM_BUF_S);
    sbuf(x, g->xb, g->xo, NN_GEMM_BUF_X);
    sbuf(x, g->yb, g->yo, NN_GEMM_BUF_Y);
    sbytes(x, &a, sizeof a, NN_GEMM_BUF_ARGS);
    run(x, x->pp->gemm[fmt_index(t->fmt)][g->round][g->cap], cdiv(g->n, NN_GEMM_BM), cdiv(t->rows, NN_GEMM_BN),
        (NSUInteger)batch, NN_GEMM_TG);
}

/* bf16-rounded projection of the chunk: scratch [T, cols] at xo -> scratch [T, rows] at yo */
static void proj(px_t *x, const nn_wt_t *t, size_t xo, size_t yo) {
    const gemm_in_t g = {.t = t,
                         .xb = x->X,
                         .yb = x->X,
                         .xo = xo,
                         .yo = yo,
                         .n = x->T,
                         .ldx = (int)t->cols,
                         .ldy = (int)t->rows,
                         .round = 1};
    gemm_run(x, &g);
}

/* n rows of D in the buffer at xo, one shared gamma */
static void rmsw(px_t *x, id<MTLBuffer> xb, size_t xo, const nn_wt_t *gamma, id<MTLBuffer> ob, size_t oo, int n) {
    const nn_rmsw_args a = {(int32_t)x->m->D, 0, x->m->eps};
    sbuf(x, xb, xo, NN_RMSW_BUF_X);
    sw(x, gamma, NN_RMSW_BUF_GAMMA);
    sbuf(x, ob, oo, NN_RMSW_BUF_OUT);
    sbytes(x, &a, sizeof a, NN_RMSW_BUF_ARGS);
    run(x, x->p->rmsw, (NSUInteger)n, 1, 1, NN_RMSW_TG);
}

/* P6 for n tokens over the sources at so (source stride ss bytes, token stride D); query j's
 * outputs at out + j * T D */
static void
attn_res(px_t *x, size_t so, int nsrc, size_t ss, id<MTLBuffer> qb, uint64_t qo, int nq, size_t out, int n) {
    /* ambiguity 25: the class-default eps, not rms_norm_eps */
    const nn_attn_res_t_args a = {(int32_t)x->m->D, nsrc, (int32_t)(ss / 4), (int32_t)(slot(x) / 4), 1e-6f};
    sx(x, so, NN_ATTN_RES_BUF_SRC);
    sbuf(x, qb, qo, NN_ATTN_RES_BUF_Q);
    sx(x, out, NN_ATTN_RES_BUF_OUT);
    sbytes(x, &a, sizeof a, NN_ATTN_RES_BUF_ARGS);
    run(x, x->pp->attn_res, (NSUInteger)nq, (NSUInteger)n, 1, NN_ATTN_RES_TG);
}

/* attn_res over B ++ [h] of every token of the chunk */
static void attn_res_bh(px_t *x, id<MTLBuffer> qb, uint64_t qo, int nq, size_t out) {
    attn_res(x, S(x, 0), x->nb + 1, slot(x), qb, qo, nq, out, x->T);
}

/* P9 for controllers c0 .. c0 + ng - 1 of L over the chunk: gate g reads x at xo + g x_gs (bytes;
 * 0 shares x) and the message at mo + g T D, writes out + g T D */
static void msg_gate(px_t *x, size_t xo, size_t x_gs, size_t mo, const nn_layer_wt_t *L, int c0, int ng, size_t out) {
    const int T = x->T;
    const int32_t D = (int32_t)x->m->D, R = (int32_t)x->m->rank, td = (int32_t)(slot(x) / 4);
    const nn_msgt_args ma = {D, T, (int32_t)(x_gs / 4), D, td, D, td, D, x->m->eps};
    sx(x, xo, NN_MSGT_BUF_X);
    sx(x, mo, NN_MSGT_BUF_M);
    sx(x, x->L.umsg, NN_MSGT_BUF_U);
    sbytes(x, &ma, sizeof ma, NN_MSGT_BUF_ARGS);
    run(x, x->pp->msg_norm, (NSUInteger)T, (NSUInteger)ng, 1, NN_MSG_TG);

    gemm_in_t g = {.t = &L->ctl_down[c0],
                   .xb = x->X,
                   .yb = x->X,
                   .xo = x->L.umsg,
                   .yo = x->L.z,
                   .n = T,
                   .ldx = 2 * D,
                   .ldy = R,
                   .round = 1,
                   .batch = ng,
                   .x_bs = T * 2 * D,
                   .y_bs = T * R,
                   .w_bs = L->ctl_stride[0],
                   .s_bs = L->ctl_sstride[0]};
    for (int i = 0; i < ng; i++) g.factor[i] = L->ctl_down[c0 + i].factor;
    gemm_run(x, &g);
    for (int k = 0; k < 2; k++) {
        const nn_wt_t *t = k ? &L->ctl_gain[c0] : &L->ctl_forget[c0];
        g = (gemm_in_t){.t = t,
                        .xb = x->X,
                        .yb = x->X,
                        .xo = x->L.z,
                        .yo = k ? x->L.gz : x->L.fz,
                        .n = T,
                        .ldx = R,
                        .ldy = D,
                        .batch = ng,
                        .x_bs = T * R,
                        .y_bs = td,
                        .w_bs = L->ctl_stride[1],
                        .s_bs = L->ctl_sstride[1]};
        for (int i = 0; i < ng; i++) g.factor[i] = t[i].factor;
        gemm_run(x, &g);
    }
    sx(x, xo, NN_MSGT_BUF_X);
    sx(x, mo, NN_MSGT_BUF_M);
    sx(x, x->L.fz, NN_MSGT_BUF_FZ);
    sx(x, x->L.gz, NN_MSGT_BUF_GZ);
    sx(x, out, NN_MSGT_BUF_OUT);
    sbytes(x, &ma, sizeof ma, NN_MSGT_BUF_ARGS);
    run(x, x->pp->msg_mix, cdiv(D / 4, NN_MSG_TG), (NSUInteger)T, (NSUInteger)ng, NN_MSG_TG);
}

/* sconv_res_T: conv input at xo, state of visit v slot s, out = [base +] SConv over S[nb] */
static void sconv(px_t *x, size_t xo, const nn_wt_t *wt, int v, int s, int has_base, int round) {
    const nn_sconvt_args a = {(int32_t)x->m->D, has_base, round, x->T, (int32_t)x->m->D};
    sx(x, xo, NN_SCONV_BUF_X);
    sw(x, wt, NN_SCONV_BUF_W);
    sbuf(x, x->c->conv, x->c->conv_off[v][s], NN_SCONV_BUF_STATE);
    sx(x, S(x, x->nb), NN_SCONV_BUF_BASE);
    sx(x, S(x, x->nb), NN_SCONV_BUF_OUT);
    sbytes(x, &a, sizeof a, NN_SCONV_BUF_ARGS);
    run(x, x->pp->sconv, cdiv(x->m->D, NN_SCONV_TG), cdiv(x->T, NN_SCONVT_TOK), 1, NN_SCONV_TG);
}

/* §3.3 A1-A8 and L5-L6 for visit v over the chunk; r goes to S[nb] (nb already advanced at a block
 * boundary). The chunk's keys and values are staged in kc / vc and committed to the cache last. */
static void attention(px_t *x, const nn_layer_wt_t *L, int v, const size_t u[3], int bd) {
    const nn_dims_t *m = x->m;
    const nn_pf_layout_t *P = &x->L;
    const int T = x->T;
    const int32_t H = (int32_t)m->H, G = (int32_t)m->G, d = (int32_t)m->d, R = (int32_t)m->R;
    const int32_t Dq = H * d, Nq = (int32_t)nq_cols(m);
    proj(x, &L->uq, u[0], P->qg);
    proj(x, &L->wk, u[1], P->k0);
    proj(x, &L->wv, u[2], P->v0);
    if (L->global) {
        proj(x, &L->k_dyn, u[1], P->dk);
        proj(x, &L->v_dyn, u[2], P->dv);
    }

    const nn_qrt_args qa = {d,  R,  (int32_t)m->X, T,        x->t0,     L->global, Nq,
                            Nq, Dq, H * R,         m->th_qk, m->th_rel, m->alpha,  (float)m->n0};
    sx(x, P->qg, NN_QR_BUF_QIN);
    sx(x, P->qg + (size_t)(2 * Dq) * 4, NN_QR_BUF_RIN);
    sw(x, &L->q_scale, NN_QR_BUF_QSCALE);
    sw(x, &L->rel_scale, NN_QR_BUF_RSCALE);
    sx(x, P->q, NN_QRT_BUF_Q);
    sx(x, P->r, NN_QRT_BUF_R);
    sbytes(x, &qa, sizeof qa, NN_QRT_BUF_ARGS);
    run(x, x->pp->qr, (NSUInteger)H, (NSUInteger)T, 1, (NSUInteger)d);

    const nn_kvt_args ka = {G, d, T, T, L->global, G * d, G * 4, m->th_qk, m->eps};
    sx(x, P->k0, NN_KV_BUF_XK);
    sx(x, P->v0, NN_KV_BUF_XV);
    sw(x, &L->k_conv, NN_KV_BUF_WK);
    sw(x, &L->v_conv, NN_KV_BUF_WV);
    sx(x, P->dk, NN_KV_BUF_DK);
    sx(x, P->dv, NN_KV_BUF_DV);
    sbuf(x, x->c->conv, x->c->conv_off[v][NN_CONV_K], NN_KV_BUF_SK);
    sbuf(x, x->c->conv, x->c->conv_off[v][NN_CONV_V], NN_KV_BUF_SV);
    sx(x, P->kc, NN_KV_BUF_K);
    sx(x, P->vc, NN_KV_BUF_V);
    sbytes(x, &ka, sizeof ka, NN_KV_BUF_ARGS);
    run(x, x->pp->kv, (NSUInteger)G, 2, cdiv(T, NN_KVT_TOK), (NSUInteger)d);

    const int32_t window = L->global ? 0 : (int32_t)m->W, rows = (int32_t)nn_visit_kv_rows(m, v, x->c->ctx);
    const size_t kv = x->c->kv_off[v], half = nn_kv_half_bytes(G, d, rows);
    const nn_apf_args aa = {
        H, d, R, (int32_t)m->X, T, x->t0, window, rows, T, Dq, H * R, Nq, Nq, Dq, (float)(1.0 / sqrt((double)d))};
    sx(x, P->q, NN_APF_BUF_Q);
    sx(x, P->r, NN_APF_BUF_R);
    sw(x, &L->rel_proj, NN_APF_BUF_PROJ);
    sx(x, P->qg + (size_t)(2 * Dq + H * R) * 4, NN_APF_BUF_SINK);
    sx(x, P->qg + (size_t)Dq * 4, NN_APF_BUF_GATE);
    sbuf(x, x->c->kv, kv, NN_APF_BUF_K);
    sbuf(x, x->c->kv, kv + half, NN_APF_BUF_V);
    sx(x, P->kc, NN_APF_BUF_KC);
    sx(x, P->vc, NN_APF_BUF_VC);
    sx(x, P->o, NN_APF_BUF_OUT);
    sbytes(x, &aa, sizeof aa, NN_APF_BUF_ARGS);
    run(x, x->pp->attn, cdiv(T, NN_APF_QB), (NSUInteger)G, 1, NN_APF_TG);

    const nn_kvc_args ca = {G, d, T, x->t0, window, rows, T};
    sx(x, P->kc, NN_KVC_BUF_KC);
    sx(x, P->vc, NN_KVC_BUF_VC);
    sbuf(x, x->c->kv, kv, NN_KVC_BUF_K);
    sbuf(x, x->c->kv, kv + half, NN_KVC_BUF_V);
    sbytes(x, &ca, sizeof ca, NN_KVC_BUF_ARGS);
    run(x, x->pp->commit, cdiv((int64_t)(T < rows ? T : rows) * d / 8, NN_KVC_TG), (NSUInteger)G, 2, NN_KVC_TG);

    /* L5-L6: a = wo o (bf16), r = [h +] SConv(a); a takes xa slot 0, dead since the projections */
    proj(x, &L->wo, P->o, P->xa);
    sconv(x, P->xa, &L->attn_sconv, v, NN_CONV_ATTN, !bd, 0);
}

/* §3.4 and L9-L11 over the chunk from y at yo: router logits, selection, the tokens grouped per
 * expert, the two expert GEMMs, the weighted sum m, then h_out = bf16(r + SConv(m)) over S[nb] */
static void moe(px_t *x, const nn_layer_wt_t *L, int v, size_t yo) {
    const nn_dims_t *m = x->m;
    const nn_pf_layout_t *P = &x->L;
    const int T = x->T;
    const int32_t E = (int32_t)m->E, k = (int32_t)m->k;
    const gemm_in_t rg = {
        .t = &L->router_w, .xb = x->X, .yb = x->X, .xo = yo, .yo = P->zr, .n = T, .ldx = (int)m->D, .ldy = E};
    gemm_run(x, &rg);

    const nn_route_t_args ra = {T, E, k, E, m->route_scale};
    sx(x, P->zr, NN_ROUTET_BUF_Z);
    sw(x, &L->router_b, NN_ROUTET_BUF_BIAS);
    sx(x, P->rids, NN_ROUTET_BUF_IDS);
    sx(x, P->rw, NN_ROUTET_BUF_W);
    sbytes(x, &ra, sizeof ra, NN_ROUTET_BUF_ARGS);
    run(x, x->pp->route, (NSUInteger)T, 1, 1, NN_ROUTER_TG);

    const int32_t ncol13 = (int32_t)cdiv(2 * m->I, NN_MOET_BN), ncol2 = (int32_t)cdiv(m->D, NN_MOET_BN);
    const nn_moe_group_args ga = {T, k, E, ncol13, ncol2};
    sx(x, P->rids, NN_MGRP_BUF_IDS);
    sx(x, P->hdr, NN_MGRP_BUF_HDR);
    sx(x, P->off, NN_MGRP_BUF_OFF);
    sx(x, P->list, NN_MGRP_BUF_LIST);
    sx(x, P->tiles, NN_MGRP_BUF_TILES);
    sbytes(x, &ga, sizeof ga, NN_MGRP_BUF_ARGS);
    run(x, x->pp->group, 1, 1, 1, NN_MGRP_TG);

    const nn_moe_t_args ma = {T,         (int32_t)m->D, (int32_t)m->I, k,         (int32_t)m->D, (int32_t)m->D,
                              L->stride, L->w13_off,    L->w13_soff,   L->w2_off, L->w2_soff,    0};
    const int nv = L->xfmt == NN_QFMT_NVFP4;
    sbuf(x, L->xbuf, L->xoff, NN_MOET_BUF_W);
    /* MXFP8 reads no factor; any buffer satisfies the binding */
    if (nv) sw(x, &L->factors, NN_MOET_BUF_FACTOR);
    else sx(x, P->rw, NN_MOET_BUF_FACTOR);
    sx(x, P->list, NN_MOET_BUF_LIST);
    sx(x, P->tiles, NN_MOET_BUF_TILES);
    sx(x, P->hdr, NN_MOET_BUF_HDR);
    sx(x, yo, NN_MOET_BUF_X);
    sx(x, P->act, NN_MOET_BUF_OUT);
    sbytes(x, &ma, sizeof ma, NN_MOET_BUF_ARGS);
    [x->e setComputePipelineState:x->pp->w13[L->xfmt]];
    [x->e dispatchThreadgroupsWithIndirectBuffer:x->X
                            indirectBufferOffset:P->hdr + offsetof(nn_moe_group_hdr, grid13)
                           threadsPerThreadgroup:MTLSizeMake(NN_MOET_TG, 1, 1)];
    if (nv) sbuf(x, L->factors.buf, L->factors.off + (uint64_t)E * 4, NN_MOET_BUF_FACTOR);
    sx(x, P->act, NN_MOET_BUF_X);
    sx(x, P->dout, NN_MOET_BUF_OUT);
    [x->e setComputePipelineState:x->pp->w2[L->xfmt]];
    [x->e dispatchThreadgroupsWithIndirectBuffer:x->X
                            indirectBufferOffset:P->hdr + offsetof(nn_moe_group_hdr, grid2)
                           threadsPerThreadgroup:MTLSizeMake(NN_MOET_TG, 1, 1)];

    /* m takes xa slot 2: xa is dead once the MLP input is normed */
    const size_t mo = P->xa + 2 * slot(x);
    sx(x, P->dout, NN_MOET_BUF_X);
    sx(x, P->rw, NN_MOET_BUF_RW);
    sx(x, mo, NN_MOET_BUF_OUT);
    run(x, x->pp->sum, cdiv(m->D / 4, NN_MOE_SUM_TG), (NSUInteger)T, 1, NN_MOE_SUM_TG);
    sconv(x, mo, &L->mlp_sconv, v, NN_CONV_MLP, 1, 1);
}

/* §3.2 L1-L11 for visit v over the chunk; j is the loop-layer index whose messages gate the inputs
 * (passes 2 and 3), or -1 */
static void layer(px_t *x, int l, int v, int j) {
    const nn_layer_wt_t *L = &x->w->layer[l];
    const nn_pf_layout_t *P = &x->L;
    const size_t sl = slot(x);
    const int nq = L->global ? 3 : 1;
    size_t u[3];
    for (int i = 0; i < 3; i++) u[i] = P->u + (L->global ? (size_t)i * sl : 0);
    if (l == 0) {
        rmsw(x, x->X, S(x, x->nb), &L->in_norm[0], x->X, P->u, x->T);
    } else {
        attn_res_bh(x, L->attn_query.buf, L->attn_query.off, nq, P->xa);
        size_t xin = P->xa;
        if (j >= 0) {
            /* L2: controllers attn, k, v gate q, k, v (ambiguity 12); local inputs share one x */
            msg_gate(x, P->xa, L->global ? sl : 0, P->msgs, L, 0, 3, P->xg);
            xin = P->xg;
        }
        if (L->global || j < 0) {
            for (int i = 0; i < nq; i++) rmsw(x, x->X, xin + (size_t)i * sl, &L->in_norm[i], x->X, u[i], x->T);
        } else {
            /* ambiguity 16: one attn_norm over three differently gated inputs */
            rmsw(x, x->X, xin, &L->in_norm[0], x->X, P->u, 3 * x->T);
            for (int i = 0; i < 3; i++) u[i] = P->u + (size_t)i * sl;
        }
    }

    /* L6, ambiguity 14: at a block boundary h joins B and the residual restarts at a' */
    const int bd = l % NN_BLOCK == 0;
    if (bd) x->nb++;
    attention(x, L, v, u, bd);

    /* x2 takes xa slot 1 and the MLP input y u slot 0, both dead by now */
    const size_t x2 = P->xa + sl;
    attn_res_bh(x, L->mlp_query.buf, L->mlp_query.off, 1, x2);
    size_t xin = x2;
    if (j >= 0) {
        msg_gate(x, x2, 0, P->msgs + 3 * sl, L, 3, 1, P->xg);
        xin = P->xg;
    }
    rmsw(x, x->X, xin, &L->mlp_norm, x->X, P->u, x->T);
    moe(x, L, v, P->u);
}

static void blit(px_t *x, id<MTLBuffer> src, size_t so, id<MTLBuffer> dst, size_t dof, size_t n) {
    [x->e endEncoding];
    id<MTLBlitCommandEncoder> b = [x->cb blitCommandEncoder];
    [b copyFromBuffer:src sourceOffset:so toBuffer:dst destinationOffset:dof size:n];
    [b endEncoding];
    x->e = [x->cb computeCommandEncoder];
}

static void trace(px_t *x, int v) {
    const size_t row = (size_t)x->m->D * 4, krow = (size_t)x->m->k * 4,
                 at = (size_t)v * (size_t)x->c->ctx + (size_t)x->t0;
    blit(x, x->X, S(x, x->nb), x->c->trace_ph, at * row, slot(x));
    blit(x, x->X, x->L.rids, x->c->trace_pr, at * krow, (size_t)x->T * krow);
}

/* y = bf16(W x) softcapped, the decode unembedding of one token */
static void gemv_cap(px_t *x, const nn_wt_t *t, id<MTLBuffer> b, size_t xo, size_t yo) {
    sbuf(x, b, xo, t->fmt == NNQ_BF16 ? NN_GEMV_BUF_X : NN_GEMVQ_BUF_X);
    sbuf(x, b, yo, t->fmt == NNQ_BF16 ? NN_GEMV_BUF_Y : NN_GEMVQ_BUF_Y);
    sw(x, t, t->fmt == NNQ_BF16 ? NN_GEMV_BUF_W : NN_GEMVQ_BUF_W);
    if (t->fmt == NNQ_BF16) {
        const nn_gemv_args a = {(int32_t)t->rows, (int32_t)t->cols, 0, x->m->softcap};
        sbytes(x, &a, sizeof a, NN_GEMV_BUF_ARGS);
        run(x, x->p->gemv[0][1], cdiv(t->rows, NN_GEMV_ROWS_PER_TG), 1, 1, NN_GEMV_TG);
        return;
    }
    const nn_gemvq_args a = {(int32_t)t->rows, (int32_t)t->cols, 0, x->m->softcap, t->factor};
    sbuf(x, t->sbuf, t->soff, NN_GEMVQ_BUF_S);
    sbytes(x, &a, sizeof a, NN_GEMVQ_BUF_ARGS);
    run(x, x->p->gemv[fmt_index(t->fmt)][1], cdiv(t->rows, NN_GEMVQ_ROWS_PER_TG), 1, 1, NN_GEMVQ_TG);
}

void nn_pf_encode(id<MTLCommandBuffer> cb,
                  const nn_pipes_t *p,
                  const nn_weights_t *w,
                  nn_ctx_bufs_t *c,
                  id<MTLBuffer> scratch,
                  const int32_t *ids,
                  int T,
                  int flags) {
    px_t x = {.cb = cb,
              .p = p,
              .pp = &p->pf,
              .w = w,
              .c = c,
              .m = &w->dm,
              .L = nn_pf_layout(&w->dm, T),
              .X = scratch,
              .T = T,
              .t0 = (int32_t)c->pos};
    const nn_pf_layout_t *P = &x.L;
    x.e = [cb computeCommandEncoder];

    /* T1 */
    const nn_embed_t_args ea = {(int32_t)w->dm.D, w->embed.factor};
    sw(&x, &w->embed, NN_EMBEDT_BUF_W);
    sbuf(&x, w->embed.sbuf, w->embed.soff, NN_EMBEDT_BUF_S);
    sx(&x, P->xa, NN_EMBEDT_BUF_OUT);
    sbytes(&x, ids, (NSUInteger)T * 4, NN_EMBEDT_BUF_IDS);
    sbytes(&x, &ea, sizeof ea, NN_EMBEDT_BUF_ARGS);
    run(&x, x.pp->embed[w->embed.fmt == NNQ_NVFP4 ? NN_EMBED_NVFP4 : NN_EMBED_BF16], cdiv(w->dm.D, NN_EMBED_TG),
        (NSUInteger)T, 1, NN_EMBED_TG);
    rmsw(&x, scratch, P->xa, &w->embed_norm, scratch, S(&x, 0), T);

    for (int v = 0; v < NN_VISITS; v++) {
        int j = -1;
        if (v >= NN_LOOP_END && v < NN_VISITS - (NN_LAYERS - NN_LOOP_END)) {
            j = (v - NN_LOOP_END) % NN_LOOP_LAYERS;
            if (j == 0) {
                /* T5: S_prev = B[2:] ++ [h] = [P2, P3] of the previous pass (ambiguity 13) is kept aside,
                 * since the pass overwrites S[2..3]; (h, B) restart from (h_pre, B_pre) in S[0..1].
                 * Each loop layer's 4 messages are computed from it just before that layer, so the
                 * chunk never holds all 48 messages of a pass. */
                blit(&x, scratch, S(&x, 2), scratch, P->sprev, (size_t)(x.nb - 1) * slot(&x));
                x.nb = 1;
            }
            attn_res(&x, P->sprev, 2, slot(&x), w->msgq, (uint64_t)(4 * j) * (uint64_t)w->dm.D * 4, 4, P->msgs, T);
        }
        layer(&x, nn_visit_layer(v), v, j);
        if (c->trace) trace(&x, v);
    }

    if (flags & NN_PF_ROWS) {
        /* T7 for every token: yf rows in u slot 0 for nn_pf_encode_rows */
        attn_res_bh(&x, w->out_query.buf, w->out_query.off, 1, P->xa);
        rmsw(&x, scratch, P->xa, &w->norm, scratch, P->u, T);
    } else if (flags & NN_PF_LOGITS) {
        /* T7, T8 for the last token, into the arena as a decode step leaves them */
        const nn_arena_t *ar = &c->ar;
        const size_t lg = ar->logits + (size_t)((c->pos + T - 1) % 2) * (size_t)w->dm.Vu * 4;
        attn_res(&x, S(&x, 0) + (size_t)(T - 1) * (size_t)w->dm.D * 4, x.nb + 1, slot(&x), w->out_query.buf,
                 w->out_query.off, 1, P->xa, 1);
        rmsw(&x, scratch, P->xa, &w->norm, c->arena, ar->yf, 1);
        gemv_cap(&x, &w->unembed, c->arena, ar->yf, lg);
    }
    [x.e endEncoding];
    c->pos += T;
}

void nn_pf_encode_rows(id<MTLCommandBuffer> cb,
                       const nn_pipes_t *p,
                       const nn_weights_t *w,
                       id<MTLBuffer> scratch,
                       int T,
                       int r0,
                       int n,
                       id<MTLBuffer> out) {
    px_t x = {.cb = cb, .p = p, .pp = &p->pf, .w = w, .m = &w->dm, .L = nn_pf_layout(&w->dm, T), .X = scratch, .T = T};
    x.e = [cb computeCommandEncoder];
    const gemm_in_t g = {.t = &w->unembed,
                         .xb = scratch,
                         .yb = out,
                         .xo = x.L.u + (size_t)r0 * (size_t)w->dm.D * 4,
                         .n = n,
                         .ldx = (int)w->dm.D,
                         .ldy = (int)w->dm.Vu,
                         .round = 1,
                         .cap = 1};
    gemm_run(&x, &g);
    [x.e endEncoding];
}
