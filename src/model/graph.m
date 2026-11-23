#include "model/graph.h"

#include <math.h>
#include <stdio.h>

#include "gpu/abi.h"
#include "gpu/kv_layout.h"
#include "nomnom/nomnom.h"

int nn_pipes_init(nn_pipes_t *p, nn_gpu_t *g, char *err, size_t errlen) {
    static const char *const gemv_fn[3] = {"gemv_bf16", "gemv_nvfp4", "gemv_mxfp8"};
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
        nn_fc_t fe[1] = {{NN_FC_EMBED_FMT, 0, f}};
        PIPE(p->embed[f], "embed_gather", fe, 1);
        nn_fc_t fq[1] = {{NN_FC_QFMT, 0, f}};
        PIPE(p->w13[f], "moe_w13_act", fq, 1);
        PIPE(p->w2[f], "moe_w2_acc", fq, 1);
    }
    PIPE(p->rmsw, "rmsnorm_w", NULL, 0);
    PIPE(p->attn_res, "attn_res", NULL, 0);
    PIPE(p->msg_down, "msg_gate_down", NULL, 0);
    PIPE(p->msg_out, "msg_gate_out", NULL, 0);
    PIPE(p->msg_down_q, "msg_gate_down_q", NULL, 0);
    PIPE(p->msg_out_q, "msg_gate_out_q", NULL, 0);
    PIPE(p->qr, "qr_post", NULL, 0);
    PIPE(p->kv, "kv_post", NULL, 0);
    PIPE(p->qk, "attn_dec_qk", NULL, 0);
    PIPE(p->pv, "attn_dec_pv", NULL, 0);
    PIPE(p->out, "attn_dec_out", NULL, 0);
    PIPE(p->sconv, "sconv_res", NULL, 0);
    PIPE(p->router, "router", NULL, 0);
#undef PIPE
    if (bad) {
        snprintf(err, errlen, "Metal kernel %s is missing or failed to build", bad);
        nn_pipes_free(p);
        return NN_E_GPU;
    }
    return NN_OK;
}

void nn_pipes_free(nn_pipes_t *p) {
    for (int f = 0; f < 3; f++) p->gemv[f][0] = p->gemv[f][1] = nil;
    for (int f = 0; f < 2; f++) p->embed[f] = p->w13[f] = p->w2[f] = nil;
    p->rmsw = p->attn_res = p->msg_down = p->msg_out = p->msg_down_q = p->msg_out_q = p->qr = p->kv = nil;
    p->qk = p->pv = p->out = p->sconv = p->router = nil;
}

/* One token's encoding state. Every dispatch goes to one serial compute encoder, so each sees the
 * previous one's writes without explicit barriers; correctness first, the overlap a concurrent
 * encoder could win is left on the table. */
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

static size_t S(const gx_t *x, int i) { return x->ar->S + (size_t)i * (size_t)x->m->D * 4; }

static void arg_a(gx_t *x, size_t off, NSUInteger i) { [x->e setBuffer:x->A offset:off atIndex:i]; }

static void arg_w(gx_t *x, const nn_wt_t *t, NSUInteger i) { [x->e setBuffer:t->buf offset:t->off atIndex:i]; }

static void run(gx_t *x, id<MTLComputePipelineState> ps, NSUInteger gx, NSUInteger gy, NSUInteger tg) {
    [x->e setComputePipelineState:ps];
    [x->e dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

static NSUInteger cdiv(int64_t a, int64_t b) { return (NSUInteger)((a + b - 1) / b); }

/* y = bf16(W x), softcapped when cap */
static void gemv(gx_t *x, const nn_wt_t *t, size_t xo, size_t yo, int cap) {
    arg_a(x, xo, t->fmt == NNQ_BF16 ? NN_GEMV_BUF_X : NN_GEMVQ_BUF_X);
    arg_a(x, yo, t->fmt == NNQ_BF16 ? NN_GEMV_BUF_Y : NN_GEMVQ_BUF_Y);
    if (t->fmt == NNQ_BF16) {
        const nn_gemv_args a = {(int32_t)t->rows, (int32_t)t->cols, 0, x->m->softcap};
        arg_w(x, t, NN_GEMV_BUF_W);
        [x->e setBytes:&a length:sizeof a atIndex:NN_GEMV_BUF_ARGS];
        run(x, x->p->gemv[0][cap], cdiv(t->rows, NN_GEMV_ROWS_PER_TG), 1, NN_GEMV_TG);
        return;
    }
    const nn_gemvq_args a = {(int32_t)t->rows, (int32_t)t->cols, 0, x->m->softcap, t->factor};
    arg_w(x, t, NN_GEMVQ_BUF_W);
    [x->e setBuffer:t->sbuf offset:t->soff atIndex:NN_GEMVQ_BUF_S];
    [x->e setBytes:&a length:sizeof a atIndex:NN_GEMVQ_BUF_ARGS];
    run(x, x->p->gemv[t->fmt == NNQ_NVFP4 ? 1 : 2][cap], cdiv(t->rows, NN_GEMVQ_ROWS_PER_TG), 1, NN_GEMVQ_TG);
}

/* n rows of D at xo, one shared gamma */
static void rmsw(gx_t *x, size_t xo, const nn_wt_t *gamma, size_t out, int n) {
    const nn_rmsw_args a = {(int32_t)x->m->D, n, 0, x->m->eps};
    arg_a(x, xo, NN_RMSW_BUF_X);
    arg_w(x, gamma, NN_RMSW_BUF_GAMMA);
    arg_a(x, out, NN_RMSW_BUF_OUT);
    [x->e setBytes:&a length:sizeof a atIndex:NN_RMSW_BUF_ARGS];
    run(x, x->p->rmsw, (NSUInteger)n, 1, NN_RMSW_TG);
}

/* P6 over the n sources at S[first..first+n) */
static void attn_res(gx_t *x, int first, int n, id<MTLBuffer> qb, uint64_t qo, int nq, size_t out) {
    /* ambiguity 25: the class-default eps, not rms_norm_eps */
    const nn_attn_res_args a = {(int32_t)x->m->D, n, nq, 1e-6f};
    arg_a(x, S(x, first), NN_ATTN_RES_BUF_SRC);
    [x->e setBuffer:qb offset:qo atIndex:NN_ATTN_RES_BUF_Q];
    arg_a(x, out, NN_ATTN_RES_BUF_OUT);
    [x->e setBytes:&a length:sizeof a atIndex:NN_ATTN_RES_BUF_ARGS];
    run(x, x->p->attn_res, (NSUInteger)nq, 1, NN_ATTN_RES_TG);
}

/* byte strides between controllers t[0..ng) when they sit at fixed strides in one buffer (codes and
 * scales separately), as the converter lays them out */
static int ctl_stride(const nn_wt_t *t, int ng, int64_t *dd, int64_t *ds) {
    *dd = *ds = 0;
    if (ng == 1) return 1;
    *dd = (int64_t)t[1].off - (int64_t)t[0].off;
    *ds = (int64_t)t[1].soff - (int64_t)t[0].soff;
    if (*dd <= 0 || *ds <= 0 || *dd > INT32_MAX || *ds > INT32_MAX) return 0;
    for (int g = 1; g < ng; g++)
        if (t[g].buf != t[0].buf || t[g].sbuf != t[0].sbuf || t[g].off != t[0].off + (uint64_t)(g * *dd) ||
            t[g].soff != t[0].soff + (uint64_t)(g * *ds))
            return 0;
    return 1;
}

/* P9 for controllers c0..c0+ng-1 of L: gate g reads x + g * x_stride (elements) and the message at
 * mo + g * D, writes out + g * D. One launch pair when the controllers sit at fixed strides,
 * otherwise one pair per gate. The controllers of a layer are all bf16 or all NVFP4 (q4). */
static void msg_gate(gx_t *x, size_t xo, int32_t x_stride, size_t mo, const nn_layer_wt_t *L, int c0, int ng,
                     size_t out) {
    const nn_wt_t *dn = &L->ctl_down[c0], *fg = &L->ctl_forget[c0], *gn = &L->ctl_gain[c0];
    const int64_t D = x->m->D;
    int64_t dd, ds, fd, fs, gd, gs;
    const int regular = ctl_stride(dn, ng, &dd, &ds) && ctl_stride(fg, ng, &fd, &fs) && ctl_stride(gn, ng, &gd, &gs) &&
                        fd == gd && fs == gs;
    if (!regular) {
        for (int g = 0; g < ng; g++)
            msg_gate(x, xo + (size_t)(g * x_stride) * 4, 0, mo + (size_t)(g * D) * 4, L, c0 + g, 1,
                     out + (size_t)(g * D) * 4);
        return;
    }
    const NSUInteger down_tg = (NSUInteger)(x->m->rank / NN_MSG_DOWN_ROWS_PER_TG);
    const NSUInteger out_tg = (NSUInteger)(D / NN_MSG_OUT_ROWS_PER_TG);
    if (dn->fmt == NNQ_BF16) {
        const nn_msg_args a = {(int32_t)D,        (int32_t)x->m->rank, x_stride,
                               (int32_t)(dd / 2), (int32_t)(fd / 2),   x->m->eps};
        arg_a(x, xo, NN_MSG_BUF_X);
        arg_a(x, mo, NN_MSG_BUF_M);
        arg_w(x, dn, NN_MSG_BUF_DOWN);
        arg_a(x, x->ar->z, NN_MSG_BUF_Z);
        [x->e setBytes:&a length:sizeof a atIndex:NN_MSG_BUF_ARGS];
        run(x, x->p->msg_down, down_tg, (NSUInteger)ng, NN_MSG_TG);
        arg_w(x, fg, NN_MSG_BUF_F);
        arg_w(x, gn, NN_MSG_BUF_GN);
        arg_a(x, out, NN_MSG_BUF_OUT);
        run(x, x->p->msg_out, out_tg, (NSUInteger)ng, NN_MSG_TG);
        return;
    }
    nn_msgq_args a = {(int32_t)D, (int32_t)x->m->rank, x_stride, (uint32_t)dd, (uint32_t)ds, x->m->eps, {0}, {0}};
    for (int g = 0; g < ng; g++) a.f[g] = dn[g].factor;
    arg_a(x, xo, NN_MSGQ_BUF_X);
    arg_a(x, mo, NN_MSGQ_BUF_M);
    arg_w(x, dn, NN_MSGQ_BUF_W);
    [x->e setBuffer:dn->sbuf offset:dn->soff atIndex:NN_MSGQ_BUF_S];
    arg_a(x, x->ar->z, NN_MSGQ_BUF_Z);
    [x->e setBytes:&a length:sizeof a atIndex:NN_MSGQ_BUF_ARGS];
    run(x, x->p->msg_down_q, down_tg, (NSUInteger)ng, NN_MSG_TG);
    a.w_stride = (uint32_t)fd;
    a.s_stride = (uint32_t)fs;
    for (int g = 0; g < ng; g++) {
        a.f[g] = fg[g].factor;
        a.f2[g] = gn[g].factor;
    }
    arg_w(x, fg, NN_MSGQ_BUF_W);
    [x->e setBuffer:fg->sbuf offset:fg->soff atIndex:NN_MSGQ_BUF_S];
    arg_w(x, gn, NN_MSGQ_BUF_W2);
    [x->e setBuffer:gn->sbuf offset:gn->soff atIndex:NN_MSGQ_BUF_S2];
    arg_a(x, out, NN_MSGQ_BUF_OUT);
    [x->e setBytes:&a length:sizeof a atIndex:NN_MSGQ_BUF_ARGS];
    run(x, x->p->msg_out_q, out_tg, (NSUInteger)ng, NN_MSG_TG);
}

/* P7 with the residual: out = [base +] SConv(x), bf16-rounded when round */
static void sconv(gx_t *x, size_t xo, const nn_wt_t *w, uint64_t state, int has_base, size_t base, size_t out,
                  int round) {
    const nn_sconv_args a = {(int32_t)x->m->D, has_base, round};
    arg_a(x, xo, NN_SCONV_BUF_X);
    arg_w(x, w, NN_SCONV_BUF_W);
    [x->e setBuffer:x->c->conv offset:state atIndex:NN_SCONV_BUF_STATE];
    arg_a(x, base, NN_SCONV_BUF_BASE);
    arg_a(x, out, NN_SCONV_BUF_OUT);
    [x->e setBytes:&a length:sizeof a atIndex:NN_SCONV_BUF_ARGS];
    run(x, x->p->sconv, cdiv(x->m->D, NN_SCONV_TG), 1, NN_SCONV_TG);
}

/* §3.3 A1-A8 for visit v: a = wo . (o * sigmoid(gate)) at ar->a */
static void attention(gx_t *x, const nn_layer_wt_t *L, int v, size_t uq, size_t uk, size_t uv) {
    const nn_dims_t *m = x->m;
    const nn_arena_t *ar = x->ar;
    const size_t Dq = (size_t)(m->H * m->d);
    const size_t o_gate = ar->qg + Dq * 4, o_r = ar->qg + 2 * Dq * 4, o_sink = o_r + (size_t)(m->H * m->R) * 4;
    gemv(x, &L->uq, uq, ar->qg, 0);
    gemv(x, &L->wk, uk, ar->k0, 0);
    gemv(x, &L->wv, uv, ar->v0, 0);
    if (L->global) {
        gemv(x, &L->k_dyn, uk, ar->dk, 0);
        gemv(x, &L->v_dyn, uv, ar->dv, 0);
    }

    const nn_qr_args qa = {(int32_t)m->H, (int32_t)m->d, (int32_t)m->R, (int32_t)m->X, x->t,
                           L->global,     m->th_qk,      m->th_rel,     m->alpha,      (float)m->n0};
    arg_a(x, ar->qg, NN_QR_BUF_QIN);
    arg_a(x, o_r, NN_QR_BUF_RIN);
    arg_w(x, &L->q_scale, NN_QR_BUF_QSCALE);
    arg_w(x, &L->rel_scale, NN_QR_BUF_RSCALE);
    arg_w(x, &L->rel_proj, NN_QR_BUF_PROJ);
    arg_a(x, ar->q, NN_QR_BUF_Q);
    arg_a(x, ar->lrel, NN_QR_BUF_LREL);
    [x->e setBytes:&qa length:sizeof qa atIndex:NN_QR_BUF_ARGS];
    run(x, x->p->qr, (NSUInteger)m->H, 1, NN_QR_TG);

    const int32_t window = L->global ? 0 : (int32_t)m->W;
    const int64_t rows = nn_kv_rows(window, x->c->ctx);
    const size_t kv = x->c->kv_off[v], half = nn_kv_half_bytes((int32_t)m->G, (int32_t)m->d, rows);
    const nn_kv_args ka = {(int32_t)m->G, (int32_t)m->d, (int32_t)rows, (int32_t)nn_kv_row(x->t, window),
                           L->global,     m->th_qk,      m->eps};
    arg_a(x, ar->k0, NN_KV_BUF_XK);
    arg_a(x, ar->v0, NN_KV_BUF_XV);
    arg_w(x, &L->k_conv, NN_KV_BUF_WK);
    arg_w(x, &L->v_conv, NN_KV_BUF_WV);
    arg_a(x, ar->dk, NN_KV_BUF_DK);
    arg_a(x, ar->dv, NN_KV_BUF_DV);
    [x->e setBuffer:x->c->conv offset:x->c->conv_off[v][NN_CONV_K] atIndex:NN_KV_BUF_SK];
    [x->e setBuffer:x->c->conv offset:x->c->conv_off[v][NN_CONV_V] atIndex:NN_KV_BUF_SV];
    [x->e setBuffer:x->c->kv offset:kv atIndex:NN_KV_BUF_K];
    [x->e setBuffer:x->c->kv offset:kv + half atIndex:NN_KV_BUF_V];
    [x->e setBytes:&ka length:sizeof ka atIndex:NN_KV_BUF_ARGS];
    run(x, x->p->kv, (NSUInteger)m->G, 2, (NSUInteger)m->d);

    nn_attn_args aa = {(int32_t)m->H,
                       (int32_t)m->G,
                       (int32_t)m->d,
                       (int32_t)m->X,
                       x->t,
                       window,
                       (int32_t)rows,
                       0,
                       0,
                       (float)(1.0 / sqrt((double)m->d))};
    nn_attn_split(x->t - nn_attn_first_key(x->t, window) + 1, &aa.chunk, &aa.nsplit);
    arg_a(x, ar->q, NN_ATTN_BUF_Q);
    [x->e setBuffer:x->c->kv offset:kv atIndex:NN_ATTN_BUF_K];
    [x->e setBuffer:x->c->kv offset:kv + half atIndex:NN_ATTN_BUF_V];
    arg_a(x, ar->lrel, NN_ATTN_BUF_LREL);
    arg_a(x, o_sink, NN_ATTN_BUF_SINK);
    arg_a(x, o_gate, NN_ATTN_BUF_GATE);
    arg_a(x, ar->att_logits, NN_ATTN_BUF_LOGITS);
    arg_a(x, ar->att_stats, NN_ATTN_BUF_STATS);
    arg_a(x, ar->att_part, NN_ATTN_BUF_PART);
    arg_a(x, ar->o, NN_ATTN_BUF_OUT);
    [x->e setBytes:&aa length:sizeof aa atIndex:NN_ATTN_BUF_ARGS];
    run(x, x->p->qk, (NSUInteger)aa.nsplit, (NSUInteger)m->G, NN_ATTN_TG);
    run(x, x->p->pv, (NSUInteger)aa.nsplit, (NSUInteger)m->G, NN_ATTN_TG);
    run(x, x->p->out, (NSUInteger)m->H, 1, (NSUInteger)m->d);

    gemv(x, &L->wo, ar->o, ar->a, 0);
}

/* §3.4: router, then the selected experts; the ids stay in the route buffer on the GPU */
static void moe(gx_t *x, const nn_layer_wt_t *L) {
    const nn_dims_t *m = x->m;
    const nn_arena_t *ar = x->ar;
    const nn_router_args ra = {(int32_t)m->E, (int32_t)m->D, (int32_t)m->k, m->route_scale};
    arg_w(x, &L->router_w, NN_ROUTER_BUF_W);
    arg_w(x, &L->router_b, NN_ROUTER_BUF_BIAS);
    arg_a(x, ar->y, NN_ROUTER_BUF_Y);
    arg_a(x, ar->route, NN_ROUTER_BUF_ROUTE);
    [x->e setBytes:&ra length:sizeof ra atIndex:NN_ROUTER_BUF_ARGS];
    run(x, x->p->router, cdiv(m->E, NN_ROUTER_ROWS_PER_TG), 1, NN_ROUTER_TG);

    const nn_moe_args ma = {(int32_t)m->D, (int32_t)m->I, (int32_t)m->k, L->stride,
                            L->w13_off,    L->w13_soff,   L->w2_off,     L->w2_soff};
    const int nv = L->xfmt == NN_QFMT_NVFP4;
    [x->e setBuffer:L->xbuf offset:L->xoff atIndex:NN_MOE_BUF_W];
    /* MXFP8 reads no factor; any buffer satisfies the binding */
    if (nv) arg_w(x, &L->factors, NN_MOE_BUF_FACTOR);
    else arg_a(x, ar->route, NN_MOE_BUF_FACTOR);
    arg_a(x, ar->route, NN_MOE_BUF_ROUTE);
    arg_a(x, ar->y, NN_MOE_BUF_X);
    arg_a(x, ar->act, NN_MOE_BUF_OUT);
    [x->e setBytes:&ma length:sizeof ma atIndex:NN_MOE_BUF_ARGS];
    run(x, x->p->w13[L->xfmt], cdiv(2 * m->I, NN_MOE_W13_ROWS_PER_TG), (NSUInteger)m->k, NN_MOE_TG);
    if (nv) [x->e setBuffer:L->factors.buf offset:L->factors.off + (uint64_t)m->E * 4 atIndex:NN_MOE_BUF_FACTOR];
    arg_a(x, ar->act, NN_MOE_BUF_X);
    arg_a(x, ar->m, NN_MOE_BUF_OUT);
    run(x, x->p->w2[L->xfmt], cdiv(m->D, NN_MOE_W2_ROWS_PER_TG), 1, NN_MOE_TG);
}

/* §3.2 L1-L11. j is the loop-layer index whose messages gate the inputs (passes 2 and 3), or -1. */
static void layer(gx_t *x, int l, int v, int j) {
    const nn_layer_wt_t *L = &x->w->layer[l];
    const nn_arena_t *ar = x->ar;
    const size_t row = (size_t)x->m->D * 4;
    size_t xi[3], u[3];
    if (l == 0) {
        xi[0] = xi[1] = xi[2] = S(x, x->nb);
    } else {
        attn_res(x, 0, x->nb + 1, L->attn_query.buf, L->attn_query.off, L->global ? 3 : 1, ar->xa);
        for (int i = 0; i < 3; i++) xi[i] = ar->xa + (L->global ? (size_t)i * row : 0);
    }
    const size_t mo = j >= 0 ? ar->msgs + (size_t)j * 4 * row : 0;
    if (j >= 0) {
        /* L2: controllers attn, k, v gate q, k, v (ambiguity 12); local inputs share one x */
        msg_gate(x, xi[0], L->global ? (int32_t)x->m->D : 0, mo, L, 0, 3, ar->xg);
        for (int i = 0; i < 3; i++) xi[i] = ar->xg + (size_t)i * row;
    }
    if (L->global) {
        for (int i = 0; i < 3; i++) rmsw(x, xi[i], &L->in_norm[i], u[i] = ar->u + (size_t)i * row, 1);
    } else if (j >= 0) {
        /* ambiguity 16: one attn_norm over three differently gated inputs */
        rmsw(x, xi[0], &L->in_norm[0], ar->u, 3);
        for (int i = 0; i < 3; i++) u[i] = ar->u + (size_t)i * row;
    } else {
        rmsw(x, xi[0], &L->in_norm[0], ar->u, 1);
        u[0] = u[1] = u[2] = ar->u;
    }
    attention(x, L, v, u[0], u[1], u[2]);

    /* L6, ambiguity 14: at a block boundary h joins B and the residual restarts at a' */
    const int bd = l % NN_BLOCK == 0;
    if (bd) x->nb++;
    sconv(x, ar->a, &L->attn_sconv, x->c->conv_off[v][NN_CONV_ATTN], !bd, S(x, x->nb), S(x, x->nb), 0);

    attn_res(x, 0, x->nb + 1, L->mlp_query.buf, L->mlp_query.off, 1, ar->x2);
    size_t x2 = ar->x2;
    if (j >= 0) {
        msg_gate(x, ar->x2, 0, mo + 3 * row, L, 3, 1, ar->x2g);
        x2 = ar->x2g;
    }
    rmsw(x, x2, &L->mlp_norm, ar->y, 1);
    moe(x, L);
    sconv(x, ar->m, &L->mlp_sconv, x->c->conv_off[v][NN_CONV_MLP], 1, S(x, x->nb), S(x, x->nb), 1);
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

void nn_graph_encode(id<MTLCommandBuffer> cb, const nn_pipes_t *p, const nn_weights_t *w, nn_ctx_bufs_t *c, int32_t id,
                     int want_logits) {
    gx_t x = {.cb = cb, .p = p, .w = w, .c = c, .m = &w->dm, .ar = &c->ar, .A = c->arena, .t = (int32_t)c->pos};
    const nn_arena_t *ar = &c->ar;
    x.e = [cb computeCommandEncoder];

    /* T1 */
    const nn_embed_args ea = {(int32_t)w->dm.D, id, w->embed.factor};
    arg_w(&x, &w->embed, NN_EMBED_BUF_W);
    [x.e setBuffer:w->embed.sbuf offset:w->embed.soff atIndex:NN_EMBED_BUF_S];
    arg_a(&x, ar->emb, NN_EMBED_BUF_OUT);
    [x.e setBytes:&ea length:sizeof ea atIndex:NN_EMBED_BUF_ARGS];
    run(&x, p->embed[w->embed.fmt == NNQ_NVFP4 ? NN_EMBED_NVFP4 : NN_EMBED_BF16], cdiv(w->dm.D, NN_EMBED_TG), 1,
        NN_EMBED_TG);
    rmsw(&x, ar->emb, &w->embed_norm, S(&x, 0), 1);

    for (int v = 0; v < NN_VISITS; v++) {
        int j = -1;
        if (v >= NN_LOOP_END && v < NN_VISITS - (NN_LAYERS - NN_LOOP_END)) {
            j = (v - NN_LOOP_END) % NN_LOOP_LAYERS;
            if (j == 0) {
                /* T5: the 4 messages of every loop layer attend over S_prev = B[2:] ++ [h] = [P2, P3] of
                 * the previous pass (ambiguity 13), computed before (h, B) restart from (h_pre, B_pre),
                 * which still sit untouched in S[0..1] */
                attn_res(&x, 2, x.nb - 1, w->msgq, 0, 4 * NN_LOOP_LAYERS, ar->msgs);
                x.nb = 1;
            }
        }
        layer(&x, nn_visit_layer(v), v, j);
        if (c->trace) trace(&x, v);
    }

    if (want_logits) {
        /* T7, T8 */
        attn_res(&x, 0, x.nb + 1, w->out_query.buf, w->out_query.off, 1, ar->xf);
        rmsw(&x, ar->xf, &w->norm, ar->yf, 1);
        gemv(&x, &w->unembed, ar->yf, ar->logits, 1);
    }
    [x.e endEncoding];
    c->pos++;
}
