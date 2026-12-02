#include "model/rows.h"

#include <math.h>
#include <stddef.h>
#include <stdio.h>

#include "gpu/kv_layout.h"
#include "model/enc.h"
#include "model/prof.h"
#include "model/xhop.h"
#include "nomnom/nomnom.h"

/* columns of the fused u_q projection: [q (H d) | gate (H d) | r (H R) | sink (H)] */
static size_t nq_cols(const nn_dims_t *m) { return (size_t)(2 * m->H * m->d + m->H * m->R + m->H); }

nn_rows_layout_t nn_rows_layout(const nn_dims_t *m, int R, int64_t ctx_rows) {
    const size_t r = (size_t)R, D = (size_t)m->D, Dq = (size_t)(m->H * m->d), Dkv = (size_t)(m->G * m->d);
    const size_t rk = r * (size_t)m->k, pr = (r + 1) / 2;
    nn_rows_layout_t a = {0};
    size_t top = 0;
    a.amax = nn_take(&top, NN_ROWS_MAX * sizeof(nn_argmax_part));
    a.S = nn_take(&top, NN_ATTN_RES_MAX_SRC * r * D * 4);
    a.msgs = nn_take(&top, 4 * NN_LOOP_LAYERS * r * D * 4);
    a.xa = nn_take(&top, 3 * r * D * 4);
    a.xg = nn_take(&top, 3 * r * D * 4);
    a.u = nn_take(&top, 3 * r * D * 4);
    a.up = nn_take(&top, 3 * pr * D * 4);
    a.qg = nn_take(&top, r * nq_cols(m) * 4);
    a.k0 = nn_take(&top, r * Dkv * 4);
    a.v0 = nn_take(&top, r * Dkv * 4);
    a.dk = nn_take(&top, r * (size_t)m->G * 4 * 4);
    a.dv = nn_take(&top, r * (size_t)m->G * 4 * 4);
    a.kst = nn_take(&top, 2 * r * Dkv * 2);
    a.q = nn_take(&top, r * Dq * 4);
    a.lrel = nn_take(&top, r * (size_t)m->H * (size_t)m->X * 4);
    a.att_logits = nn_take(&top, r * (size_t)m->H * (size_t)ctx_rows * 2);
    a.att_stats = nn_take(&top, r * nn_attn_stats_bytes((int32_t)m->H));
    a.att_part = nn_take(&top, r * nn_attn_part_bytes((int32_t)m->H, (int32_t)m->d));
    a.o = nn_take(&top, r * Dq * 4);
    a.op = nn_take(&top, pr * Dq * 4);
    a.x2 = nn_take(&top, r * D * 4);
    a.x2g = nn_take(&top, r * D * 4);
    a.y = nn_take(&top, r * D * 4);
    a.z = nn_take(&top, r * 4 * (size_t)m->rank * 4);
    a.zr = nn_take(&top, r * (size_t)m->E * 4);
    a.rids = nn_take(&top, rk * 4);
    a.rw = nn_take(&top, rk * 4);
    a.hdr = nn_take(&top, sizeof(nn_moer_hdr));
    a.list = nn_take(&top, rk * 4);
    a.tiles = nn_take(&top, (size_t)NN_MOE_CLASSES * NN_ROUTER_MAX_E * 16);
    a.act = nn_take(&top, rk * (size_t)m->I * 4);
    a.dout = nn_take(&top, rk * D * 4);
    a.yb = nn_take(&top, r * D * 2);
    a.yf = nn_take(&top, r * D * 4);
    a.yfp = nn_take(&top, pr * D * 4);
    a.logits = nn_take(&top, r * (size_t)m->Vu * 4);
    a.pick = nn_take(&top, r * 4);
    a.total = top;
    return a;
}

static size_t rb_conv_slot_bytes(const nn_dims_t *m, int slot) {
    const size_t C = slot < 2 ? (size_t)(m->G * m->d) : (size_t)m->D;
    return (size_t)NN_ROWS_MAX * C * 2;
}

static size_t rb_base(const nn_dims_t *m, nn_rollback_layout_t *a) {
    size_t top = 0;
    for (int v = 0; v < NN_VISITS; v++)
        for (int s = 0; s < 4; s++) (void)nn_take(&top, rb_conv_slot_bytes(m, s));
    const size_t state = nn_take(&top, nn_conv_bytes(m));
    const size_t logits = nn_take(&top, (size_t)m->Vu * 4);
    const size_t ring = top;
    const size_t bytes = (size_t)NN_ROWS_MAX * 2 * (size_t)(m->G * m->d) * 2;
    for (int v = 0; v < NN_VISITS; v++)
        if (!nn_layer_global(nn_visit_layer(v))) (void)nn_take(&top, bytes);
    if (a) *a = (nn_rollback_layout_t){state, logits, ring, top};
    return top;
}

nn_rollback_layout_t nn_rollback_layout(const nn_dims_t *m, int runs) {
    nn_rollback_layout_t a;
    size_t top = rb_base(m, &a);
    for (int slot = 1; slot < runs; slot++) {
        (void)nn_take(&top, nn_conv_bytes(m));
        (void)nn_take(&top, (size_t)m->Vu * 4);
    }
    a.total = top;
    return a;
}

size_t nn_rollback_state_off(const nn_dims_t *m, int slot) {
    nn_rollback_layout_t a;
    size_t top = rb_base(m, &a);
    if (!slot) return a.state;
    for (int q = 1; q < NN_RB_MAX; q++) {
        const size_t at = nn_take(&top, nn_conv_bytes(m));
        if (q == slot) return at;
        (void)nn_take(&top, (size_t)m->Vu * 4);
    }
    return 0;
}

size_t nn_rollback_logits_off(const nn_dims_t *m, int slot) {
    nn_rollback_layout_t a;
    size_t top = rb_base(m, &a);
    if (!slot) return a.logits;
    for (int q = 1; q < NN_RB_MAX; q++) {
        (void)nn_take(&top, nn_conv_bytes(m));
        const size_t at = nn_take(&top, (size_t)m->Vu * 4);
        if (q == slot) return at;
    }
    return 0;
}

size_t nn_rollback_conv_off(const nn_dims_t *m, int v, int slot) {
    size_t top = 0;
    for (int vv = 0; vv < NN_VISITS; vv++)
        for (int ss = 0; ss < 4; ss++) {
            const size_t at = nn_take(&top, rb_conv_slot_bytes(m, ss));
            if (vv == v && ss == slot) return at;
        }
    return 0;
}

size_t nn_rollback_ring_off(const nn_dims_t *m, int v) {
    size_t top = nn_rollback_layout(m, 1).ring;
    const size_t bytes = (size_t)NN_ROWS_MAX * 2 * (size_t)(m->G * m->d) * 2;
    for (int vv = 0; vv < NN_VISITS; vv++) {
        if (nn_layer_global(nn_visit_layer(vv))) continue;
        const size_t at = nn_take(&top, bytes);
        if (vv == v) return at;
    }
    return 0;
}

/* the tile-size classes a step of R rows can fill: <= 4, <= 8 or <= 16 entries */
static int rows_moe_classes(int R) { return R > 8 ? NN_MOE_CLASSES : R > 4 ? 2 : 1; }

int nn_rows_pipes_init(nn_rows_pipes_t *p, nn_gpu_t *g, const nn_weights_t *w, int R, char *err, size_t errlen) {
    const nn_dims_t *dm = &w->dm;
    const char *bad = NULL;
#define PIPE(dst, fn, fcs, n)                                                                                          \
    do {                                                                                                               \
        dst = nn_gpu_pipeline_fc(g, fn, fcs, n);                                                                       \
        if (!dst && !bad) bad = fn;                                                                                    \
    } while (0)
    const nn_fc_t rows = {NN_FC_ROWS, 0, R};
    PIPE(p->pack, "rows_pack", NULL, 0);
    for (int f = 0; f < 2; f++) {
        const nn_fc_t fmt = {NN_FC_ROWS_FMT, 0, f ? NN_QFMT_NVFP4 : NN_QFMT_BF16};
        const nn_fc_t fproj[2] = {rows, fmt}, fwo[3] = {rows, fmt, {NN_FC_ROWS_SCONV, 1, 1}};
        const nn_fc_t fhead[3] = {rows, fmt, {NN_FC_ROWS_SOFTCAP, 1, 1}};
        PIPE(p->proj[f], "gemv_rows", fproj, 2);
        PIPE(p->wo[f], "gemv_rows", fwo, 3);
        PIPE(p->head[f], "gemv_rows", fhead, 3);
    }
    PIPE(p->router, "router_rows", &rows, 1);
    for (int f = 0; f < 2; f++)
        for (int c = 0; c < rows_moe_classes(R); c++) {
            const nn_fc_t fx[2] = {{NN_FC_ROWS, 0, 4 << c}, {NN_FC_ROWS_FMT, 0, f}};
            PIPE(p->w13[f][c], "moe_w13_rows", fx, 2);
            PIPE(p->w2[f][c], "moe_w2_rows", fx, 2);
        }
    PIPE(p->group, "moe_group_rows", NULL, 0);
    PIPE(p->ybf, "moe_ybf_rows", NULL, 0);
    PIPE(p->sum, "moe_sum_rows", NULL, 0);
    const nn_fc_t fd[2] = {{NN_FC_HEAD_D, 0, (int32_t)dm->d}, {NN_FC_REL_R, 0, (int32_t)dm->R}};
    PIPE(p->kv[0], "kv_rows", fd, 2);
    PIPE(p->attn[0], "attn_rows", fd, 2);
    PIPE(p->qr, "qr_rows", fd, 2);
    PIPE(p->qk[0], "attn_dec_qk_rows", fd, 2);
    PIPE(p->pv[0], "attn_dec_pv_rows", fd, 2);
    PIPE(p->out, "attn_dec_out_rows", fd, 2);
    p->kv[1] = p->kv[0];
    p->attn[1] = p->attn[0];
    p->qk[1] = p->qk[0];
    p->pv[1] = p->pv[0];
    PIPE(p->commit, "kv_commit_rows", fd, 1);
    PIPE(p->ring, "kv_ring_rows", fd, 1);
    const nn_fc_t fn = {NN_FC_ATTN_RES_NORM, 1, 1};
    PIPE(p->attn_res_norm, "attn_res_T", &fn, 1);
    PIPE(p->msg_down, "msg_gate_down_rows", &rows, 1);
    PIPE(p->msg_out, "msg_gate_out_rows", &rows, 1);
    const nn_fc_t msgrows = {NN_FC_MSG_ROWS, 1, 1};
    PIPE(p->msg_down_q, "msg_gate_down_q", &msgrows, 1);
    PIPE(p->msg_out_q, "msg_gate_out_q", &msgrows, 1);
    PIPE(p->argmax, "argmax_rows", NULL, 0);
#undef PIPE
    if (bad) {
        snprintf(err, errlen, "Metal kernel %s is missing or failed to build", bad);
        *p = (nn_rows_pipes_t){0};
        return NN_E_GPU;
    }
    return NN_OK;
}

const char *nn_rows_unsupported(const nn_weights_t *w) {
    if (w->embed.fmt != NN_FMT_BF16 && w->embed.fmt != NN_FMT_NVFP4) return "the embedding is not BF16 or NVFP4";
    if (w->unembed.fmt != NN_FMT_BF16 && w->unembed.fmt != NN_FMT_NVFP4) return "the unembedding is not BF16 or NVFP4";
    if (w->dm.W > NN_AF_MAX_KEYS) return "the local window exceeds the fused attention's keys";
    for (int l = 0; l < NN_LAYERS; l++) {
        const nn_layer_wt_t *L = &w->layer[l];
        const nn_wt_t *t[6] = {&L->uq, &L->wk, &L->wv, &L->wo, &L->k_dyn, &L->v_dyn};
        for (int i = 0; i < (L->global ? 6 : 4); i++)
            if (t[i]->fmt != NN_FMT_BF16 && t[i]->fmt != NN_FMT_NVFP4) return "a dense projection is not BF16 or NVFP4";
        if (!L->loop) continue;
        const int fmt = L->ctl_down[0].fmt;
        if (fmt != NN_FMT_BF16 && fmt != NN_FMT_NVFP4) return "a message gate is not BF16 or NVFP4";
        for (int c = 0; c < 4; c++)
            if (L->ctl_down[c].fmt != fmt || L->ctl_forget[c].fmt != fmt || L->ctl_gain[c].fmt != fmt)
                return "a layer's message gates are not one format";
    }
    return NULL;
}

/* One step's encoding state; one serial compute encoder orders every dispatch after the previous. */
typedef struct {
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> e;
    const nn_pipes_t *p;
    const nn_rows_pipes_t *rp;
    const nn_weights_t *w;
    const nn_dims_t *m;
    nn_ctx_bufs_t *const *c;
    nn_rows_layout_t L;
    id<MTLBuffer> X, rb;
    nn_xhop_t *xhop;
    int R, rb_first, rb_n, nb; /* |B|; h lives at S[nb] */
    nn_row rows[NN_ROWS_MAX];
} rx_t;

/* bytes of one [R, D] slot */
static size_t slot(const rx_t *x) { return (size_t)x->R * (size_t)x->m->D * 4; }
static size_t S(const rx_t *x, int i) { return x->L.S + (size_t)i * slot(x); }

static void sx(rx_t *x, size_t off, NSUInteger i) { nn_set_buf(x->e, x->X, off, i); }
static void sw(rx_t *x, const nn_wt_t *t, NSUInteger i) { nn_set_buf(x->e, t->buf, t->off, i); }
static void set_rows(rx_t *x, NSUInteger i) { nn_set_bytes(x->e, x->rows, (NSUInteger)x->R * sizeof(nn_row), i); }

/* the contexts' KV and conv buffers, which kernels reach through the row table's GPU addresses */
static void use_ctx(rx_t *x) {
    for (int r = 0; r < x->R; r++) {
        if (r && x->c[r] == x->c[r - 1]) continue;
        [x->e useResource:x->c[r]->kv usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [x->e useResource:x->c[r]->conv usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    }
}

static void mark(rx_t *x, int g) {
#ifdef NN_PROFILE
    const void *e = (__bridge const void *)x->e;
    NN_PROF(x->cb, x->e, g);
    if ((__bridge const void *)x->e != e) use_ctx(x);
#else
    (void)x;
    (void)g;
#endif
}

/* bytes of one [R, K] operand as bf16 row pairs */
static size_t pairs_bytes(const rx_t *x, int64_t K) { return (size_t)(x->R + 1) / 2 * (size_t)K * 4; }

/* the nb [R, K] operands at xo (xs bytes apart) as bf16 row pairs at po, pairs_bytes apart */
static void pack(rx_t *x, size_t xo, size_t xs, size_t po, int64_t K, int nb) {
    const nn_packr_args a = {(int32_t)K, x->R, (uint32_t)(xs / 4), (uint32_t)(pairs_bytes(x, K) / 4)};
    sx(x, xo, NN_PACKR_BUF_X);
    sx(x, po, NN_PACKR_BUF_XP);
    nn_set_bytes(x->e, &a, sizeof a, NN_PACKR_BUF_ARGS);
    nn_dispatch(x->e, x->rp->pack, nn_cdiv(K / 4, NN_PACKR_TG), (NSUInteger)(x->R + 1) / 2, (NSUInteger)nb,
                NN_PACKR_TG);
}

/* gemv_rows over up to NN_SEG_MAX matrices of one K: t[i] reads the bf16 row pairs at xo[i] and writes
 * rows at yo[i]; the conv epilogue's bindings are the caller's */
typedef struct {
    const nn_wt_t *t;
    size_t xo, yo;
} gr_in_t;

static void gemv_rows(rx_t *x,
                      id<MTLComputePipelineState> ps,
                      const gr_in_t *in,
                      int n,
                      int64_t K,
                      float softcap,
                      int has_base,
                      uint64_t conv_off,
                      size_t cap_off) {
    nn_gemvr_args a = {.K = (int32_t)K,
                       .nseg = n,
                       .has_base = has_base,
                       .conv_off = (uint32_t)conv_off,
                       .softcap = softcap,
                       .cap = cap_off != 0};
    int tiles = 0;
    for (int i = 0; i < NN_SEG_MAX; i++) {
        const nn_wt_t *t = in[i < n ? i : 0].t;
        sw(x, t, NN_GEMVR_BUF_W + (NSUInteger)i);
        nn_set_buf(x->e, t->sbuf, t->soff, NN_GEMVR_BUF_S + (NSUInteger)i);
        if (i >= n) continue;
        tiles += (int)nn_cdiv(t->rows, NN_GEMVR_ROWS_PER_TG);
        const float factor = t->fmt == NN_FMT_NVFP4 ? t->factor : 1.0f;
        a.s[i] = (nn_seg){tiles, (int32_t)t->rows, (int32_t)(in[i].xo / 4), (int32_t)(in[i].yo / 4), factor, {0}};
    }
    sx(x, 0, NN_GEMVR_BUF_X);
    sx(x, 0, NN_GEMVR_BUF_Y);
    nn_set_buf(x->e, cap_off && x->rb ? x->rb : x->X, cap_off, NN_GEMVR_BUF_CAP);
    nn_set_bytes(x->e, &a, sizeof a, NN_GEMVR_BUF_ARGS);
    nn_dispatch(x->e, ps, (NSUInteger)tiles, 1, 1, NN_GEMVR_TG);
}

/* One launch per dense weight format; the outputs are disjoint, so the BF16-first order does not
 * change them. */
static void gemv_rows_any(rx_t *x,
                          id<MTLComputePipelineState> const ps[2],
                          const gr_in_t *in,
                          int n,
                          int64_t K,
                          float softcap,
                          int has_base,
                          uint64_t conv_off,
                          size_t cap_off) {
    for (int f = 0; f < 2; f++) {
        gr_in_t one[NN_SEG_MAX];
        int ns = 0;
        for (int i = 0; i < n; i++)
            if ((in[i].t->fmt == NN_FMT_NVFP4) == f) one[ns++] = in[i];
        if (ns) gemv_rows(x, ps[f], one, ns, K, softcap, has_base, conv_off, cap_off);
    }
}

/* n rows of D in the scratch at xo, one shared gamma */
static void rmsw(rx_t *x, size_t xo, const nn_wt_t *gamma, size_t out, int n) {
    const nn_rmsw_args a = {(int32_t)x->m->D, 0, x->m->eps};
    sx(x, xo, NN_RMSW_BUF_X);
    sw(x, gamma, NN_RMSW_BUF_GAMMA);
    sx(x, out, NN_RMSW_BUF_OUT);
    nn_set_bytes(x->e, &a, sizeof a, NN_RMSW_BUF_ARGS);
    nn_dispatch(x->e, x->p->rmsw, (NSUInteger)n, 1, 1, NN_RMSW_TG);
}

/* P6 for every row over the n sources at S[first..first+n); query j's rows at out + j slot; with
 * gamma, output j is also rmsw'd by gamma[j] */
static void
attn_res(rx_t *x, int first, int n, id<MTLBuffer> qb, uint64_t qo, int nq, size_t out, const nn_wt_t *gamma) {
    /* ambiguity 25: the class-default eps, not rms_norm_eps */
    const nn_attn_rest_args a = {(int32_t)x->m->D, n, (int32_t)(slot(x) / 4), (int32_t)(slot(x) / 4), 1e-6f};
    sx(x, S(x, first), NN_ATTN_RES_BUF_SRC);
    nn_set_buf(x->e, qb, qo, NN_ATTN_RES_BUF_Q);
    sx(x, out, NN_ATTN_RES_BUF_OUT);
    nn_set_bytes(x->e, &a, sizeof a, NN_ATTN_RES_BUF_ARGS);
    if (gamma) {
        const nn_attn_res_norm_args na = {x->m->eps};
        nn_set_bytes(x->e, &na, sizeof na, NN_ATTN_RES_BUF_NORM);
        for (int j = 0; j < 3; j++) sw(x, &gamma[j < nq ? j : 0], NN_ATTN_RES_BUF_GAMMA + (NSUInteger)j);
    }
    nn_dispatch(x->e, gamma ? x->rp->attn_res_norm : x->p->pf.attn_res, (NSUInteger)nq, (NSUInteger)x->R, 1,
                NN_ATTN_RES_TG);
}

/* P9 for controllers c0..c0+ng-1 of L, every row: gate g reads x at xo + g x_gs (bytes; 0 shares x)
 * and the message at mo + g slot, writes out + g slot */
static void msg_gate(rx_t *x, size_t xo, size_t x_gs, size_t mo, const nn_layer_wt_t *L, int c0, int ng, size_t out) {
    const nn_wt_t *dn = &L->ctl_down[c0], *fg = &L->ctl_forget[c0], *gn = &L->ctl_gain[c0];
    const int64_t D = x->m->D;
    const NSUInteger down_tg = (NSUInteger)(x->m->rank / NN_MSG_DOWN_ROWS_PER_TG);
    const NSUInteger out_tg = (NSUInteger)(D / NN_MSG_OUT_ROWS_PER_TG);
    const nn_msgr_args ra = {(int32_t)(slot(x) / 4), (int32_t)D, 4 * (int32_t)x->m->rank, 0};
    if (dn->fmt == NN_FMT_BF16) {
        const nn_msg_args a = {(int32_t)D,
                               (int32_t)x->m->rank,
                               (int32_t)(x_gs / 4),
                               (int32_t)(L->ctl_stride[0] / 2),
                               (int32_t)(L->ctl_stride[1] / 2),
                               x->m->eps};
        sx(x, xo, NN_MSG_BUF_X);
        sx(x, mo, NN_MSG_BUF_M);
        sw(x, dn, NN_MSG_BUF_DOWN);
        sx(x, x->L.z, NN_MSG_BUF_Z);
        nn_set_bytes(x->e, &a, sizeof a, NN_MSG_BUF_ARGS);
        nn_set_bytes(x->e, &ra, sizeof ra, NN_MSG_BUF_ROWS);
        nn_dispatch(x->e, x->rp->msg_down, down_tg, (NSUInteger)ng, 1, NN_MSG_DOWN_TG);
        sw(x, fg, NN_MSG_BUF_F);
        sw(x, gn, NN_MSG_BUF_GN);
        sx(x, out, NN_MSG_BUF_OUT);
        nn_dispatch(x->e, x->rp->msg_out, out_tg, (NSUInteger)ng, 1, NN_MSG_TG);
        return;
    }
    nn_msgq_args a = {
        (int32_t)D, (int32_t)x->m->rank, (int32_t)(x_gs / 4), L->ctl_stride[0], L->ctl_sstride[0], x->m->eps, {0}, {0}};
    for (int g = 0; g < ng; g++) a.f[g] = dn[g].factor;
    sx(x, xo, NN_MSGQ_BUF_X);
    sx(x, mo, NN_MSGQ_BUF_M);
    sw(x, dn, NN_MSGQ_BUF_W);
    nn_set_buf(x->e, dn->sbuf, dn->soff, NN_MSGQ_BUF_S);
    sx(x, x->L.z, NN_MSGQ_BUF_Z);
    nn_set_bytes(x->e, &a, sizeof a, NN_MSGQ_BUF_ARGS);
    nn_set_bytes(x->e, &ra, sizeof ra, NN_MSGQ_BUF_ROWS);
    nn_dispatch(x->e, x->rp->msg_down_q, down_tg, (NSUInteger)ng, (NSUInteger)x->R, NN_MSG_DOWN_TG);
    a.w_stride = L->ctl_stride[1];
    a.s_stride = L->ctl_sstride[1];
    for (int g = 0; g < ng; g++) {
        a.f[g] = fg[g].factor;
        a.f2[g] = gn[g].factor;
    }
    sw(x, fg, NN_MSGQ_BUF_W);
    nn_set_buf(x->e, fg->sbuf, fg->soff, NN_MSGQ_BUF_S);
    sw(x, gn, NN_MSGQ_BUF_W2);
    nn_set_buf(x->e, gn->sbuf, gn->soff, NN_MSGQ_BUF_S2);
    sx(x, out, NN_MSGQ_BUF_OUT);
    nn_set_bytes(x->e, &a, sizeof a, NN_MSGQ_BUF_ARGS);
    nn_dispatch(x->e, x->rp->msg_out_q, out_tg, (NSUInteger)ng, (NSUInteger)x->R, NN_MSG_TG);
}

/* The decode split path for every row past attn_fused's keys, batched over rows. */
static void attention_split(rx_t *x, const nn_layer_wt_t *L, const nn_attnr_args *aa) {
    const nn_dims_t *m = x->m;
    const nn_rows_layout_t *P = &x->L;
    const size_t Dq = (size_t)(m->H * m->d);
    int nsmax = 0;
    for (int r = 0; r < x->R; r++)
        if (x->rows[r].t >= aa->tmax) {
            int32_t chunk, ns;
            const int32_t n = x->rows[r].t - nn_attn_first_key(x->rows[r].t, aa->window) + 1;
            nn_attn_split(n, &chunk, &ns);
            if (ns > nsmax) nsmax = ns;
        }
    if (!nsmax) return;
    mark(x, NN_PG_ATTN_SPLIT);

    sx(x, P->qg, NN_QR_BUF_QIN);
    sx(x, P->qg + 2 * Dq * 4, NN_QR_BUF_RIN);
    sw(x, &L->q_scale, NN_QR_BUF_QSCALE);
    sw(x, &L->rel_scale, NN_QR_BUF_RSCALE);
    sw(x, &L->rel_proj, NN_QR_BUF_PROJ);
    sx(x, P->q, NN_QR_BUF_Q);
    sx(x, P->lrel, NN_QR_BUF_LREL);
    nn_set_bytes(x->e, aa, sizeof *aa, NN_QR_BUF_ARGS);
    set_rows(x, NN_QR_BUF_ROWS);
    nn_dispatch(x->e, x->rp->qr, (NSUInteger)m->H, 1, (NSUInteger)x->R, NN_QR_TG);

    sx(x, P->q, NN_ATTN_BUF_Q);
    sx(x, P->lrel, NN_ATTN_BUF_LREL);
    sx(x, P->qg + (2 * Dq + (size_t)(m->H * m->R)) * 4, NN_ATTN_BUF_SINK);
    sx(x, P->qg + Dq * 4, NN_ATTN_BUF_GATE);
    sx(x, P->att_logits, NN_ATTN_BUF_LOGITS);
    sx(x, P->att_stats, NN_ATTN_BUF_STATS);
    sx(x, P->att_part, NN_ATTN_BUF_PART);
    sx(x, P->o, NN_ATTN_BUF_OUT);
    nn_set_bytes(x->e, aa, sizeof *aa, NN_ATTN_BUF_ARGS);
    set_rows(x, NN_ATTN_BUF_ROWS);
    nn_dispatch(x->e, x->rp->qk[L->global], (NSUInteger)nsmax, (NSUInteger)m->G, (NSUInteger)x->R, NN_ATTN_TG);
    nn_dispatch(x->e, x->rp->pv[L->global], (NSUInteger)nsmax, (NSUInteger)m->G, (NSUInteger)x->R, NN_ATTN_TG);
    nn_dispatch(x->e, x->rp->out, (NSUInteger)m->H, 1, (NSUInteger)x->R, (NSUInteger)m->d);
}

/* §3.3 A1-A8 and L5-L6 for visit v: the projections, the K and V rows, attention per row, then wo
 * with the attention conv writing r to S[nb] (nb already advanced at a block boundary) */
static void attention(rx_t *x, const nn_layer_wt_t *L, int v, const size_t u[3], int bd) {
    const nn_dims_t *m = x->m;
    const nn_rows_layout_t *P = &x->L;
    const nn_ctx_bufs_t *c0 = x->c[0];
    const size_t ps = pairs_bytes(x, m->D), sl = slot(x);
    size_t up[3];
    for (int i = 0; i < 3; i++) up[i] = P->up + (u[i] - u[0]) / sl * ps;
    const gr_in_t in[5] = {{&L->uq, up[0], P->qg},
                           {&L->wk, up[1], P->k0},
                           {&L->wv, up[2], P->v0},
                           {&L->k_dyn, up[1], P->dk},
                           {&L->v_dyn, up[2], P->dv}};
    mark(x, NN_PG_PROJ);
    pack(x, u[0], sl, P->up, m->D, u[1] == u[0] ? 1 : 3);
    gemv_rows_any(x, x->rp->proj, in, L->global ? 5 : 3, m->D, 0, 0, 0, 0);

    const int32_t G = (int32_t)m->G, d = (int32_t)m->d, crows = (int32_t)nn_visit_kv_rows(m, v, c0->ctx);
    nn_attnr_args a = {x->R,
                       (int32_t)m->H,
                       G,
                       (int32_t)m->X,
                       L->global ? 0 : (int32_t)m->W,
                       crows,
                       L->global,
                       !L->global,
                       L->global ? NN_AF_MAX_KEYS : INT32_MAX,
                       (int32_t)nq_cols(m),
                       (uint32_t)c0->kv_off[v],
                       (uint32_t)nn_kv_half_bytes(G, d, crows),
                       {(uint32_t)c0->conv_off[v][NN_CONV_K], (uint32_t)c0->conv_off[v][NN_CONV_V]},
                       m->th_qk,
                       m->th_rel,
                       m->alpha,
                       (float)m->n0,
                       m->eps,
                       (float)(1.0 / sqrt((double)m->d)),
                       0,
                       {0}};
    a.cap = x->rb != nil;
    mark(x, NN_PG_ATTN);
    sx(x, P->k0, NN_KVR_BUF_XK);
    sx(x, P->v0, NN_KVR_BUF_XV);
    sw(x, &L->k_conv, NN_KVR_BUF_WK);
    sw(x, &L->v_conv, NN_KVR_BUF_WV);
    sx(x, P->dk, NN_KVR_BUF_DK);
    sx(x, P->dv, NN_KVR_BUF_DV);
    sx(x, P->kst, NN_KVR_BUF_ST);
    nn_set_buf(x->e, x->rb ? x->rb : x->X, x->rb ? nn_rollback_conv_off(m, v, NN_CONV_K) : 0, NN_KVR_BUF_CAPK);
    nn_set_buf(x->e, x->rb ? x->rb : x->X, x->rb ? nn_rollback_conv_off(m, v, NN_CONV_V) : 0, NN_KVR_BUF_CAPV);
    nn_set_bytes(x->e, &a, sizeof a, NN_KVR_BUF_ARGS);
    set_rows(x, NN_KVR_BUF_ROWS);
    nn_dispatch(x->e, x->rp->kv[L->global], (NSUInteger)G, 2, (NSUInteger)x->R, (NSUInteger)d);
    attention_split(x, L, &a);

    mark(x, NN_PG_ATTN);
    sx(x, P->qg, NN_AR_BUF_QIN);
    sw(x, &L->q_scale, NN_AR_BUF_QSCALE);
    sw(x, &L->rel_scale, NN_AR_BUF_RSCALE);
    sw(x, &L->rel_proj, NN_AR_BUF_PROJ);
    sx(x, P->kst, NN_AR_BUF_ST);
    sx(x, P->o, NN_AR_BUF_OUT);
    nn_set_bytes(x->e, &a, sizeof a, NN_AR_BUF_ARGS);
    set_rows(x, NN_AR_BUF_ROWS);
    nn_dispatch(x->e, x->rp->attn[L->global], (NSUInteger)G, (NSUInteger)x->R, 1, NN_AF_TG);
    if (a.staged) {
        if (x->rb) {
            const nn_ringr_args z = {x->rb_first, x->rb_n, 0, 0};
            nn_set_buf(x->e, x->rb, nn_rollback_ring_off(m, v), NN_KVR_BUF_ST);
            nn_set_bytes(x->e, &a, sizeof a, NN_KVR_BUF_ARGS);
            set_rows(x, NN_KVR_BUF_ROWS);
            nn_set_bytes(x->e, &z, sizeof z, NN_KVR_BUF_RING);
            nn_dispatch(x->e, x->rp->ring, nn_cdiv(G * d / 8, NN_KVCR_TG), 2, (NSUInteger)x->R, NN_KVCR_TG);
        }
        sx(x, P->kst, NN_KVR_BUF_ST);
        nn_set_bytes(x->e, &a, sizeof a, NN_KVR_BUF_ARGS);
        set_rows(x, NN_KVR_BUF_ROWS);
        nn_dispatch(x->e, x->rp->commit, nn_cdiv(G * d / 8, NN_KVCR_TG), 2, (NSUInteger)x->R, NN_KVCR_TG);
    }

    const gr_in_t wo = {&L->wo, P->op, S(x, x->nb)};
    mark(x, NN_PG_WO);
    pack(x, P->o, 0, P->op, m->H * m->d, 1);
    sw(x, &L->attn_sconv, NN_GEMVR_BUF_CW);
    set_rows(x, NN_GEMVR_BUF_ROWS);
    sx(x, S(x, x->nb), NN_GEMVR_BUF_BASE);
    gemv_rows_any(x, x->rp->wo, &wo, 1, m->H * m->d, 0, !bd, c0->conv_off[v][NN_CONV_ATTN],
                  x->rb ? nn_rollback_conv_off(m, v, NN_CONV_ATTN) : 0);
}

/* §3.4 and L10-L11 for every row: logits, selection, one tile per distinct expert, the two expert
 * matmuls, then the weighted sum with the MLP conv writing h over r at S[nb] */
static void moe(rx_t *x, const nn_layer_wt_t *L, int l, int v) {
    const nn_dims_t *m = x->m;
    const nn_rows_layout_t *P = &x->L;
    const int32_t E = (int32_t)m->E, k = (int32_t)m->k;
    const nn_routerr_args ra = {E, (int32_t)m->D};
    mark(x, NN_PG_ROUTER);
    sw(x, &L->router_w, NN_ROUTERR_BUF_W);
    sx(x, P->y, NN_ROUTERR_BUF_Y);
    sx(x, P->zr, NN_ROUTERR_BUF_Z);
    nn_set_bytes(x->e, &ra, sizeof ra, NN_ROUTERR_BUF_ARGS);
    nn_dispatch(x->e, x->rp->router, nn_cdiv(E, NN_ROUTER_ROWS_PER_TG), 1, 1, NN_ROUTER_TG);
    const nn_routet_args rs = {E, k, E, m->route_scale};
    sx(x, P->zr, NN_ROUTET_BUF_Z);
    sw(x, &L->router_b, NN_ROUTET_BUF_BIAS);
    sx(x, P->rids, NN_ROUTET_BUF_IDS);
    sx(x, P->rw, NN_ROUTET_BUF_W);
    nn_set_bytes(x->e, &rs, sizeof rs, NN_ROUTET_BUF_ARGS);
    nn_dispatch(x->e, x->p->pf.route, (NSUInteger)x->R, 1, 1, NN_ROUTER_TG);

    nn_moer_args ma = {(int32_t)m->D,
                       (int32_t)m->I,
                       k,
                       (uint32_t)x->c[0]->conv_off[v][NN_CONV_MLP],
                       x->R,
                       E,
                       (int32_t)(2 * m->I / NN_MOE_W13_ROWS_PER_TG),
                       (int32_t)(m->D / NN_MOEW2R_ROWS_PER_TG),
                       0};
    const NSUInteger xo = (NSUInteger)l * NN_XPARTS * (NSUInteger)E * 8;
    mark(x, NN_PG_MOE_GROUP);
    sx(x, P->rids, NN_MOER_BUF_IDS);
    sx(x, P->hdr, NN_MOER_BUF_HDR);
    sx(x, P->list, NN_MOER_BUF_LIST);
    sx(x, P->tiles, NN_MOER_BUF_TILES);
    nn_set_bytes(x->e, &ma, sizeof ma, NN_MOER_BUF_ARGS);
    nn_dispatch(x->e, x->rp->group, 1, 1, 1, NN_ROUTER_MAX_E);
    const uint32_t n4 = (uint32_t)(x->R * m->D / 4);
    sx(x, P->y, NN_MOER_BUF_X);
    sx(x, P->yb, NN_MOER_BUF_OUT);
    nn_set_bytes(x->e, &n4, sizeof n4, NN_MOER_BUF_ARGS);
    nn_dispatch(x->e, x->rp->ybf, nn_cdiv(n4, 256), 1, 1, 256);
    if (x->xhop && !L->xresident) {
        const int32_t *ids = (const int32_t *)((const uint8_t *)x->X.contents + P->rids);
        x->e = nn_xhop_encode(x->xhop, x->cb, x->e, l, ids, x->R, k);
        use_ctx(x);
    }

    /* one launch per tile class a row count can fill: an expert has at most R entries */
    const int nv = L->xfmt == NN_QFMT_NVFP4;
    for (int s = 0; s < 2; s++) {
        mark(x, s ? NN_PG_W2 : NN_PG_W13);
        nn_set_buf(x->e, x->w->xtab, xo, NN_MOER_BUF_XTAB);
        /* MXFP8 reads no factor; any buffer satisfies the binding */
        if (nv) nn_set_buf(x->e, L->factors.buf, L->factors.off + (s ? (uint64_t)E * 4 : 0), NN_MOER_BUF_FACTOR);
        else sx(x, P->rw, NN_MOER_BUF_FACTOR);
        sx(x, P->list, NN_MOER_BUF_LIST);
        sx(x, s ? P->act : P->y, NN_MOER_BUF_X);
        sx(x, P->yb, NN_MOER_BUF_XB);
        sx(x, s ? P->dout : P->act, NN_MOER_BUF_OUT);
        nn_set_bytes(x->e, &ma, sizeof ma, NN_MOER_BUF_ARGS);
        for (int c = 0; c < rows_moe_classes(x->R); c++) {
            sx(x, P->tiles + (size_t)c * NN_ROUTER_MAX_E * 16, NN_MOER_BUF_TILES);
            [x->e setComputePipelineState:s ? x->rp->w2[L->xfmt][c] : x->rp->w13[L->xfmt][c]];
            const NSUInteger tg = NN_MOE_TG;
            [x->e dispatchThreadgroupsWithIndirectBuffer:x->X
                                    indirectBufferOffset:P->hdr +
                                                         (s ? offsetof(nn_moer_hdr, grid2[c])
                                                            : offsetof(nn_moer_hdr, grid13[c]))threadsPerThreadgroup
                                                        :MTLSizeMake(tg, 1, 1)];
        }
    }
    sx(x, P->dout, NN_MOER_BUF_X);
    sx(x, P->rw, NN_MOER_BUF_RW);
    sw(x, &L->mlp_sconv, NN_MOER_BUF_CW);
    set_rows(x, NN_MOER_BUF_ROWS);
    sx(x, S(x, x->nb), NN_MOER_BUF_OUT);
    ma.cap = x->rb != nil;
    nn_set_buf(x->e, x->rb ? x->rb : x->X, x->rb ? nn_rollback_conv_off(m, v, NN_CONV_MLP) : 0, NN_MOER_BUF_CAP);
    nn_set_bytes(x->e, &ma, sizeof ma, NN_MOER_BUF_ARGS);
    nn_dispatch(x->e, x->rp->sum, nn_cdiv(m->D, NN_MOESR_TG), 1, 1, NN_MOESR_TG);
}

/* §3.2 L1-L11 for visit v; j is the loop-layer index whose messages gate the inputs, or -1 */
static void layer(rx_t *x, int l, int v, int j) {
    const nn_layer_wt_t *L = &x->w->layer[l];
    const nn_rows_layout_t *P = &x->L;
    const size_t sl = slot(x);
    const int nq = L->global ? 3 : 1;
    const size_t mo = j >= 0 ? P->msgs + (size_t)(4 * j) * sl : 0;
    size_t u[3];
    for (int i = 0; i < 3; i++) u[i] = P->u + (L->global ? (size_t)i * sl : 0);
    mark(x, NN_PG_ATTN_RES);
    if (l == 0) {
        rmsw(x, S(x, x->nb), &L->in_norm[0], P->u, x->R);
    } else if (j < 0) {
        attn_res(x, 0, x->nb + 1, L->attn_query.buf, L->attn_query.off, nq, P->u, L->in_norm);
    } else {
        attn_res(x, 0, x->nb + 1, L->attn_query.buf, L->attn_query.off, nq, P->xa, NULL);
        /* L2: controllers attn, k, v gate q, k, v (ambiguity 12); local inputs share one x */
        mark(x, NN_PG_MSG);
        msg_gate(x, P->xa, L->global ? sl : 0, mo, L, 0, 3, P->xg);
        mark(x, NN_PG_ATTN_RES);
        if (L->global) {
            for (int i = 0; i < 3; i++) rmsw(x, P->xg + (size_t)i * sl, &L->in_norm[i], u[i], x->R);
        } else {
            /* ambiguity 16: one attn_norm over three differently gated inputs */
            rmsw(x, P->xg, &L->in_norm[0], P->u, 3 * x->R);
            for (int i = 0; i < 3; i++) u[i] = P->u + (size_t)i * sl;
        }
    }

    /* L6, ambiguity 14: at a block boundary h joins B and the residual restarts at a' */
    const int bd = l % NN_BLOCK == 0;
    if (bd) x->nb++;
    attention(x, L, v, u, bd);

    mark(x, NN_PG_ATTN_RES);
    if (j < 0) {
        attn_res(x, 0, x->nb + 1, L->mlp_query.buf, L->mlp_query.off, 1, P->y, &L->mlp_norm);
    } else {
        attn_res(x, 0, x->nb + 1, L->mlp_query.buf, L->mlp_query.off, 1, P->x2, NULL);
        mark(x, NN_PG_MSG);
        msg_gate(x, P->x2, 0, mo + 3 * sl, L, 3, 1, P->x2g);
        mark(x, NN_PG_ATTN_RES);
        rmsw(x, P->x2g, &L->mlp_norm, P->y, x->R);
    }
    moe(x, L, l, v);
}

void nn_rows_encode(id<MTLCommandBuffer> cb,
                    const nn_pipes_t *p,
                    const nn_rows_pipes_t *rp,
                    const nn_weights_t *w,
                    nn_ctx_bufs_t *const *c,
                    const int32_t *ids,
                    int R,
                    int pick,
                    id<MTLBuffer> scratch,
                    id<MTLBuffer> rollback,
                    int rb_first,
                    int rb_n,
                    nn_xhop_t *xhop) {
    rx_t x = {.cb = cb,
              .p = p,
              .rp = rp,
              .w = w,
              .m = &w->dm,
              .c = c,
              .L = nn_rows_layout(&w->dm, R, c[0]->ctx),
              .X = scratch,
              .rb = rollback,
              .xhop = xhop,
              .R = R,
              .rb_first = rb_first,
              .rb_n = rb_n};
    const nn_rows_layout_t *P = &x.L;
    for (int r = 0; r < R; r++) {
        const int run = r && c[r] == c[r - 1] ? x.rows[r - 1].run : r;
        x.rows[r] = (nn_row){c[r]->kv.gpuAddress, c[r]->conv.gpuAddress, (int32_t)(c[r]->pos + (r - run)), run, {0}};
    }
    x.e = [cb computeCommandEncoder];
    use_ctx(&x);

    /* T1 */
    nn_wt_t table = w->embed;
    const int32_t *eids = ids;
    if (xhop && w->embed_src.row) {
        /* every writer of the large slots (prefill, multi-row steps) waits for its command buffers before
         * returning, and decode writes only the small ring, inside its own hop, so large slot 0 is free */
        const size_t eo = nn_xhop_embed_large_off(xhop, 0);
        nn_xhop_embed_copy(xhop, ids, R, eo);
        table = nn_xhop_embed_wt(xhop, eo, R);
        eids = nn_xhop_embed_seq(xhop);
    }
    const nn_embedt_args ea = {(int32_t)w->dm.D, table.factor};
    mark(&x, NN_PG_EMBED);
    sw(&x, &table, NN_EMBEDT_BUF_W);
    nn_set_buf(x.e, table.sbuf, table.soff, NN_EMBEDT_BUF_S);
    sx(&x, P->xa, NN_EMBEDT_BUF_OUT);
    nn_set_bytes(x.e, eids, (NSUInteger)R * 4, NN_EMBEDT_BUF_IDS);
    nn_set_bytes(x.e, &ea, sizeof ea, NN_EMBEDT_BUF_ARGS);
    nn_dispatch(x.e, p->pf.embed[table.fmt == NN_FMT_NVFP4 ? NN_EMBED_NVFP4 : NN_EMBED_BF16],
                nn_cdiv(w->dm.D, NN_EMBED_TG), (NSUInteger)R, 1, NN_EMBED_TG);
    rmsw(&x, P->xa, &w->embed_norm, S(&x, 0), R);

    for (int v = 0; v < NN_VISITS; v++) {
        const int j = nn_visit_loop_index(v);
        if (j == 0) {
            /* T5 as in the decode graph: every loop message of the pass from [P2, P3] of the previous pass */
            mark(&x, NN_PG_ATTN_RES);
            attn_res(&x, 2, x.nb - 1, w->msgq, 0, 4 * NN_LOOP_LAYERS, P->msgs, NULL);
            x.nb = 1;
        }
        layer(&x, nn_visit_layer(v), v, j);
    }

    /* T7, T8: the unembedding writes every row's logits whether or not argmax_rows picks them */
    mark(&x, NN_PG_ATTN_RES);
    attn_res(&x, 0, x.nb + 1, w->out_query.buf, w->out_query.off, 1, P->yf, &w->norm);
    const gr_in_t head = {&w->unembed, P->yfp, P->logits};
    mark(&x, NN_PG_UNEMBED);
    pack(&x, P->yf, 0, P->yfp, w->dm.D, 1);
    gemv_rows_any(&x, rp->head, &head, 1, w->dm.D, w->dm.softcap, 0, 0, 0);
    if (pick) {
        const nn_argmax_args aa = {(int32_t)w->dm.Vu, 0};
        mark(&x, NN_PG_ARGMAX);
        sx(&x, P->logits, NN_ARGMAX_BUF_LOGITS);
        sx(&x, P->pick, NN_ARGMAX_BUF_RING);
        sx(&x, P->amax, NN_ARGMAX_BUF_PART);
        nn_set_bytes(x.e, &aa, sizeof aa, NN_ARGMAX_BUF_ARGS);
        nn_dispatch(x.e, rp->argmax, NN_ARGMAX_TGS, (NSUInteger)R, 1, NN_ARGMAX_TG);
    }
    [x.e endEncoding];

    /* each context's last row's logits where a decode step leaves them; positions advance */
    const size_t V = (size_t)w->dm.Vu * 4;
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    for (int r = 0; r < R; r++) {
        if (r + 1 < R && c[r + 1] == c[r]) continue;
        [b copyFromBuffer:scratch
                 sourceOffset:P->logits + (size_t)r * V
                     toBuffer:c[r]->arena
            destinationOffset:c[r]->ar.logits + (size_t)(x.rows[r].t % 2) * V
                         size:V];
        c[r]->pos = x.rows[r].t + 1;
    }
    [b endEncoding];
}

void nn_rows_restore_encode(id<MTLCommandBuffer> cb,
                            const nn_rows_pipes_t *rp,
                            const nn_weights_t *w,
                            nn_ctx_bufs_t *c,
                            const nn_row *rows,
                            int R,
                            int first,
                            int n,
                            id<MTLBuffer> rollback) {
    const nn_dims_t *m = &w->dm;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e useResource:c->kv usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    const nn_ringr_args z = {first, n, 1, 0};
    for (int v = 0; v < NN_VISITS; v++) {
        const nn_layer_wt_t *L = &w->layer[nn_visit_layer(v)];
        if (L->global) continue;
        const int32_t G = (int32_t)m->G, d = (int32_t)m->d, crows = (int32_t)nn_visit_kv_rows(m, v, c->ctx);
        const nn_attnr_args a = {R,
                                 (int32_t)m->H,
                                 G,
                                 (int32_t)m->X,
                                 (int32_t)m->W,
                                 crows,
                                 0,
                                 1,
                                 INT32_MAX,
                                 (int32_t)nq_cols(m),
                                 (uint32_t)c->kv_off[v],
                                 (uint32_t)nn_kv_half_bytes(G, d, crows),
                                 {(uint32_t)c->conv_off[v][NN_CONV_K], (uint32_t)c->conv_off[v][NN_CONV_V]},
                                 m->th_qk,
                                 m->th_rel,
                                 m->alpha,
                                 (float)m->n0,
                                 m->eps,
                                 (float)(1.0 / sqrt((double)m->d)),
                                 0,
                                 {0}};
        nn_set_buf(e, rollback, nn_rollback_ring_off(m, v), NN_KVR_BUF_ST);
        nn_set_bytes(e, &a, sizeof a, NN_KVR_BUF_ARGS);
        nn_set_bytes(e, rows, (NSUInteger)R * sizeof(nn_row), NN_KVR_BUF_ROWS);
        nn_set_bytes(e, &z, sizeof z, NN_KVR_BUF_RING);
        nn_dispatch(e, rp->ring, nn_cdiv(G * d / 8, NN_KVCR_TG), 2, (NSUInteger)R, NN_KVCR_TG);
    }
    [e endEncoding];
}
