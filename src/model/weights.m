#include "model/weights.h"

#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gpu/abi.h"
#include "nomnom/nomnom.h"

enum {
    F_BF16 = 1 << NNQ_BF16,
    F_F32 = 1 << NNQ_F32,
    F_NVFP4 = 1 << NNQ_NVFP4,
    F_MXFP8 = 1 << NNQ_MXFP8,
    F_U2H = 1 << NNQ_U2H,
    F_GEMV = F_BF16 | F_NVFP4 | F_MXFP8,
    F_SEG = F_BF16 | F_NVFP4, /* the gemv_seg formats: attention projections */
};

static int fail(int rc, char *err, size_t errlen, const char *fmt, ...) __attribute__((format(printf, 4, 5)));
static int fail(int rc, char *err, size_t errlen, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
    return rc;
}

static int pow2(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

/* every limit the kernels put on the dimensions (src/gpu/abi.h) */
static int check_dims(const nnq_config_t *c, nn_dims_t *dm, char *err, size_t errlen) {
    if (c->num_hidden_layers != NN_LAYERS || c->n_layers_per_attn_res_block != NN_BLOCK ||
        c->loop_core_start != NN_LOOP_START || c->loop_core_end != NN_LOOP_END || c->loop_num_passes != 3 ||
        c->sconv_kernel_size != 4)
        return fail(NN_E_UNSUPPORTED, err, errlen,
                    "layer layout (%lld layers, blocks of %lld, loop %lld..%lld x %lld, conv %lld) is not Inkling-2's",
                    (long long)c->num_hidden_layers, (long long)c->n_layers_per_attn_res_block,
                    (long long)c->loop_core_start, (long long)c->loop_core_end, (long long)c->loop_num_passes,
                    (long long)c->sconv_kernel_size);
    *dm = (nn_dims_t){
        .D = c->hidden_size,
        .H = c->num_attention_heads,
        .G = c->num_key_value_heads,
        .d = c->head_dim,
        .R = c->d_rel,
        .X = c->rel_extent,
        .W = c->sliding_window_size,
        .n0 = c->log_scaling_n_floor,
        .E = c->n_routed_experts,
        .k = c->num_experts_per_tok,
        .I = c->intermediate_size,
        .V = c->vocab_size,
        .Vu = c->unpadded_vocab_size,
        .rank = c->loop_gate_rank,
        .eos = c->eos_token_id,
        .eps = (float)c->rms_norm_eps,
        .th_qk = (float)c->qk_l2_clip_threshold,
        .th_rel = (float)c->rel_l2_clip_threshold,
        .alpha = (float)c->log_scaling_alpha,
        .route_scale = (float)c->route_scale,
        .softcap = (float)c->final_logit_softcapping,
    };
    const char *why = NULL;
    if (dm->H != NN_ATTN_GROUP * dm->G) why = "heads != 3 x kv heads";
    else if (dm->d % 32 || !pow2(dm->d / 8) || dm->d / 8 < NN_ATTN_GROUP || dm->d > 256) why = "head_dim";
    else if (dm->R > 32 || (dm->H * dm->R) % 4) why = "d_rel";
    /* local layers take bias extent W (§3.3), which must index inside rel_logits_proj's X columns */
    else if (dm->W < 1 || dm->W > dm->X) why = "sliding window wider than rel_extent";
    else if (dm->D % 32) why = "hidden_size not a multiple of 32";
    else if (dm->I % 32) why = "intermediate_size not a multiple of 32";
    else if (dm->E > NN_ROUTER_MAX_E || dm->k > NN_MOE_MAX_K || dm->k > dm->E || dm->k < 1) why = "expert counts";
    else if (dm->rank % 8 || !pow2(dm->rank / 8) || dm->rank / 8 > 32) why = "loop gate rank";
    else if (dm->Vu > dm->V || dm->Vu < 1) why = "vocabulary";
    /* moe.h and moe_prefill.metal hardcode the expert activation's softcaps */
    else if (c->mlp_gate_softcap != 4.0 || c->mlp_up_softcap != 25.0) why = "mlp softcaps other than 4 and 25";
    if (why) return fail(NN_E_UNSUPPORTED, err, errlen, "config not supported by the kernels: %s", why);
    return 0;
}

static int chunk_of(const nn_weights_t *w, uint64_t off, uint64_t n) {
    for (int i = 0; i < w->n_chunks; i++)
        if (off >= w->cstart[i] && off + n <= w->cend[i]) return i;
    return -1;
}

static void fmt_shape(char *s, size_t n, int ndim, const int64_t *shape) {
    int k = snprintf(s, n, "[");
    for (int i = 0; i < ndim && k > 0 && (size_t)k < n; i++)
        k += snprintf(s + k, n - (size_t)k, i ? ", %lld" : "%lld", (long long)shape[i]);
    if (k > 0 && (size_t)k < n) snprintf(s + k, n - (size_t)k, "]");
}

/* NVFP4 and u2h scales are e4m3fn, whose 0x7F and 0xFF codes are NaN. The scale decoders no longer
 * test for them, so scan them here, 8 bytes at a time. */
typedef struct {
    const char *name;
    char own_name[96];
    const uint8_t *p;
    uint64_t n;
    size_t bad; /* first NaN byte, or SIZE_MAX */
} scale_span_t;

static size_t scan_scale_span(const uint8_t *p, uint64_t n) {
    const uint64_t low7 = 0x7f7f7f7f7f7f7f7full, ones = 0x0101010101010101ull, high = 0x8080808080808080ull;
    uint64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        memcpy(&v, p + i, 8);
        if (((v & low7) + ones) & high)
            for (uint64_t j = i; j < i + 8; j++)
                if ((p[j] & 0x7f) == 0x7f) return (size_t)j;
    }
    for (; i < n; i++)
        if ((p[i] & 0x7f) == 0x7f) return (size_t)i;
    return SIZE_MAX;
}

typedef struct {
    scale_span_t *spans;
    int n;
    _Atomic int next;
} scale_scan_t;

static void *scale_scan_worker(void *arg) {
    scale_scan_t *q = arg;
    for (int i; (i = atomic_fetch_add(&q->next, 1)) < q->n;)
        q->spans[i].bad = scan_scale_span(q->spans[i].p, q->spans[i].n);
    return NULL;
}

static int verify_scales(nn_weights_t *w, char *err, size_t errlen) {
    const nnq_file_t *f = w->f;
    const int64_t E = f->cfg.n_routed_experts;
    const size_t cap = (size_t)f->n_tensors + (size_t)f->cfg.num_hidden_layers * (size_t)E * 2;
    scale_span_t *spans = calloc(cap ? cap : 1, sizeof *spans);
    if (!spans) return fail(NN_E_IO, err, errlen, "out of memory");
    int n = 0;
    for (int i = 0; i < f->n_tensors; i++) {
        const nnq_tensor_t *t = &f->tensors[i];
        if ((t->format != NNQ_NVFP4 && t->format != NNQ_U2H) || !t->scales.nbytes) continue;
        spans[n++] = (scale_span_t){.name = t->name, .p = nnq_scales(f, t), .n = t->scales.nbytes, .bad = SIZE_MAX};
    }
    for (int l = 0; l < f->cfg.num_hidden_layers; l++) {
        const nnq_experts_t *x = nnq_experts(f, l);
        if (!x || x->format != NNQ_NVFP4) continue;
        for (int e = 0; e < E; e++) {
            const uint8_t *b = nnq_expert_block(f, x, e);
            scale_span_t *s = &spans[n++];
            snprintf(s->own_name, sizeof s->own_name, "layers.%d.mlp.experts.%d.w13", l, e);
            s->name = s->own_name;
            s->p = b + x->w13_scales.off;
            s->n = x->w13_scales.nbytes;
            s->bad = SIZE_MAX;
            s = &spans[n++];
            snprintf(s->own_name, sizeof s->own_name, "layers.%d.mlp.experts.%d.w2", l, e);
            s->name = s->own_name;
            s->p = b + x->w2_scales.off;
            s->n = x->w2_scales.nbytes;
            s->bad = SIZE_MAX;
        }
    }
    if (n) {
        int threads = (int)sysconf(_SC_NPROCESSORS_ONLN);
        if (threads > n) threads = n;
        if (threads > 64) threads = 64;
        scale_scan_t q = {.spans = spans, .n = n};
        pthread_t th[64];
        int started = 0;
        for (; started < threads - 1; started++)
            if (pthread_create(&th[started], NULL, scale_scan_worker, &q) != 0) break;
        scale_scan_worker(&q);
        for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
    }
    int rc = 0;
    for (int i = 0; i < n && rc == 0; i++)
        if (spans[i].bad != SIZE_MAX)
            rc = fail(NN_E_FORMAT, err, errlen, "tensor %s: e4m3 scale byte 0x%02x is a NaN code", spans[i].name,
                      spans[i].p[spans[i].bad]);
    free(spans);
    return rc;
}

/* Resolves the tensor named by fmt..., which must have one of the formats in fmts and the shape
 * [d0] / [d0, d1] / [d0, d1, d2] (ndim 1..3). */
static int resolve(nn_weights_t *w,
                   nn_wt_t *o,
                   int fmts,
                   int ndim,
                   int64_t d0,
                   int64_t d1,
                   int64_t d2,
                   char *err,
                   size_t errlen,
                   const char *fmt,
                   ...) __attribute__((format(printf, 10, 11)));
static int resolve(nn_weights_t *w,
                   nn_wt_t *o,
                   int fmts,
                   int ndim,
                   int64_t d0,
                   int64_t d1,
                   int64_t d2,
                   char *err,
                   size_t errlen,
                   const char *fmt,
                   ...) {
    char name[160];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof name, fmt, ap);
    va_end(ap);
    const nnq_tensor_t *t = nnq_find(w->f, name);
    if (!t) return fail(NN_E_FORMAT, err, errlen, "tensor %s is missing", name);
    if (!(fmts & (1 << t->format)))
        return fail(NN_E_UNSUPPORTED, err, errlen, "tensor %s: format %s is not supported here", name,
                    nnq_format_name(t->format));
    const int64_t want[3] = {d0, d1, d2};
    int ok = t->ndim == ndim;
    for (int i = 0; ok && i < ndim; i++) ok = t->shape[i] == want[i];
    if (!ok) {
        char got[96], exp[96];
        fmt_shape(got, sizeof got, t->ndim, t->shape);
        fmt_shape(exp, sizeof exp, ndim, want);
        return fail(NN_E_FORMAT, err, errlen, "tensor %s: shape %s, expected %s", name, got, exp);
    }
    if (t->format == NNQ_MXFP8) {
        const uint8_t *sc = nnq_scales(w->f, t);
        uint8_t mx = 0;
        for (uint64_t i = 0; i < t->scales.nbytes; i++) mx = sc[i] > mx ? sc[i] : mx;
        if (mx >= NN_UE8M0_LIMIT)
            return fail(NN_E_FORMAT, err, errlen, "tensor %s: ue8m0 scale %u is out of range (at most %d)", name, mx,
                        NN_UE8M0_LIMIT - 1);
    }
    const int c = chunk_of(w, t->data.off, t->data.nbytes);
    const int cs = t->scales.nbytes ? chunk_of(w, t->scales.off, t->scales.nbytes) : c;
    if (c < 0 || cs < 0) return fail(NN_E_FORMAT, err, errlen, "tensor %s lies outside the wrapped regions", name);
    *o = (nn_wt_t){
        .buf = w->chunk[c],
        .sbuf = w->chunk[cs],
        .off = t->data.off - w->cstart[c],
        .soff = (t->scales.nbytes ? t->scales.off : t->data.off) - w->cstart[cs],
        .fmt = t->format,
        .rows = d0,
        .cols = ndim > 1 ? d1 : 1,
        .factor = t->factor,
    };
    return 0;
}

static int wrap_regions(nn_weights_t *w, nn_gpu_t *g, size_t max_chunk, char *err, size_t errlen) {
    const size_t page = (size_t)getpagesize();
    const size_t dev_max = (size_t)g->dev.maxBufferLength / page * page;
    if (max_chunk == 0 || max_chunk > dev_max) max_chunk = dev_max;
    const nnq_file_t *f = w->f;
    for (int i = 0; i < f->n_regions;) {
        const uint64_t start = f->regions[i].offset;
        if (start % page) return fail(NN_E_FORMAT, err, errlen, "region at %llu is not page aligned", start);
        uint64_t end = start + f->regions[i].nbytes;
        if (end - start > dev_max)
            return fail(NN_E_UNSUPPORTED, err, errlen, "region at %llu (%llu bytes) exceeds the %zu-byte buffer limit",
                        start, f->regions[i].nbytes, dev_max);
        for (i++; i < f->n_regions && f->regions[i].offset + f->regions[i].nbytes - start <= max_chunk; i++)
            end = f->regions[i].offset + f->regions[i].nbytes;
        if (w->n_chunks == NN_MAX_CHUNKS)
            return fail(NN_E_UNSUPPORTED, err, errlen, "more than %d weight buffers", NN_MAX_CHUNKS);
        id<MTLBuffer> b = nn_gpu_wrap(g, f->map + start, (size_t)(end - start));
        if (!b) return fail(NN_E_GPU, err, errlen, "cannot wrap file bytes [%llu, %llu) in a Metal buffer", start, end);
        w->chunk[w->n_chunks] = b;
        w->cstart[w->n_chunks] = start;
        w->cend[w->n_chunks++] = end;
        w->bytes += (size_t)(end - start);
    }
    return 0;
}

static int load_msgq(nn_weights_t *w, nn_gpu_t *g, char *err, size_t errlen) {
    const int64_t D = w->dm.D, n = 2 * NN_LOOP_LAYERS;
    nn_wt_t q, kv;
    int rc;
    if ((rc = resolve(w, &q, F_F32, 2, n, D, 0, err, errlen, "middle_cycle_cross_pass_queries")) ||
        (rc = resolve(w, &kv, F_F32, 2, n, D, 0, err, errlen, "middle_cycle_cross_pass_kv_queries")))
        return rc;
    w->msgq = nn_gpu_alloc(g, (size_t)(4 * NN_LOOP_LAYERS * D) * 4, 0);
    if (!w->msgq) return fail(NN_E_GPU, err, errlen, "message query buffer allocation failed");
    const float *pq = (const float *)((const uint8_t *)q.buf.contents + q.off);
    const float *pkv = (const float *)((const uint8_t *)kv.buf.contents + kv.off);
    float *dst = w->msgq.contents;
    for (int j = 0; j < NN_LOOP_LAYERS; j++) {
        /* §2.1: Qmsg[j] = [cpq[2j], cpkv[2j], cpkv[2j+1], cpq[2j+1]] */
        const float *src[4] = {pq + 2 * j * D, pkv + 2 * j * D, pkv + (2 * j + 1) * D, pq + (2 * j + 1) * D};
        for (int r = 0; r < 4; r++) memcpy(dst + (4 * j + r) * D, src[r], (size_t)D * 4);
    }
    return 0;
}

static int load_experts(nn_weights_t *w, nn_layer_wt_t *L, int l, char *err, size_t errlen) {
    const nnq_experts_t *x = nnq_experts(w->f, l);
    const int64_t E = w->dm.E;
    if (!x || (x->format != NNQ_NVFP4 && x->format != NNQ_MXFP8))
        return fail(NN_E_FORMAT, err, errlen, "layer %d: no expert block", l);
    if (x->stride > UINT32_MAX)
        return fail(NN_E_UNSUPPORTED, err, errlen, "layer %d: expert stride %llu too large", l, x->stride);
    const int c = chunk_of(w, x->offset, (uint64_t)E * x->stride);
    if (c < 0) return fail(NN_E_FORMAT, err, errlen, "layer %d: experts lie outside the wrapped regions", l);
    L->xfmt = x->format == NNQ_NVFP4 ? NN_QFMT_NVFP4 : NN_QFMT_MXFP8;
    const uint64_t base = x->offset - w->cstart[c];
    L->w13 = (nn_wt_t){.buf = w->chunk[c],
                       .sbuf = w->chunk[c],
                       .off = base + x->w13_codes.off,
                       .soff = base + x->w13_scales.off,
                       .fmt = x->format,
                       .rows = 2 * w->dm.I,
                       .cols = w->dm.D};
    L->w2 = (nn_wt_t){.buf = w->chunk[c],
                      .sbuf = w->chunk[c],
                      .off = base + x->w2_codes.off,
                      .soff = base + x->w2_scales.off,
                      .fmt = x->format,
                      .rows = w->dm.D,
                      .cols = w->dm.I};
    L->w13_stride = L->w13_sstride = L->w2_stride = L->w2_sstride = (uint32_t)x->stride;
    if (L->xfmt != NN_QFMT_NVFP4) return 0;
    return resolve(w, &L->factors, F_F32, 2, 2, E, 0, err, errlen, "%s", x->factors->name);
}

/* The message-gate kernels reach controller g's matrices at a fixed byte stride from controller 0's,
 * as the converter lays them out: one stride per matrix role for the data and one for the scales,
 * forget and gain sharing theirs. */
static int ctl_strides(nn_layer_wt_t *L, int l, char *err, size_t errlen) {
    static const char *const role[3] = {"down", "forget", "gain"};
    const nn_wt_t *const t[3] = {L->ctl_down, L->ctl_forget, L->ctl_gain};
    int64_t dd[3], ds[3];
    for (int r = 0; r < 3; r++) {
        dd[r] = (int64_t)t[r][1].off - (int64_t)t[r][0].off;
        ds[r] = (int64_t)t[r][1].soff - (int64_t)t[r][0].soff;
        int ok = dd[r] > 0 && ds[r] > 0 && dd[r] <= INT32_MAX && ds[r] <= INT32_MAX;
        for (int g = 1; ok && g < 4; g++)
            ok = t[r][g].buf == t[r][0].buf && t[r][g].sbuf == t[r][0].sbuf &&
                 t[r][g].off == t[r][0].off + (uint64_t)(g * dd[r]) &&
                 t[r][g].soff == t[r][0].soff + (uint64_t)(g * ds[r]);
        if (!ok)
            return fail(NN_E_UNSUPPORTED, err, errlen,
                        "layers.%d.controllers: the %s matrices are not at a fixed stride", l, role[r]);
    }
    if (dd[1] != dd[2] || ds[1] != ds[2])
        return fail(NN_E_UNSUPPORTED, err, errlen, "layers.%d.controllers: forget and gain strides differ", l);
    L->ctl_stride[0] = (uint32_t)dd[0];
    L->ctl_sstride[0] = (uint32_t)ds[0];
    L->ctl_stride[1] = (uint32_t)dd[1];
    L->ctl_sstride[1] = (uint32_t)ds[1];
    return 0;
}

static int load_layer(nn_weights_t *w, int l, char *err, size_t errlen) {
    const nn_dims_t *m = &w->dm;
    nn_layer_wt_t *L = &w->layer[l];
    const int64_t D = m->D, Dq = m->H * m->d, Dkv = m->G * m->d;
    L->global = nn_layer_global(l);
    L->loop = l >= NN_LOOP_START && l < NN_LOOP_END;
    int rc;
#define R(o, f, nd, a, b, c, ...)                                                                                      \
    if ((rc = resolve(w, o, f, nd, a, b, c, err, errlen, "layers.%d." __VA_ARGS__))) return rc
    R(&L->uq, F_SEG, 2, 2 * Dq + m->H * m->R + m->H, D, 0, "attn.uq_fused", l);
    R(&L->wk, F_SEG, 2, Dkv, D, 0, "attn.wk_dv.weight", l);
    R(&L->wv, F_SEG, 2, Dkv, D, 0, "attn.wv_dv.weight", l);
    R(&L->wo, F_SEG, 2, D, Dq, 0, "attn.wo_ud.weight", l);
    R(&L->rel_proj, F_BF16, 2, m->R, m->X, 0, "attn.rel_logits_proj.proj", l);
    R(&L->rel_scale, F_BF16, 2, m->H, m->R, 0, "attn.rel_l2_clip.scale", l);
    R(&L->q_scale, F_BF16, 2, m->H, m->d, 0, "attn.q_l2_clip.scale", l);
    if (L->global) {
        R(&L->k_conv, F_BF16, 2, 4, Dkv, 0, "attn.k_sconv.static_w", l);
        R(&L->v_conv, F_BF16, 2, 4, Dkv, 0, "attn.v_sconv.static_w", l);
        R(&L->k_dyn, F_SEG, 2, m->G * 4, D, 0, "attn.k_sconv.weight_proj", l);
        R(&L->v_dyn, F_SEG, 2, m->G * 4, D, 0, "attn.v_sconv.weight_proj", l);
        R(&L->in_norm[0], F_BF16, 1, D, 0, 0, "q_input_norm.weight", l);
        R(&L->in_norm[1], F_BF16, 1, D, 0, 0, "k_input_norm.weight", l);
        R(&L->in_norm[2], F_BF16, 1, D, 0, 0, "v_input_norm.weight", l);
    } else {
        R(&L->k_conv, F_BF16, 3, Dkv, 1, 4, "attn.k_sconv.weight", l);
        R(&L->v_conv, F_BF16, 3, Dkv, 1, 4, "attn.v_sconv.weight", l);
        R(&L->in_norm[0], F_BF16, 1, D, 0, 0, "attn_norm.weight", l);
        L->in_norm[1] = L->in_norm[2] = L->in_norm[0];
    }
    R(&L->attn_sconv, F_BF16, 3, D, 1, 4, "attn_sconv.weight", l);
    R(&L->mlp_norm, F_BF16, 1, D, 0, 0, "mlp_norm.weight", l);
    R(&L->mlp_sconv, F_BF16, 3, D, 1, 4, "mlp_sconv.weight", l);
    R(&L->router_w, F_BF16, 2, m->E, D, 0, "mlp.gate.weight", l);
    R(&L->router_b, F_F32, 1, m->E, 0, 0, "mlp.gate.bias", l);
    if (L->loop) {
        static const char *const ctl[4] = {"attn", "k", "v", "mlp"};
        const int f = m->rank % 16 ? F_BF16 : F_BF16 | F_NVFP4;
        for (int c = 0; c < 4; c++) {
            R(&L->ctl_down[c], f, 2, m->rank, 2 * D, 0, "controllers.%s.down_weight", l, ctl[c]);
            R(&L->ctl_forget[c], f, 2, D, m->rank, 0, "controllers.%s.forget_weight", l, ctl[c]);
            R(&L->ctl_gain[c], f, 2, D, m->rank, 0, "controllers.%s.gain_weight", l, ctl[c]);
            if (L->ctl_down[c].fmt != L->ctl_down[0].fmt || L->ctl_forget[c].fmt != L->ctl_down[0].fmt ||
                L->ctl_gain[c].fmt != L->ctl_down[0].fmt)
                return fail(NN_E_UNSUPPORTED, err, errlen, "layers.%d.controllers: mixed bf16 / nvfp4 formats", l);
        }
        if ((rc = ctl_strides(L, l, err, errlen))) return rc;
    }
#undef R
    /* attn_queries.N belongs to layer N + 1 (ambiguity 10) */
    if (l > 0) {
        if (L->global)
            rc = resolve(w, &L->attn_query, F_F32, 2, 3, D, 0, err, errlen, "attn_res.attn_queries.%d", l - 1);
        else rc = resolve(w, &L->attn_query, F_F32, 1, D, 0, 0, err, errlen, "attn_res.attn_queries.%d", l - 1);
        if (rc) return rc;
    }
    if ((rc = resolve(w, &L->mlp_query, F_F32, 1, D, 0, 0, err, errlen, "attn_res.mlp_queries.%d", l))) return rc;
    return load_experts(w, L, l, err, errlen);
}

int nn_weights_open(nn_weights_t **out, nn_gpu_t *g, const char *path, size_t max_chunk, char *err, size_t errlen) {
    *out = NULL;
    nn_weights_t *w = calloc(1, sizeof *w);
    if (!w) return fail(NN_E_IO, err, errlen, "out of memory");
    int rc = nnq_open(&w->f, path, err, errlen);
    if (rc == NN_OK) rc = check_dims(&w->f->cfg, &w->dm, err, errlen);
    if (rc == NN_OK) rc = verify_scales(w, err, errlen);
    if (rc == NN_OK) rc = wrap_regions(w, g, max_chunk, err, errlen);
    const int64_t D = w->dm.D;
    if (rc == NN_OK) rc = resolve(w, &w->embed, F_BF16 | F_NVFP4, 2, w->dm.V, D, 0, err, errlen, "embed.weight");
    if (rc == NN_OK) rc = resolve(w, &w->embed_norm, F_BF16, 1, D, 0, 0, err, errlen, "embed_norm.weight");
    if (rc == NN_OK) rc = resolve(w, &w->norm, F_BF16, 1, D, 0, 0, err, errlen, "norm.weight");
    if (rc == NN_OK) rc = resolve(w, &w->unembed, F_GEMV, 2, w->dm.Vu, D, 0, err, errlen, "unembed.weight");
    if (rc == NN_OK && nnq_find(w->f, "unembed.proxy_u2h")) {
        rc = resolve(w, &w->unembed_proxy, F_U2H, 2, w->dm.Vu, D, 0, err, errlen, "unembed.proxy_u2h");
        w->has_unembed_proxy = rc == NN_OK;
    }
    if (rc == NN_OK) rc = resolve(w, &w->out_query, F_F32, 1, D, 0, 0, err, errlen, "attn_res.output_query");
    if (rc == NN_OK) rc = load_msgq(w, g, err, errlen);
    for (int l = 0; rc == NN_OK && l < NN_LAYERS; l++) rc = load_layer(w, l, err, errlen);
    if (rc == NN_OK) {
        NSMutableArray<id<MTLBuffer>> *all = [NSMutableArray arrayWithCapacity:(NSUInteger)w->n_chunks + 1];
        for (int i = 0; i < w->n_chunks; i++) [all addObject:w->chunk[i]];
        [all addObject:w->msgq];
        w->residency = nn_gpu_residency_new(g, all, err, errlen);
        if (!w->residency) rc = NN_E_GPU;
    }
    if (rc != NN_OK) {
        nn_weights_free(w, g);
        return rc;
    }
    *out = w;
    return NN_OK;
}

void nn_weights_free(nn_weights_t *w, nn_gpu_t *g) {
    if (!w) return;
    if (w->residency) nn_gpu_residency_free(g, w->residency);
    w->residency = nil;
    for (int i = 0; i < w->n_chunks; i++) w->chunk[i] = nil;
    w->msgq = nil;
    nnq_close(w->f);
    free(w);
}
