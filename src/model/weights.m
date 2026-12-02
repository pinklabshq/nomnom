#include "model/weights.h"

#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <unistd.h>

#include "gpu/abi.h"
#include "nomnom/nomnom.h"

enum {
    F_BF16 = 1 << NN_FMT_BF16,
    F_F32 = 1 << NN_FMT_F32,
    F_NVFP4 = 1 << NN_FMT_NVFP4,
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

static uint64_t xtab_bytes(const nn_dims_t *dm) { return (uint64_t)NN_LAYERS * NN_XPARTS * (uint64_t)dm->E * 8; }

/* every limit the kernels put on the dimensions (src/gpu/abi.h) */
static int check_dims(const nn_config_t *c, nn_dims_t *dm, char *err, size_t errlen) {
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

static void fmt_shape(char *s, size_t n, int ndim, const int64_t *shape) {
    int k = snprintf(s, n, "[");
    for (int i = 0; i < ndim && k > 0 && (size_t)k < n; i++)
        k += snprintf(s + k, n - (size_t)k, i ? ", %lld" : "%lld", (long long)shape[i]);
    if (k > 0 && (size_t)k < n) snprintf(s + k, n - (size_t)k, "]");
}

/* NVFP4 scales are e4m3fn, whose 0x7F and 0xFF codes are NaN. The scale decoders no longer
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

/* Tensors bound in place must start 16-byte aligned: the kernels load weights as uint4. */
#define NN_WT_ALIGN 16
/* Tensors bound in place share a buffer when no more than this many unread bytes separate them, so
 * the checkpoint's other tensors (vision tower, MTP head) are never made resident. */
#define NN_WT_GAP (1ull << 20)
#define NN_OWN_ALIGN 256

static uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

void nn_weights_budget_layers(const nn_weights_t *w, nn_budget_layer_t layers[NN_LAYERS]) {
    for (int l = 0; l < NN_LAYERS; l++) {
        if (w->layer[l].xowned) {
            layers[l] =
                (nn_budget_layer_t){.xfmt = NN_QFMT_NVFP4, .bytes = w->layer[l].xbytes, .slot_bytes = 0, .fixed = 1};
            continue;
        }
        uint64_t bytes = 0, slot = 0;
        for (int p = 0; p < NN_XPARTS; p++) {
            bytes += w->layer[l].xsrc[p].raw * (uint64_t)w->dm.E;
            slot += align_up(w->layer[l].xsrc[p].raw, NN_WT_ALIGN);
        }
        layers[l] = (nn_budget_layer_t){.xfmt = w->layer[l].xfmt, .bytes = bytes, .slot_bytes = slot};
    }
}

static const hf_tensor_t *tensor(const nn_weights_t *w, const char *name) {
    char full[192];
    snprintf(full, sizeof full, "model.llm.%s", name);
    return hf_find(w->hf, full);
}

static int add_span(nn_weights_t *w, int shard, uint64_t lo, uint64_t hi, char *err, size_t errlen) {
    if (w->n_spans == w->cap_spans) {
        const int cap = w->cap_spans ? 2 * w->cap_spans : 256;
        nn_span_t *s = realloc(w->spans, (size_t)cap * sizeof *s);
        if (!s) return fail(NN_E_IO, err, errlen, "out of memory");
        w->spans = s;
        w->cap_spans = cap;
    }
    w->spans[w->n_spans++] = (nn_span_t){shard, lo, hi};
    return 0;
}

static int chunk_of(const nn_weights_t *w, int shard, uint64_t lo, uint64_t hi) {
    for (int i = 0; i < w->n_chunks; i++)
        if (w->cshard[i] == shard && lo >= w->cstart[i] && hi <= w->cend[i]) return i;
    return -1;
}

/* Reserves n bytes of the owned buffer; while binding, returns where to write them. */
static uint8_t *own_take(nn_weights_t *w, uint64_t n, uint64_t *off) {
    *off = w->own_at;
    w->own_at += align_up(n, NN_OWN_ALIGN);
    if (!w->binding) {
        w->own_bytes = w->own_at;
        return NULL;
    }
    return w->own_p + *off;
}

/* Registers one matrix for the compact quantization pass, which needs the owned buffer's addresses
 * and therefore only runs while binding. */
static int add_qmat(nn_weights_t *w,
                    const nn_qmat_t *m,
                    uint8_t *codes,
                    uint8_t *scales,
                    float *factor,
                    char *err,
                    size_t errlen,
                    const char *name) {
    if (!w->binding) return 0;
    if (m->K > NN_QROW_MAX)
        return fail(NN_E_UNSUPPORTED, err, errlen, "%s: %lld columns exceed the encoder's row limit", name,
                    (long long)m->K);
    if (w->n_qt == w->cap_qt) {
        const int cap = w->cap_qt ? 2 * w->cap_qt : 256;
        nn_qmat_task_t *q = realloc(w->qt, (size_t)cap * sizeof *q);
        if (!q) return fail(NN_E_IO, err, errlen, "out of memory");
        w->qt = q;
        w->cap_qt = cap;
    }
    nn_qmat_task_t *q = &w->qt[w->n_qt++];
    memset(q, 0, sizeof *q);
    q->m = *m;
    q->codes = codes;
    q->scales = scales;
    q->factor = factor;
    snprintf(q->name, sizeof q->name, "%s", name);
    /* row ranges of about 1M weights: the factor needs the whole matrix's amax, so the pass reduces
     * these back together before any code is written */
    const int mat = w->n_qt - 1;
    const int64_t K = m->K, per = K >= (1 << 20) ? 1 : (1 << 20) / K;
    const int64_t n = (m->N + per - 1) / per;
    if (w->n_qc + (int)n > w->cap_qc) {
        int cap = w->cap_qc ? w->cap_qc : 256;
        while (cap < w->n_qc + (int)n) cap *= 2;
        nn_qchunk_t *c = realloc(w->qc, (size_t)cap * sizeof *c);
        if (!c) return fail(NN_E_IO, err, errlen, "out of memory");
        w->qc = c;
        w->cap_qc = cap;
    }
    for (int64_t r = 0; r < m->N; r += per) {
        w->qc[w->n_qc++] = (nn_qchunk_t){.mat = mat, .r0 = r, .r1 = r + per < m->N ? r + per : m->N, .amax = 0};
    }
    return 0;
}

/* Compact precision: the np source pieces (row-stacked into one [N, K] matrix) quantized to NVFP4 at
 * open: codes [N, K/2] then scales [N, K/16] in the owned buffer, the factor over the whole matrix. */
static int quantize_matrix(nn_weights_t *w,
                           nn_wt_t *o,
                           const hf_tensor_t *const *src,
                           const int64_t *prows,
                           int np,
                           int64_t cols,
                           char *err,
                           size_t errlen,
                           const char *name) {
    if (np < 1 || np > 4) return fail(NN_E_UNSUPPORTED, err, errlen, "%s: %d source pieces", name, np);
    nn_qmat_t m = {.K = cols, .n_pieces = np};
    uint64_t bytes = 0;
    for (int i = 0; i < np; i++) {
        const hf_tensor_t *t = src[i];
        /* a piece may be the leading rows of its tensor, as the unembedding's unpadded vocabulary is */
        if (t->dtype != ST_BF16 || t->ndim != 2 || t->shape[0] < prows[i] || t->shape[1] != cols)
            return fail(NN_E_FORMAT, err, errlen, "tensor %s: expected bf16 [%lld, %lld]", t->name, (long long)prows[i],
                        (long long)cols);
        m.piece[i] = (nn_qsrc_t){.fmt = NN_QSRC_BF16, .scales = NULL, .data = t->data, .rows = prows[i]};
        m.N += prows[i];
        bytes += (uint64_t)prows[i] * (uint64_t)cols * 2;
    }
    if (!m.N || cols % 16 || cols > NN_QROW_MAX)
        return fail(NN_E_UNSUPPORTED, err, errlen, "%s: %lldx%lld cannot be quantized to NVFP4", name, (long long)m.N,
                    (long long)cols);
    const uint64_t nd = (uint64_t)m.N * (uint64_t)cols / 2, ns = (uint64_t)m.N * (uint64_t)cols / 16;
    uint64_t co, so;
    uint8_t *codes = own_take(w, nd, &co);
    uint8_t *scales = own_take(w, ns, &so);
    *o = (nn_wt_t){.fmt = NN_FMT_NVFP4, .rows = m.N, .cols = cols, .factor = 1.0f};
    w->compact_saving += bytes > nd + ns ? bytes - (nd + ns) : 0;
    if (!w->binding) return 0;
    o->buf = o->sbuf = w->own;
    o->off = co;
    o->soff = so;
    return add_qmat(w, &m, codes, scales, &o->factor, err, errlen, name);
}

typedef struct {
    nn_weights_t *w;
    int phase; /* 0: amax, 1: codes and scales */
    _Atomic int next;
} qrun_t;

static void *quant_chunk_worker(void *arg) {
    qrun_t *r = arg;
    nn_weights_t *w = r->w;
    for (int i; (i = atomic_fetch_add(&r->next, 1)) < w->n_qc;) {
        const nn_qchunk_t *c = &w->qc[i];
        const nn_qmat_task_t *t = &w->qt[c->mat];
        if (r->phase == 0) w->qc[i].amax = nn_qmat_amax(&t->m, c->r0, c->r1);
        else nn_nvfp4_rows(&t->m, *t->factor, c->r0, c->r1, t->codes, t->scales);
    }
    return NULL;
}

/* Runs one phase of the chunk list on every CPU, the calling thread included. */
static void quant_chunks(nn_weights_t *w, int phase) {
    int n = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 64) n = 64;
    if (n > w->n_qc) n = w->n_qc;
    if (n < 1) n = 1;
    qrun_t r = {.w = w, .phase = phase};
    pthread_t th[64];
    int started = 0;
    for (; started < n - 1; started++)
        if (pthread_create(&th[started], NULL, quant_chunk_worker, &r) != 0) break;
    quant_chunk_worker(&r);
    for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
}

typedef struct {
    int fd;
    uint64_t off, len;
} qread_t;

/* Reads the checkpoint bytes at p..p+len into the page cache as large reads, queued per shard. */
static void queue_read(const nn_weights_t *w, const void *p, uint64_t len, qread_t **v, int *n, int *cap, int *fds) {
    const uint8_t *b = p;
    for (int i = 0; i < w->hf->n_shards; i++) {
        const hf_shard_t *sh = &w->hf->shards[i];
        if (b < sh->map || b + len > sh->map + sh->size || fds[i] < 0) continue;
        const uint64_t piece = 8ull << 20;
        for (uint64_t at = 0; at < len; at += piece) {
            if (*n == *cap) {
                const int c2 = *cap ? 2 * *cap : 256;
                qread_t *q = realloc(*v, (size_t)c2 * sizeof *q);
                if (!q) return;
                *v = q;
                *cap = c2;
            }
            (*v)[(*n)++] = (qread_t){fds[i], (uint64_t)(b - sh->map) + at, len - at < piece ? len - at : piece};
        }
        return;
    }
}

/* The sources are mapped checkpoint pages a cold open would fault in one page at a time from every
 * worker; reading them first in 8 MB pieces, many at once, runs the SSD at its full rate. */
static void warm_sources(const nn_weights_t *w) {
    int fds[HF_MAX_SHARDS];
    for (int i = 0; i < HF_MAX_SHARDS; i++) fds[i] = i < w->hf->n_shards ? open(w->hf->shards[i].path, O_RDONLY) : -1;
    qread_t *v = NULL;
    int n = 0, cap = 0;
    for (int i = 0; i < w->n_qt; i++)
        for (int j = 0; j < w->qt[i].m.n_pieces; j++) {
            const nn_qsrc_t *q = &w->qt[i].m.piece[j];
            const uint64_t e = (uint64_t)q->rows * (uint64_t)w->qt[i].m.K;
            queue_read(w, q->data,
                       q->fmt == NN_QSRC_MXFP8 ? e
                       : q->fmt == NN_QSRC_F32 ? 4 * e
                                               : 2 * e,
                       &v, &n, &cap, fds);
            if (q->scales) queue_read(w, q->scales, e / 32, &v, &n, &cap, fds);
        }
    if (n)
        dispatch_apply((size_t)n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            static __thread uint8_t *buf;
            if (!buf) buf = malloc(8u << 20);
            if (buf) (void)!pread(v[i].fd, buf, (size_t)v[i].len, (off_t)v[i].off);
        });
    free(v);
    for (int i = 0; i < HF_MAX_SHARDS; i++)
        if (fds[i] >= 0) close(fds[i]);
}

/* Quantizes every registered matrix: amax over all rows sets each factor, then the codes and scales.
 * The bytes do not depend on the thread count. */
static int quantize_all(nn_weights_t *w, char *err, size_t errlen) {
    if (!w->n_qt) return 0;
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    warm_sources(w);
    quant_chunks(w, 0);
    for (int i = 0; i < w->n_qc; i++) {
        nn_qmat_task_t *t = &w->qt[w->qc[i].mat];
        t->amax = t->amax < 0 || w->qc[i].amax < 0 ? -1 : fmax(t->amax, w->qc[i].amax);
    }
    for (int i = 0; i < w->n_qt; i++) {
        nn_qmat_task_t *t = &w->qt[i];
        if (t->amax < 0) return fail(NN_E_FORMAT, err, errlen, "tensor %s holds a value that is not finite", t->name);
        *t->factor = nn_nvfp4_factor(t->amax);
    }
    quant_chunks(w, 1);
    clock_gettime(CLOCK_MONOTONIC, &b);
    w->quant_s = (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) / 1e9;
    return 0;
}

/* Compact precision: the four MXFP8 expert parts of layer l requantized to NVFP4, one factor per
 * expert and matrix, into owned buffers the layer keeps resident. The bindings follow NN_XPART_*:
 * w13 codes, w13 scales, w2 codes, w2 scales. */
static int
quantize_experts(nn_weights_t *w, nn_layer_wt_t *L, int l, const hf_tensor_t *const t[4], char *err, size_t errlen) {
    const int64_t E = w->dm.E, D = w->dm.D, I = w->dm.I;
    const int64_t rows[2] = {2 * I, D}, cols[2] = {D, I};
    uint64_t n[4], off[4];
    uint8_t *dst[4];
    for (int k = 0; k < 2; k++) {
        n[2 * k] = (uint64_t)rows[k] * (uint64_t)cols[k] / 2;
        n[2 * k + 1] = (uint64_t)rows[k] * (uint64_t)cols[k] / 16;
    }
    uint64_t total = 0;
    for (int p = 0; p < NN_XPARTS; p++) {
        dst[p] = own_take(w, n[p] * (uint64_t)E, &off[p]);
        total += n[p] * (uint64_t)E;
    }
    uint64_t foff;
    uint8_t *fdst = own_take(w, (uint64_t)(2 * E) * 4, &foff);
    L->xfmt = NN_QFMT_NVFP4;
    L->xresident = 1;
    L->xowned = 1;
    L->xbytes = total;
    memset(L->xsrc, 0, sizeof L->xsrc);
    L->factors = (nn_wt_t){.fmt = NN_FMT_F32, .rows = 2, .cols = E, .factor = 1.0f};
    uint64_t src = 0;
    for (int p = 0; p < NN_XPARTS; p++) src += t[p]->nbytes;
    w->compact_saving += src > total ? src - total : 0;
    if (!w->binding) return 0;
    L->factors.buf = L->factors.sbuf = w->own;
    L->factors.off = L->factors.soff = foff;
    uint64_t *tab = (uint64_t *)w->xtab.contents + (uint64_t)l * NN_XPARTS * E;
    for (int p = 0; p < NN_XPARTS; p++) {
        const uint64_t base = w->own.gpuAddress + off[p];
        for (int64_t e = 0; e < E; e++) tab[p * E + e] = base + (uint64_t)e * n[p];
    }
    for (int64_t e = 0; e < E; e++)
        for (int k = 0; k < 2; k++) {
            nn_qmat_t m = {
                .n_pieces = 1,
                .N = rows[k],
                .K = cols[k],
                .piece = {{.fmt = NN_QSRC_MXFP8,
                           .data = (const uint8_t *)t[2 * k]->data + (uint64_t)e * (t[2 * k]->nbytes / (uint64_t)E),
                           .scales =
                               (const uint8_t *)t[2 * k + 1]->data + (uint64_t)e * (t[2 * k + 1]->nbytes / (uint64_t)E),
                           .rows = rows[k]}},
            };
            char name[96];
            snprintf(name, sizeof name, "layers.%d.mlp.experts.%s[%lld]", l, k ? "w2" : "w13", (long long)e);
            float *factor = ((float *)fdst) + k * E + e;
            const int rc = add_qmat(w, &m, dst[2 * k] + (uint64_t)e * n[2 * k],
                                    dst[2 * k + 1] + (uint64_t)e * n[2 * k + 1], factor, err, errlen, name);
            if (rc) return rc;
        }
    return 0;
}

static int fmt_of(st_dtype_t dt) { return dt == ST_BF16 ? NN_FMT_BF16 : dt == ST_F32 ? NN_FMT_F32 : 0; }
/* Finds the tensor named by fmt..., which must have one of the formats in fmts and the shape
 * [d0] / [d0, d1] / [d0, d1, d2] (ndim 1..3), except that a 2-D tensor may hold more rows than d0,
 * of which only the first d0 are read. */
static int lookup(nn_weights_t *w,
                  const hf_tensor_t **out,
                  int fmts,
                  int ndim,
                  int64_t d0,
                  int64_t d1,
                  int64_t d2,
                  int prefix_rows,
                  char *err,
                  size_t errlen,
                  const char *fmt,
                  va_list ap) __attribute__((format(printf, 11, 0)));
static int lookup(nn_weights_t *w,
                  const hf_tensor_t **out,
                  int fmts,
                  int ndim,
                  int64_t d0,
                  int64_t d1,
                  int64_t d2,
                  int prefix_rows,
                  char *err,
                  size_t errlen,
                  const char *fmt,
                  va_list ap) {
    char name[160];
    vsnprintf(name, sizeof name, fmt, ap);
    const hf_tensor_t *t = tensor(w, name);
    if (!t) return fail(NN_E_FORMAT, err, errlen, "tensor %s is missing", name);
    const int f = fmt_of(t->dtype);
    if (!f || !(fmts & (1 << f)))
        return fail(NN_E_UNSUPPORTED, err, errlen, "tensor %s: dtype %s is not supported here", name,
                    st_dtype_name(t->dtype));
    const int64_t want[3] = {d0, d1, d2};
    int ok = t->ndim == ndim;
    for (int i = 0; ok && i < ndim; i++) ok = i == 0 && prefix_rows ? t->shape[0] >= want[0] : t->shape[i] == want[i];
    if (!ok) {
        char got[96], exp[96];
        fmt_shape(got, sizeof got, t->ndim, t->shape);
        fmt_shape(exp, sizeof exp, ndim, want);
        return fail(NN_E_FORMAT, err, errlen, "tensor %s: shape %s, expected %s", name, got, exp);
    }
    *out = t;
    return 0;
}

/* Binds n bytes of t's data in place, or copies them into the owned buffer when t is misaligned. */
static int bind(nn_weights_t *w, nn_wt_t *o, const hf_tensor_t *t, uint64_t n, char *err, size_t errlen) {
    if (t->offset % NN_WT_ALIGN) {
        uint64_t off;
        uint8_t *dst = own_take(w, n, &off);
        if (dst) {
            memcpy(dst, t->data, n);
            o->buf = o->sbuf = w->own;
            o->off = o->soff = off;
        }
        return 0;
    }
    if (!w->binding) return add_span(w, t->shard_index, t->offset, t->offset + n, err, errlen);
    const int c = chunk_of(w, t->shard_index, t->offset, t->offset + n);
    if (c < 0) return fail(NN_E_FORMAT, err, errlen, "tensor %s lies outside the wrapped spans", t->name);
    o->buf = o->sbuf = w->chunk[c];
    o->off = o->soff = t->offset - w->cstart[c];
    return 0;
}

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
    va_list ap;
    va_start(ap, fmt);
    const hf_tensor_t *t = NULL;
    int rc = lookup(w, &t, fmts, ndim, d0, d1, d2, 0, err, errlen, fmt, ap);
    va_end(ap);
    if (rc) return rc;
    const uint64_t esz = t->dtype == ST_BF16 ? 2 : 4;
    const uint64_t n = (uint64_t)d0 * (uint64_t)(ndim > 1 ? d1 : 1) * (uint64_t)(ndim > 2 ? d2 : 1) * esz;
    *o = (nn_wt_t){.fmt = fmt_of(t->dtype), .rows = d0, .cols = ndim > 1 ? d1 : 1, .factor = 1.0f};
    return bind(w, o, t, n, err, errlen);
}

/* A BF16 [rows, cols] read from the first rows of a 2-D tensor that may hold more. */
static int
resolve_rows(nn_weights_t *w, nn_wt_t *o, int64_t rows, int64_t cols, char *err, size_t errlen, const char *fmt, ...)
    __attribute__((format(printf, 7, 8)));
static int
resolve_rows(nn_weights_t *w, nn_wt_t *o, int64_t rows, int64_t cols, char *err, size_t errlen, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    const hf_tensor_t *t = NULL;
    int rc = lookup(w, &t, F_BF16, 2, rows, cols, 0, 1, err, errlen, fmt, ap);
    va_end(ap);
    if (rc) return rc;
    *o = (nn_wt_t){.fmt = NN_FMT_BF16, .rows = rows, .cols = cols, .factor = 1.0f};
    return bind(w, o, t, (uint64_t)rows * (uint64_t)cols * 2, err, errlen);
}

/* Compact precision: the tensor named by fmt..., a bf16 [d0, d1], quantized to NVFP4 at open. */
static int
resolve_quant(nn_weights_t *w, nn_wt_t *o, int64_t d0, int64_t d1, char *err, size_t errlen, const char *fmt, ...)
    __attribute__((format(printf, 7, 8)));
static int
resolve_quant(nn_weights_t *w, nn_wt_t *o, int64_t d0, int64_t d1, char *err, size_t errlen, const char *fmt, ...) {
    char name[160];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof name, fmt, ap);
    va_end(ap);
    const hf_tensor_t *t = tensor(w, name);
    if (!t) return fail(NN_E_FORMAT, err, errlen, "tensor %s is missing", name);
    return quantize_matrix(w, o, &t, &d0, 1, d1, err, errlen, name);
}

/* The input embedding. Cache mode keeps it in the shard map instead: embed_src locates its rows,
 * and no span or owned copy is planned. Compact precision always quantizes it, so it stays resident. */
static int resolve_embed(nn_weights_t *w, char *err, size_t errlen) {
    const hf_tensor_t *t = tensor(w, "embed.weight");
    if (!t) return fail(NN_E_FORMAT, err, errlen, "tensor embed.weight is missing");
    if (t->dtype != ST_BF16 || t->ndim != 2 || t->shape[0] != w->dm.V || t->shape[1] != w->dm.D)
        return fail(NN_E_FORMAT, err, errlen, "tensor %s: expected bf16 [%lld, %lld]", t->name, (long long)w->dm.V,
                    (long long)w->dm.D);
    const uint64_t row = (uint64_t)w->dm.D * 2;
    w->embed_bytes = row * (uint64_t)w->dm.V;
    if (w->compact) {
        const int64_t rows = w->dm.V;
        return quantize_matrix(w, &w->embed, &t, &rows, 1, w->dm.D, err, errlen, "embed.weight");
    }
    w->embed = (nn_wt_t){.fmt = NN_FMT_BF16, .rows = w->dm.V, .cols = w->dm.D, .factor = 1.0f};
    w->embed_src = (nn_embed_src_t){.shard = t->shard_index, .off = t->offset, .row = row};
    if (w->xcached) return 0;
    return bind(w, &w->embed, t, w->embed_bytes, err, errlen);
}

/* The unembedding: only the first unpadded_vocab_size rows reach the logits (ambiguity 22). */
static int resolve_unembed(nn_weights_t *w, char *err, size_t errlen) {
    if (!w->compact) return resolve_rows(w, &w->unembed, w->dm.Vu, w->dm.D, err, errlen, "unembed.weight");
    const hf_tensor_t *t = tensor(w, "unembed.weight");
    if (!t) return fail(NN_E_FORMAT, err, errlen, "tensor unembed.weight is missing");
    if (t->dtype != ST_BF16 || t->ndim != 2 || t->shape[0] < w->dm.Vu || t->shape[1] != w->dm.D)
        return fail(NN_E_FORMAT, err, errlen, "tensor %s: expected bf16 [%lld, %lld]", t->name, (long long)w->dm.Vu,
                    (long long)w->dm.D);
    const int64_t rows = w->dm.Vu;
    return quantize_matrix(w, &w->unembed, &t, &rows, 1, w->dm.D, err, errlen, "unembed.weight");
}

/* Copies the BF16 tensors parts[0..n) of layer l, each [rows_i, cols], one after another into the owned
 * buffer as one [sum rows_i, cols] tensor. */
static int concat_bf16(nn_weights_t *w,
                       nn_wt_t *o,
                       int l,
                       int n,
                       const char *const *parts,
                       const int64_t *rows,
                       int64_t cols,
                       char *err,
                       size_t errlen) {
    const hf_tensor_t *t[8];
    uint64_t total = 0;
    int64_t sum = 0;
    for (int i = 0; i < n; i++) {
        char name[160];
        snprintf(name, sizeof name, "layers.%d.%s", l, parts[i]);
        t[i] = tensor(w, name);
        if (!t[i]) return fail(NN_E_FORMAT, err, errlen, "tensor %s is missing", name);
        if (t[i]->dtype != ST_BF16 || t[i]->ndim != 2 || t[i]->shape[0] != rows[i] || t[i]->shape[1] != cols)
            return fail(NN_E_FORMAT, err, errlen, "tensor %s: expected bf16 [%lld, %lld]", t[i]->name,
                        (long long)rows[i], (long long)cols);
        total += t[i]->nbytes;
        sum += rows[i];
    }
    uint64_t off;
    uint8_t *dst = own_take(w, total, &off);
    *o = (nn_wt_t){.fmt = NN_FMT_BF16, .rows = sum, .cols = cols, .factor = 1.0f};
    if (!dst) return 0;
    for (int i = 0; i < n; i++) {
        memcpy(dst, t[i]->data, t[i]->nbytes);
        dst += t[i]->nbytes;
    }
    o->buf = o->sbuf = w->own;
    o->off = o->soff = off;
    return 0;
}

static int load_msgq(nn_weights_t *w, nn_gpu_t *g, char *err, size_t errlen) {
    const int64_t D = w->dm.D, n = 2 * NN_LOOP_LAYERS;
    const hf_tensor_t *q = tensor(w, "middle_cycle_cross_pass_queries");
    const hf_tensor_t *kv = tensor(w, "middle_cycle_cross_pass_kv_queries");
    for (int i = 0; i < 2; i++) {
        const hf_tensor_t *t = i ? kv : q;
        if (!t)
            return fail(NN_E_FORMAT, err, errlen, "tensor model.llm.middle_cycle_cross_pass_%squeries is missing",
                        i ? "kv_" : "");
        if (t->dtype != ST_F32 || t->ndim != 2 || t->shape[0] != n || t->shape[1] != D)
            return fail(NN_E_FORMAT, err, errlen, "tensor %s: expected f32 [%lld, %lld]", t->name, (long long)n,
                        (long long)D);
    }
    if (!g) return 0;
    w->msgq = nn_gpu_alloc(g, (size_t)(4 * NN_LOOP_LAYERS * D) * 4, 0);
    if (!w->msgq) return fail(NN_E_GPU, err, errlen, "message query buffer allocation failed");
    const float *pq = (const float *)q->data, *pkv = (const float *)kv->data;
    float *dst = w->msgq.contents;
    for (int j = 0; j < NN_LOOP_LAYERS; j++) {
        /* §2.1: Qmsg[j] = [cpq[2j], cpkv[2j], cpkv[2j+1], cpq[2j+1]] */
        const float *src[4] = {pq + 2 * j * D, pkv + 2 * j * D, pkv + (2 * j + 1) * D, pq + (2 * j + 1) * D};
        for (int r = 0; r < 4; r++) memcpy(dst + (4 * j + r) * D, src[r], (size_t)D * 4);
    }
    return 0;
}

static float f32_at(const uint8_t *p, int64_t i) {
    float v;
    memcpy(&v, p + 4 * i, 4);
    return v;
}

static float bf16_round(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) != 0x7f800000u) u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    memcpy(&x, &u, 4);
    return x;
}

/* The NVFP4 factor f_e = bf16(amax_e) / bf16(denominator) of each expert's w13 and w2 (§5.2,
 * ambiguity 3), into f32 [2, E] of the owned buffer. */
static int load_factors(nn_weights_t *w, nn_layer_wt_t *L, int l, char *err, size_t errlen) {
    const int64_t E = w->dm.E;
    const hf_tensor_t *amax[2], *den[2];
    for (int k = 0; k < 2; k++) {
        char name[160];
        snprintf(name, sizeof name, "layers.%d.mlp.experts.%s_weight_amax", l, k ? "w2" : "w13");
        amax[k] = tensor(w, name);
        snprintf(name, sizeof name, "layers.%d.mlp.experts.%s_weight_outer_scale_denominator", l, k ? "w2" : "w13");
        den[k] = tensor(w, name);
        if (!amax[k] || !den[k] || amax[k]->dtype != ST_F32 || den[k]->dtype != ST_F32 || amax[k]->ndim != 1 ||
            amax[k]->shape[0] != E || den[k]->ndim != 1 || den[k]->shape[0] != 1)
            return fail(NN_E_FORMAT, err, errlen, "layer %d: NVFP4 experts need f32 %s amax [%lld] and denominator [1]",
                        l, k ? "w2" : "w13", (long long)E);
    }
    uint64_t off;
    uint8_t *dst = own_take(w, (uint64_t)(2 * E) * 4, &off);
    L->factors = (nn_wt_t){.fmt = NN_FMT_F32, .rows = 2, .cols = E, .factor = 1.0f};
    for (int k = 0; k < 2; k++) {
        const float d = bf16_round(f32_at(den[k]->data, 0));
        if (!isfinite(d) || !(d > 0))
            return fail(NN_E_FORMAT, err, errlen, "tensor %s is %g, not a positive finite number", den[k]->name, d);
        for (int64_t e = 0; e < E; e++) {
            const float f = bf16_round(f32_at(amax[k]->data, e)) / d;
            if (!isfinite(f) || !(f > 0))
                return fail(NN_E_FORMAT, err, errlen, "tensor %s[%lld] gives factor %g, not a positive finite number",
                            amax[k]->name, (long long)e, f);
            if (dst) memcpy(dst + (k * E + e) * 4, &f, 4);
        }
    }
    if (dst) {
        L->factors.buf = L->factors.sbuf = w->own;
        L->factors.off = L->factors.soff = off;
    }
    return 0;
}

/* Binds the [E, rows, cols] expert part t in place, or copies it into the owned buffer with 16-byte
 * aligned expert bases when the checkpoint stores it misaligned. The copy counts toward the resident
 * bytes the open checks against the working set. */
static int bind_part(nn_weights_t *w,
                     const hf_tensor_t *t,
                     int resident,
                     __unsafe_unretained id<MTLBuffer> *buf,
                     uint64_t *off,
                     uint32_t *stride,
                     char *err,
                     size_t errlen) {
    const uint64_t E = (uint64_t)w->dm.E, raw = t->nbytes / E;
    if (!raw || raw > UINT32_MAX)
        return fail(NN_E_UNSUPPORTED, err, errlen, "tensor %s is too large per expert", t->name);
    if (w->xcached && !resident) {
        *buf = nil;
        *off = 0;
        *stride = 0;
        return 0;
    }
    if (t->offset % NN_WT_ALIGN || raw % NN_WT_ALIGN) {
        const uint64_t padded = align_up(raw, NN_WT_ALIGN);
        if (padded > UINT32_MAX)
            return fail(NN_E_UNSUPPORTED, err, errlen, "tensor %s is too large per expert", t->name);
        uint64_t at;
        uint8_t *dst = own_take(w, padded * (E - 1) + raw, &at);
        if (dst)
            for (uint64_t e = 0; e < E; e++) memcpy(dst + e * padded, t->data + e * raw, (size_t)raw);
        *buf = w->own;
        *off = at;
        *stride = (uint32_t)padded;
        return 0;
    }
    *stride = (uint32_t)raw;
    if (!w->binding) return add_span(w, t->shard_index, t->offset, t->offset + t->nbytes, err, errlen);
    const int c = chunk_of(w, t->shard_index, t->offset, t->offset + t->nbytes);
    if (c < 0) return fail(NN_E_FORMAT, err, errlen, "tensor %s lies outside the wrapped spans", t->name);
    *buf = w->chunk[c];
    *off = t->offset - w->cstart[c];
    return 0;
}

/* The experts of layer l as their checkpoint stores them: w13 and w2 codes and scales, each one
 * [E, rows, cols] tensor read in place. */
static int load_experts(nn_weights_t *w, nn_layer_wt_t *L, int l, char *err, size_t errlen) {
    const int64_t E = w->dm.E, D = w->dm.D, I = w->dm.I;
    static const char *const part[4] = {"w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"};
    const hf_tensor_t *t[4];
    for (int k = 0; k < 4; k++) {
        char name[160];
        snprintf(name, sizeof name, "layers.%d.mlp.experts.%s", l, part[k]);
        if (!(t[k] = tensor(w, name))) return fail(NN_E_FORMAT, err, errlen, "tensor model.llm.%s is missing", name);
    }
    const int nv = t[0]->dtype == ST_U8;
    /* NVFP4: U8 codes two per byte, e4m3 scales per 16; MXFP8: e4m3 values, ue8m0 scales per 32 along
     * K despite the [32, 32] block metadata (ambiguity 5) */
    const st_dtype_t want_dt[4] = {nv ? ST_U8 : ST_F8_E4M3, nv ? ST_F8_E4M3 : ST_U8, nv ? ST_U8 : ST_F8_E4M3,
                                   nv ? ST_F8_E4M3 : ST_U8};
    const int64_t rows[4] = {2 * I, 2 * I, D, D};
    const int64_t cols[4] = {nv ? D / 2 : D, D / (nv ? 16 : 32), nv ? I / 2 : I, I / (nv ? 16 : 32)};
    for (int k = 0; k < 4; k++) {
        if (t[k]->dtype != want_dt[k] || t[k]->ndim != 3 || t[k]->shape[0] != E || t[k]->shape[1] != rows[k] ||
            t[k]->shape[2] != cols[k])
            return fail(NN_E_FORMAT, err, errlen, "tensor %s: expected %s [%lld, %lld, %lld]", t[k]->name,
                        st_dtype_name(want_dt[k]), (long long)E, (long long)rows[k], (long long)cols[k]);
        if (t[k]->nbytes % (uint64_t)E)
            return fail(NN_E_FORMAT, err, errlen, "tensor %s does not split into whole experts", t[k]->name);
        if (!w->compact || nv) {
            L->xsrc[k] =
                (nn_xsrc_t){.shard = t[k]->shard_index, .off = t[k]->offset, .raw = t[k]->nbytes / (uint64_t)E};
            w->expert_bytes += t[k]->nbytes;
        }
    }
    /* compact precision turns every MXFP8 expert layer into resident NVFP4, as the q4 converter did */
    if (w->compact && !nv) return quantize_experts(w, L, l, t, err, errlen);
    L->xfmt = nv ? NN_QFMT_NVFP4 : NN_QFMT_MXFP8;
    __unsafe_unretained id<MTLBuffer> buf[NN_XPARTS] = {nil};
    uint64_t off[NN_XPARTS];
    uint32_t stride[NN_XPARTS];
    for (int p = 0; p < NN_XPARTS; p++) {
        const int rc = bind_part(w, t[p], L->xresident, &buf[p], &off[p], &stride[p], err, errlen);
        if (rc) return rc;
    }
    if (w->binding && (!w->xcached || L->xresident)) {
        uint64_t *tab = (uint64_t *)w->xtab.contents + (uint64_t)l * NN_XPARTS * E;
        for (int p = 0; p < NN_XPARTS; p++) {
            const uint64_t base = buf[p].gpuAddress + off[p];
            for (int64_t e = 0; e < E; e++) tab[p * E + e] = base + (uint64_t)e * stride[p];
        }
    }
    return nv ? load_factors(w, L, l, err, errlen) : 0;
}

/* The message-gate kernels reach controller g's matrices at a fixed byte stride from controller 0's:
 * one stride per matrix role for the data and one for the scales, forget and gain sharing theirs. */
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

/* The message-gate kernels reach controller g's matrices at a fixed byte stride from controller 0's,
 * so the twelve controller matrices of a loop layer are copied down, forget, gain per controller.
 * Compact precision quantizes all twelve, or none: the kernels need one format, and forget and gain
 * have rank columns, which only hold NVFP4 blocks when rank is a multiple of 16. */
static int load_controllers(nn_weights_t *w, nn_layer_wt_t *L, int l, char *err, size_t errlen) {
    static const char *const ctl[4] = {"attn", "k", "v", "mlp"};
    const int64_t D = w->dm.D, rank = w->dm.rank;
    const int q = w->compact && rank % 16 == 0;
    for (int c = 0; c < 4; c++) {
        char down[96], forget[96], gain[96];
        snprintf(down, sizeof down, "controllers.%s.down_weight", ctl[c]);
        snprintf(forget, sizeof forget, "controllers.%s.forget_weight", ctl[c]);
        snprintf(gain, sizeof gain, "controllers.%s.gain_weight", ctl[c]);
        const char *const d1[1] = {down}, *const f1[1] = {forget}, *const g1[1] = {gain};
        int rc;
        if (q) {
            if ((rc = resolve_quant(w, &L->ctl_down[c], rank, 2 * D, err, errlen,
                                    "layers.%d.controllers.%s.down_weight", l, ctl[c])) ||
                (rc = resolve_quant(w, &L->ctl_forget[c], D, rank, err, errlen,
                                    "layers.%d.controllers.%s.forget_weight", l, ctl[c])) ||
                (rc = resolve_quant(w, &L->ctl_gain[c], D, rank, err, errlen, "layers.%d.controllers.%s.gain_weight", l,
                                    ctl[c])))
                return rc;
        } else if ((rc = concat_bf16(w, &L->ctl_down[c], l, 1, d1, (const int64_t[]){rank}, 2 * D, err, errlen)) ||
                   (rc = concat_bf16(w, &L->ctl_forget[c], l, 1, f1, (const int64_t[]){D}, rank, err, errlen)) ||
                   (rc = concat_bf16(w, &L->ctl_gain[c], l, 1, g1, (const int64_t[]){D}, rank, err, errlen)))
            return rc;
    }
    return w->binding ? ctl_strides(L, l, err, errlen) : 0;
}

static int verify_scales(nn_weights_t *w, char *err, size_t errlen) {
    scale_span_t *spans = calloc((size_t)NN_LAYERS * 2, sizeof *spans);
    if (!spans) return fail(NN_E_IO, err, errlen, "out of memory");
    int n = 0;
    for (int l = 0; l < NN_LAYERS; l++)
        for (int k = 0; k < 2; k++) {
            char name[96];
            snprintf(name, sizeof name, "layers.%d.mlp.experts.%s_weight_scale", l, k ? "w2" : "w13");
            const hf_tensor_t *t = tensor(w, name);
            if (!t || t->dtype != ST_F8_E4M3) continue;
            spans[n++] = (scale_span_t){.name = t->name, .p = t->data, .n = t->nbytes, .bad = SIZE_MAX};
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

static int load_layer(nn_weights_t *w, int l, char *err, size_t errlen) {
    const nn_dims_t *m = &w->dm;
    nn_layer_wt_t *L = &w->layer[l];
    const int64_t D = m->D, Dq = m->H * m->d, Dkv = m->G * m->d;
    L->global = nn_layer_global(l);
    L->loop = l >= NN_LOOP_START && l < NN_LOOP_END;
    int rc;
#define R(o, f, nd, a, b, c, ...)                                                                                      \
    if ((rc = resolve(w, o, f, nd, a, b, c, err, errlen, "layers.%d." __VA_ARGS__))) return rc
    static const char *const uq[4] = {"attn.wq_du.weight", "attn.gate_attn.weight", "attn.wr_du.weight",
                                      "attn.attn_sink_proj.weight"};
    if (w->compact) {
        const hf_tensor_t *t[4];
        const int64_t rows[4] = {Dq, Dq, m->H * m->R, m->H};
        for (int i = 0; i < 4; i++) {
            char name[160];
            snprintf(name, sizeof name, "layers.%d.%s", l, uq[i]);
            if (!(t[i] = tensor(w, name))) return fail(NN_E_FORMAT, err, errlen, "tensor %s is missing", name);
        }
        char qname[64];
        snprintf(qname, sizeof qname, "layers.%d.attn.uq_fused", l);
        if ((rc = quantize_matrix(w, &L->uq, t, rows, 4, D, err, errlen, qname))) return rc;
        if ((rc = resolve_quant(w, &L->wk, Dkv, D, err, errlen, "layers.%d.attn.wk_dv.weight", l)) ||
            (rc = resolve_quant(w, &L->wv, Dkv, D, err, errlen, "layers.%d.attn.wv_dv.weight", l)) ||
            (rc = resolve_quant(w, &L->wo, D, Dq, err, errlen, "layers.%d.attn.wo_ud.weight", l)))
            return rc;
    } else {
        if ((rc = concat_bf16(w, &L->uq, l, 4, uq, (const int64_t[]){Dq, Dq, m->H * m->R, m->H}, D, err, errlen)))
            return rc;
        R(&L->wk, F_SEG, 2, Dkv, D, 0, "attn.wk_dv.weight", l);
        R(&L->wv, F_SEG, 2, Dkv, D, 0, "attn.wv_dv.weight", l);
        R(&L->wo, F_SEG, 2, D, Dq, 0, "attn.wo_ud.weight", l);
    }
    R(&L->rel_proj, F_BF16, 2, m->R, m->X, 0, "attn.rel_logits_proj.proj", l);
    R(&L->rel_scale, F_BF16, 2, m->H, m->R, 0, "attn.rel_l2_clip.scale", l);
    R(&L->q_scale, F_BF16, 2, m->H, m->d, 0, "attn.q_l2_clip.scale", l);
    if (L->global) {
        R(&L->k_conv, F_BF16, 2, 4, Dkv, 0, "attn.k_sconv.static_w", l);
        R(&L->v_conv, F_BF16, 2, 4, Dkv, 0, "attn.v_sconv.static_w", l);
        if (w->compact) {
            if ((rc = resolve_quant(w, &L->k_dyn, m->G * 4, D, err, errlen, "layers.%d.attn.k_sconv.weight_proj", l)) ||
                (rc = resolve_quant(w, &L->v_dyn, m->G * 4, D, err, errlen, "layers.%d.attn.v_sconv.weight_proj", l)))
                return rc;
        } else {
            R(&L->k_dyn, F_SEG, 2, m->G * 4, D, 0, "attn.k_sconv.weight_proj", l);
            R(&L->v_dyn, F_SEG, 2, m->G * 4, D, 0, "attn.v_sconv.weight_proj", l);
        }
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
    if (L->loop && (rc = load_controllers(w, L, l, err, errlen))) return rc;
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

/* Every tensor the graph reads, planned (binding 0: records the spans read in place and the owned
 * bytes) or bound (binding 1: to the wrapped chunks and the filled owned buffer). */
static int walk(nn_weights_t *w, char *err, size_t errlen) {
    const int64_t D = w->dm.D;
    w->own_at = 0;
    w->expert_bytes = 0;
    w->compact_saving = 0;
    w->n_qt = 0;
    w->n_qc = 0;
    int rc = resolve_embed(w, err, errlen);
    if (rc == NN_OK) rc = resolve(w, &w->embed_norm, F_BF16, 1, D, 0, 0, err, errlen, "embed_norm.weight");
    if (rc == NN_OK) rc = resolve(w, &w->norm, F_BF16, 1, D, 0, 0, err, errlen, "norm.weight");
    /* only the first unpadded_vocab_size rows reach the logits (ambiguity 22) */
    if (rc == NN_OK) rc = resolve_unembed(w, err, errlen);
    if (rc == NN_OK) rc = resolve(w, &w->out_query, F_F32, 1, D, 0, 0, err, errlen, "attn_res.output_query");
    for (int l = 0; rc == NN_OK && l < NN_LAYERS; l++) rc = load_layer(w, l, err, errlen);
    return rc;
}

static int by_offset(const void *a, const void *b) {
    const nn_span_t *x = a, *y = b;
    if (x->shard != y->shard) return x->shard < y->shard ? -1 : 1;
    return x->lo < y->lo ? -1 : x->lo > y->lo;
}

/* Sorts the spans and merges the ones that overlap. */
static void merge_spans(nn_weights_t *w) {
    if (!w->n_spans) return;
    qsort(w->spans, (size_t)w->n_spans, sizeof *w->spans, by_offset);
    int n = 0;
    for (int i = 1; i < w->n_spans; i++) {
        nn_span_t *p = &w->spans[n];
        const nn_span_t *s = &w->spans[i];
        if (s->shard == p->shard && s->lo < p->hi) {
            if (s->hi > p->hi) p->hi = s->hi;
        } else w->spans[++n] = *s;
    }
    w->n_spans = n + 1;
}

int nn_weights_open(nn_weights_t **out,
                    const char *dir,
                    int experts_cached,
                    uint64_t xcache_bytes,
                    int precision,
                    char *err,
                    size_t errlen) {
    *out = NULL;
    if (precision != NN_PRECISION_OFFICIAL && precision != NN_PRECISION_COMPACT)
        return fail(NN_E_ARG, err, errlen, "precision %d is not NN_PRECISION_OFFICIAL or NN_PRECISION_COMPACT",
                    precision);
    nn_weights_t *w = calloc(1, sizeof *w);
    if (!w) return fail(NN_E_IO, err, errlen, "out of memory");
    w->xcached = experts_cached != 0;
    w->compact = precision == NN_PRECISION_COMPACT;
    int rc = hf_open(&w->hf, dir, err, errlen);
    if (rc == NN_OK) rc = check_dims(&w->hf->cfg, &w->dm, err, errlen);
    if (rc == NN_OK) rc = verify_scales(w, err, errlen);
    if (rc == NN_OK) rc = load_msgq(w, NULL, err, errlen);
    if (rc == NN_OK) rc = walk(w, err, errlen);
    if (rc == NN_OK && w->xcached && xcache_bytes) {
        nn_budget_layer_t x[NN_LAYERS];
        uint8_t resident[NN_LAYERS];
        nn_weights_budget_layers(w, x);
        nn_budget_resident_layers(x, NN_LAYERS, NN_LOOP_START, NN_LOOP_END, (uint64_t)w->dm.E, xcache_bytes, resident,
                                  &w->xsplit);
        for (int l = 0; l < NN_LAYERS; l++) w->layer[l].xresident = resident[l];
        if (w->xsplit.nresident) {
            /* the first pass only measured the expert tensors; wrap the resident ones on the second */
            w->n_spans = 0;
            w->own_bytes = 0;
            rc = walk(w, err, errlen);
        }
    }
    if (rc != NN_OK) {
        nn_weights_free(w, NULL);
        return rc;
    }
    merge_spans(w);
    uint64_t bytes = w->own_bytes + xtab_bytes(&w->dm) + (uint64_t)(4 * NN_LOOP_LAYERS * w->dm.D) * 4;
    for (int i = 0; i < w->n_spans; i++) bytes += w->spans[i].hi - w->spans[i].lo;
    w->bytes = (size_t)bytes;
    *out = w;
    return NN_OK;
}

/* Packs the merged spans into chunks: a chunk starts at the page below its first span and takes the
 * following spans of its shard while they lie within NN_WT_GAP of it and the chunk stays within
 * max_chunk. */
static int wrap_spans(nn_weights_t *w, nn_gpu_t *g, size_t max_chunk, char *err, size_t errlen) {
    const uint64_t page = (uint64_t)getpagesize();
    const uint64_t dev_max = (uint64_t)g->dev.maxBufferLength / page * page;
    if (max_chunk == 0 || max_chunk > dev_max) max_chunk = (size_t)dev_max;
    w->chunk = (__strong id<MTLBuffer> *)calloc((size_t)w->n_spans, sizeof(id<MTLBuffer>));
    w->cshard = calloc((size_t)w->n_spans, sizeof *w->cshard);
    w->cstart = calloc((size_t)w->n_spans, sizeof *w->cstart);
    w->cend = calloc((size_t)w->n_spans, sizeof *w->cend);
    if (!w->chunk || !w->cshard || !w->cstart || !w->cend) return fail(NN_E_IO, err, errlen, "out of memory");
    uint64_t bytes = 0;
    for (int i = 0; i < w->n_spans;) {
        const int shard = w->spans[i].shard;
        const uint64_t start = w->spans[i].lo / page * page;
        uint64_t end = w->spans[i].hi;
        if (align_up(end, page) - start > dev_max)
            return fail(NN_E_UNSUPPORTED, err, errlen, "tensor span of %llu bytes exceeds the %llu-byte buffer limit",
                        (unsigned long long)(end - start), (unsigned long long)dev_max);
        for (i++; i < w->n_spans && w->spans[i].shard == shard && w->spans[i].lo - end <= NN_WT_GAP &&
                  align_up(w->spans[i].hi, page) - start <= max_chunk;
             i++) {
            /* a small embedding would otherwise ride in a gap the filler spans did not need */
            const nn_embed_src_t es = w->embed_src;
            if (w->xcached && shard == es.shard && end <= es.off && w->spans[i].lo >= es.off + w->embed_bytes) break;
            end = w->spans[i].hi;
        }
        const hf_shard_t *s = &w->hf->shards[shard];
        id<MTLBuffer> b = nn_gpu_wrap(g, s->map + start, (size_t)(end - start));
        if (!b)
            return fail(NN_E_GPU, err, errlen, "cannot wrap file bytes [%llu, %llu) in a Metal buffer",
                        (unsigned long long)start, (unsigned long long)end);
        const int c = w->n_chunks++;
        w->chunk[c] = b;
        w->cshard[c] = shard;
        w->cstart[c] = start;
        w->cend[c] = end;
        bytes += b.length;
    }
    w->bytes = (size_t)(bytes + w->own_bytes + xtab_bytes(&w->dm) + (uint64_t)(4 * NN_LOOP_LAYERS * w->dm.D) * 4);
    return 0;
}

int nn_weights_load(nn_weights_t *w, nn_gpu_t *g, size_t max_chunk, int experts_cached, char *err, size_t errlen) {
    if ((experts_cached != 0) != w->xcached)
        return fail(NN_E_ARG, err, errlen, "weights open and load disagree on expert caching");
    int rc = wrap_spans(w, g, max_chunk, err, errlen);
    if (rc == NN_OK) {
        w->xtab = nn_gpu_alloc(g, (size_t)xtab_bytes(&w->dm), 0);
        if (!w->xtab) rc = fail(NN_E_GPU, err, errlen, "expert address table allocation failed");
    }
    if (rc == NN_OK && w->own_bytes) {
        w->own = nn_gpu_alloc(g, (size_t)w->own_bytes, 0);
        if (!w->own)
            rc = fail(NN_E_GPU, err, errlen, "weight buffer allocation of %llu bytes failed",
                      (unsigned long long)w->own_bytes);
        else w->own_p = w->own.contents;
    }
    if (rc == NN_OK) rc = load_msgq(w, g, err, errlen);
    if (rc == NN_OK) {
        w->binding = 1;
        rc = walk(w, err, errlen);
    }
    if (rc == NN_OK && w->compact) rc = quantize_all(w, err, errlen);
    if (rc == NN_OK) {
        NSMutableArray<id<MTLBuffer>> *all = [NSMutableArray arrayWithCapacity:(NSUInteger)w->n_chunks + 3];
        for (int i = 0; i < w->n_chunks; i++) [all addObject:w->chunk[i]];
        [all addObject:w->msgq];
        [all addObject:w->xtab];
        if (w->own) [all addObject:w->own];
        w->residency = nn_gpu_residency_new(g, all, err, errlen);
        if (!w->residency) rc = NN_E_GPU;
    }
    return rc;
}

void nn_weights_free(nn_weights_t *w, nn_gpu_t *g) {
    if (!w) return;
    if (w->residency) nn_gpu_residency_free(g, w->residency);
    w->residency = nil;
    for (int i = 0; w->chunk && i < w->n_chunks; i++) w->chunk[i] = nil;
    free(w->chunk);
    free(w->cshard);
    free(w->cstart);
    free(w->cend);
    free(w->spans);
    free(w->qt);
    free(w->qc);
    w->msgq = nil;
    w->xtab = nil;
    w->own = nil;
    hf_close(w->hf);
    free(w);
}
