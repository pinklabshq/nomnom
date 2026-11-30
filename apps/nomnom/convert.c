/* nomnom convert <hf_dir> -o <out.nnq> [--quant q4|native] [--unembed nvfp4|mxfp8] [--unembed-proxy]
 *        [--threads N]
 * nomnom convert --add-proxy <in.nnq> -o <out.nnq> [--threads N]
 * q4 (default): dense GEMV weights, the unembedding and the MXFP8 expert layers become NVFP4
 * (--unembed mxfp8 keeps an MXFP8 unembedding); native keeps the checkpoint's encodings.
 * --unembed-proxy adds unembed.proxy_u2h, a 2-bit half-decode proxy of the NVFP4 unembedding. */
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "cli.h"
#include "quant.h"
#include "format/json_walk.h"
#include "format/nnq.h"
#include "format/safetensors.h"
#include "format/sha256.h"
#include "gpu/abi.h"
#include "tok/tok_build.h"

#define PREFIX "model.llm."
#define MAX_SHARDS 64
#define NAME_MAX_LEN 96
#define LIST_MAX 20
#define WRITE_CHUNK (64ull << 20)

static uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

static int oom(void) {
    fprintf(stderr, "convert: out of memory\n");
    return -1;
}

static int global_layer(int64_t l) { return (l + 1) % 6 == 0; } /* docs/inkling2.md §1.1 */

typedef struct {
    char *p;
    size_t n, cap;
    int oom;
} sb_t;

static void __attribute__((format(printf, 2, 3))) sb_printf(sb_t *s, const char *fmt, ...) {
    for (;;) {
        va_list ap;
        va_start(ap, fmt);
        const int k = vsnprintf(s->p ? s->p + s->n : NULL, s->p ? s->cap - s->n : 0, fmt, ap);
        va_end(ap);
        if (k < 0) {
            s->oom = 1;
            return;
        }
        if (s->p && s->n + (size_t)k < s->cap) {
            s->n += (size_t)k;
            return;
        }
        const size_t cap = (s->cap + (size_t)k + 1) * 2;
        char *np = realloc(s->p, cap);
        if (!np) {
            s->oom = 1;
            return;
        }
        s->p = np;
        s->cap = cap;
    }
}

static char *read_small(const char *path, size_t *len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    char *buf = NULL;
    long n = -1;
    if (fseek(fp, 0, SEEK_END) == 0 && (n = ftell(fp)) >= 0 && n < (64l << 20) && fseek(fp, 0, SEEK_SET) == 0 &&
        (buf = malloc((size_t)n + 1)) && fread(buf, 1, (size_t)n, fp) == (size_t)n) {
        buf[n] = 0;
        *len = (size_t)n;
    } else {
        free(buf);
        buf = NULL;
    }
    fclose(fp);
    return buf;
}

typedef struct {
    nnq_config_t *cfg;
    uint64_t seen;
} cfgp_t;

static int set_field(cfgp_t *p, jl_cursor *c, const char *key, int *handled, char *err, size_t errlen) {
    *handled = 0;
    for (int i = 0; i < nnq_n_config_fields; i++) {
        const nnq_config_field_t *fd = &nnq_config_fields[i];
        if (strcmp(fd->key, key) != 0) continue;
        *handled = 1;
        if (p->seen & (1ull << i)) return nn_fmt_fail(err, errlen, "config.json: %s given twice", key);
        p->seen |= 1ull << i;
        char *dst = (char *)p->cfg + fd->off;
        if (fd->is_f64) {
            double v;
            if (jw_f64(c, &v) != 0) return nn_fmt_fail(err, errlen, "config.json: %s is not a number", key);
            memcpy(dst, &v, sizeof v);
        } else {
            int64_t v;
            if (jl_parse_i64(c, &v) != 0) return nn_fmt_fail(err, errlen, "config.json: %s is not an integer", key);
            memcpy(dst, &v, sizeof v);
        }
        return 0;
    }
    return 0;
}

static int skip_unhandled(jl_cursor *c, int handled, const char *key, char *err, size_t errlen) {
    if (handled || jl_skip_value(c) == 0) return 0;
    return nn_fmt_fail(err, errlen, "config.json: malformed value for %s", key);
}

static int loop_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    char name[JW_KEY_MAX + 8];
    int handled;
    snprintf(name, sizeof name, "loop_%s", key);
    if (set_field(ctx, c, name, &handled, err, errlen) != 0) return -1;
    return skip_unhandled(c, handled, key, err, errlen);
}

static int text_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    if (strcmp(key, "loop_config") == 0) return jw_object(c, loop_member, ctx, err, errlen);
    int handled;
    if (set_field(ctx, c, key, &handled, err, errlen) != 0) return -1;
    return skip_unhandled(c, handled, key, err, errlen);
}

static int config_top_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    if (strcmp(key, "text_config") == 0) return jw_object(c, text_member, ctx, err, errlen);
    int handled = 0;
    if (strcmp(key, "eos_token_id") == 0 && set_field(ctx, c, key, &handled, err, errlen) != 0) return -1;
    return skip_unhandled(c, handled, key, err, errlen);
}

static int load_config(const char *dir, nnq_config_t *cfg) {
    char path[4096], err[512];
    size_t len;
    snprintf(path, sizeof path, "%s/config.json", dir);
    char *buf = read_small(path, &len);
    if (!buf) {
        fprintf(stderr, "convert: cannot read %s\n", path);
        return -1;
    }
    cfgp_t p = {.cfg = cfg};
    jl_cursor c = {buf, buf + len};
    int rc = jw_object(&c, config_top_member, &p, err, sizeof err);
    free(buf);
    for (int i = 0; rc == 0 && i < nnq_n_config_fields; i++)
        if (!(p.seen & (1ull << i)))
            rc = nn_fmt_fail(err, sizeof err, "config.json lacks %s", nnq_config_fields[i].key);
    if (rc == 0) rc = nnq_config_check(cfg, err, sizeof err);
    if (rc != 0) fprintf(stderr, "convert: %s: %s\n", path, err);
    return rc;
}

typedef struct {
    st_file_t *shard[MAX_SHARDS];
    char *claimed[MAX_SHARDS];
    int n;
    char names[MAX_SHARDS][256];
} src_t;

static const st_tensor_t *src_find(const src_t *s, const char *name, int claim) {
    for (int i = 0; i < s->n; i++) {
        const st_tensor_t *t = st_find(s->shard[i], name);
        if (!t) continue;
        if (claim) s->claimed[i][t - s->shard[i]->tensors] = 1;
        return t;
    }
    return NULL;
}

static const void *src_data(const src_t *s, const st_tensor_t *t) {
    for (int i = 0; i < s->n; i++)
        if (t >= s->shard[i]->tensors && t < s->shard[i]->tensors + s->shard[i]->n_tensors)
            return st_data(s->shard[i], t);
    return NULL;
}

static int shard_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    src_t *s = ctx;
    char file[256];
    if (jw_string(c, file, sizeof file) != 0 || !file[0] || strchr(file, '/') || strcmp(file, "..") == 0)
        return nn_fmt_fail(err, errlen, "weight_map[%s] is not a plain file name", key);
    for (int i = 0; i < s->n; i++)
        if (strcmp(s->names[i], file) == 0) return 0;
    if (s->n == MAX_SHARDS) return nn_fmt_fail(err, errlen, "more than %d shards", MAX_SHARDS);
    memcpy(s->names[s->n++], file, sizeof file);
    return 0;
}

static int index_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    if (strcmp(key, "weight_map") == 0) return jw_object(c, shard_member, ctx, err, errlen);
    return jl_skip_value(c) == 0 ? 0 : nn_fmt_fail(err, errlen, "malformed value for %s", key);
}

static void close_sources(src_t *s) {
    for (int i = 0; i < s->n; i++) {
        st_close(s->shard[i]);
        free(s->claimed[i]);
    }
    s->n = 0;
}

static int open_sources(const char *dir, src_t *s) {
    char path[4096], err[1024];
    size_t len;
    memset(s, 0, sizeof *s);
    snprintf(path, sizeof path, "%s/model.safetensors.index.json", dir);
    char *idx = read_small(path, &len);
    if (idx) {
        jl_cursor c = {idx, idx + len};
        const int rc = jw_object(&c, index_member, s, err, sizeof err);
        free(idx);
        if (rc != 0 || s->n == 0) {
            fprintf(stderr, "convert: %s: %s\n", path, rc ? err : "empty weight_map");
            return -1;
        }
    } else {
        s->n = 1;
        snprintf(s->names[0], sizeof s->names[0], "model.safetensors");
    }
    const int n = s->n;
    s->n = 0;
    for (int i = 0; i < n; i++) {
        snprintf(path, sizeof path, "%s/%s", dir, s->names[i]);
        if (st_open(&s->shard[i], path, err, sizeof err) != NN_OK) {
            fprintf(stderr, "convert: %s\n", err);
            close_sources(s);
            return -1;
        }
        s->n = i + 1;
        if (!(s->claimed[i] = calloc((size_t)s->shard[i]->n_tensors + 1, 1))) {
            close_sources(s);
            return -1;
        }
        for (int j = 0; j < s->shard[i]->n_tensors; j++)
            for (int k = 0; k < i; k++)
                if (st_find(s->shard[k], s->shard[i]->tensors[j].name)) {
                    fprintf(stderr, "convert: %s is in both %s and %s\n", s->shard[i]->tensors[j].name, s->names[k],
                            s->names[i]);
                    close_sources(s);
                    return -1;
                }
    }
    return 0;
}

typedef enum { K_DENSE, K_UNEMBED, K_UQ, K_UQ_PART, K_EXPERT } kind_t;

typedef struct {
    char name[NAME_MAX_LEN];
    kind_t kind;
    int layer;
    st_dtype_t dt;
    int ndim;
    int64_t shape[ST_MAX_DIMS];
    const st_tensor_t *src;
} want_t;

typedef struct {
    want_t *v;
    int n, cap, oom;
} wants_t;

static void __attribute__((format(printf, 8, 9)))
want(wants_t *w, kind_t kind, int layer, st_dtype_t dt, int ndim, int64_t d0, int64_t d1, const char *fmt, ...) {
    if (w->n == w->cap) {
        const int cap = w->cap ? w->cap * 2 : 1024;
        want_t *nv = realloc(w->v, (size_t)cap * sizeof *nv);
        if (!nv) {
            w->oom = 1;
            return;
        }
        w->v = nv;
        w->cap = cap;
    }
    want_t *x = &w->v[w->n++];
    memset(x, 0, sizeof *x);
    x->kind = kind;
    x->layer = layer;
    x->dt = dt;
    x->ndim = ndim;
    x->shape[0] = d0;
    x->shape[1] = d1;
    const int k = snprintf(x->name, sizeof x->name, PREFIX);
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(x->name + k, sizeof x->name - (size_t)k, fmt, ap);
    va_end(ap);
}

static void
want3(wants_t *w, kind_t kind, int layer, st_dtype_t dt, int64_t d0, int64_t d1, int64_t d2, const char *name) {
    want(w, kind, layer, dt, 3, d0, d1, "layers.%d.%s", layer, name);
    if (!w->oom) w->v[w->n - 1].shape[2] = d2;
}

static int is_nvfp4(const src_t *s, int l) {
    char name[NAME_MAX_LEN];
    snprintf(name, sizeof name, PREFIX "layers.%d.mlp.experts.w13_weight_amax", l);
    return src_find(s, name, 0) != NULL;
}

static void build_wants(wants_t *w, const nnq_config_t *c, const src_t *src) {
    const int64_t D = c->hidden_size, V = c->vocab_size, H = c->num_attention_heads, d = c->head_dim;
    const int64_t Dkv = c->num_key_value_heads * d, R = c->d_rel, E = c->n_routed_experts, I = c->intermediate_size;
    const int64_t Kc = c->sconv_kernel_size, rank = c->loop_gate_rank;
    const int L = (int)c->num_hidden_layers;
    want(w, K_DENSE, -1, ST_BF16, 2, V, D, "embed.weight");
    want(w, K_DENSE, -1, ST_BF16, 1, D, 0, "embed_norm.weight");
    want(w, K_DENSE, -1, ST_BF16, 1, D, 0, "norm.weight");
    want(w, K_UNEMBED, -1, ST_BF16, 2, V, D, "unembed.weight");
    /* attn_queries.N belongs to layer N+1; global layers take q, k, v queries (ambiguity 10) */
    for (int n = 0; n + 1 < L; n++)
        if (global_layer(n + 1)) want(w, K_DENSE, -1, ST_F32, 2, 3, D, "attn_res.attn_queries.%d", n);
        else want(w, K_DENSE, -1, ST_F32, 1, D, 0, "attn_res.attn_queries.%d", n);
    for (int n = 0; n < L; n++) want(w, K_DENSE, -1, ST_F32, 1, D, 0, "attn_res.mlp_queries.%d", n);
    want(w, K_DENSE, -1, ST_F32, 1, D, 0, "attn_res.output_query");
    const int64_t nmsg = 2 * (c->loop_core_end - c->loop_core_start);
    want(w, K_DENSE, -1, ST_F32, 2, nmsg, D, "middle_cycle_cross_pass_queries");
    want(w, K_DENSE, -1, ST_F32, 2, nmsg, D, "middle_cycle_cross_pass_kv_queries");
    for (int l = 0; l < L; l++) {
#define W2(kind, dt, d0, d1, name) want(w, kind, l, dt, 2, d0, d1, "layers.%d." name, l)
#define W1(dt, d0, name) want(w, K_DENSE, l, dt, 1, d0, 0, "layers.%d." name, l)
#define WX1(dt, d0, name) want(w, K_EXPERT, l, dt, 1, d0, 0, "layers.%d." name, l)
        W2(K_UQ, ST_BF16, H * d, D, "attn.wq_du.weight");
        W2(K_DENSE, ST_BF16, Dkv, D, "attn.wk_dv.weight");
        W2(K_DENSE, ST_BF16, Dkv, D, "attn.wv_dv.weight");
        W2(K_DENSE, ST_BF16, D, H * d, "attn.wo_ud.weight");
        W2(K_UQ_PART, ST_BF16, H * d, D, "attn.gate_attn.weight");
        W2(K_UQ_PART, ST_BF16, H * R, D, "attn.wr_du.weight");
        W2(K_DENSE, ST_BF16, R, c->rel_extent, "attn.rel_logits_proj.proj");
        W2(K_DENSE, ST_BF16, H, R, "attn.rel_l2_clip.scale");
        W2(K_DENSE, ST_BF16, H, d, "attn.q_l2_clip.scale");
        W2(K_UQ_PART, ST_BF16, H, D, "attn.attn_sink_proj.weight");
        if (global_layer(l)) {
            W2(K_DENSE, ST_BF16, Kc, Dkv, "attn.k_sconv.static_w");
            W2(K_DENSE, ST_BF16, c->num_key_value_heads * Kc, D, "attn.k_sconv.weight_proj");
            W2(K_DENSE, ST_BF16, Kc, Dkv, "attn.v_sconv.static_w");
            W2(K_DENSE, ST_BF16, c->num_key_value_heads * Kc, D, "attn.v_sconv.weight_proj");
            W1(ST_BF16, D, "q_input_norm.weight");
            W1(ST_BF16, D, "k_input_norm.weight");
            W1(ST_BF16, D, "v_input_norm.weight");
        } else {
            want3(w, K_DENSE, l, ST_BF16, Dkv, 1, Kc, "attn.k_sconv.weight");
            want3(w, K_DENSE, l, ST_BF16, Dkv, 1, Kc, "attn.v_sconv.weight");
            W1(ST_BF16, D, "attn_norm.weight");
        }
        want3(w, K_DENSE, l, ST_BF16, D, 1, Kc, "attn_sconv.weight");
        W1(ST_BF16, D, "mlp_norm.weight");
        want3(w, K_DENSE, l, ST_BF16, D, 1, Kc, "mlp_sconv.weight");
        W2(K_DENSE, ST_BF16, E, D, "mlp.gate.weight");
        W1(ST_F32, E, "mlp.gate.bias");
        if (l >= c->loop_core_start && l < c->loop_core_end) {
            static const char *const ctl[] = {"attn", "k", "v", "mlp"};
            for (int k = 0; k < 4; k++) {
                want(w, K_DENSE, l, ST_BF16, 2, rank, 2 * D, "layers.%d.controllers.%s.down_weight", l, ctl[k]);
                want(w, K_DENSE, l, ST_BF16, 2, D, rank, "layers.%d.controllers.%s.forget_weight", l, ctl[k]);
                want(w, K_DENSE, l, ST_BF16, 2, D, rank, "layers.%d.controllers.%s.gain_weight", l, ctl[k]);
            }
        }
        if (is_nvfp4(src, l)) {
            want3(w, K_EXPERT, l, ST_U8, E, 2 * I, D / 2, "mlp.experts.w13_weight");
            want3(w, K_EXPERT, l, ST_F8_E4M3, E, 2 * I, D / 16, "mlp.experts.w13_weight_scale");
            want3(w, K_EXPERT, l, ST_U8, E, D, I / 2, "mlp.experts.w2_weight");
            want3(w, K_EXPERT, l, ST_F8_E4M3, E, D, I / 16, "mlp.experts.w2_weight_scale");
            WX1(ST_F32, E, "mlp.experts.w13_weight_amax");
            WX1(ST_F32, 1, "mlp.experts.w13_weight_outer_scale_denominator");
            WX1(ST_F32, E, "mlp.experts.w2_weight_amax");
            WX1(ST_F32, 1, "mlp.experts.w2_weight_outer_scale_denominator");
        } else {
            /* MXFP8 scales are 1x32 along K despite the [32, 32] metadata (ambiguity 5) */
            want3(w, K_EXPERT, l, ST_F8_E4M3, E, 2 * I, D, "mlp.experts.w13_weight");
            want3(w, K_EXPERT, l, ST_U8, E, 2 * I, D / 32, "mlp.experts.w13_weight_scale");
            want3(w, K_EXPERT, l, ST_F8_E4M3, E, D, I, "mlp.experts.w2_weight");
            want3(w, K_EXPERT, l, ST_U8, E, D, I / 32, "mlp.experts.w2_weight_scale");
        }
#undef WX1
#undef W1
#undef W2
    }
}

static void fmt_shape(char *buf, size_t n, st_dtype_t dt, int ndim, const int64_t *shape) {
    int k = snprintf(buf, n, "%s [", st_dtype_name(dt));
    for (int i = 0; i < ndim && k > 0 && (size_t)k < n; i++)
        k += snprintf(buf + k, n - (size_t)k, "%s%lld", i ? ", " : "", (long long)shape[i]);
    if (k > 0 && (size_t)k < n) snprintf(buf + k, n - (size_t)k, "]");
}

static void list_item(int *count, const char *what, const char *fmt, ...) {
    if (++*count > LIST_MAX) return;
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "  %s: ", what);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
}

static int check_tensors(wants_t *w, src_t *s) {
    int missing = 0, wrong = 0, extra = 0;
    for (int i = 0; i < w->n; i++) {
        want_t *x = &w->v[i];
        x->src = src_find(s, x->name, 1);
        if (!x->src) {
            list_item(&missing, "missing", "%s", x->name);
            continue;
        }
        const st_tensor_t *t = x->src;
        int same = t->dtype == x->dt && t->ndim == x->ndim;
        for (int k = 0; same && k < x->ndim; k++) same = t->shape[k] == x->shape[k];
        if (!same) {
            char have[128], need[128];
            fmt_shape(have, sizeof have, t->dtype, t->ndim, t->shape);
            fmt_shape(need, sizeof need, x->dt, x->ndim, x->shape);
            list_item(&wrong, "wrong", "%s is %s, expected %s", x->name, have, need);
        }
    }
    for (int i = 0; i < s->n; i++)
        for (int j = 0; j < s->shard[i]->n_tensors; j++)
            if (!s->claimed[i][j] && strncmp(s->shard[i]->tensors[j].name, "model.visual.", 13) != 0)
                list_item(&extra, "unexpected", "%s", s->shard[i]->tensors[j].name);
    if (missing + wrong + extra == 0) return 0;
    fprintf(stderr, "convert: checkpoint does not match docs/inkling2.md §2: %d missing, %d wrong, %d unexpected%s\n",
            missing, wrong, extra,
            missing > LIST_MAX || wrong > LIST_MAX || extra > LIST_MAX ? " (lists truncated)" : "");
    return -1;
}

typedef struct {
    const void *p;
    uint64_t n;
} part_t;

/* One output part (data or scales), concatenated from up to four source pieces. */
typedef struct {
    part_t src[4];
    int n_src;
    nnq_span_t out;
} piece_t;

typedef struct {
    char name[NAME_MAX_LEN];
    int format;
    int ndim;
    int64_t shape[ST_MAX_DIMS];
    piece_t part[2]; /* data, scales */
    float factor;
    float *owned;
    uint8_t *qbuf;
} dense_t;

typedef struct {
    int layer, format;
    uint64_t offset, stride, src_stride;
    nnq_span_t span[4];
    const uint8_t *src[4];
    char factors[NAME_MAX_LEN];
    uint8_t *owned;
} xlayer_t;

typedef struct {
    uint64_t offset, nbytes;
    int xl; /* -1: the dense region, -2: the tokenizer */
    uint8_t sha[32];
    char err[256];
} region_t;

/* One matrix for the q4 quantizer: source rows in m, output parts at codes and scales. */
typedef struct {
    char name[NAME_MAX_LEN];
    nn_qmat_t m;
    int format;
    uint8_t *codes, *scales;
    float *factor; /* NVFP4 only */
    double amax;
} qtask_t;

typedef struct {
    int task;
    int64_t r0, r1;
    double amax;
} qchunk_t;

typedef struct {
    nnq_config_t cfg;
    int q4, unembed_fmt, proxy;
    qtask_t *qt;
    int n_qt;
    dense_t *dense;
    int n_dense;
    xlayer_t *xl;
    int n_xl;
    region_t *regions;
    int n_regions;
    uint64_t file_size;
    const uint8_t *tok;
    uint64_t tok_off, tok_len;
    int fd;
    _Atomic int next;
} plan_t;

static float bf16_round(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return x;
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    memcpy(&x, &u, 4);
    return x;
}

static float f32_at(const void *p, int64_t i) {
    float v;
    memcpy(&v, (const uint8_t *)p + 4 * i, 4);
    return v;
}

static dense_t *add_dense(plan_t *pl, const want_t *x, const char *name) {
    dense_t *d = &pl->dense[pl->n_dense++];
    memset(d, 0, sizeof *d);
    snprintf(d->name, sizeof d->name, "%s", name ? name : x->name + strlen(PREFIX));
    d->format = x->dt == ST_F32 ? NNQ_F32 : NNQ_BF16;
    d->ndim = x->ndim;
    memcpy(d->shape, x->shape, sizeof d->shape);
    return d;
}

static void add_data(dense_t *d, const void *p, uint64_t n) {
    piece_t *pc = &d->part[0];
    pc->src[pc->n_src++] = (part_t){p, n};
    pc->out.nbytes += n;
}

static const want_t *find_want(const wants_t *w, int from, const char *suffix) {
    char name[NAME_MAX_LEN];
    snprintf(name, sizeof name, PREFIX "layers.%d.%s", w->v[from].layer, suffix);
    for (int i = from; i < w->n; i++)
        if (strcmp(w->v[i].name, name) == 0) return &w->v[i];
    return NULL;
}

static int quantizable(const want_t *x, int64_t block) {
    return x->ndim == 2 && x->shape[1] % block == 0 && x->shape[1] <= NN_QROW_MAX;
}

/* q4 keeps the router, norms, conv taps, queries, clip scales and rel bank at full precision: router
 * selection is discontinuous and the rest is too small to matter (docs/inkling2.md §6, §8). */
static int q4_nvfp4(const want_t *x) {
    static const char *const suffix[] = {".attn.wk_dv.weight", ".attn.wv_dv.weight", ".attn.wo_ud.weight",
                                         "_sconv.weight_proj", ".down_weight",       ".forget_weight",
                                         ".gain_weight"};
    if (!quantizable(x, 16)) return 0;
    if (strcmp(x->name, PREFIX "embed.weight") == 0) return 1;
    const size_t n = strlen(x->name);
    for (size_t k = 0; k < sizeof suffix / sizeof suffix[0]; k++) {
        const size_t m = strlen(suffix[k]);
        if (n >= m && strcmp(x->name + n - m, suffix[k]) == 0) return 1;
    }
    return 0;
}

static qtask_t *add_qtask(
    plan_t *pl, const char *name, int format, int64_t N, int64_t K, uint8_t *codes, uint8_t *scales, float *factor) {
    qtask_t *t = &pl->qt[pl->n_qt++];
    memset(t, 0, sizeof *t);
    snprintf(t->name, sizeof t->name, "%s", name);
    t->format = format;
    t->m.N = N;
    t->m.K = K;
    t->codes = codes;
    t->scales = scales;
    t->factor = factor;
    return t;
}

static void add_qsrc(qtask_t *t, int fmt, const void *data, const uint8_t *scales, int64_t rows) {
    t->m.piece[t->m.n_pieces++] = (nn_qsrc_t){fmt, data, scales, rows};
}

/* Makes d an NVFP4 or MXFP8 tensor whose parts the quantizer fills; the caller adds the source rows. */
static qtask_t *quant_dense(plan_t *pl, dense_t *d, int format) {
    const uint64_t N = (uint64_t)d->shape[0], K = (uint64_t)d->shape[1];
    const uint64_t nd = format == NNQ_NVFP4 ? N * K / 2 : N * K, ns = N * K / (format == NNQ_NVFP4 ? 16 : 32);
    if (!(d->qbuf = malloc(nd + ns))) return NULL;
    d->format = format;
    add_data(d, d->qbuf, nd);
    d->part[1].src[d->part[1].n_src++] = (part_t){d->qbuf + nd, ns};
    d->part[1].out.nbytes = ns;
    return add_qtask(pl, d->name, format, (int64_t)N, (int64_t)K, d->qbuf, d->qbuf + nd,
                     format == NNQ_NVFP4 ? &d->factor : NULL);
}

static int qsrc_fmt(st_dtype_t dt) { return dt == ST_F32 ? NN_QSRC_F32 : NN_QSRC_BF16; }

/* An MXFP8 expert layer rewritten as NVFP4: per expert and matrix one quantizer task with its own factor. */
static int requant_experts(plan_t *pl, xlayer_t *xl) {
    const nnq_config_t *c = &pl->cfg;
    const int64_t E = c->n_routed_experts, D = c->hidden_size, I = c->intermediate_size;
    const int64_t rows[2] = {2 * I, D}, cols[2] = {D, I};
    const uint8_t *msrc[4];
    uint64_t mbytes[4], n[4], total = 0;
    for (int k = 0; k < 4; k++) {
        msrc[k] = xl->src[k];
        mbytes[k] = xl->span[k].nbytes;
        const uint64_t el = (uint64_t)rows[k / 2] * (uint64_t)cols[k / 2];
        n[k] = k % 2 ? el / 16 : el / 2;
        total += n[k] * (uint64_t)E;
    }
    if (!(xl->owned = malloc(total))) return oom();
    uint8_t *dst[4];
    for (int k = 0; k < 4; k++) {
        xl->src[k] = dst[k] = k ? dst[k - 1] + n[k - 1] * (uint64_t)E : xl->owned;
        xl->span[k] =
            (nnq_span_t){k ? align_up(xl->span[k - 1].off + xl->span[k - 1].nbytes, NNQ_TENSOR_ALIGN) : 0, n[k]};
    }
    xl->format = NNQ_NVFP4;
    snprintf(xl->factors, sizeof xl->factors, "layers.%d.mlp.experts.factor", xl->layer);
    want_t fw = {.dt = ST_F32, .ndim = 2, .shape = {2, E}};
    dense_t *d = add_dense(pl, &fw, xl->factors);
    if (!(d->owned = malloc((size_t)E * 2 * sizeof(float)))) return oom();
    add_data(d, d->owned, (uint64_t)E * 2 * sizeof(float));
    for (int64_t e = 0; e < E; e++)
        for (int k = 0; k < 2; k++) {
            char name[NAME_MAX_LEN];
            snprintf(name, sizeof name, "layers.%d.mlp.experts.%s[%lld]", xl->layer, k ? "w2" : "w13", (long long)e);
            qtask_t *t = add_qtask(pl, name, NNQ_NVFP4, rows[k], cols[k], dst[2 * k] + (uint64_t)e * n[2 * k],
                                   dst[2 * k + 1] + (uint64_t)e * n[2 * k + 1], &d->owned[k * E + e]);
            add_qsrc(t, NN_QSRC_MXFP8, msrc[2 * k] + (uint64_t)e * mbytes[2 * k],
                     msrc[2 * k + 1] + (uint64_t)e * mbytes[2 * k + 1], rows[k]);
        }
    return 0;
}

static int build_plan(plan_t *pl, const wants_t *w, const src_t *s) {
    const nnq_config_t *c = &pl->cfg;
    const int64_t E = c->n_routed_experts;
    pl->dense = calloc((size_t)w->n + (size_t)c->num_hidden_layers + 1, sizeof *pl->dense);
    pl->xl = calloc((size_t)c->num_hidden_layers, sizeof *pl->xl);
    pl->regions = calloc((size_t)c->num_hidden_layers + 2, sizeof *pl->regions);
    pl->qt = calloc((size_t)w->n + (size_t)c->num_hidden_layers * 2 * (size_t)E, sizeof *pl->qt);
    if (!pl->dense || !pl->xl || !pl->regions || !pl->qt) return oom();
    for (int i = 0; i < w->n; i++) {
        const want_t *x = &w->v[i];
        if (x->kind == K_DENSE) {
            dense_t *d = add_dense(pl, x, NULL);
            if (!pl->q4 || !q4_nvfp4(x)) {
                add_data(d, src_data(s, x->src), x->src->nbytes);
                continue;
            }
            qtask_t *t = quant_dense(pl, d, NNQ_NVFP4);
            if (!t) return oom();
            add_qsrc(t, qsrc_fmt(x->dt), src_data(s, x->src), NULL, x->shape[0]);
        } else if (x->kind == K_UNEMBED) {
            /* only the first unpadded_vocab_size rows reach the logits (ambiguity 22) */
            dense_t *d = add_dense(pl, x, NULL);
            d->shape[0] = c->unpadded_vocab_size;
            if (!pl->q4 || !quantizable(x, pl->unembed_fmt == NNQ_NVFP4 ? 16 : 32)) {
                add_data(d, src_data(s, x->src), (uint64_t)c->unpadded_vocab_size * (uint64_t)c->hidden_size * 2);
                continue;
            }
            qtask_t *t = quant_dense(pl, d, pl->unembed_fmt);
            if (!t) return oom();
            add_qsrc(t, NN_QSRC_BF16, src_data(s, x->src), NULL, c->unpadded_vocab_size);
        } else if (x->kind == K_UQ) {
            char name[NAME_MAX_LEN];
            snprintf(name, sizeof name, "layers.%d.attn.uq_fused", x->layer);
            dense_t *d = add_dense(pl, x, name);
            static const char *const parts[] = {"attn.wq_du.weight", "attn.gate_attn.weight", "attn.wr_du.weight",
                                                "attn.attn_sink_proj.weight"};
            const want_t *p[4];
            d->shape[0] = 0;
            for (int k = 0; k < 4; k++) {
                p[k] = find_want(w, i, parts[k]);
                d->shape[0] += p[k]->shape[0];
            }
            qtask_t *t = NULL;
            if (pl->q4 && quantizable(x, 16) && !(t = quant_dense(pl, d, NNQ_NVFP4))) return oom();
            for (int k = 0; k < 4; k++)
                if (t) add_qsrc(t, qsrc_fmt(p[k]->dt), src_data(s, p[k]->src), NULL, p[k]->shape[0]);
                else add_data(d, src_data(s, p[k]->src), p[k]->src->nbytes);
        }
    }
    for (int l = 0; l < c->num_hidden_layers; l++) {
        xlayer_t *xl = &pl->xl[pl->n_xl++];
        char name[NAME_MAX_LEN];
        xl->layer = l;
        xl->format = is_nvfp4(s, l) ? NNQ_NVFP4 : NNQ_MXFP8;
        static const char *const parts[] = {"w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"};
        uint64_t off = 0;
        for (int k = 0; k < 4; k++) {
            snprintf(name, sizeof name, PREFIX "layers.%d.mlp.experts.%s", l, parts[k]);
            const st_tensor_t *t = src_find(s, name, 0);
            xl->src[k] = src_data(s, t);
            xl->span[k] = (nnq_span_t){align_up(off, NNQ_TENSOR_ALIGN), t->nbytes / (uint64_t)E};
            off = xl->span[k].off + xl->span[k].nbytes;
        }
        if (pl->q4 && xl->format == NNQ_MXFP8) {
            if (requant_experts(pl, xl) != 0) return -1;
            off = xl->span[3].off + xl->span[3].nbytes;
            xl->stride = align_up(off, NNQ_REGION_ALIGN);
            continue;
        }
        xl->stride = align_up(off, NNQ_REGION_ALIGN);
        if (xl->format != NNQ_NVFP4) continue;
        snprintf(xl->factors, sizeof xl->factors, "layers.%d.mlp.experts.factor", l);
        want_t fw = {.dt = ST_F32, .ndim = 2, .shape = {2, E}};
        dense_t *d = add_dense(pl, &fw, xl->factors);
        if (!(d->owned = malloc((size_t)E * 2 * sizeof(float)))) return oom();
        for (int k = 0; k < 2; k++) {
            const char *mat = k ? "w2" : "w13";
            char amax_name[NAME_MAX_LEN];
            snprintf(amax_name, sizeof amax_name, PREFIX "layers.%d.mlp.experts.%s_weight_amax", l, mat);
            const void *amax = src_data(s, src_find(s, amax_name, 0));
            snprintf(name, sizeof name, PREFIX "layers.%d.mlp.experts.%s_weight_outer_scale_denominator", l, mat);
            /* the reference rounds amax and the denominator to bf16 before dividing (ambiguity 3) */
            const float den = bf16_round(f32_at(src_data(s, src_find(s, name, 0)), 0));
            if (!isfinite(den) || !(den > 0)) {
                fprintf(stderr, "convert: %s is %g, not a positive finite number\n", name, den);
                return -1;
            }
            for (int64_t e = 0; e < E; e++) {
                const float fe = d->owned[k * E + e] = bf16_round(f32_at(amax, e)) / den;
                if (!isfinite(fe) || !(fe > 0)) {
                    fprintf(stderr, "convert: %s[%lld] gives factor %g, not a positive finite number\n", amax_name,
                            (long long)e, fe);
                    return -1;
                }
            }
        }
        add_data(d, d->owned, (uint64_t)E * 2 * sizeof(float));
    }
    return 0;
}

typedef struct {
    plan_t *pl;
    qchunk_t *ch;
    int n_ch, phase;
    _Atomic int next;
} qpool_t;

static void *quant_worker(void *arg) {
    qpool_t *q = arg;
    for (int i; (i = atomic_fetch_add(&q->next, 1)) < q->n_ch;) {
        qchunk_t *c = &q->ch[i];
        const qtask_t *t = &q->pl->qt[c->task];
        if (q->phase == 0) c->amax = nn_qmat_amax(&t->m, c->r0, c->r1);
        else if (t->format == NNQ_NVFP4) nn_nvfp4_rows(&t->m, *t->factor, c->r0, c->r1, t->codes, t->scales);
        else nn_mxfp8_rows(&t->m, c->r0, c->r1, t->codes, t->scales);
    }
    return NULL;
}

static void run_pool(qpool_t *q, int phase, int n_threads) {
    pthread_t th[256];
    int started = 0;
    q->phase = phase;
    atomic_store(&q->next, 0);
    for (; started < n_threads - 1 && started < 256; started++)
        if (pthread_create(&th[started], NULL, quant_worker, q) != 0) break;
    quant_worker(q);
    for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
}

/* Two passes over row chunks of about 1M weights: amax per matrix (it sets the NVFP4 factor), then the codes. */
static int quantize_all(plan_t *pl, int n_threads) {
    if (pl->n_qt == 0) return 0;
    int64_t n_ch = 0;
    for (int i = 0; i < pl->n_qt; i++) {
        const nn_qmat_t *m = &pl->qt[i].m;
        const int64_t per = m->K >= (1 << 20) ? 1 : (1 << 20) / m->K;
        n_ch += (m->N + per - 1) / per;
    }
    qpool_t q = {.pl = pl, .ch = calloc((size_t)n_ch + 1, sizeof *q.ch)};
    if (!q.ch) return -1;
    for (int i = 0; i < pl->n_qt; i++) {
        const nn_qmat_t *m = &pl->qt[i].m;
        const int64_t per = m->K >= (1 << 20) ? 1 : (1 << 20) / m->K;
        for (int64_t r = 0; r < m->N; r += per) q.ch[q.n_ch++] = (qchunk_t){i, r, r + per < m->N ? r + per : m->N, 0};
    }
    run_pool(&q, 0, n_threads);
    for (int i = 0; i < q.n_ch; i++) {
        qtask_t *t = &pl->qt[q.ch[i].task];
        t->amax = q.ch[i].amax < 0 || t->amax < 0 ? -1 : fmax(t->amax, q.ch[i].amax);
    }
    int rc = 0;
    for (int i = 0; i < pl->n_qt; i++) {
        qtask_t *t = &pl->qt[i];
        if (t->amax < 0) {
            fprintf(stderr, "convert: %s holds a value that is not finite\n", t->name);
            rc = -1;
        } else if (t->format == NNQ_MXFP8 && t->amax > ldexp(448, NN_UE8M0_LIMIT - 128)) {
            fprintf(stderr, "convert: %s holds a value too large for an in-range MXFP8 scale\n", t->name);
            rc = -1;
        } else if (t->factor) {
            *t->factor = nn_nvfp4_factor(t->amax);
        }
    }
    if (rc == 0) run_pool(&q, 1, n_threads);
    free(q.ch);
    return rc;
}

typedef struct {
    const uint8_t *codes, *scales;
    uint8_t *ucodes, *uscales;
    float factor;
    int64_t N, K, rows_per;
    _Atomic int64_t next;
} u2h_pool_t;

static void *u2h_worker(void *arg) {
    u2h_pool_t *p = arg;
    for (int64_t r; (r = atomic_fetch_add(&p->next, p->rows_per)) < p->N;) {
        const int64_t r1 = r + p->rows_per < p->N ? r + p->rows_per : p->N;
        nn_u2h_from_nvfp4_rows(p->codes, p->scales, p->factor, p->K, r, r1, p->ucodes, p->uscales);
    }
    return NULL;
}

static int u2h_quantize(const uint8_t *codes,
                        const uint8_t *scales,
                        float factor,
                        int64_t N,
                        int64_t K,
                        uint8_t *ucodes,
                        uint8_t *uscales,
                        int n_threads) {
    u2h_pool_t p = {codes, scales, ucodes, uscales, factor, N, K, 32, 0};
    pthread_t th[256];
    int started = 0;
    for (; started < n_threads - 1 && started < 256; started++)
        if (pthread_create(&th[started], NULL, u2h_worker, &p) != 0) break;
    u2h_worker(&p);
    for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
    return 0;
}

/* Adds unembed.proxy_u2h after the unembedding's NVFP4 pass, so its source values are exactly the
 * values the full unembedding kernel multiplies. */
static int add_proxy_dense(plan_t *pl, const dense_t *src, int n_threads) {
    if (src->format != NNQ_NVFP4 || src->ndim != 2) {
        fprintf(stderr, "convert: unembed.proxy_u2h needs an NVFP4 unembed.weight\n");
        return -1;
    }
    const uint64_t N = (uint64_t)src->shape[0], K = (uint64_t)src->shape[1];
    if (K % 32) {
        fprintf(stderr, "convert: unembed.proxy_u2h needs a multiple of 32 columns\n");
        return -1;
    }
    dense_t *d = &pl->dense[pl->n_dense++];
    memset(d, 0, sizeof *d);
    snprintf(d->name, sizeof d->name, "unembed.proxy_u2h");
    d->format = NNQ_U2H;
    d->ndim = 2;
    d->shape[0] = src->shape[0];
    d->shape[1] = src->shape[1];
    const uint64_t nd = N * K / 4, ns = N * K / 16;
    if (!(d->qbuf = malloc(nd + ns))) return oom();
    add_data(d, d->qbuf, nd);
    d->part[1].src[d->part[1].n_src++] = (part_t){d->qbuf + nd, ns};
    d->part[1].out.nbytes = ns;
    const uint8_t *codes = src->qbuf ? src->qbuf : src->part[0].src[0].p;
    const uint8_t *scales = src->qbuf ? src->qbuf + N * K / 2 : src->part[1].src[0].p;
    return u2h_quantize(codes, scales, src->factor, (int64_t)N, (int64_t)K, d->qbuf, d->qbuf + nd, n_threads);
}

static dense_t *find_dense(plan_t *pl, const char *name) {
    for (int i = 0; i < pl->n_dense; i++)
        if (strcmp(pl->dense[i].name, name) == 0) return &pl->dense[i];
    return NULL;
}

static void layout(plan_t *pl, uint64_t data_start) {
    uint64_t off = data_start;
    for (int i = 0; i < pl->n_dense; i++)
        for (int k = 0; k < 2; k++) {
            piece_t *pc = &pl->dense[i].part[k];
            if (!pc->n_src) continue;
            off = align_up(off, NNQ_TENSOR_ALIGN);
            pc->out.off = off;
            off += pc->out.nbytes;
        }
    pl->n_regions = 0;
    pl->regions[pl->n_regions++] = (region_t){.offset = data_start, .nbytes = off - data_start, .xl = -1};
    for (int i = 0; i < pl->n_xl; i++) {
        xlayer_t *x = &pl->xl[i];
        off = align_up(off, NNQ_REGION_ALIGN);
        x->offset = off;
        const uint64_t n = x->stride * (uint64_t)pl->cfg.n_routed_experts;
        pl->regions[pl->n_regions++] = (region_t){.offset = off, .nbytes = n, .xl = i};
        off += n;
    }
    if (pl->tok_len) {
        pl->tok_off = off = align_up(off, NNQ_REGION_ALIGN);
        pl->regions[pl->n_regions++] = (region_t){.offset = off, .nbytes = pl->tok_len, .xl = -2};
        off += pl->tok_len;
    }
    pl->file_size = off;
}

static void render_header(const plan_t *pl, sb_t *s) {
    s->n = 0;
    sb_printf(s, "{\"model\":\"%s\",\"quant\":\"%s\",\n\"config\":{", NNQ_MODEL, pl->q4 ? "q4" : "native");
    for (int i = 0; i < nnq_n_config_fields; i++) {
        const nnq_config_field_t *fd = &nnq_config_fields[i];
        const char *p = (const char *)&pl->cfg + fd->off;
        if (fd->is_f64) {
            double v;
            memcpy(&v, p, sizeof v);
            sb_printf(s, "%s\"%s\":%.17g", i ? "," : "", fd->key, v);
        } else {
            int64_t v;
            memcpy(&v, p, sizeof v);
            sb_printf(s, "%s\"%s\":%lld", i ? "," : "", fd->key, (long long)v);
        }
    }
    sb_printf(s, "},\n\"tensors\":[");
    for (int i = 0; i < pl->n_dense; i++) {
        const dense_t *d = &pl->dense[i];
        sb_printf(s, "%s\n{\"name\":\"%s\",\"format\":\"%s\",\"shape\":[", i ? "," : "", d->name,
                  nnq_format_name(d->format));
        for (int k = 0; k < d->ndim; k++) sb_printf(s, "%s%lld", k ? "," : "", (long long)d->shape[k]);
        sb_printf(s, "],\"parts\":{");
        for (int k = 0; k < 2; k++)
            if (d->part[k].n_src)
                sb_printf(s, "%s\"%s\":[%llu,%llu]", k ? "," : "", k ? "scales" : "data",
                          (unsigned long long)d->part[k].out.off, (unsigned long long)d->part[k].out.nbytes);
        sb_printf(s, "}");
        if (d->format == NNQ_NVFP4) sb_printf(s, ",\"factor\":%.9g", d->factor);
        sb_printf(s, "}");
    }
    sb_printf(s, "],\n\"experts\":{\"layers\":[");
    static const char *const spans[] = {"w13_codes", "w13_scales", "w2_codes", "w2_scales"};
    for (int i = 0; i < pl->n_xl; i++) {
        const xlayer_t *x = &pl->xl[i];
        sb_printf(s, "%s\n{\"layer\":%d,\"format\":\"%s\",\"offset\":%llu,\"stride\":%llu", i ? "," : "", x->layer,
                  x->format == NNQ_NVFP4 ? "nvfp4" : "mxfp8", (unsigned long long)x->offset,
                  (unsigned long long)x->stride);
        for (int k = 0; k < 4; k++)
            sb_printf(s, ",\"%s\":[%llu,%llu]", spans[k], (unsigned long long)x->span[k].off,
                      (unsigned long long)x->span[k].nbytes);
        if (x->factors[0]) sb_printf(s, ",\"factors\":\"%s\"", x->factors);
        sb_printf(s, "}");
    }
    sb_printf(s, "]},\n");
    if (pl->tok_len)
        sb_printf(s, "\"tokenizer\":{\"offset\":%llu,\"nbytes\":%llu},\n", (unsigned long long)pl->tok_off,
                  (unsigned long long)pl->tok_len);
    sb_printf(s, "\"sha256\":[");
    for (int i = 0; i < pl->n_regions; i++) {
        const region_t *r = &pl->regions[i];
        sb_printf(s, "%s\n{\"offset\":%llu,\"nbytes\":%llu,\"hex\":\"", i ? "," : "", (unsigned long long)r->offset,
                  (unsigned long long)r->nbytes);
        for (int k = 0; k < 32; k++) sb_printf(s, "%02x", r->sha[k]);
        sb_printf(s, "\"}");
    }
    sb_printf(s, "]}\n");
}

typedef struct {
    int fd;
    uint64_t pos;
    nn_sha256_t sha;
    region_t *r;
} writer_t;

static int put(writer_t *w, const void *p, uint64_t n) {
    const uint8_t *b = p;
    while (n) {
        const size_t k = n > WRITE_CHUNK ? WRITE_CHUNK : (size_t)n;
        const ssize_t got = pwrite(w->fd, b, k, (off_t)w->pos);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) {
            snprintf(w->r->err, sizeof w->r->err, "write at %llu: %s", (unsigned long long)w->pos,
                     got < 0 ? strerror(errno) : "no progress");
            return -1;
        }
        nn_sha256_update(&w->sha, b, (size_t)got);
        b += got;
        n -= (uint64_t)got;
        w->pos += (uint64_t)got;
    }
    return 0;
}

/* The output was ftruncate'd to its full size, so gaps already read as zeros. */
static void skip_to(writer_t *w, uint64_t pos) {
    static const uint8_t zero[4096];
    while (w->pos < pos) {
        const uint64_t k = pos - w->pos < sizeof zero ? pos - w->pos : sizeof zero;
        nn_sha256_update(&w->sha, zero, (size_t)k);
        w->pos += k;
    }
}

static int write_dense(writer_t *w, const dense_t *d) {
    for (int k = 0; k < 2; k++) {
        const piece_t *pc = &d->part[k];
        if (pc->n_src) skip_to(w, pc->out.off);
        for (int j = 0; j < pc->n_src; j++)
            if (put(w, pc->src[j].p, pc->src[j].n) != 0) return -1;
    }
    return 0;
}

/* Expert e's slice of each of the four source tensors, at the block's 256-aligned spans. */
static int write_expert_block(writer_t *w, const xlayer_t *x, int64_t e) {
    const uint64_t block = x->offset + (uint64_t)e * x->stride;
    for (int k = 0; k < 4; k++) {
        skip_to(w, block + x->span[k].off);
        if (put(w, x->src[k] + (uint64_t)e * (x->src_stride ? x->src_stride : x->span[k].nbytes), x->span[k].nbytes) !=
            0)
            return -1;
    }
    skip_to(w, block + x->stride);
    return 0;
}

static int write_region(const plan_t *pl, region_t *r) {
    writer_t w = {.fd = pl->fd, .pos = r->offset, .r = r};
    nn_sha256_init(&w.sha);
    if (r->xl == -2) {
        if (put(&w, pl->tok, pl->tok_len) != 0) return -1;
    } else if (r->xl < 0) {
        for (int i = 0; i < pl->n_dense; i++)
            if (write_dense(&w, &pl->dense[i]) != 0) return -1;
    } else {
        const xlayer_t *x = &pl->xl[r->xl];
        for (int64_t e = 0; e < pl->cfg.n_routed_experts; e++)
            if (write_expert_block(&w, x, e) != 0) return -1;
    }
    if (w.pos != r->offset + r->nbytes) {
        snprintf(r->err, sizeof r->err, "region at %llu wrote %llu of %llu bytes", (unsigned long long)r->offset,
                 (unsigned long long)(w.pos - r->offset), (unsigned long long)r->nbytes);
        return -1;
    }
    nn_sha256_final(&w.sha, r->sha);
    return 0;
}

static void *write_worker(void *arg) {
    plan_t *pl = arg;
    for (int i; (i = atomic_fetch_add(&pl->next, 1)) < pl->n_regions;) write_region(pl, &pl->regions[i]);
    return NULL;
}

static int write_header(const plan_t *pl, const sb_t *hdr, region_t *r) {
    uint8_t pre[NNQ_PREAMBLE] = {'N', 'N', 'Q', '3'};
    for (int i = 0; i < 4; i++) pre[4 + i] = (uint8_t)((uint32_t)NNQ_VERSION >> (8 * i));
    for (int i = 0; i < 8; i++) pre[8 + i] = (uint8_t)((uint64_t)hdr->n >> (8 * i));
    writer_t w = {.fd = pl->fd, .r = r};
    nn_sha256_init(&w.sha);
    if (put(&w, pre, sizeof pre) != 0 || put(&w, hdr->p, hdr->n) != 0) return -1;
    uint8_t digest[NNQ_HEADER_SHA];
    nn_sha256_final(&w.sha, digest);
    return put(&w, digest, sizeof digest);
}

static int full_sync(int fd) {
#ifdef F_FULLFSYNC
    if (fcntl(fd, F_FULLFSYNC) == 0) return 0;
#endif
    return fsync(fd);
}

/* Writes the regions, then the header that carries their hashes; closes pl->fd. */
static int write_all(plan_t *pl, sb_t *hdr, const char *tmp, int n_threads) {
    int rc = 0;
    if (ftruncate(pl->fd, (off_t)pl->file_size) != 0) {
        fprintf(stderr, "convert: %s: cannot size to %llu bytes: %s\n", tmp, (unsigned long long)pl->file_size,
                strerror(errno));
        rc = -1;
    }
    if (rc == 0) {
        if (n_threads > pl->n_regions) n_threads = pl->n_regions;
        pthread_t th[256];
        int started = 0;
        atomic_store(&pl->next, 0);
        for (; started < n_threads - 1 && started < 256; started++)
            if (pthread_create(&th[started], NULL, write_worker, pl) != 0) break;
        write_worker(pl);
        for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
        for (int i = 0; i < pl->n_regions; i++)
            if (pl->regions[i].err[0]) {
                fprintf(stderr, "convert: %s: %s\n", tmp, pl->regions[i].err);
                rc = -1;
            }
    }
    if (rc == 0) {
        const size_t want_len = hdr->n;
        render_header(pl, hdr);
        region_t hr = {0};
        if (hdr->oom || hdr->n != want_len) {
            fprintf(stderr, "convert: header changed size after hashing\n");
            rc = -1;
        } else if (write_header(pl, hdr, &hr) != 0) {
            fprintf(stderr, "convert: %s: header %s\n", tmp, hr.err);
            rc = -1;
        } else if (full_sync(pl->fd) != 0) {
            fprintf(stderr, "convert: %s: sync: %s\n", tmp, strerror(errno));
            rc = -1;
        }
    }
    if (close(pl->fd) != 0 && rc == 0) {
        fprintf(stderr, "convert: %s: %s\n", tmp, strerror(errno));
        rc = -1;
    }
    return rc;
}

static int create_temp(const char *out, char *tmp, size_t n, int *fd) {
    if ((size_t)snprintf(tmp, n, "%s.XXXXXX", out) >= n) {
        fprintf(stderr, "convert: %s: path too long\n", out);
        return -1;
    }
    if ((*fd = mkstemp(tmp)) < 0) {
        fprintf(stderr, "convert: %s: %s\n", tmp, strerror(errno));
        return -1;
    }
    if (fchmod(*fd, 0644) != 0) {
        fprintf(stderr, "convert: %s: %s\n", tmp, strerror(errno));
        close(*fd);
        unlink(tmp);
        return -1;
    }
    return 0;
}

static int publish(const char *tmp, const char *out) {
    if (rename(tmp, out) != 0) {
        fprintf(stderr, "convert: %s: %s\n", out, strerror(errno));
        return -1;
    }
    char dir[4096];
    snprintf(dir, sizeof dir, "%s", out);
    char *slash = strrchr(dir, '/');
    if (!slash) snprintf(dir, sizeof dir, ".");
    else if (slash == dir) dir[1] = 0;
    else *slash = 0;
    const int dfd = open(dir, O_RDONLY);
    if (dfd < 0 || fsync(dfd) != 0) {
        fprintf(stderr, "convert: %s: cannot sync the directory: %s\n", dir, strerror(errno));
        if (dfd >= 0) close(dfd);
        return -1;
    }
    close(dfd);
    return 0;
}

static void free_plan(plan_t *pl);

static int dense_data_first(const void *aa, const void *bb) {
    const dense_t *a = aa, *b = bb;
    return (a->part[0].out.off > b->part[0].out.off) - (a->part[0].out.off < b->part[0].out.off);
}

static int copy_plan_from_nnq(plan_t *pl, const nnq_file_t *f) {
    pl->cfg = f->cfg;
    pl->q4 = f->quant == NNQ_QUANT_Q4;
    pl->proxy = 1;
    const int64_t L = f->cfg.num_hidden_layers;
    pl->dense = calloc((size_t)f->n_tensors + 1, sizeof *pl->dense);
    pl->xl = calloc((size_t)L, sizeof *pl->xl);
    pl->regions = calloc((size_t)L + 2, sizeof *pl->regions);
    if (!pl->dense || !pl->xl || !pl->regions) return oom();
    for (int i = 0; i < f->n_tensors; i++) {
        const nnq_tensor_t *t = &f->tensors[i];
        if (strcmp(t->name, "unembed.proxy_u2h") == 0) {
            fprintf(stderr, "convert: input already has unembed.proxy_u2h\n");
            return -1;
        }
        dense_t *d = &pl->dense[pl->n_dense++];
        memset(d, 0, sizeof *d);
        snprintf(d->name, sizeof d->name, "%s", t->name);
        d->format = t->format;
        d->ndim = t->ndim;
        memcpy(d->shape, t->shape, sizeof d->shape);
        d->factor = t->factor;
        d->part[0].src[d->part[0].n_src++] = (part_t){nnq_data(f, t), t->data.nbytes};
        d->part[0].out = t->data;
        if (t->scales.nbytes) {
            d->part[1].src[d->part[1].n_src++] = (part_t){nnq_scales(f, t), t->scales.nbytes};
            d->part[1].out = t->scales;
        }
    }
    qsort(pl->dense, (size_t)pl->n_dense, sizeof *pl->dense, dense_data_first);
    for (int64_t l = 0; l < L; l++) {
        const nnq_experts_t *xe = nnq_experts(f, (int)l);
        if (!xe) {
            fprintf(stderr, "convert: input lacks expert layer %lld\n", (long long)l);
            return -1;
        }
        xlayer_t *x = &pl->xl[pl->n_xl++];
        memset(x, 0, sizeof *x);
        x->layer = (int)l;
        x->format = xe->format;
        x->stride = xe->stride;
        x->src_stride = xe->stride;
        const nnq_span_t *sp[4] = {&xe->w13_codes, &xe->w13_scales, &xe->w2_codes, &xe->w2_scales};
        for (int k = 0; k < 4; k++) {
            x->span[k] = *sp[k];
            x->src[k] = f->map + xe->offset + sp[k]->off;
        }
        if (xe->factors) snprintf(x->factors, sizeof x->factors, "%s", xe->factors->name);
    }
    pl->tok = f->tok_nbytes ? f->map + f->tok_offset : NULL;
    pl->tok_len = f->tok_nbytes;
    return 0;
}

static int same_file(const char *a, const char *b) {
    struct stat sa, sb;
    return stat(a, &sa) == 0 && stat(b, &sb) == 0 && sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
}

static int convert_add_proxy(const char *in, const char *out, int n_threads) {
    if (same_file(in, out) || strcmp(in, out) == 0) {
        fprintf(stderr, "convert: --add-proxy writes a new file; input and output must differ\n");
        return 2;
    }
    char err[1024], tmp[4096];
    nnq_file_t *f = NULL;
    if (nnq_open(&f, in, err, sizeof err) != NN_OK) {
        fprintf(stderr, "convert: %s\n", err);
        return 1;
    }
    int rc = 1;
    plan_t pl = {0};
    sb_t hdr = {0};
    do {
        if (f->quant != NNQ_QUANT_Q4) {
            fprintf(stderr, "convert: --add-proxy expects a q4 .nnq input\n");
            break;
        }
        if (copy_plan_from_nnq(&pl, f) != 0) break;
        dense_t *src = find_dense(&pl, "unembed.weight");
        if (!src) {
            fprintf(stderr, "convert: input lacks unembed.weight\n");
            break;
        }
        const double tq = now_s();
        if (add_proxy_dense(&pl, src, n_threads) != 0) break;
        printf("quantized unembed.proxy_u2h in %.2f s\n", now_s() - tq);
        uint64_t data_start = NNQ_REGION_ALIGN;
        int layout_bad = 0;
        for (int iter = 0;; iter++) {
            layout(&pl, data_start);
            render_header(&pl, &hdr);
            const uint64_t need = align_up(NNQ_PREAMBLE + hdr.n + NNQ_HEADER_SHA, NNQ_REGION_ALIGN);
            if (hdr.oom || iter == 8) {
                fprintf(stderr, "convert: cannot lay out the header\n");
                layout_bad = 1;
                break;
            }
            if (need <= data_start) break;
            data_start = need;
        }
        if (layout_bad) break;
        if (create_temp(out, tmp, sizeof tmp, &pl.fd) != 0) break;
        if (write_all(&pl, &hdr, tmp, n_threads) != 0 || publish(tmp, out) != 0) {
            unlink(tmp);
            break;
        }
        printf("wrote %s (q4 + unembed proxy): %.2f GB\n", out, pl.file_size / 1e9);
        rc = 0;
    } while (0);
    free(hdr.p);
    free_plan(&pl);
    nnq_close(f);
    return rc;
}

static void free_plan(plan_t *pl) {
    for (int i = 0; pl->dense && i < pl->n_dense; i++) {
        free(pl->dense[i].owned);
        free(pl->dense[i].qbuf);
    }
    for (int i = 0; pl->xl && i < pl->n_xl; i++) free(pl->xl[i].owned);
    free(pl->dense);
    free(pl->xl);
    free(pl->qt);
    free(pl->regions);
}

int cmd_convert(int argc, char **argv) {
    const char *dir = NULL, *out = NULL, *quant = "q4", *unembed = NULL, *proxy_in = NULL;
    int proxy = 0, has_quant = 0, n_threads = (int)sysconf(_SC_NPROCESSORS_ONLN), bad = 0;
    for (int i = 0; i < argc && !bad; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (strcmp(a, "-o") == 0 && v) out = argv[++i];
        else if (strcmp(a, "--quant") == 0 && v) quant = argv[++i], has_quant = 1;
        else if (strcmp(a, "--unembed") == 0 && v) unembed = argv[++i];
        else if (strcmp(a, "--unembed-proxy") == 0) proxy = 1;
        else if (strcmp(a, "--add-proxy") == 0 && v) proxy_in = argv[++i];
        else if (strcmp(a, "--threads") == 0 && v) bad = cli_i32(a, argv[++i], 1, 1024, &n_threads);
        else if (a[0] != '-' && !dir) dir = a;
        else {
            cli_bad_arg(a);
            bad = 1;
        }
    }
    if (!bad && strcmp(quant, "q4") != 0 && strcmp(quant, "native") != 0) {
        fprintf(stderr, "--quant expects q4 or native, got '%s'\n", quant);
        bad = 1;
    }
    if (!bad && unembed && strcmp(unembed, "mxfp8") != 0 && strcmp(unembed, "nvfp4") != 0) {
        fprintf(stderr, "--unembed expects mxfp8 or nvfp4, got '%s'\n", unembed);
        bad = 1;
    }
    if (!bad && unembed && strcmp(quant, "q4") != 0) {
        fprintf(stderr, "--unembed applies to --quant q4 only\n");
        bad = 1;
    }
    if (!bad && proxy && (strcmp(quant, "q4") != 0 || (unembed && strcmp(unembed, "mxfp8") == 0))) {
        fprintf(stderr, "--unembed-proxy applies to --quant q4 with an NVFP4 unembedding only\n");
        bad = 1;
    }
    if (!bad && proxy_in && dir) {
        fprintf(stderr, "--add-proxy takes no checkpoint directory\n");
        bad = 1;
    }
    if (!bad && proxy_in && (has_quant || unembed || proxy)) {
        fprintf(stderr, "--add-proxy takes neither --quant, --unembed nor --unembed-proxy\n");
        bad = 1;
    }
    if (!bad && !proxy_in && (!dir || !out)) fprintf(stderr, "missing %s\n", !dir ? "<hf_dir>" : "-o <out.nnq>");
    if (!bad && proxy_in && !out) fprintf(stderr, "missing -o <out.nnq>\n");
    if (bad || (!proxy_in && (!dir || !out)) || (proxy_in && !out)) {
        fprintf(stderr, "usage: nomnom convert <hf_dir> -o <out.nnq> [--quant q4|native] [--unembed nvfp4|mxfp8] "
                        "[--unembed-proxy] [--threads N]\n"
                        "       nomnom convert --add-proxy <in.nnq> -o <out.nnq> [--threads N]\n");
        return 2;
    }
    if (proxy_in) return convert_add_proxy(proxy_in, out, n_threads);
    const double t0 = now_s();
    plan_t pl = {.q4 = strcmp(quant, "q4") == 0,
                 .unembed_fmt = unembed && strcmp(unembed, "mxfp8") == 0 ? NNQ_MXFP8 : NNQ_NVFP4,
                 .proxy = proxy};
    src_t src;
    wants_t w = {0};
    sb_t hdr = {0};
    char tmp[4096], tok_err[512];
    uint8_t *tok = NULL;
    size_t tok_len = 0;
    int rc = -1;
    if (load_config(dir, &pl.cfg) != 0) return 1;
    if (open_sources(dir, &src) != 0) return 1;
    build_wants(&w, &pl.cfg, &src);
    if (w.oom || check_tensors(&w, &src) != 0) goto done;
    if (build_plan(&pl, &w, &src) != 0) goto done;
    if (nn_tok_build(dir, &tok, &tok_len, tok_err, sizeof tok_err) < 0) {
        fprintf(stderr, "convert: %s\n", tok_err);
        goto done;
    }
    pl.tok = tok;
    pl.tok_len = tok_len;
    const double tq = now_s();
    if (quantize_all(&pl, n_threads) != 0) goto done;
    if (pl.n_qt) printf("quantized %d matrices in %.2f s\n", pl.n_qt, now_s() - tq);
    if (pl.proxy && add_proxy_dense(&pl, find_dense(&pl, "unembed.weight"), n_threads) != 0) goto done;
    uint64_t data_start = NNQ_REGION_ALIGN;
    for (int iter = 0;; iter++) {
        layout(&pl, data_start);
        render_header(&pl, &hdr);
        const uint64_t need = align_up(NNQ_PREAMBLE + hdr.n + NNQ_HEADER_SHA, NNQ_REGION_ALIGN);
        if (hdr.oom || iter == 8) {
            fprintf(stderr, "convert: cannot lay out the header\n");
            goto done;
        }
        if (need <= data_start) break;
        data_start = need;
    }
    if (create_temp(out, tmp, sizeof tmp, &pl.fd) != 0) goto done;
    if (write_all(&pl, &hdr, tmp, n_threads) != 0 || publish(tmp, out) != 0) {
        unlink(tmp);
        goto done;
    }
    int nv = 0;
    for (int i = 0; i < pl.n_xl; i++) nv += pl.xl[i].format == NNQ_NVFP4;
    printf("wrote %s (%s): %d dense tensors, %d expert layers (%d nvfp4, %d mxfp8), %.2f GB in %.1f s\n", out, quant,
           pl.n_dense, pl.n_xl, nv, pl.n_xl - nv, pl.file_size / 1e9, now_s() - t0);
    rc = 0;
done:
    free(tok);
    free(hdr.p);
    free_plan(&pl);
    free(w.v);
    close_sources(&src);
    return rc == 0 ? 0 : 1;
}
