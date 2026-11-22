#include "convert.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "cli.h"
#include "format/json_walk.h"
#include "format/nnq.h"
#include "format/safetensors.h"
#include "format/sha256.h"

#define PREFIX "model.llm."
#define MAX_SHARDS 64
#define NAME_MAX_LEN 96
#define LIST_MAX 20
#define WRITE_CHUNK (64ull << 20)

static uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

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

/* ---- config.json ---- */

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
        if (p->seen & (1ull << i)) return jw_fail(err, errlen, "config.json: %s given twice", key);
        p->seen |= 1ull << i;
        char *dst = (char *)p->cfg + fd->off;
        if (fd->is_f64) {
            double v;
            if (jw_f64(c, &v) != 0) return jw_fail(err, errlen, "config.json: %s is not a number", key);
            memcpy(dst, &v, sizeof v);
        } else {
            int64_t v;
            if (jl_parse_i64(c, &v) != 0) return jw_fail(err, errlen, "config.json: %s is not an integer", key);
            memcpy(dst, &v, sizeof v);
        }
        return 0;
    }
    return 0;
}

static int skip_unhandled(jl_cursor *c, int handled, const char *key, char *err, size_t errlen) {
    if (handled || jl_skip_value(c) == 0) return 0;
    return jw_fail(err, errlen, "config.json: malformed value for %s", key);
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
        if (!(p.seen & (1ull << i))) rc = jw_fail(err, sizeof err, "config.json lacks %s", nnq_config_fields[i].key);
    if (rc == 0) rc = nnq_config_check(cfg, err, sizeof err);
    if (rc != 0) fprintf(stderr, "convert: %s: %s\n", path, err);
    return rc;
}

/* ---- source shards ---- */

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
        return jw_fail(err, errlen, "weight_map[%s] is not a plain file name", key);
    for (int i = 0; i < s->n; i++)
        if (strcmp(s->names[i], file) == 0) return 0;
    if (s->n == MAX_SHARDS) return jw_fail(err, errlen, "more than %d shards", MAX_SHARDS);
    memcpy(s->names[s->n++], file, sizeof file);
    return 0;
}

static int index_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    if (strcmp(key, "weight_map") == 0) return jw_object(c, shard_member, ctx, err, errlen);
    return jl_skip_value(c) == 0 ? 0 : jw_fail(err, errlen, "malformed value for %s", key);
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

/* ---- the tensors docs/inkling2.md §2 requires ---- */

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

static void __attribute__((format(printf, 8, 9))) want(wants_t *w, kind_t kind, int layer, st_dtype_t dt, int ndim,
                                                       int64_t d0, int64_t d1, const char *fmt, ...) {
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

static void want3(wants_t *w, kind_t kind, int layer, st_dtype_t dt, int64_t d0, int64_t d1, int64_t d2,
                  const char *name) {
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

/* ---- output plan ---- */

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
} dense_t;

typedef struct {
    int layer, format;
    uint64_t offset, stride;
    nnq_span_t span[4];
    const uint8_t *src[4];
    char factors[NAME_MAX_LEN];
} xlayer_t;

typedef struct {
    uint64_t offset, nbytes;
    int xl; /* -1: the dense region */
    uint8_t sha[32];
    char err[256];
} region_t;

typedef struct {
    nnq_config_t cfg;
    dense_t *dense;
    int n_dense;
    xlayer_t *xl;
    int n_xl;
    region_t *regions;
    int n_regions;
    uint64_t data_start, file_size;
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

static int build_plan(plan_t *pl, const wants_t *w, const src_t *s) {
    const nnq_config_t *c = &pl->cfg;
    const int64_t E = c->n_routed_experts;
    pl->dense = calloc((size_t)w->n + (size_t)c->num_hidden_layers, sizeof *pl->dense);
    pl->xl = calloc((size_t)c->num_hidden_layers, sizeof *pl->xl);
    pl->regions = calloc((size_t)c->num_hidden_layers + 1, sizeof *pl->regions);
    if (!pl->dense || !pl->xl || !pl->regions) return -1;
    for (int i = 0; i < w->n; i++) {
        const want_t *x = &w->v[i];
        if (x->kind == K_DENSE) {
            add_data(add_dense(pl, x, NULL), src_data(s, x->src), x->src->nbytes);
        } else if (x->kind == K_UNEMBED) {
            /* only the first unpadded_vocab_size rows reach the logits (ambiguity 22) */
            dense_t *d = add_dense(pl, x, NULL);
            d->shape[0] = c->unpadded_vocab_size;
            add_data(d, src_data(s, x->src), (uint64_t)c->unpadded_vocab_size * (uint64_t)c->hidden_size * 2);
        } else if (x->kind == K_UQ) {
            char name[NAME_MAX_LEN];
            snprintf(name, sizeof name, "layers.%d.attn.uq_fused", x->layer);
            dense_t *d = add_dense(pl, x, name);
            static const char *const parts[] = {"attn.wq_du.weight", "attn.gate_attn.weight", "attn.wr_du.weight",
                                                "attn.attn_sink_proj.weight"};
            d->shape[0] = 0;
            for (int k = 0; k < 4; k++) {
                const want_t *p = find_want(w, i, parts[k]);
                d->shape[0] += p->shape[0];
                add_data(d, src_data(s, p->src), p->src->nbytes);
            }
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
        xl->stride = align_up(off, NNQ_REGION_ALIGN);
        if (xl->format != NNQ_NVFP4) continue;
        snprintf(xl->factors, sizeof xl->factors, "layers.%d.mlp.experts.factor", l);
        want_t fw = {.dt = ST_F32, .ndim = 2, .shape = {2, E}};
        dense_t *d = add_dense(pl, &fw, xl->factors);
        if (!(d->owned = malloc((size_t)E * 2 * sizeof(float)))) return -1;
        for (int k = 0; k < 2; k++) {
            const char *mat = k ? "w2" : "w13";
            snprintf(name, sizeof name, PREFIX "layers.%d.mlp.experts.%s_weight_amax", l, mat);
            const void *amax = src_data(s, src_find(s, name, 0));
            snprintf(name, sizeof name, PREFIX "layers.%d.mlp.experts.%s_weight_outer_scale_denominator", l, mat);
            const float den = bf16_round(f32_at(src_data(s, src_find(s, name, 0)), 0));
            /* the reference rounds amax and the denominator to bf16 before dividing (ambiguity 3) */
            for (int64_t e = 0; e < E; e++) d->owned[k * E + e] = bf16_round(f32_at(amax, e)) / den;
        }
        add_data(d, d->owned, (uint64_t)E * 2 * sizeof(float));
    }
    return 0;
}

static void layout(plan_t *pl, uint64_t data_start) {
    uint64_t off = data_start;
    pl->data_start = data_start;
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
    pl->file_size = off;
}

static void render_header(const plan_t *pl, sb_t *s) {
    s->n = 0;
    sb_printf(s, "{\"model\":\"%s\",\"quant\":\"native\",\n\"config\":{", NNQ_MODEL);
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
    sb_printf(s, "]},\n\"sha256\":[");
    for (int i = 0; i < pl->n_regions; i++) {
        const region_t *r = &pl->regions[i];
        sb_printf(s, "%s\n{\"offset\":%llu,\"nbytes\":%llu,\"hex\":\"", i ? "," : "", (unsigned long long)r->offset,
                  (unsigned long long)r->nbytes);
        for (int k = 0; k < 32; k++) sb_printf(s, "%02x", r->sha[k]);
        sb_printf(s, "\"}");
    }
    sb_printf(s, "]}\n");
}

/* ---- writing ---- */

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
        if (put(w, x->src[k] + (uint64_t)e * x->span[k].nbytes, x->span[k].nbytes) != 0) return -1;
    }
    skip_to(w, block + x->stride);
    return 0;
}

static int write_region(const plan_t *pl, region_t *r) {
    writer_t w = {.fd = pl->fd, .pos = r->offset, .r = r};
    nn_sha256_init(&w.sha);
    if (r->xl < 0) {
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

static int write_all(plan_t *pl, sb_t *hdr, const char *tmp, int n_threads) {
    pl->fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (pl->fd < 0) {
        fprintf(stderr, "convert: %s: %s\n", tmp, strerror(errno));
        return -1;
    }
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
        uint8_t pre[NNQ_PREAMBLE] = {'N', 'N', 'Q', '3'};
        for (int i = 0; i < 4; i++) pre[4 + i] = (uint8_t)((uint32_t)NNQ_VERSION >> (8 * i));
        for (int i = 0; i < 8; i++) pre[8 + i] = (uint8_t)((uint64_t)hdr->n >> (8 * i));
        if (hdr->oom || hdr->n != want_len) {
            fprintf(stderr, "convert: header changed size after hashing\n");
            rc = -1;
        } else if (pwrite(pl->fd, pre, sizeof pre, 0) != (ssize_t)sizeof pre ||
                   pwrite(pl->fd, hdr->p, hdr->n, NNQ_PREAMBLE) != (ssize_t)hdr->n || fsync(pl->fd) != 0) {
            fprintf(stderr, "convert: %s: writing the header failed: %s\n", tmp, strerror(errno));
            rc = -1;
        }
    }
    if (close(pl->fd) != 0 && rc == 0) {
        fprintf(stderr, "convert: %s: %s\n", tmp, strerror(errno));
        rc = -1;
    }
    return rc;
}

static void free_plan(plan_t *pl) {
    for (int i = 0; pl->dense && i < pl->n_dense; i++) free(pl->dense[i].owned);
    free(pl->dense);
    free(pl->xl);
    free(pl->regions);
}

int cmd_convert(int argc, char **argv) {
    const char *dir = NULL, *out = NULL;
    int n_threads = (int)sysconf(_SC_NPROCESSORS_ONLN), bad = 0;
    for (int i = 0; i < argc && !bad; i++) {
        if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) out = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (argv[i][0] != '-' && !dir) dir = argv[i];
        else bad = 1;
    }
    if (bad || !dir || !out || n_threads < 1) {
        fprintf(stderr, "usage: nomnom convert <hf_dir> -o <out.nnq> [--threads N]\n");
        return 2;
    }
    const double t0 = now_s();
    plan_t pl = {0};
    src_t src;
    wants_t w = {0};
    sb_t hdr = {0};
    char tmp[4096];
    int rc = -1;
    if (load_config(dir, &pl.cfg) != 0) return 1;
    if (open_sources(dir, &src) != 0) return 1;
    build_wants(&w, &pl.cfg, &src);
    if (w.oom || check_tensors(&w, &src) != 0) goto done;
    if (build_plan(&pl, &w, &src) != 0) {
        fprintf(stderr, "convert: out of memory\n");
        goto done;
    }
    uint64_t data_start = NNQ_REGION_ALIGN;
    for (int iter = 0;; iter++) {
        layout(&pl, data_start);
        render_header(&pl, &hdr);
        const uint64_t need = align_up(NNQ_PREAMBLE + hdr.n, NNQ_REGION_ALIGN);
        if (hdr.oom || iter == 8) {
            fprintf(stderr, "convert: cannot lay out the header\n");
            goto done;
        }
        if (need <= data_start) break;
        data_start = need;
    }
    snprintf(tmp, sizeof tmp, "%s.tmp", out);
    if (write_all(&pl, &hdr, tmp, n_threads) != 0) {
        unlink(tmp);
        goto done;
    }
    if (rename(tmp, out) != 0) {
        fprintf(stderr, "convert: %s: %s\n", out, strerror(errno));
        unlink(tmp);
        goto done;
    }
    int nv = 0;
    for (int i = 0; i < pl.n_xl; i++) nv += pl.xl[i].format == NNQ_NVFP4;
    printf("wrote %s: %d dense tensors, %d expert layers (%d nvfp4, %d mxfp8), %.2f GB in %.1f s\n", out, pl.n_dense,
           pl.n_xl, nv, pl.n_xl - nv, pl.file_size / 1e9, now_s() - t0);
    rc = 0;
done:
    free(hdr.p);
    free_plan(&pl);
    free(w.v);
    close_sources(&src);
    return rc == 0 ? 0 : 1;
}
