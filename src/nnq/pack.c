/* pack - .nnq v2 writer (HF safetensors + MLX import + verify).
 *
 * Streaming one-pass writer: payloads are quantized tensor-by-tensor and
 * written behind a reserved header window while being hashed; the header is
 * written last into the reserve. Peak memory = one tensor's A/B regions.
 *
 * Tensor order (fixed, deterministic):
 *   embed, per layer {input_norm, qkv, qkv_bias, o, post_norm, gate_up, down},
 *   final_norm, tokenizer blob.
 *
 * Fused row mappings:
 *   qkv     rows [q(0..H-1); k(0..kvd-1); v(0..kvd-1)]
 *   gate_up 64-row interleave: out 128j+t (t<64) = gate 64j+t,
 *           out 128j+64+t = up 64j+t
 */
#include "pack.h"
#include "nnq.h"
#include "quant.h"
#include "sha256.h"
#include "../util/json.h"
#include "../util/st.h"
#include "../util/pool.h"

#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define HEADER_RESERVE (1u << 20)   /* 1 MiB header window; multiple of 16384 */
#define EMIT_MAX_PARTS 3
#define PACKER_ID "nomnom-pack-2.0.0"

/* ---- error accumulation -------------------------------------------------- */

static void perr(char *err, size_t errsz, const char *fmt, ...) {
    va_list ap;
    size_t len = strlen(err);
    if (len && len + 2 < errsz) { err[len] = ';'; err[len + 1] = ' '; err[len + 2] = 0; len += 2; }
    va_start(ap, fmt);
    vsnprintf(err + len, errsz - len, fmt, ap);
    va_end(ap);
}

/* ---- flat-JSON config lookup ---------------------------------------------- */

/* dotted-path lookup ("quantization.group_size"); positions c at the value */
static int cj_find(jl_cursor *c, const char *dotted) {
    char path[128];
    snprintf(path, sizeof path, "%s", dotted);
    char *toks[8];
    int ntok = 0;
    char *saveptr = NULL;
    for (char *tok = strtok_r(path, ".", &saveptr); tok && ntok < 8; tok = strtok_r(NULL, ".", &saveptr))
        toks[ntok++] = tok;
    if (jl_expect(c, '{') != 0) return 0;
    for (int ti = 0; ti < ntok; ti++) {
        int found = 0;
        for (;;) {
            int pk = jl_peek(c);
            if (pk == '}' || pk < 0) return 0;
            if (pk == ',') { jl_expect(c, ','); continue; }
            char k[64];
            if (jl_parse_string(c, k, sizeof k, NULL) != 0 || jl_expect(c, ':') != 0) return 0;
            if (strcmp(k, toks[ti]) == 0) { found = 1; break; }
            if (jl_skip_value(c) != 0) return 0;
        }
        if (!found) return 0;
        if (ti + 1 < ntok) {
            if (jl_expect(c, '{') != 0) return 0;          /* descend */
        }
    }
    return 1;
}

static int cj_num(const char *json, size_t len, const char *key, double *out) {
    jl_cursor c = { json, json + len };
    if (!cj_find(&c, key)) return -1;
    int64_t i = 0; double d = 0; int is_int = 0;
    if (jl_parse_num(&c, &i, &d, &is_int) != 0) return -1;
    *out = is_int ? (double)i : d;
    return 0;
}

static int cj_bool(const char *json, size_t len, const char *key, int *out) {
    jl_cursor c = { json, json + len };
    if (!cj_find(&c, key)) return -1;
    int pk = jl_peek(&c);
    if (pk == 't') { jl_skip_value(&c); *out = 1; return 0; }
    if (pk == 'f') { jl_skip_value(&c); *out = 0; return 0; }
    return -1;
}

/* string value; returns malloc'd NUL-terminated, or NULL */
static char *cj_strd(const char *json, size_t len, const char *key) {
    jl_cursor c = { json, json + len };
    if (!cj_find(&c, key)) return NULL;
    char tmp[65536];
    size_t n = 0;
    if (jl_parse_string(&c, tmp, sizeof tmp, &n) != 0) return NULL;
    char *out = malloc(n + 1);
    memcpy(out, tmp, n + 1);
    return out;
}

static int cj_str(const char *json, size_t len, const char *key, char *buf, size_t bufsz) {
    char *s = cj_strd(json, len, key);
    if (!s) return -1;
    snprintf(buf, bufsz, "%s", s);
    free(s);
    return 0;
}

static char *read_file(const char *path, size_t *len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long n = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char *buf = malloc((size_t)n + 1);
    if (fread(buf, 1, (size_t)n, fp) != (size_t)n) { fclose(fp); free(buf); return NULL; }
    fclose(fp);
    buf[n] = 0;
    if (len) *len = (size_t)n;
    return buf;
}

static void mtime_utc(const char *path, char *out, size_t outsz) {
    struct stat st;
    if (stat(path, &st) != 0) { snprintf(out, outsz, "1970-01-01T00:00:00Z"); return; }
    struct tm tmv;
    gmtime_r(&st.st_mtime, &tmv);
    strftime(out, outsz, "%Y-%m-%dT%H:%M:%SZ", &tmv);
}

/* ---- output writer --------------------------------------------------------- */

typedef struct {
    int fd;
    uint64_t payload_base;
    uint64_t cursor;
    char *json; size_t json_len, json_cap;
} writer_t;

static void winit(writer_t *w, int fd) {
    w->fd = fd;
    w->payload_base = HEADER_RESERVE;
    w->cursor = w->payload_base;
    w->json_cap = HEADER_RESERVE;
    w->json = malloc(w->json_cap);
    w->json_len = 0;
    w->json[0] = 0;
}

static void wj(writer_t *w, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (w->json_len + (size_t)need + 1 > w->json_cap) {
        while (w->json_len + (size_t)need + 1 > w->json_cap) w->json_cap *= 2;
        w->json = realloc(w->json, w->json_cap);
    }
    va_start(ap, fmt);
    vsnprintf(w->json + w->json_len, (size_t)need + 1, fmt, ap);
    va_end(ap);
    w->json_len += (size_t)need;
}

static int wstream(writer_t *w, nn_sha256_t *sha, const void *buf, uint64_t len) {
    const uint8_t *p = buf;
    uint64_t left = len;
    while (left > 0) {
        size_t chunk = left > (1u << 20) ? (1u << 20) : (size_t)left;
        if (pwrite(w->fd, p, chunk, (off_t)w->cursor) != (ssize_t)chunk) return -1;
        if (sha) nn_sha256_update(sha, p, chunk);
        w->cursor += chunk;
        p += chunk; left -= chunk;
    }
    return 0;
}

static int wzeros(writer_t *w, uint64_t n) {
    static const char zeros[4096] = {0};
    while (n > 0) {
        size_t chunk = n > 4096 ? 4096 : (size_t)n;
        if (wstream(w, NULL, zeros, chunk) != 0) return -1;
        n -= chunk;
    }
    return 0;
}

static int walign16k(writer_t *w) {
    uint64_t aligned = (w->cursor + NNQ_ALIGN - 1) & ~(NNQ_ALIGN - 1);
    return wzeros(w, aligned - w->cursor);
}

/* raw span of a top-level key's value */
static int raw_span(const char *json, size_t len, const char *key, const char **s, const char **e2) {
    jl_cursor c = { json, json + len };
    if (!cj_find(&c, key)) return -1;
    *s = c.p;
    if (jl_skip_value(&c) != 0) return -1;
    *e2 = c.p;
    return 0;
}

/* ---- safetensors shard set -------------------------------------------------- */

typedef struct { nn_st_index_t ix; char *path; int fd; } stfile_t;
typedef struct { stfile_t *f; int n; } stset_t;

#define MAX_SHARDS 16

static const nn_tensor_info_t *stset_find(const stset_t *ss, const char *name) {
    for (int i = 0; i < ss->n; i++) {
        const nn_tensor_info_t *t = nn_st_find(&ss->f[i].ix, name, strlen(name));
        if (t) return t;
    }
    return NULL;
}

static int stset_fd_of(const stset_t *ss, const nn_tensor_info_t *info) {
    for (int i = 0; i < ss->n; i++)
        if (info >= ss->f[i].ix.info && info < ss->f[i].ix.info + (ptrdiff_t)ss->f[i].ix.n_tensors)
            return ss->f[i].ix.fd;
    return -1;
}

/* open the single safetensors or all shards named by the index */
static int open_stset(const char *dir, stset_t *ss, char (*files)[128], int *n_files,
                      char *err, size_t errsz) {
    char path[512];
    ss->f = calloc(MAX_SHARDS, sizeof(stfile_t));
    ss->n = 0;
    *n_files = 0;

    char idxpath[512];
    snprintf(idxpath, sizeof idxpath, "%s/model.safetensors.index.json", dir);
    size_t ilen; char *idx = read_file(idxpath, &ilen);
    if (idx) {
        const char *s, *e2;
        if (raw_span(idx, ilen, "weight_map", &s, &e2) != 0) { perr(err, errsz, "index.json: no weight_map"); return -1; }
        const char *p = s;
        while (p < e2 && *n_files < MAX_SHARDS) {
            const char *q = memmem(p, (size_t)(e2 - p), ".safetensors\"", 13);
            if (!q) break;
            const char *b = q;
            while (b > s && *b != '"') b--;
            b++;
            size_t flen2 = (size_t)(q + 12 - b);
            char fn[128];
            if (flen2 > 0 && flen2 < sizeof fn) {
                memcpy(fn, b, flen2); fn[flen2] = 0;
                int seen = 0;
                for (int i = 0; i < *n_files; i++) if (strcmp(files[i], fn) == 0) seen = 1;
                if (!seen) { snprintf(files[*n_files], 128, "%s", fn); (*n_files)++; }
            }
            p = q + 12;
        }
        free(idx);
        if (*n_files == 0) { perr(err, errsz, "index.json: no safetensors files found"); return -1; }
    } else {
        snprintf(files[*n_files], 128, "model.safetensors");
        (*n_files)++;
    }

    for (int i = 0; i < *n_files; i++) {
        snprintf(path, sizeof path, "%s/%s", dir, files[i]);
        ss->f[i].path = strdup(path);
        ss->f[i].fd = -1;
        if (nn_st_open(&ss->f[i].ix, path, err, errsz) != 0) return -1;
        ss->f[i].fd = ss->f[i].ix.fd;
        ss->n++;
    }
    return 0;
}

static void stset_close(stset_t *ss) {
    for (int i = 0; i < ss->n; i++) { nn_st_close(&ss->f[i].ix); free(ss->f[i].path); }
    free(ss->f);
}

/* ---- plan -------------------------------------------------------------------- */

typedef enum { EM_HF_QUANT, EM_HF_F32, EM_MLX_COPY, EM_MLX_F32 } emit_mode_t;

typedef struct {
    const nn_tensor_info_t *w;    /* HF: the tensor; MLX: the U32 weight */
    const nn_tensor_info_t *s;    /* MLX: scales */
    const nn_tensor_info_t *b;    /* MLX: biases */
    int64_t rows;
} plan_src_t;

typedef struct {
    char *name; char *role;
    int cls;
    int64_t shape[2];
    int64_t q_rows, kv_rows, block;
    emit_mode_t mode;
    int bits;
    plan_src_t src[EMIT_MAX_PARTS];
    int nparts;
    uint64_t offset, nbytes;
    uint8_t sha256[32];
    double mean_rel, worst_rel;
    int64_t worst_row;
} plan_t;

typedef struct { plan_t *t; int n, cap; } planlist_t;

static plan_t *pl_add(planlist_t *pl, const char *name, const char *role, int cls,
                      int64_t N, int64_t K) {
    if (pl->n == pl->cap) {
        pl->cap = pl->cap ? pl->cap * 2 : 64;
        pl->t = realloc(pl->t, (size_t)pl->cap * sizeof(plan_t));
    }
    plan_t *t = &pl->t[pl->n++];
    memset(t, 0, sizeof *t);
    t->name = strdup(name);
    t->role = strdup(role);
    t->cls = cls;
    t->shape[0] = N; t->shape[1] = K;
    return t;
}

static uint64_t tensor_payload_bytes(const plan_t *t) {
    if (t->cls == NNQ_CLASS_Q4A_G64 || t->cls == NNQ_CLASS_Q8A_G64) {
        uint64_t a = t->cls == NNQ_CLASS_Q4A_G64
            ? (uint64_t)t->shape[0] * (uint64_t)(t->shape[1] / 8) * 4
            : (uint64_t)t->shape[0] * (uint64_t)t->shape[1];
        uint64_t b = (uint64_t)t->shape[0] * (uint64_t)(t->shape[1] / 64) * 4;
        return a + ((64 - (a % 64)) % 64) + b;
    }
    if (t->cls == NNQ_CLASS_F32) return (uint64_t)t->shape[0] * (uint64_t)t->shape[1] * 4;
    if (t->cls == NNQ_CLASS_F16) return (uint64_t)t->shape[0] * (uint64_t)t->shape[1] * 2;
    return 0;
}

/* ---- qwen2 family map (HF) ---------------------------------------------------- */

static int plan_hf_qwen2(const stset_t *ss, int64_t layers, int bits, int embed_bits,
                         planlist_t *pl, char *err, size_t errsz) {
    char nm[160], nm2[160];
    const nn_tensor_info_t *t = NULL;

    if (!(t = stset_find(ss, "model.embed_tokens.weight"))) { perr(err, errsz, "missing model.embed_tokens.weight"); return -1; }
    plan_t *e = pl_add(pl, "embed", "embed",
                       embed_bits == 16 ? NNQ_CLASS_F32 : (embed_bits == 8 ? NNQ_CLASS_Q8A_G64 : NNQ_CLASS_Q4A_G64),
                       t->shape[0], t->shape[1]);
    e->mode = embed_bits == 16 ? EM_HF_F32 : EM_HF_QUANT;
    e->bits = embed_bits;
    e->src[0] = (plan_src_t){ .w = t, .rows = t->shape[0] };
    e->nparts = 1;

    for (int64_t i = 0; i < layers; i++) {
        const int cls = bits == 8 ? NNQ_CLASS_Q8A_G64 : NNQ_CLASS_Q4A_G64;
        const nn_tensor_info_t *q = NULL, *k = NULL, *v = NULL, *g = NULL, *u = NULL;

        snprintf(nm, sizeof nm, "model.layers.%ld.input_layernorm.weight", (long)i);
        if (!(t = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm2, sizeof nm2, "blk.%ld.input_norm", (long)i);
        plan_t *p = pl_add(pl, nm2, "input_norm", NNQ_CLASS_F32, 1, t->shape[0]);
        p->mode = EM_HF_F32;
        p->src[0] = (plan_src_t){ .w = t, .rows = t->shape[0] };
        p->nparts = 1;

        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.q_proj.weight", (long)i);
        if (!(q = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.k_proj.weight", (long)i);
        if (!(k = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.v_proj.weight", (long)i);
        if (!(v = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        const int64_t qrows = q->shape[0], krows = k->shape[0], vrows = v->shape[0];
        if (q->shape[1] != k->shape[1] || q->shape[1] != v->shape[1]) {
            perr(err, errsz, "layer %ld: q/k/v widths differ", (long)i); return -1;
        }
        snprintf(nm, sizeof nm, "blk.%ld.qkv", (long)i);
        p = pl_add(pl, nm, "qkv", cls, qrows + krows + vrows, q->shape[1]);
        p->mode = EM_HF_QUANT; p->bits = bits;
        p->q_rows = qrows; p->kv_rows = krows;
        p->src[0] = (plan_src_t){ .w = q, .rows = qrows };
        p->src[1] = (plan_src_t){ .w = k, .rows = krows };
        p->src[2] = (plan_src_t){ .w = v, .rows = vrows };
        p->nparts = 3;

        const nn_tensor_info_t *qb = NULL, *kb = NULL, *vb = NULL;
        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.q_proj.bias", (long)i);
        qb = stset_find(ss, nm);
        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.k_proj.bias", (long)i);
        if (qb) kb = stset_find(ss, nm);
        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.v_proj.bias", (long)i);
        if (qb && kb) vb = stset_find(ss, nm);
        if (qb && kb && vb) {
            snprintf(nm, sizeof nm, "blk.%ld.qkv_bias", (long)i);
            p = pl_add(pl, nm, "qkv_bias", NNQ_CLASS_F32, 1, qb->shape[0] + kb->shape[0] + vb->shape[0]);
            p->mode = EM_HF_F32;
            p->src[0] = (plan_src_t){ .w = qb, .rows = qb->shape[0] };
            p->src[1] = (plan_src_t){ .w = kb, .rows = kb->shape[0] };
            p->src[2] = (plan_src_t){ .w = vb, .rows = vb->shape[0] };
            p->nparts = 3;
        }

        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.o_proj.weight", (long)i);
        if (!(t = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "blk.%ld.o", (long)i);
        p = pl_add(pl, nm, "o", cls, t->shape[0], t->shape[1]);
        p->mode = EM_HF_QUANT; p->bits = bits;
        p->src[0] = (plan_src_t){ .w = t, .rows = t->shape[0] };
        p->nparts = 1;

        snprintf(nm, sizeof nm, "model.layers.%ld.post_attention_layernorm.weight", (long)i);
        if (!(t = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "blk.%ld.post_norm", (long)i);
        p = pl_add(pl, nm, "post_norm", NNQ_CLASS_F32, 1, t->shape[0]);
        p->mode = EM_HF_F32;
        p->src[0] = (plan_src_t){ .w = t, .rows = t->shape[0] };
        p->nparts = 1;

        snprintf(nm, sizeof nm, "model.layers.%ld.mlp.gate_proj.weight", (long)i);
        if (!(g = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "model.layers.%ld.mlp.up_proj.weight", (long)i);
        if (!(u = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        if (g->shape[0] != u->shape[0] || g->shape[0] % 128 != 0 || g->shape[1] != u->shape[1]) {
            perr(err, errsz, "layer %ld: gate/up shapes not interleave-compatible (%lld rows)",
                 (long)i, (long long)g->shape[0]);
            return -1;
        }
        snprintf(nm, sizeof nm, "blk.%ld.gate_up", (long)i);
        p = pl_add(pl, nm, "gate_up", cls, g->shape[0] * 2, g->shape[1]);
        p->mode = EM_HF_QUANT; p->bits = bits; p->block = 64;
        p->src[0] = (plan_src_t){ .w = g, .rows = g->shape[0] };
        p->src[1] = (plan_src_t){ .w = u, .rows = u->shape[0] };
        p->nparts = 2;

        snprintf(nm, sizeof nm, "model.layers.%ld.mlp.down_proj.weight", (long)i);
        if (!(t = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "blk.%ld.down", (long)i);
        p = pl_add(pl, nm, "down", cls, t->shape[0], t->shape[1]);
        p->mode = EM_HF_QUANT; p->bits = bits;
        p->src[0] = (plan_src_t){ .w = t, .rows = t->shape[0] };
        p->nparts = 1;
    }

    if (!(t = stset_find(ss, "model.norm.weight"))) { perr(err, errsz, "missing model.norm.weight"); return -1; }
    plan_t *f = pl_add(pl, "final_norm", "final_norm", NNQ_CLASS_F32, 1, t->shape[0]);
    f->mode = EM_HF_F32;
    f->src[0] = (plan_src_t){ .w = t, .rows = t->shape[0] };
    f->nparts = 1;
    return 0;
}

/* MLX import: quantized linears re-laid-out; norms/biases widened to F32 */
static int plan_mlx_qwen2(const stset_t *ss, int64_t layers, int bits,
                          planlist_t *pl, char *err, size_t errsz) {
    char nm[160], nm2[160], nm3[160];
    const nn_tensor_info_t *t = NULL;

    snprintf(nm, sizeof nm, "model.embed_tokens.weight");
    snprintf(nm2, sizeof nm2, "model.embed_tokens.scales");
    snprintf(nm3, sizeof nm3, "model.embed_tokens.biases");
    if (!(t = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
    const nn_tensor_info_t *es = stset_find(ss, nm2);
    const nn_tensor_info_t *eb = stset_find(ss, nm3);
    plan_t *e = pl_add(pl, "embed", "embed", bits == 8 ? NNQ_CLASS_Q8A_G64 : NNQ_CLASS_Q4A_G64,
                       t->shape[0], t->shape[1] * 8);
    e->mode = EM_MLX_COPY; e->bits = bits;
    e->src[0] = (plan_src_t){ .w = t, .s = es, .b = eb, .rows = t->shape[0] };
    e->nparts = 1;

    for (int64_t i = 0; i < layers; i++) {
        const int cls = bits == 8 ? NNQ_CLASS_Q8A_G64 : NNQ_CLASS_Q4A_G64;
        const nn_tensor_info_t *q = NULL, *k = NULL, *v = NULL, *g = NULL, *u = NULL;

        snprintf(nm, sizeof nm, "model.layers.%ld.input_layernorm.weight", (long)i);
        if (!(t = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm2, sizeof nm2, "blk.%ld.input_norm", (long)i);
        plan_t *p = pl_add(pl, nm2, "input_norm", NNQ_CLASS_F32, 1, t->shape[0]);
        p->mode = EM_MLX_F32;
        p->src[0] = (plan_src_t){ .w = t, .rows = t->shape[0] };
        p->nparts = 1;

        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.q_proj.weight", (long)i);
        if (!(q = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.k_proj.weight", (long)i);
        if (!(k = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.v_proj.weight", (long)i);
        if (!(v = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        const int64_t qrows = q->shape[0], krows = k->shape[0], vrows = v->shape[0], K = q->shape[1] * 8;

        const nn_tensor_info_t *qs = NULL, *ks = NULL, *vs = NULL, *qbi = NULL, *kbi = NULL, *vbi2 = NULL;
        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.q_proj.scales", (long)i);
        if (!(qs = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.k_proj.scales", (long)i);
        if (!(ks = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.v_proj.scales", (long)i);
        if (!(vs = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.q_proj.biases", (long)i);
        if (!(qbi = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.k_proj.biases", (long)i);
        if (!(kbi = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.v_proj.biases", (long)i);
        if (!(vbi2 = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "blk.%ld.qkv", (long)i);
        p = pl_add(pl, nm, "qkv", cls, qrows + krows + vrows, K);
        p->mode = EM_MLX_COPY; p->bits = bits;
        p->q_rows = qrows; p->kv_rows = krows;
        p->src[0] = (plan_src_t){ .w = q, .s = qs, .b = qbi, .rows = qrows };
        p->src[1] = (plan_src_t){ .w = k, .s = ks, .b = kbi, .rows = krows };
        p->src[2] = (plan_src_t){ .w = v, .s = vs, .b = vbi2, .rows = vrows };
        p->nparts = 3;

        const nn_tensor_info_t *qbf = NULL, *kbf = NULL, *vbf = NULL;
        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.q_proj.bias", (long)i);
        if (!(qbf = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.k_proj.bias", (long)i);
        if (!(kbf = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.v_proj.bias", (long)i);
        if (!(vbf = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "blk.%ld.qkv_bias", (long)i);
        p = pl_add(pl, nm, "qkv_bias", NNQ_CLASS_F32, 1, qbf->shape[0] + kbf->shape[0] + vbf->shape[0]);
        p->mode = EM_MLX_F32;
        p->src[0] = (plan_src_t){ .w = qbf, .rows = qbf->shape[0] };
        p->src[1] = (plan_src_t){ .w = kbf, .rows = kbf->shape[0] };
        p->src[2] = (plan_src_t){ .w = vbf, .rows = vbf->shape[0] };
        p->nparts = 3;

        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.o_proj.weight", (long)i);
        if (!(t = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.o_proj.scales", (long)i);
        const nn_tensor_info_t *os = stset_find(ss, nm);
        snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.o_proj.biases", (long)i);
        const nn_tensor_info_t *ob = stset_find(ss, nm);
        snprintf(nm, sizeof nm, "blk.%ld.o", (long)i);
        p = pl_add(pl, nm, "o", cls, t->shape[0], t->shape[1] * 8);
        p->mode = EM_MLX_COPY; p->bits = bits;
        p->src[0] = (plan_src_t){ .w = t, .s = os, .b = ob, .rows = t->shape[0] };
        p->nparts = 1;

        snprintf(nm, sizeof nm, "model.layers.%ld.post_attention_layernorm.weight", (long)i);
        if (!(t = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "blk.%ld.post_norm", (long)i);
        p = pl_add(pl, nm, "post_norm", NNQ_CLASS_F32, 1, t->shape[0]);
        p->mode = EM_MLX_F32;
        p->src[0] = (plan_src_t){ .w = t, .rows = t->shape[0] };
        p->nparts = 1;

        snprintf(nm, sizeof nm, "model.layers.%ld.mlp.gate_proj.weight", (long)i);
        if (!(g = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "model.layers.%ld.mlp.up_proj.weight", (long)i);
        if (!(u = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "model.layers.%ld.mlp.gate_proj.scales", (long)i);
        const nn_tensor_info_t *gs = stset_find(ss, nm);
        snprintf(nm, sizeof nm, "model.layers.%ld.mlp.gate_proj.biases", (long)i);
        const nn_tensor_info_t *gb = stset_find(ss, nm);
        snprintf(nm, sizeof nm, "model.layers.%ld.mlp.up_proj.scales", (long)i);
        const nn_tensor_info_t *us = stset_find(ss, nm);
        snprintf(nm, sizeof nm, "model.layers.%ld.mlp.up_proj.biases", (long)i);
        const nn_tensor_info_t *ub = stset_find(ss, nm);
        snprintf(nm, sizeof nm, "blk.%ld.gate_up", (long)i);
        p = pl_add(pl, nm, "gate_up", cls, g->shape[0] * 2, g->shape[1] * 8);
        p->mode = EM_MLX_COPY; p->bits = bits; p->block = 64;
        p->src[0] = (plan_src_t){ .w = g, .s = gs, .b = gb, .rows = g->shape[0] };
        p->src[1] = (plan_src_t){ .w = u, .s = us, .b = ub, .rows = u->shape[0] };
        p->nparts = 2;

        snprintf(nm, sizeof nm, "model.layers.%ld.mlp.down_proj.weight", (long)i);
        if (!(t = stset_find(ss, nm))) { perr(err, errsz, "missing %s", nm); return -1; }
        snprintf(nm, sizeof nm, "model.layers.%ld.mlp.down_proj.scales", (long)i);
        const nn_tensor_info_t *ds = stset_find(ss, nm);
        snprintf(nm, sizeof nm, "model.layers.%ld.mlp.down_proj.biases", (long)i);
        const nn_tensor_info_t *db = stset_find(ss, nm);
        snprintf(nm, sizeof nm, "blk.%ld.down", (long)i);
        p = pl_add(pl, nm, "down", cls, t->shape[0], t->shape[1] * 8);
        p->mode = EM_MLX_COPY; p->bits = bits;
        p->src[0] = (plan_src_t){ .w = t, .s = ds, .b = db, .rows = t->shape[0] };
        p->nparts = 1;
    }

    if (!(t = stset_find(ss, "model.norm.weight"))) { perr(err, errsz, "missing model.norm.weight"); return -1; }
    plan_t *f = pl_add(pl, "final_norm", "final_norm", NNQ_CLASS_F32, 1, t->shape[0]);
    f->mode = EM_MLX_F32;
    f->src[0] = (plan_src_t){ .w = t, .rows = t->shape[0] };
    f->nparts = 1;
    return 0;
}

/* ---- emission ------------------------------------------------------------------ */

typedef struct {
    int w_fd[EMIT_MAX_PARTS];
    int s_fd[EMIT_MAX_PARTS];
    int b_fd[EMIT_MAX_PARTS];
    emit_mode_t mode;
    int bits;
    int64_t K, ng, N;
    int64_t q_rows, kv_rows;
    int is_gate_up;
    const plan_t *t;
    uint8_t  *A;
    uint32_t *B;
    int64_t a_bytes, b_bytes, a_pad;
    int nparts;
    int64_t block_rows, n_blocks;
    uint8_t *scratch;
    size_t scratch_per_job;
    int64_t sample_row[64];
    double  sum_err[64], sum_w[64], rel[64];
    int n_sample;
    int io_fail;
} emit_t;

static void emit_map(const emit_t *e, int64_t out_row, int *part, int64_t *local) {
    if (e->nparts == 1) { *part = 0; *local = out_row; return; }
    if (e->q_rows > 0) {
        if (out_row < e->q_rows) { *part = 0; *local = out_row; }
        else if (out_row < e->q_rows + e->kv_rows) { *part = 1; *local = out_row - e->q_rows; }
        else { *part = 2; *local = out_row - e->q_rows - e->kv_rows; }
        return;
    }
    if (e->is_gate_up) {
        const int64_t j = out_row / 128, tt = out_row % 128;
        if (tt < 64) { *part = 0; *local = 64 * j + tt; }
        else         { *part = 1; *local = 64 * j + (tt - 64); }
        return;
    }
    *part = 0; *local = out_row;
}

static void emit_init_samples(emit_t *e) {
    e->n_sample = e->N < 64 ? (int)e->N : 64;
    for (int i = 0; i < e->n_sample; i++)
        e->sample_row[i] = e->N <= 64 ? i : ((e->N - 1) * i) / 63;
    memset(e->sum_err, 0, sizeof e->sum_err);
    memset(e->sum_w, 0, sizeof e->sum_w);
    memset(e->rel, 0, sizeof e->rel);
}

static void emit_quant_row(emit_t *e, int64_t out_row, const float *wf32) {
    uint8_t *arow = e->A + (size_t)out_row * (size_t)nn_quant_region_a_bytes(e->bits, 1, e->K);
    uint32_t *brow = e->B + (size_t)out_row * (size_t)e->ng;
    nn_quant_affine(wf32, 1, e->K, e->bits, arow, brow);
    for (int i = 0; i < e->n_sample; i++) {
        if (e->sample_row[i] != out_row) continue;
        double serr = 0, sw = 0;
        for (int64_t k = 0; k < e->K; k++) {
            const uint32_t bword = brow[k / 64];          /* per-group scale/bias */
            const float scale = nn_f16_to_f32((uint16_t)(bword & 0xFFFF));
            const float bias  = nn_f16_to_f32((uint16_t)(bword >> 16));
            int q;
            if (e->bits == 4) {
                uint32_t word;
                memcpy(&word, arow + 4 * (k >> 3), 4);
                q = (int)((word >> (4 * (k & 7))) & 0xF);
            } else {
                q = arow[k];
            }
            const float dq = scale * (float)q + bias;
            serr += fabs((double)wf32[k] - (double)dq);
            sw   += fabs((double)wf32[k]);
        }
        e->sum_err[i] = serr;
        e->sum_w[i] = sw;
        e->rel[i] = sw > 0 ? serr / sw : 0.0;
    }
}

/* HF worker: widen source rows to f32 and quantize into the tensor regions */
static void emit_job_hf(size_t p, void *arg) {
    emit_t *e = arg;
    const int64_t row0 = (int64_t)p * e->block_rows;
    const int64_t n = (row0 + e->block_rows > e->N) ? e->N - row0 : e->block_rows;
    if (n <= 0) return;
    float *f32 = (float *)(e->scratch + (size_t)p * e->scratch_per_job);
    uint16_t *raw = (uint16_t *)(f32 + (size_t)e->block_rows * (size_t)e->K);
    for (int64_t r = 0; r < n; r++) {
        const int64_t out_row = row0 + r;
        int part; int64_t local;
        emit_map(e, out_row, &part, &local);
        const plan_src_t *src = &e->t->src[part];
        const int eb = src->w->dtype == NN_DTYPE_F32 ? 4 : 2;
        const size_t raw_bytes = (size_t)e->K * (size_t)eb;
        pread(e->w_fd[part], raw, raw_bytes, (off_t)(src->w->abs_off + (uint64_t)local * raw_bytes));
        if (eb == 4) {
            memcpy(f32 + (size_t)r * (size_t)e->K, raw, (size_t)e->K * 4);
        } else {
            for (int64_t k = 0; k < e->K; k++) {
                uint32_t bits32 = (uint32_t)raw[k] << 16;
                memcpy(f32 + (size_t)r * (size_t)e->K + k, &bits32, 4);
            }
        }
        /* MLX's convert pipeline carries weights in float16 before quantizing;
         * rounding to binary16 here reproduces its arithmetic exactly. */
        if (e->mode == EM_HF_QUANT) {
            float *rowf = f32 + (size_t)r * (size_t)e->K;
            for (int64_t k = 0; k < e->K; k++) {
                _Float16 h = (_Float16)rowf[k];
                rowf[k] = (float)h;
            }
        }
        emit_quant_row(e, out_row, f32 + (size_t)r * (size_t)e->K);
    }
}

/* MLX worker: copy weight rows verbatim; widen scales/biases to binary16 */
static void emit_job_mlx(size_t p, void *arg) {
    emit_t *e = arg;
    const int64_t row0 = (int64_t)p * e->block_rows;
    const int64_t n = (row0 + e->block_rows > e->N) ? e->N - row0 : e->block_rows;
    if (n <= 0) return;
    const int64_t arow_bytes = e->K / 8 * 4;
    uint16_t *srow = malloc((size_t)e->ng * 2);
    uint16_t *brow = malloc((size_t)e->ng * 2);
    for (int64_t r = 0; r < n; r++) {
        const int64_t out_row = row0 + r;
        int part; int64_t local;
        emit_map(e, out_row, &part, &local);
        const plan_src_t *src = &e->t->src[part];
        pread(e->w_fd[part], e->A + (size_t)out_row * (size_t)arow_bytes, (size_t)arow_bytes,
              (off_t)(src->w->abs_off + (uint64_t)local * (uint64_t)arow_bytes));
        if (src->s && src->b) {
            if (pread(e->s_fd[part], srow, (size_t)e->ng * 2, (off_t)(src->s->abs_off + (uint64_t)local * (uint64_t)e->ng * 2)) != (ssize_t)(e->ng * 2)) e->io_fail = 1;
            if (pread(e->b_fd[part], brow, (size_t)e->ng * 2, (off_t)(src->b->abs_off + (uint64_t)local * (uint64_t)e->ng * 2)) != (ssize_t)(e->ng * 2)) e->io_fail = 1;
            for (int64_t g = 0; g < e->ng; g++) {
                float s, b;
                { uint32_t bits32 = (uint32_t)srow[g] << 16; memcpy(&s, &bits32, 4); }
                { uint32_t bits32 = (uint32_t)brow[g] << 16; memcpy(&b, &bits32, 4); }
                e->B[(size_t)out_row * (size_t)e->ng + (size_t)g] =
                    ((uint32_t)nn_f32_to_f16(b) << 16) | (uint32_t)nn_f32_to_f16(s);
            }
        }
    }
    free(srow); free(brow);
}

/* emit one planned tensor at the writer cursor; fills offset/sha/receipts */
static int emit_tensor(writer_t *w, plan_t *t, const stset_t *ss, nn_pw_t *pw,
                       char *err, size_t errsz) {
    emit_t e;
    memset(&e, 0, sizeof e);
    e.mode = t->mode;
    e.bits = t->bits;
    e.K = t->shape[1];
    e.ng = t->shape[1] / 64;
    e.N = t->shape[0];
    e.q_rows = t->q_rows;
    e.kv_rows = t->kv_rows;
    e.is_gate_up = t->block == 64;
    e.t = t;
    e.nparts = t->nparts;
    for (int p = 0; p < t->nparts; p++) {
        e.w_fd[p] = stset_fd_of(ss, t->src[p].w);
        e.s_fd[p] = t->src[p].s ? stset_fd_of(ss, t->src[p].s) : -1;
        e.b_fd[p] = t->src[p].b ? stset_fd_of(ss, t->src[p].b) : -1;
    }
    t->offset = w->cursor;

    if (t->cls == NNQ_CLASS_F32 || t->cls == NNQ_CLASS_F16) {
        const uint64_t nbytes = tensor_payload_bytes(t);
        uint8_t *buf = malloc((size_t)nbytes + 64);
        int64_t done = 0;   /* elements so far */
        for (int p = 0; p < t->nparts; p++) {
            const plan_src_t *src = &t->src[p];
            const int64_t elems = src->rows;
            const int eb = src->w->dtype == NN_DTYPE_F32 ? 4 : 2;
            uint16_t *raw = malloc((size_t)elems * (size_t)eb + 64);
            pread(e.w_fd[p], raw, (size_t)elems * (size_t)eb, (off_t)src->w->abs_off);
            if (t->cls == NNQ_CLASS_F32) {
                if (eb == 4) {
                    memcpy(buf + (size_t)done * 4, raw, (size_t)elems * 4);
                } else {
                    for (int64_t k = 0; k < elems; k++) {
                        uint32_t bits32 = (uint32_t)raw[k] << 16;
                        memcpy(buf + (size_t)(done + k) * 4, &bits32, 4);
                    }
                }
            } else {   /* F16 output */
                float *f32 = malloc((size_t)elems * 4 + 64);
                if (eb == 4) {
                    memcpy(f32, raw, (size_t)elems * 4);
                } else {
                    for (int64_t k = 0; k < elems; k++) {
                        uint32_t bits32 = (uint32_t)raw[k] << 16;
                        memcpy(f32 + k, &bits32, 4);
                    }
                }
                for (int64_t k = 0; k < elems; k++) {
                    _Float16 h = (_Float16)f32[k];
                    memcpy(buf + (size_t)(done + k) * 2, &h, 2);
                }
                free(f32);
            }
            done += elems;
            free(raw);
        }
        nn_sha256_t sha; nn_sha256_init(&sha);
        if (wstream(w, &sha, buf, nbytes) != 0) { perr(err, errsz, "%s: write failed", t->name); free(buf); return -1; }
        nn_sha256_final(&sha, t->sha256);
        t->nbytes = nbytes;
        t->mean_rel = 0; t->worst_rel = 0; t->worst_row = 0;
        free(buf);
        return 0;
    }

    /* quantized */
    e.a_bytes = (int64_t)nn_quant_region_a_bytes(e.bits, e.N, e.K);
    e.b_bytes = (int64_t)nn_quant_region_b_bytes(e.N, e.K);
    e.a_pad = (64 - (e.a_bytes % 64)) % 64;
    e.A = calloc(1, (size_t)e.a_bytes + (size_t)e.b_bytes + 256);
    e.B = (uint32_t *)(e.A + e.a_bytes + e.a_pad);
    emit_init_samples(&e);
    e.block_rows = 256;
    e.n_blocks = (e.N + e.block_rows - 1) / e.block_rows;
    e.scratch_per_job = (size_t)e.block_rows * (size_t)e.K * 4 + (size_t)e.K * 4 + 64;
    e.scratch = malloc(e.scratch_per_job * (size_t)e.n_blocks);

    void (*job)(size_t, void *) = (t->mode == EM_HF_QUANT) ? emit_job_hf : emit_job_mlx;
    nn_pw_begin(pw, (size_t)e.n_blocks, job, &e);
    nn_pw_wait(pw);
    if (e.io_fail) { perr(err, errsz, "%s: source read failed", t->name); free(e.A); free(e.scratch); return -1; }

    nn_sha256_t sha; nn_sha256_init(&sha);
    if (wstream(w, &sha, e.A, (uint64_t)e.a_bytes) != 0 ||
        wzeros(w, (uint64_t)e.a_pad) != 0 ||
        wstream(w, &sha, e.B, (uint64_t)e.b_bytes) != 0) {
        perr(err, errsz, "%s: write failed", t->name);
        free(e.A); free(e.scratch);
        return -1;
    }
    nn_sha256_final(&sha, t->sha256);
    t->nbytes = (uint64_t)(e.a_bytes + e.a_pad + e.b_bytes);

    double serr = 0, sw = 0, worst = 0;
    int64_t worst_row = 0;
    for (int i = 0; i < e.n_sample; i++) {
        serr += e.sum_err[i];
        sw += e.sum_w[i];
        if (e.rel[i] > worst) { worst = e.rel[i]; worst_row = e.sample_row[i]; }
    }
    t->mean_rel = sw > 0 ? serr / sw : 0.0;
    t->worst_rel = worst;
    t->worst_row = worst_row;

    free(e.A); free(e.scratch);
    return 0;
}
/* ---- tokenizer.json -> blob --------------------------------------------------- */

#define TOKHASH_BITS 18
#define TOKHASH_SIZE ((size_t)1 << TOKHASH_BITS)

typedef struct {
    char *json; size_t len;
    uint32_t *slots;
    char **byid;
    int64_t n_vocab;
    uint32_t *added_ids, *added_special;
    char **added_str;
    int64_t n_added;
    uint32_t *merge_l, *merge_r;
    int64_t n_merges;
    uint32_t pre_tokenizer;
    uint32_t byte_level;
} toksrc_t;

static uint32_t fnv1a(const char *s, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) { h ^= (uint8_t)s[i]; h *= 16777619u; }
    return h;
}

static void toksrc_hash_put(toksrc_t *t, const char *s, size_t n, int64_t id) {
    uint32_t h = fnv1a(s, n) & (TOKHASH_SIZE - 1);
    for (uint32_t probe = 0; probe < TOKHASH_SIZE; probe++) {
        uint32_t *slot = &t->slots[(h + probe) & (TOKHASH_SIZE - 1)];
        if (*slot == 0) { *slot = (uint32_t)id + 1; return; }
    }
}

static int64_t toksrc_hash_get(const toksrc_t *t, const char *s, size_t n) {
    /* probe with verification: collisions are expected at this load factor */
    uint32_t h = fnv1a(s, n) & (TOKHASH_SIZE - 1);
    for (uint32_t probe = 0; probe < TOKHASH_SIZE; probe++) {
        uint32_t v = t->slots[(h + probe) & (TOKHASH_SIZE - 1)];
        if (v == 0) return -1;
        const char *cand = t->byid[v - 1];
        if (cand && strlen(cand) == n && memcmp(cand, s, n) == 0) return (int64_t)v - 1;
    }
    return -1;
}

static int toksrc_parse_vocab(toksrc_t *t, jl_cursor *c, char *err, size_t errsz) {
    if (jl_expect(c, '{') != 0) { perr(err, errsz, "tokenizer.json: vocab is not an object"); return -1; }
    int64_t max_id = -1;
    int64_t cap = 160000;
    if (!t->byid) t->byid = calloc((size_t)cap, sizeof(char *));   /* added_tokens may have allocated it first */
    for (;;) {
        int pk = jl_peek(c);
        if (pk == '}' || pk < 0) { if (pk == '}') jl_expect(c, '}'); break; }
        if (pk == ',') { jl_expect(c, ','); continue; }
        char tmp[512]; size_t n = 0;
        if (jl_parse_string(c, tmp, sizeof tmp, &n) != 0) { perr(err, errsz, "tokenizer.json: bad vocab key"); return -1; }
        int64_t id = -1;
        if (jl_expect(c, ':') != 0 || jl_parse_i64(c, &id) != 0) { perr(err, errsz, "tokenizer.json: bad vocab entry"); return -1; }
        if (id >= cap) {
            int64_t nc = cap;
            while (nc <= id) nc *= 2;
            t->byid = realloc(t->byid, (size_t)nc * sizeof(char *));
            memset(t->byid + cap, 0, (size_t)(nc - cap) * sizeof(char *));
            cap = nc;
        }
        if (t->byid[id]) continue;          /* keep first */
        t->byid[id] = strndup(tmp, n);
        if (id > max_id) max_id = id;
        toksrc_hash_put(t, tmp, n, id);
    }
    for (int64_t i = 0; i <= max_id; i++) {
        if (!t->byid[i]) { perr(err, errsz, "tokenizer.json: vocab id %lld missing", (long long)i); return -1; }
    }
    t->n_vocab = max_id + 1;
    return 0;
}

static int toksrc_parse_merges(toksrc_t *t, jl_cursor *c, char *err, size_t errsz) {
    if (jl_expect(c, '[') != 0) { perr(err, errsz, "tokenizer.json: merges is not an array"); return -1; }
    int64_t cap = 160000;
    t->merge_l = malloc((size_t)cap * 4);
    t->merge_r = malloc((size_t)cap * 4);
    for (;;) {
        int pk = jl_peek(c);
        if (pk == ']' || pk < 0) { if (pk == ']') jl_expect(c, ']'); break; }
        if (pk == ',') { jl_expect(c, ','); continue; }
        char left[512], right[512];
        size_t ln = 0, rn = 0;
        if (jl_peek(c) == '[') {
            /* tokenizers >= 0.20 style: ["left", "right"] */
            jl_expect(c, '[');
            if (jl_parse_string(c, left, sizeof left, &ln) != 0 || jl_expect(c, ',') != 0 ||
                jl_parse_string(c, right, sizeof right, &rn) != 0) {
                perr(err, errsz, "tokenizer.json: bad merge pair at %d", (int)t->n_merges);
                return -1;
            }
            jl_expect(c, ']');
        } else {
            /* classic style: "left right" */
            if (jl_parse_string(c, left, sizeof left, &ln) != 0) {
                perr(err, errsz, "tokenizer.json: bad merge at %d", (int)t->n_merges);
                return -1;
            }
            snprintf(right, sizeof right, "%s", left);
            char *sp2 = memchr(left, ' ', ln);
            if (!sp2) { perr(err, errsz, "tokenizer.json: merge without space: %s", left); return -1; }
            *sp2 = 0;
            snprintf(right, sizeof right, "%s", sp2 + 1);
            ln = (size_t)(sp2 - left);
            rn = strlen(right);
        }
        {
            const int64_t l = toksrc_hash_get(t, left, ln);
            const int64_t r = toksrc_hash_get(t, right, rn);
            if (l < 0 || r < 0) { perr(err, errsz, "tokenizer.json: merge part not in vocab: %s %s", left, right); return -1; }
            if (t->n_merges == cap) {
                cap *= 2;
                t->merge_l = realloc(t->merge_l, (size_t)cap * 4);
                t->merge_r = realloc(t->merge_r, (size_t)cap * 4);
            }
            t->merge_l[t->n_merges] = (uint32_t)l;
            t->merge_r[t->n_merges] = (uint32_t)r;
            if (t->n_merges < 3) fprintf(stderr, "DBG merge %lld: '%s' + '%s' = ids %u,%u\n", (long long)t->n_merges, left, right, (unsigned)l, (unsigned)r);
            t->n_merges++;
        }
    }
    return 0;
}

static int toksrc_parse_added(toksrc_t *t, jl_cursor *c, char *err, size_t errsz) {
    if (jl_expect(c, '[') != 0) { perr(err, errsz, "tokenizer.json: added_tokens is not an array"); return -1; }
    int64_t cap = 64;
    if (!t->byid) { t->byid = calloc(160000, sizeof(char *)); }   /* added_tokens precedes vocab in the file */
    t->added_ids = malloc((size_t)cap * 4);
    t->added_special = malloc((size_t)cap * 4);
    t->added_str = malloc((size_t)cap * sizeof(char *));
    for (;;) {
        int pk = jl_peek(c);
        if (pk == ']' || pk < 0) { if (pk == ']') jl_expect(c, ']'); break; }
        if (pk == ',') { jl_expect(c, ','); continue; }
        if (jl_expect(c, '{') != 0) { perr(err, errsz, "tokenizer.json: bad added_tokens entry"); return -1; }
        int64_t id = -1;
        char content[512];
        int special = 0, have_c = 0;
        char key[32];
        for (;;) {
            int p2 = jl_peek(c);
            if (p2 == '}' || p2 < 0) { if (p2 == '}') jl_expect(c, '}'); break; }
            if (p2 == ',') { jl_expect(c, ','); continue; }
            if (jl_parse_string(c, key, sizeof key, NULL) != 0 || jl_expect(c, ':') != 0) { jl_skip_value(c); continue; }
            if (strcmp(key, "id") == 0) jl_parse_i64(c, &id);
            else if (strcmp(key, "content") == 0) { if (jl_parse_string(c, content, sizeof content, NULL) == 0) have_c = 1; }
            else if (strcmp(key, "special") == 0) { if (jl_peek(c) == 't') { jl_skip_value(c); special = 1; } else jl_skip_value(c); }
            else jl_skip_value(c);
        }
        if (id < 0 || !have_c) { perr(err, errsz, "tokenizer.json: added_tokens entry missing id/content"); return -1; }
        if (t->n_added == cap) {
            cap *= 2;
            t->added_ids = realloc(t->added_ids, (size_t)cap * 4);
            t->added_special = realloc(t->added_special, (size_t)cap * 4);
            t->added_str = realloc(t->added_str, (size_t)cap * sizeof(char *));
        }
        t->added_ids[t->n_added] = (uint32_t)id;
        t->added_special[t->n_added] = (uint32_t)special;
        t->added_str[t->n_added] = strdup(content);
        /* added ids sit above the base vocab; byid must cover them for hash_get */
        if (id >= t->n_vocab) t->byid[id] = t->added_str[t->n_added];
        t->n_added++;
        toksrc_hash_put(t, content, strlen(content), id);
    }
    return 0;
}

/* raw span of a top-level key's value */

static int toksrc_detect_pretokenizer(toksrc_t *t, const char *json, size_t len, char *err, size_t errsz) {
    const char *s, *e2;
    if (raw_span(json, len, "pre_tokenizer", &s, &e2) != 0) { perr(err, errsz, "tokenizer.json: no pre_tokenizer"); return -1; }
    const size_t n = (size_t)(e2 - s);
    if (memmem(s, n, "(?i:'s|'t|'re", 12) && memmem(s, n, "\\p{N}|", 6)) { t->pre_tokenizer = 0; }  /* QWEN2 */
    else if (memmem(s, n, "\\p{N}{1,3}", 10)) { t->pre_tokenizer = 2; }                               /* LLAMA3 */
    else if (memmem(s, n, "\"Metaspace\"", 11)) { t->pre_tokenizer = 3; }                            /* SPM_METASPACE */
    else if (memmem(s, n, "\"ByteLevel\"", 11)) { t->pre_tokenizer = 1; }                            /* GPT2_BYTELEVEL */
    else { perr(err, errsz, "tokenizer.json: unrecognized pre_tokenizer"); return -1; }
    t->byte_level = memmem(s, n, "\"ByteLevel\"", 11) ? 1u : 0u;
    return 0;
}

typedef struct {
    int64_t off; uint64_t nbytes;
    uint32_t pre_tokenizer, chat_template;
    int32_t bos_id;
    int32_t eos_ids[8];
    uint32_t n_eos;
} tokhdr_t;

static const char *pretok_name(uint32_t id) {
    switch (id) {
        case 0: return "QWEN2";
        case 1: return "GPT2_BYTELEVEL";
        case 2: return "LLAMA3";
        case 3: return "SPM_METASPACE";
    }
    return "UNKNOWN";
}

static const char *template_name(uint32_t id) {
    switch (id) {
        case 0: return "chatml";
        case 1: return "llama3";
        case 2: return "llama2";
        case 3: return "gemma";
        case 4: return "phi3";
        case 5: return "mistral";
    }
    return "UNKNOWN";
}

static int emit_tokenizer(writer_t *w, const char *tok_json_path, const char *tokcfg_path,
                          const char *model_type, tokhdr_t *th,
                          char *err, size_t errsz) {
    toksrc_t ts;
    memset(&ts, 0, sizeof ts);
    ts.slots = calloc(TOKHASH_SIZE, 4);
    ts.json = read_file(tok_json_path, &ts.len);
    if (!ts.json) { perr(err, errsz, "cannot read %s", tok_json_path); return -1; }

    jl_cursor c = { ts.json, ts.json + ts.len };
    if (jl_expect(&c, '{') != 0) { perr(err, errsz, "tokenizer.json: expected object"); return -1; }
    int have_vocab = 0, have_merges = 0, have_pt = 0;
    char key[32];
    for (;;) {
        int pk = jl_peek(&c);
        if (pk == '}' || pk < 0) break;
        if (pk == ',') { jl_expect(&c, ','); continue; }
        if (jl_parse_string(&c, key, sizeof key, NULL) != 0 || jl_expect(&c, ':') != 0) {
            perr(err, errsz, "tokenizer.json: bad key");
            return -1;
        }
        if (strcmp(key, "model") == 0) {
            if (jl_expect(&c, '{') != 0) { perr(err, errsz, "tokenizer.json: bad model object"); return -1; }
            char mkey[32];
            for (;;) {
                int p2 = jl_peek(&c);
                if (p2 == '}' || p2 < 0) { if (p2 == '}') jl_expect(&c, '}'); break; }
                if (p2 == ',') { jl_expect(&c, ','); continue; }
                if (jl_parse_string(&c, mkey, sizeof mkey, NULL) != 0 || jl_expect(&c, ':') != 0) { jl_skip_value(&c); continue; }
                if (strcmp(mkey, "vocab") == 0) {
                    if (toksrc_parse_vocab(&ts, &c, err, errsz) != 0) return -1;
                    have_vocab = 1;
                } else if (strcmp(mkey, "merges") == 0) {
                    if (!have_vocab) { perr(err, errsz, "tokenizer.json: merges before vocab"); return -1; }
                    if (toksrc_parse_merges(&ts, &c, err, errsz) != 0) return -1;
                    have_merges = 1;
                } else if (strcmp(mkey, "type") == 0) {
                    char mt[32];
                    if (jl_parse_string(&c, mt, sizeof mt, NULL) != 0 || strcmp(mt, "BPE") != 0) {
                        perr(err, errsz, "tokenizer.json: model.type is not BPE (only BPE for now)");
                        return -1;
                    }
                } else {
                    jl_skip_value(&c);
                }
            }
        } else if (strcmp(key, "added_tokens") == 0) {
            if (toksrc_parse_added(&ts, &c, err, errsz) != 0) return -1;
        } else if (strcmp(key, "pre_tokenizer") == 0) {
            if (jl_skip_value(&c) != 0) return -1;
            have_pt = 1;   /* detected after the scan below */
        } else {
            jl_skip_value(&c);
        }
    }
    if (!have_vocab || !have_merges) { perr(err, errsz, "tokenizer.json: missing vocab or merges"); return -1; }
    if (toksrc_detect_pretokenizer(&ts, ts.json, ts.len, err, errsz) != 0) return -1;
    (void)have_pt;

    size_t cfglen = 0;
    char *cfg = read_file(tokcfg_path, &cfglen);
    if (!cfg) { perr(err, errsz, "cannot read %s", tokcfg_path); return -1; }

    nn_tok_blob_plan_t plan;
    memset(&plan, 0, sizeof plan);
    plan.kind = 0;
    plan.pre_tokenizer = ts.pre_tokenizer;
    plan.byte_level = ts.byte_level;
    plan.n_vocab = (uint32_t)ts.n_vocab;
    plan.n_merges = (uint32_t)ts.n_merges;
    plan.n_added = (uint32_t)ts.n_added;

    if (strcmp(model_type, "qwen2") == 0) {
        plan.chat_template = 0;   /* chatml */
    } else if (strcmp(model_type, "llama") == 0) {
        plan.chat_template = 1;   /* llama */
    } else {
        perr(err, errsz, "family %s: chat template mapping arrives with M8", model_type);
        return -1;
    }

    char *tmpl = cj_strd(cfg, cfglen, "chat_template");
    plan.template_text = tmpl;

    char *bos = cj_strd(cfg, cfglen, "bos_token");
    char *eos = cj_strd(cfg, cfglen, "eos_token");
    plan.bos_id = -1;
    if (bos) {
        const int64_t id = toksrc_hash_get(&ts, bos, strlen(bos));
        if (id >= 0) plan.bos_id = (int32_t)id;
    }
    if (eos) {
        const int64_t id = toksrc_hash_get(&ts, eos, strlen(eos));
        if (id < 0) { perr(err, errsz, "eos token %s not in vocab", eos); return -1; }
        plan.eos_ids[plan.n_eos++] = (int32_t)id;
    }

    size_t blob_len = 0;
    uint8_t *blob = nn_tok_blob_build(&plan, (const char **)ts.byid,
                                      ts.added_ids, ts.added_special, (const char **)ts.added_str,
                                      ts.merge_l, ts.merge_r, &blob_len);
    if (walign16k(w) != 0) { perr(err, errsz, "tokenizer align failed"); return -1; }
    th->off = (int64_t)w->cursor;
    nn_sha256_t sha; nn_sha256_init(&sha);
    if (wstream(w, &sha, blob, blob_len) != 0) { perr(err, errsz, "tokenizer blob write failed"); return -1; }
    th->nbytes = blob_len;
    th->pre_tokenizer = plan.pre_tokenizer;
    th->chat_template = plan.chat_template;
    th->bos_id = plan.bos_id;
    th->n_eos = plan.n_eos;
    memcpy(th->eos_ids, plan.eos_ids, sizeof th->eos_ids);

    free(blob); free(tmpl); free(bos); free(eos); free(cfg);
    return 0;
}
/* ---- model config + header ------------------------------------------------------ */

typedef struct {
    char family[16];
    int64_t hidden, layers, ffn, heads, kv_heads, head_dim, vocab, max_ctx;
    double eps, rope_theta;
    char act[16];
    int tie;
} modelcfg_t;

static int load_model_cfg(const char *json, size_t len, modelcfg_t *m, char *err, size_t errsz) {
    double d;
    char s[64];
    if (cj_num(json, len, "hidden_size", &d) != 0) { perr(err, errsz, "config.json: hidden_size missing"); return -1; }
    m->hidden = (int64_t)d;
    if (cj_num(json, len, "num_hidden_layers", &d) != 0) { perr(err, errsz, "config.json: num_hidden_layers missing"); return -1; }
    m->layers = (int64_t)d;
    if (cj_num(json, len, "intermediate_size", &d) != 0) { perr(err, errsz, "config.json: intermediate_size missing"); return -1; }
    m->ffn = (int64_t)d;
    if (cj_num(json, len, "num_attention_heads", &d) != 0) { perr(err, errsz, "config.json: num_attention_heads missing"); return -1; }
    m->heads = (int64_t)d;
    if (cj_num(json, len, "num_key_value_heads", &d) != 0) { perr(err, errsz, "config.json: num_key_value_heads missing"); return -1; }
    m->kv_heads = (int64_t)d;
    if (cj_num(json, len, "vocab_size", &d) != 0) { perr(err, errsz, "config.json: vocab_size missing"); return -1; }
    m->vocab = (int64_t)d;
    if (cj_num(json, len, "rms_norm_eps", &d) != 0) { perr(err, errsz, "config.json: rms_norm_eps missing"); return -1; }
    m->eps = d;
    if (cj_num(json, len, "rope_theta", &d) != 0) { perr(err, errsz, "config.json: rope_theta missing"); return -1; }
    m->rope_theta = d;
    if (cj_num(json, len, "max_position_embeddings", &d) != 0) { perr(err, errsz, "config.json: max_position_embeddings missing"); return -1; }
    m->max_ctx = (int64_t)d;
    m->head_dim = m->heads ? m->hidden / m->heads : 0;
    if (cj_num(json, len, "head_dim", &d) == 0 && d > 0) m->head_dim = (int64_t)d;
    if (cj_str(json, len, "model_type", s, sizeof s) != 0) { perr(err, errsz, "config.json: model_type missing"); return -1; }
    snprintf(m->family, sizeof m->family, "%s", s);
    if (cj_str(json, len, "hidden_act", s, sizeof s) != 0) { perr(err, errsz, "config.json: hidden_act missing"); return -1; }
    snprintf(m->act, sizeof m->act, "%s", s);
    if (cj_bool(json, len, "tie_word_embeddings", &m->tie) != 0) m->tie = 0;
    return 0;
}

static void sha_hex(const uint8_t d[32], char out[65]) {
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) { out[2*i] = hx[d[i] >> 4]; out[2*i+1] = hx[d[i] & 15]; }
    out[64] = 0;
}

/* refuse unmapped source tensors (all problems listed) */
static int check_unmapped(const stset_t *ss, const planlist_t *pl, const char *family, char *err, size_t errsz) {
    char **names = NULL;
    int n = 0, cap = 0;
    for (int i = 0; i < pl->n; i++) {
        for (int p = 0; p < pl->t[i].nparts; p++) {
            const plan_src_t *s = &pl->t[i].src[p];
            const nn_tensor_info_t *infos[3] = { s->w, s->s, s->b };
            for (int q = 0; q < 3; q++) {
                if (!infos[q]) continue;
                if (n == cap) { cap = cap ? cap * 2 : 256; names = realloc(names, (size_t)cap * sizeof(char *)); }
                names[n++] = (char *)infos[q]->name;
            }
        }
    }
    int rc = 0;
    for (int f = 0; f < ss->n; f++) {
        for (size_t i = 0; i < ss->f[f].ix.n_tensors; i++) {
            const char *name = ss->f[f].ix.info[i].name;
            int mapped = 0;
            for (int k = 0; k < n; k++) if (strcmp(names[k], name) == 0) { mapped = 1; break; }
            if (!mapped) {
                perr(err, errsz, "unmapped tensor %s (family %s)", name, family);
                rc = -1;
            }
        }
    }
    free(names);
    return rc;
}

/* ---- artifact assembly ------------------------------------------------------------ */

static int write_artifact(const char *out_path, const modelcfg_t *m, planlist_t *pl,
                          const stset_t *ss, const char *tok_json, const char *tokcfg,
                          const char *model_type, char (*files)[128], int n_files,
                          const char *created, nn_pw_t *pw,
                          char *err, size_t errsz, nn_pack_stats_t *stats) {
    int fd = open(out_path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) { perr(err, errsz, "cannot create %s", out_path); return -1; }
    writer_t w;
    winit(&w, fd);

    for (int i = 0; i < pl->n; i++) {
        if (walign16k(&w) != 0) { perr(err, errsz, "align failed"); close(fd); return -1; }
        if (emit_tensor(&w, &pl->t[i], ss, pw, err, errsz) != 0) { close(fd); return -1; }
    }

    tokhdr_t th;
    if (emit_tokenizer(&w, tok_json, tokcfg, model_type, &th, err, errsz) != 0) { close(fd); return -1; }

    wj(&w, "{\"format\":{\"version\":2,\"packer\":\"%s\"},\"model\":{", PACKER_ID);
    wj(&w, "\"family\":\"%s\",\"hidden\":%lld,\"layers\":%lld,\"ffn\":%lld,\"heads\":%lld,\"kv_heads\":%lld,"
          "\"head_dim\":%lld,\"vocab\":%lld,\"eps\":%.10g,\"rope_theta\":%.10g,\"rope_mode\":\"neox\",\"max_ctx\":%lld,"
          "\"act\":\"%s\",\"tie_embeddings\":%s",
       m->family, (long long)m->hidden, (long long)m->layers, (long long)m->ffn, (long long)m->heads,
       (long long)m->kv_heads, (long long)m->head_dim, (long long)m->vocab, m->eps, m->rope_theta,
       (long long)m->max_ctx, m->act, m->tie ? "true" : "false");
    wj(&w, "},\"tensors\":[");
    for (int i = 0; i < pl->n; i++) {
        const plan_t *t = &pl->t[i];
        char hex[65];
        sha_hex(t->sha256, hex);
        wj(&w, "%s{\"name\":\"%s\",\"role\":\"%s\",\"class\":\"%s\",\"shape\":[%lld,%lld],\"offset\":%llu,\"nbytes\":%llu,"
              "\"sha256\":\"%s\",\"receipt\":{\"mean_rel\":%.9g,\"worst_rel\":%.9g,\"worst_row\":%lld}",
           i ? "," : "", t->name, t->role, nnq_class_name(t->cls),
           (long long)t->shape[0], (long long)t->shape[1],
           (unsigned long long)t->offset, (unsigned long long)t->nbytes, hex,
           t->mean_rel, t->worst_rel, (long long)t->worst_row);
        if (t->q_rows) wj(&w, ",\"q_rows\":%lld,\"kv_rows\":%lld", (long long)t->q_rows, (long long)t->kv_rows);
        if (t->block) wj(&w, ",\"block\":%lld", (long long)t->block);
        wj(&w, "}");
    }
    wj(&w, "],\"tokenizer\":{\"offset\":%lld,\"nbytes\":%llu,\"kind\":\"bpe_byte\",\"pre_tokenizer\":\"%s\","
          "\"chat_template\":\"%s\",\"bos_id\":%lld,\"eos_ids\":[",
       (long long)th.off, (unsigned long long)th.nbytes,
       pretok_name(th.pre_tokenizer), template_name(th.chat_template), (long long)th.bos_id);
    for (uint32_t i = 0; i < th.n_eos; i++) wj(&w, "%s%lld", i ? "," : "", (long long)th.eos_ids[i]);
    wj(&w, "]},\"provenance\":{\"source_files\":[");
    for (int i = 0; i < n_files; i++) wj(&w, "%s\"%s\"", i ? "," : "", files[i]);
    wj(&w, "],\"source_dtypes\":[\"BF16\"],\"created_utc\":\"%s\"}}", created);

    if (w.json_len + 12 > HEADER_RESERVE) {
        perr(err, errsz, "header %zu bytes exceeds reserve", w.json_len);
        close(fd);
        return -1;
    }

    uint8_t head[12];
    head[0] = 'N'; head[1] = 'N'; head[2] = 'Q'; head[3] = '2';
    for (int i = 0; i < 8; i++) head[4 + i] = (uint8_t)(w.json_len >> (8 * i));
    if (pwrite(fd, head, 12, 0) != 12 || pwrite(fd, w.json, w.json_len, 12) != (ssize_t)w.json_len) {
        perr(err, errsz, "header write failed");
        close(fd);
        return -1;
    }
    if (ftruncate(fd, (off_t)w.cursor) != 0 || fsync(fd) != 0) { perr(err, errsz, "finalize failed"); close(fd); return -1; }
    close(fd);

    if (stats) { stats->total_bytes = w.cursor; stats->n_tensors = (uint32_t)pl->n; }
    free(w.json);
    return 0;
}

static void print_summary(const planlist_t *pl) {
    printf("%-10s %8s %16s %12s %10s\n", "class", "n", "mean_rel(max)", "worst_rel", "bytes");
    const char *classes[] = { "Q4A_G64", "Q8A_G64", "BF16", "F16", "F32" };
    for (int c = 0; c < 5; c++) {
        int n = 0;
        double worst_mean = 0, worst_worst = 0;
        uint64_t bytes = 0;
        for (int i = 0; i < pl->n; i++) {
            const plan_t *t = &pl->t[i];
            if (strcmp(nnq_class_name(t->cls), classes[c]) != 0) continue;
            n++;
            bytes += t->nbytes;
            if (t->mean_rel > worst_mean) { worst_mean = t->mean_rel; worst_worst = t->worst_rel; }
        }
        if (n) printf("%-10s %8d %16.3e %12.3e %10.1f MB\n", classes[c], n, worst_mean, worst_worst, bytes / 1e6);
    }
}

/* ---- public entry points ------------------------------------------------------------ */

static int pack_common(const char *dir, const char *out_path, int bits, int embed_bits,
                       int force_mlx, char *err, size_t errsz, nn_pack_stats_t *stats) {
    char cfgpath[512];
    snprintf(cfgpath, sizeof cfgpath, "%s/config.json", dir);
    size_t cfglen = 0;
    char *cfg = read_file(cfgpath, &cfglen);
    if (!cfg) { perr(err, errsz, "cannot read %s", cfgpath); return -1; }

    double d = 0;
    const int is_mlx = force_mlx || cj_num(cfg, cfglen, "quantization.group_size", &d) == 0;
    int qlbits = bits;
    if (is_mlx) {
        double gd = 0, bd = 0;
        if (cj_num(cfg, cfglen, "quantization.group_size", &gd) != 0 || gd != 64) {
            perr(err, errsz, "quantization group unsupported (want 64)");
            return -1;
        }
        if (cj_num(cfg, cfglen, "quantization.bits", &bd) != 0 || (bd != 4 && bd != 8)) {
            perr(err, errsz, "config.json: quantization.bits missing/unsupported");
            return -1;
        }
        qlbits = (int)bd;
    } else if (bits != 4 && bits != 8) {
        perr(err, errsz, "--bits must be 4 or 8");
        return -1;
    }

    modelcfg_t m;
    if (load_model_cfg(cfg, cfglen, &m, err, errsz) != 0) return -1;
    if (strcmp(m.family, "qwen2") != 0 && strcmp(m.family, "llama") != 0) {
        perr(err, errsz, "family %s not supported yet (qwen2 and llama are supported)", m.family);
        return -1;
    }

    stset_t ss;
    char files[MAX_SHARDS][128];
    int n_files = 0;
    if (open_stset(dir, &ss, files, &n_files, err, errsz) != 0) return -1;

    planlist_t pl = {0};
    const int rc = is_mlx
        ? plan_mlx_qwen2(&ss, m.layers, qlbits, &pl, err, errsz)
        : plan_hf_qwen2(&ss, m.layers, bits, embed_bits ? embed_bits : bits, &pl, err, errsz);
    if (rc != 0) { stset_close(&ss); return -1; }
    if (check_unmapped(&ss, &pl, m.family, err, errsz) != 0) { stset_close(&ss); return -1; }

    nn_pw_t *pw = NULL;
    const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (nn_pw_init(&pw, (int)(ncpu > 8 ? 8 : ncpu)) != 0) {
        perr(err, errsz, "pw pool init failed");
        stset_close(&ss);
        return -1;
    }

    char tokjson[512], tokcfg[512];
    snprintf(tokjson, sizeof tokjson, "%s/tokenizer.json", dir);
    snprintf(tokcfg, sizeof tokcfg, "%s/tokenizer_config.json", dir);
    char created[32];
    mtime_utc(cfgpath, created, sizeof created);

    const int wrc = write_artifact(out_path, &m, &pl, &ss, tokjson, tokcfg, m.family,
                                   files, n_files, created, pw, err, errsz, stats);
    print_summary(&pl);
    nn_pw_free(pw);
    stset_close(&ss);
    return wrc;
}

int nn_pack_hf(const char *hf_dir, int bits, int embed_bits, const char *out_path,
               char *err, size_t errsz, nn_pack_stats_t *stats) {
    return pack_common(hf_dir, out_path, bits, embed_bits, 0, err, errsz, stats);
}

int nn_pack_mlx(const char *mlx_dir, const char *out_path, char *err, size_t errsz, nn_pack_stats_t *stats) {
    return pack_common(mlx_dir, out_path, 4, 0, 1, err, errsz, stats);
}

int nn_pack_verify(const char *path, char *err, size_t errsz) {
    nnq_file_t *f = NULL;
    if (nnq_open(&f, path, err, errsz) != 0) return -1;
    int bad = 0;
    printf("%-10s %8s %16s %12s\n", "class", "n", "mean_rel(max)", "worst_rel");
    const char *classes[] = { "Q4A_G64", "Q8A_G64", "BF16", "F16", "F32" };
    for (int c = 0; c < 5; c++) {
        int n = 0;
        double worst_mean = 0, worst_worst = 0;
        for (int i = 0; i < f->n_tensors; i++) {
            const nnq_tensor_t *t = &f->tensors[i];
            uint8_t digest[32];
            nn_sha256((const uint8_t *)f->map + t->offset, t->nbytes, digest);
            if (memcmp(digest, t->sha256, 32) != 0) {
                perr(err, errsz, "tensor %s: sha256 mismatch", t->name);
                bad++;
                continue;
            }
            if (strcmp(nnq_class_name(t->cls), classes[c]) != 0) continue;
            n++;
            if (t->receipt_mean_rel > worst_mean) { worst_mean = t->receipt_mean_rel; worst_worst = t->receipt_worst_rel; }
        }
        if (n) printf("%-10s %8d %16.3e %12.3e\n", classes[c], n, worst_mean, worst_worst);
    }
    nnq_close(f);
    if (bad) return -1;
    printf("verify ok: %s\n", path);
    return 0;
}
