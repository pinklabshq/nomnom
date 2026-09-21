/* nnq - .nnq v2 reader: mmap once, validate everything in one pass.
 *
 * Design (design.md D2, specs/nnq-artifact):
 *   - open = mmap + validate (magic, version, alignment, bounds, header
 *     completeness); all problems reported at once;
 *   - sha256 verification is explicit (nomnom verify), open never hashes;
 *   - no tensor is ever copied or converted at load.
 */
#include "nnq.h"
#include "sha256.h"
#include "../util/json.h"

#include <stdarg.h>
#include <fcntl.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* ---- error accumulation (all problems, one pass) --------------------- */

typedef struct { char *buf; size_t cap; int n; } erracc_t;

static void err_add(erracc_t *e, const char *fmt, ...) {
    va_list ap;
    if (e->n) { strncat(e->buf, "; ", e->cap - strlen(e->buf) - 1); }
    size_t len = strlen(e->buf);
    va_start(ap, fmt);
    vsnprintf(e->buf + len, e->cap - len, fmt, ap);
    va_end(ap);
    e->n++;
}

/* ---- small string helpers -------------------------------------------- */

typedef struct { char *buf; size_t cap, len; } arena_t;

static const char *arena_put(arena_t *a, const char *s, size_t n) {
    if (a->len + n + 1 > a->cap) {
        size_t nc = a->cap ? a->cap * 2 : 256;
        if (nc < a->len + n + 1) nc = a->len + n + 1;
        void *nb = realloc(a->buf, nc);
        if (!nb) return NULL;
        a->buf = nb; a->cap = nc;
    }
    char *out = a->buf + a->len;
    memcpy(out, s, n); out[n] = 0;
    a->len += n + 1;
    return out;
}

/* ---- class table ------------------------------------------------------ */

static const struct { const char *name; int id; } CLASSES[] = {
    { "Q4A_G64", NNQ_CLASS_Q4A_G64 },
    { "Q8A_G64", NNQ_CLASS_Q8A_G64 },
    { "BF16",    NNQ_CLASS_BF16 },
    { "F16",     NNQ_CLASS_F16 },
    { "F32",     NNQ_CLASS_F32 },
};

const char *nnq_class_name(int cls) {
    for (size_t i = 0; i < sizeof CLASSES / sizeof CLASSES[0]; i++)
        if (CLASSES[i].id == cls) return CLASSES[i].name;
    return "UNKNOWN";
}

int nnq_class_from_str(const char *s, size_t n) {
    for (size_t i = 0; i < sizeof CLASSES / sizeof CLASSES[0]; i++)
        if (strlen(CLASSES[i].name) == n && memcmp(CLASSES[i].name, s, n) == 0) return CLASSES[i].id;
    return NNQ_CLASS_UNKNOWN;
}

static int64_t elem_size(int cls) {
    switch (cls) {
        case NNQ_CLASS_BF16: case NNQ_CLASS_F16: return 2;
        case NNQ_CLASS_F32:  return 4;
        default: return 0;   /* quantized: layout-derived */
    }
}

/* expected payload bytes for a [N][K] tensor of the given class */
static uint64_t expected_bytes(int cls, int64_t N, int64_t K) {
    switch (cls) {
        case NNQ_CLASS_Q4A_G64: {
            uint64_t a = (uint64_t)N * (K / 8) * 4;
            uint64_t b = (uint64_t)N * (K / 64) * 4;
            uint64_t pad = (64 - (a % 64)) % 64;
            return a + pad + b;
        }
        case NNQ_CLASS_Q8A_G64: {
            uint64_t a = (uint64_t)N * K;
            uint64_t b = (uint64_t)N * (K / 64) * 4;
            uint64_t pad = (64 - (a % 64)) % 64;
            return a + pad + b;
        }
        default:
            return (uint64_t)N * K * (uint64_t)elem_size(cls);
    }
}

/* ---- header parsing ----------------------------------------------------
 * Hand-rolled over the json.h streaming primitives: the header is small
 * (a few hundred tensors), but refuse-to-guess semantics want explicit
 * control over which keys are required.
 */

typedef struct {
    erracc_t *err;
    arena_t  *arena;
    nnq_file_t *f;
    int       have_format, have_model, have_tensors, have_tokenizer, have_provenance;
    int       version_seen;
    int       shape_seen;
} hdr_t;

/* parse an int64 number at cursor (assumes jl_skip_ws done) */
static int hdr_i64(jl_cursor *c, int64_t *out) { return jl_parse_i64(c, out) == 0 ? 0 : -1; }

static int hdr_f64(jl_cursor *c, double *out) {
    int64_t i = 0; double d = 0; int is_int = 0;
    if (jl_parse_num(c, &i, &d, &is_int) != 0) return -1;
    *out = is_int ? (double)i : d;
    return 0;
}

/* parse a JSON string into arena; returns stable pointer or NULL */
static const char *hdr_str(jl_cursor *c, arena_t *arena) {
    char tmp[256];
    size_t n = 0;
    if (jl_parse_string(c, tmp, sizeof tmp, &n) != 0) return NULL;
    return arena_put(arena, tmp, n);
}

static int hdr_hex32(jl_cursor *c, uint8_t out[32]) {
    char tmp[65];
    size_t n = 0;
    if (jl_parse_string(c, tmp, sizeof tmp, &n) != 0 || n != 64) return -1;
    for (int i = 0; i < 32; i++) {
        int hi = tmp[2*i], lo = tmp[2*i+1];
        int hv = (hi >= '0' && hi <= '9') ? hi - '0' : (hi | 32) - 'a' + 10;
        int lv = (lo >= '0' && lo <= '9') ? lo - '0' : (lo | 32) - 'a' + 10;
        if (hv < 0 || hv > 15 || lv < 0 || lv > 15) return -1;
        out[i] = (uint8_t)((hv << 4) | lv);
    }
    return 0;
}

static void parse_tensor_obj(jl_cursor *c, hdr_t *h, int idx) {
    nnq_tensor_t *t = &h->f->tensors[idx];
    memset(t, 0, sizeof *t);
    if (jl_expect(c, '{') != 0) { err_add(h->err, "tensor %d: expected object", idx); jl_skip_value(c); return; }
    char key[64];
    for (;;) {
        if (jl_peek(c) == '}') { jl_expect(c, '}'); break; }
        if (jl_peek(c) == ',') { jl_expect(c, ','); continue; }
        if (jl_parse_string(c, key, sizeof key, NULL) != 0 || jl_expect(c, ':') != 0) {
            err_add(h->err, "tensor %d: bad key", idx); jl_skip_value(c); return;
        }
        if (strcmp(key, "name") == 0) {
            const char *s = hdr_str(c, h->arena);
            if (s) t->name = s;
        } else if (strcmp(key, "role") == 0) {
            const char *s = hdr_str(c, h->arena);
            if (s) t->role = s;
        } else if (strcmp(key, "class") == 0) {
            char cls[32]; size_t n = 0;
            if (jl_parse_string(c, cls, sizeof cls, &n) != 0 ||
                (t->cls = nnq_class_from_str(cls, n)) == NNQ_CLASS_UNKNOWN)
                err_add(h->err, "tensor %d (%s): unknown class", idx, t->name ? t->name : "?");
        } else if (strcmp(key, "shape") == 0) {
            t->ndim = 0;
            jl_expect(c, '[');
            for (;;) {
                int pk = jl_peek(c);
                if (pk == ']') { jl_expect(c, ']'); break; }
                if (pk == ',') { jl_expect(c, ','); continue; }
                int64_t d = 0;
                if (hdr_i64(c, &d) != 0) { err_add(h->err, "tensor %d: bad shape", idx); jl_skip_value(c); break; }
                if (t->ndim < 4) t->shape[t->ndim++] = d;
            }
            h->shape_seen = 1;
        } else if (strcmp(key, "offset") == 0) {
            { int64_t v = 0; hdr_i64(c, &v); t->offset = (uint64_t)v; }
        } else if (strcmp(key, "nbytes") == 0) {
            { int64_t v = 0; hdr_i64(c, &v); t->nbytes = (uint64_t)v; }
        } else if (strcmp(key, "sha256") == 0) {
            if (hdr_hex32(c, t->sha256) != 0)
                err_add(h->err, "tensor %d (%s): bad sha256", idx, t->name ? t->name : "?");
        } else if (strcmp(key, "receipt") == 0) {
            /* {mean_rel, worst_rel, worst_row}; zeros legal (raw classes) */
            char rkey[32];
            if (jl_expect(c, '{') != 0) { err_add(h->err, "tensor %d: bad receipt", idx); jl_skip_value(c); }
            else for (;;) {
                int pk = jl_peek(c);
                if (pk == '}') { jl_expect(c, '}'); break; }
                if (pk == ',') { jl_expect(c, ','); continue; }
                if (jl_parse_string(c, rkey, sizeof rkey, NULL) != 0 || jl_expect(c, ':') != 0) { jl_skip_value(c); continue; }
                if (strcmp(rkey, "mean_rel") == 0) hdr_f64(c, &t->receipt_mean_rel);
                else if (strcmp(rkey, "worst_rel") == 0) hdr_f64(c, &t->receipt_worst_rel);
                else if (strcmp(rkey, "worst_row") == 0) hdr_i64(c, &t->receipt_worst_row);
                else jl_skip_value(c);
            }
        } else if (strcmp(key, "q_rows") == 0) { hdr_i64(c, &t->q_rows); }
        else if (strcmp(key, "kv_rows") == 0) { hdr_i64(c, &t->kv_rows); }
        else if (strcmp(key, "block") == 0) { hdr_i64(c, &t->block); }
        else jl_skip_value(c);
    }
}

static const char *REQUIRED_MODEL_KEYS[] = {
    "family", "hidden", "layers", "ffn", "heads", "kv_heads", "head_dim",
    "vocab", "eps", "rope_theta", "rope_mode", "max_ctx", "act", "tie_embeddings",
};

static const char *KNOWN_FAMILIES[] = { "qwen2", "qwen3", "llama", "mistral", "gemma2", "gemma3", "phi3" };

static void parse_model(jl_cursor *c, hdr_t *h) {
    if (jl_expect(c, '{') != 0) { err_add(h->err, "model: expected object"); jl_skip_value(c); return; }
    int seen[sizeof REQUIRED_MODEL_KEYS / sizeof REQUIRED_MODEL_KEYS[0]] = {0};
    char key[64];
    for (;;) {
        int pk = jl_peek(c);
        if (pk == '}') { jl_expect(c, '}'); break; }
        if (pk == ',') { jl_expect(c, ','); continue; }
        if (jl_parse_string(c, key, sizeof key, NULL) != 0 || jl_expect(c, ':') != 0) { err_add(h->err, "model: bad key"); jl_skip_value(c); return; }
        if (strcmp(key, "family") == 0) {
            const char *s = hdr_str(c, h->arena);
            if (s) { snprintf(h->f->family, sizeof h->f->family, "%s", s); seen[0] = 1; }
        } else if (strcmp(key, "hidden") == 0)  { hdr_i64(c, &h->f->hidden);  seen[1] = 1; }
        else if (strcmp(key, "layers") == 0)    { hdr_i64(c, &h->f->layers);  seen[2] = 1; }
        else if (strcmp(key, "ffn") == 0)       { hdr_i64(c, &h->f->ffn);     seen[3] = 1; }
        else if (strcmp(key, "heads") == 0)     { hdr_i64(c, &h->f->heads);   seen[4] = 1; }
        else if (strcmp(key, "kv_heads") == 0)  { hdr_i64(c, &h->f->kv_heads);seen[5] = 1; }
        else if (strcmp(key, "head_dim") == 0)  { hdr_i64(c, &h->f->head_dim);seen[6] = 1; }
        else if (strcmp(key, "vocab") == 0)     { hdr_i64(c, &h->f->vocab);   seen[7] = 1; }
        else if (strcmp(key, "eps") == 0)       { hdr_f64(c, &h->f->eps);     seen[8] = 1; }
        else if (strcmp(key, "rope_theta") == 0){ hdr_f64(c, &h->f->rope_theta); seen[9] = 1; }
        else if (strcmp(key, "rope_mode") == 0) {
            const char *s = hdr_str(c, h->arena);
            if (s) { snprintf(h->f->rope_mode, sizeof h->f->rope_mode, "%s", s); seen[10] = 1; }
        } else if (strcmp(key, "max_ctx") == 0) { hdr_i64(c, &h->f->max_ctx); seen[11] = 1; }
        else if (strcmp(key, "act") == 0) {
            const char *s = hdr_str(c, h->arena);
            if (s) { snprintf(h->f->act, sizeof h->f->act, "%s", s); seen[12] = 1; }
        } else if (strcmp(key, "tie_embeddings") == 0) {
            /* true/false */
            int64_t one = 0; double d = 0; int is_int = 0;
            if (jl_peek(c) == 't') { /* true */ jl_skip_value(c); h->f->tie_embeddings = 1; }
            else if (jl_peek(c) == 'f') { jl_skip_value(c); h->f->tie_embeddings = 0; }
            else if (jl_parse_num(c, &one, &d, &is_int) == 0) h->f->tie_embeddings = (int)(is_int ? one : d);
            seen[13] = 1;
        } else if (strcmp(key, "rope_scaling") == 0 || strcmp(key, "sliding_pattern") == 0) {
            jl_skip_value(c); /* structured extras: consumed by arch.c */
        } else jl_skip_value(c);
    }
    for (size_t i = 0; i < sizeof REQUIRED_MODEL_KEYS / sizeof REQUIRED_MODEL_KEYS[0]; i++)
        if (!seen[i]) err_add(h->err, "model.%s missing", REQUIRED_MODEL_KEYS[i]);
    int fam_ok = 0;
    for (size_t i = 0; i < sizeof KNOWN_FAMILIES / sizeof KNOWN_FAMILIES[0]; i++)
        if (strcmp(h->f->family, KNOWN_FAMILIES[i]) == 0) fam_ok = 1;
    if (!fam_ok && h->f->family[0])
        err_add(h->err, "family %s not supported; supported: qwen2, qwen3, llama, mistral, gemma2, gemma3, phi3", h->f->family);
}

static void parse_tokenizer(jl_cursor *c, hdr_t *h) {
    if (jl_expect(c, '{') != 0) { err_add(h->err, "tokenizer: expected object"); jl_skip_value(c); return; }
    int have_off = 0, have_nb = 0, have_kind = 0, have_pt = 0, have_ct = 0, have_bos = 0, have_eos = 0;
    char key[32];
    for (;;) {
        int pk = jl_peek(c);
        if (pk == '}') { jl_expect(c, '}'); break; }
        if (pk == ',') { jl_expect(c, ','); continue; }
        if (jl_parse_string(c, key, sizeof key, NULL) != 0 || jl_expect(c, ':') != 0) { err_add(h->err, "tokenizer: bad key"); jl_skip_value(c); return; }
        if (strcmp(key, "offset") == 0)        { { int64_t v = 0; hdr_i64(c, &v); h->f->tok_offset = (uint64_t)v; }; have_off = 1; }
        else if (strcmp(key, "nbytes") == 0)   { { int64_t v = 0; hdr_i64(c, &v); h->f->tok_nbytes = (uint64_t)v; }; have_nb = 1; }
        else if (strcmp(key, "kind") == 0)     { const char *s = hdr_str(c, h->arena); if (s) h->f->tok_kind = s; have_kind = 1; }
        else if (strcmp(key, "pre_tokenizer") == 0) { const char *s = hdr_str(c, h->arena); if (s) h->f->tok_pre_tokenizer = s; have_pt = 1; }
        else if (strcmp(key, "chat_template") == 0) { const char *s = hdr_str(c, h->arena); if (s) h->f->tok_chat_template = s; have_ct = 1; }
        else if (strcmp(key, "bos_id") == 0)   { hdr_i64(c, &h->f->tok_bos_id); have_bos = 1; }
        else if (strcmp(key, "eos_ids") == 0) {
            jl_expect(c, '[');
            for (;;) {
                const char *pos = c->p;
                int p = jl_peek(c);
                if (p == ']' || p < 0) { if (p == ']') jl_expect(c, ']'); break; }
                if (p == ',') { jl_expect(c, ','); continue; }
                int64_t id = 0;
                if (hdr_i64(c, &id) != 0) { err_add(h->err, "tokenizer: bad eos id"); break; }
                if (h->f->tok_n_eos < 8) h->f->tok_eos_ids[h->f->tok_n_eos++] = id;
                if (c->p == pos) break;
            }
            have_eos = 1;
        } else jl_skip_value(c);
    }
    if (!have_off) err_add(h->err, "tokenizer.offset missing");
    if (!have_nb) err_add(h->err, "tokenizer.nbytes missing");
    if (!have_kind) err_add(h->err, "tokenizer.kind missing");
    if (!have_pt) err_add(h->err, "tokenizer.pre_tokenizer missing");
    if (!have_ct) err_add(h->err, "tokenizer.chat_template missing");
    if (!have_bos) err_add(h->err, "tokenizer.bos_id missing");
    if (!have_eos) err_add(h->err, "tokenizer.eos_ids missing");
}

/* count top-level tensors without materializing (for sizing) */
static int count_tensors(const char *json, size_t len) {
    jl_cursor c = { json, json + len };
    if (jl_expect(&c, '{') != 0) return -1;
    for (;;) {
        int pk = jl_peek(&c);
        if (pk == '}' || pk < 0) return -1;
        if (pk == ',') { jl_expect(&c, ','); continue; }
        char key[32];
        if (jl_parse_string(&c, key, sizeof key, NULL) != 0) return -1;
        if (jl_expect(&c, ':') != 0) return -1;
        if (strcmp(key, "tensors") == 0) {
            if (jl_expect(&c, '[') != 0) return -1;
            int n = 0;
            for (;;) {
                const char *pos = c.p;
                int p = jl_peek(&c);
                if (p == ']' || p < 0) { if (p == ']') return n; return -1; }
                if (p == ',') { jl_expect(&c, ','); continue; }
                if (jl_skip_value(&c) != 0) return -1;
                if (c.p == pos) return -1;
                n++;
            }
        }
        if (jl_skip_value(&c) != 0) return -1;
    }
}

/* ---- open -------------------------------------------------------------- */

int nnq_open(nnq_file_t **out, const char *path, char *err, size_t errsz) {
    err[0] = 0;
    erracc_t ea = { err, errsz, 0 };
    *out = NULL;

    nnq_file_t *f = calloc(1, sizeof *f);
    if (!f) { err_add(&ea, "out of memory"); return -1; }

    f->fd = open(path, O_RDONLY);
    if (f->fd < 0) { err_add(&ea, "cannot open %s", path); free(f); return -1; }
    struct stat st;
    if (fstat(f->fd, &st) != 0 || st.st_size < 12) {
        err_add(&ea, "%s: not an .nnq v2 file (too small)", path);
        close(f->fd); free(f); return -1;
    }
    f->map_size = (size_t)st.st_size;
    void *map = mmap(NULL, f->map_size, PROT_READ, MAP_PRIVATE, f->fd, 0);
    if (map == MAP_FAILED) { err_add(&ea, "mmap failed"); close(f->fd); free(f); return -1; }
    f->map = map;
    const uint8_t *base = map;

    if (base[0] != NNQ_MAGIC0 || base[1] != NNQ_MAGIC1 || base[2] != NNQ_MAGIC2 || base[3] != NNQ_MAGIC3)
        err_add(&ea, "bad magic (want NNQ2)");
    uint64_t header_len = 0;
    for (int i = 0; i < 8; i++) header_len |= (uint64_t)base[4 + i] << (8 * i);
    uint64_t json_off = 12;
    if (json_off + header_len > f->map_size)
        err_add(&ea, "header_len %llu overruns file", (unsigned long long)header_len);

    if (ea.n == 0) {
        f->json_len = header_len;
        f->json = malloc(header_len + 1);
        if (!f->json) err_add(&ea, "out of memory");
        else { memcpy(f->json, base + json_off, header_len); f->json[header_len] = 0; }
    }

    /* string arena for names/roles/classes/enums.
     * Pre-sized to the header length: every stored string is bounded by the
     * header size, so the buffer never reallocs and pointers stay stable. */
    arena_t arena = { NULL, 0, 0 };
    arena.cap = f->json_len + 1024;
    arena.buf = malloc(arena.cap);
    if (!arena.buf) arena.cap = 0; /* arena_put grows from zero on demand */

    /* pass 1: count tensors so we can size the table */
    int nt = f->json ? count_tensors(f->json, f->json_len) : -1;
    if (nt < 0) err_add(&ea, "header: malformed JSON");
    f->n_tensors = nt > 0 ? nt : 0;
    f->tensors = calloc((size_t)(nt > 0 ? nt : 1), sizeof(nnq_tensor_t));
    if (!f->tensors) err_add(&ea, "out of memory");

    /* pass 2: full parse */
    if (f->json) {
        hdr_t h = { &ea, &arena, f, 0, 0, 0, 0, 0, 0, 0 };
        jl_cursor c = { f->json, f->json + f->json_len };
        if (jl_expect(&c, '{') != 0) err_add(&ea, "header: expected object");
        char key[64];
        int tidx = 0;
        for (;;) {
            int pk = jl_peek(&c);
            if (pk == '}' || pk < 0) break;
            if (pk == ',') { jl_expect(&c, ','); continue; }
            if (jl_parse_string(&c, key, sizeof key, NULL) != 0 || jl_expect(&c, ':') != 0) { err_add(&ea, "header: bad key"); break; }
            if (strcmp(key, "format") == 0) {
                h.have_format = 1;
                if (jl_expect(&c, '{') == 0) {
                    char fkey[32];
                    for (;;) {
                        int p2 = jl_peek(&c);
                        if (p2 == '}') { jl_expect(&c, '}'); break; }
                        if (p2 == ',') { jl_expect(&c, ','); continue; }
                        if (jl_parse_string(&c, fkey, sizeof fkey, NULL) != 0 || jl_expect(&c, ':') != 0) { jl_skip_value(&c); continue; }
                        if (strcmp(fkey, "version") == 0) {
                            int64_t v = 0; hdr_i64(&c, &v);
                            if (v != 2) err_add(&ea, "format.version %lld != 2", (long long)v);
                            else h.version_seen = 1;
                        } else if (strcmp(fkey, "packer") == 0) {
                            const char *s = hdr_str(&c, &arena);
                            if (s) snprintf(f->packer, sizeof f->packer, "%s", s);
                        } else jl_skip_value(&c);
                    }
                } else jl_skip_value(&c);
            } else if (strcmp(key, "model") == 0) {
                h.have_model = 1;
                parse_model(&c, &h);
            } else if (strcmp(key, "tensors") == 0) {
                h.have_tensors = 1;
                if (jl_expect(&c, '[') == 0) {
                    for (;;) {
                        const char *pos = c.p;
                        int p2 = jl_peek(&c);
                        if (p2 == ']' || p2 < 0) { if (p2 == ']') jl_expect(&c, ']'); break; }
                        if (p2 == ',') { jl_expect(&c, ','); continue; }
                        if (tidx < f->n_tensors) parse_tensor_obj(&c, &h, tidx);
                        else if (jl_skip_value(&c) != 0) break;
                        tidx++;
                        if (c.p == pos) { err_add(&ea, "tensors: no progress at element %d", tidx); break; }
                    }
                } else jl_skip_value(&c);
            } else if (strcmp(key, "tokenizer") == 0) {
                h.have_tokenizer = 1;
                parse_tokenizer(&c, &h);
            } else if (strcmp(key, "provenance") == 0) {
                h.have_provenance = 1;
                if (jl_expect(&c, '{') == 0) {
                    char pkey[32];
                    for (;;) {
                        int p2 = jl_peek(&c);
                        if (p2 == '}') { jl_expect(&c, '}'); break; }
                        if (p2 == ',') { jl_expect(&c, ','); continue; }
                        if (jl_parse_string(&c, pkey, sizeof pkey, NULL) != 0 || jl_expect(&c, ':') != 0) { jl_skip_value(&c); continue; }
                        if (strcmp(pkey, "created_utc") == 0) { f->created_utc = hdr_str(&c, &arena); }
                        else jl_skip_value(&c);
                    }
                } else jl_skip_value(&c);
            } else jl_skip_value(&c);
        }
        if (!h.have_format) err_add(&ea, "format missing");
        if (!h.have_model) err_add(&ea, "model missing");
        if (!h.have_tensors) err_add(&ea, "tensors missing");
        if (!h.have_tokenizer) err_add(&ea, "tokenizer missing");
        if (!h.have_provenance) err_add(&ea, "provenance missing");
        if (h.have_format && !h.version_seen) err_add(&ea, "format.version missing");
    }

    /* alignment + bounds + per-class layout, all in the same pass */
    for (int i = 0; i < f->n_tensors; i++) {
        nnq_tensor_t *t = &f->tensors[i];
        if (!t->name) { err_add(&ea, "tensor %d: name missing", i); continue; }
        if (!t->role) { err_add(&ea, "tensor %s: role missing", t->name); }
        if (t->cls == NNQ_CLASS_UNKNOWN) { err_add(&ea, "tensor %s: class missing/unknown", t->name); continue; }
        if (t->ndim < 2 && (t->cls == NNQ_CLASS_Q4A_G64 || t->cls == NNQ_CLASS_Q8A_G64))
            err_add(&ea, "tensor %s: shape missing", t->name);
        if (t->offset % NNQ_ALIGN != 0)
            err_add(&ea, "tensor %s: offset %llu not %llu-aligned", t->name,
                    (unsigned long long)t->offset, (unsigned long long)NNQ_ALIGN);
        if (t->offset + t->nbytes > f->map_size)
            err_add(&ea, "tensor %s (index %d): payload overruns file by %llu bytes",
                    t->name, i, (unsigned long long)(t->offset + t->nbytes - f->map_size));
        if (t->ndim == 2 && (t->cls == NNQ_CLASS_Q4A_G64 || t->cls == NNQ_CLASS_Q8A_G64)) {
            int64_t K = t->shape[1];
            if (K % 64 != 0)
                err_add(&ea, "tensor %s: K=%lld not a multiple of 64", t->name, (long long)K);
            else {
                uint64_t want = expected_bytes(t->cls, t->shape[0], K);
                if (t->nbytes != want)
                    err_add(&ea, "tensor %s: nbytes %llu != %llu for class %s [%lld][%lld]",
                            t->name, (unsigned long long)t->nbytes, (unsigned long long)want,
                            nnq_class_name(t->cls), (long long)t->shape[0], (long long)K);
            }
        } else if (t->ndim == 2 && elem_size(t->cls) > 0) {
            uint64_t want = expected_bytes(t->cls, t->shape[0], t->shape[1]);
            if (t->nbytes != want)
                err_add(&ea, "tensor %s: nbytes %llu != %llu for class %s [%lld][%lld]",
                        t->name, (unsigned long long)t->nbytes, (unsigned long long)want,
                        nnq_class_name(t->cls), (long long)t->shape[0], (long long)t->shape[1]);
        }
    }

    /* tokenizer blob bounds */
    if (f->tok_nbytes && f->tok_offset + f->tok_nbytes > f->map_size)
        err_add(&ea, "tokenizer blob overruns file");

    if (ea.n != 0) { nnq_close(f); free(arena.buf); return -1; }
    f->arena = arena.buf;   /* name/role pointers live here; freed by nnq_close */
    f->format_version = 2;
    *out = f;
    return 0;
}

const nnq_tensor_t *nnq_find(const nnq_file_t *f, const char *name) {
    for (int i = 0; i < f->n_tensors; i++)
        if (strcmp(f->tensors[i].name, name) == 0) return &f->tensors[i];
    return NULL;
}

const void *nnq_payload(const nnq_file_t *f, const nnq_tensor_t *t) {
    return (const uint8_t *)f->map + t->offset;
}

const void *nnq_tokenizer(const nnq_file_t *f, uint64_t *nbytes) {
    if (nbytes) *nbytes = f->tok_nbytes;
    return (const uint8_t *)f->map + f->tok_offset;
}

int nnq_verify_sha256(const nnq_file_t *f, char *err, size_t errsz) {
    err[0] = 0;
    int bad = 0;
    for (int i = 0; i < f->n_tensors; i++) {
        const nnq_tensor_t *t = &f->tensors[i];
        uint8_t digest[32];
        nn_sha256((const uint8_t *)f->map + t->offset, t->nbytes, digest);
        if (memcmp(digest, t->sha256, 32) != 0) {
            if (bad < 8) {
                size_t len = strlen(err);
                snprintf(err + len, errsz - len, "%stensor %s: sha256 mismatch",
                         bad ? "; " : "", t->name);
            }
            bad++;
        }
    }
    return bad ? -1 : 0;
}

void nnq_close(nnq_file_t *f) {
    if (!f) return;
    if (f->map && f->map != MAP_FAILED) munmap(f->map, f->map_size);
    if (f->fd >= 0) close(f->fd);
    free(f->json);
    free(f->tensors);
    free(f->arena);
    free(f);
}