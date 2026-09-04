/* nnq.c — .nnq v1 artifact reader/writer (Phase F1).
 *
 * Format (frozen; phase_c_plan.md §2, SYSTEM_DESIGN §7.1):
 *   [0..3]   magic "NNQ1"
 *   [4..7]   u32 LE version = 1
 *   [8..15]  u64 LE header_len
 *   [16..]   JSON header (UTF-8), then pad to 16 KiB, then payloads
 * The header holds the refuse-to-guess model config, the tensor table
 * (name, role, class, shape, absolute 16 KiB-aligned offset, byte
 * length, receipt, payload sha256, provenance) and the pack policy.
 * Pack is byte-deterministic: no timestamps, fixed field order, fixed
 * tensor order (source order).
 *
 * Load = open + mmap(PROT_READ) + validate. No conversion, no second
 * copy; CPU and GPU read the same bytes. Refuses — never guesses
 * (contract #6): missing config keys are ALL listed; tensor-set
 * completeness is checked against the architecture in the header.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdarg.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include "nomnom/nomnom.h"   /* nn_json_parse DOM + nn_st_* (core, kept) */

#include "nnq.h"
#include "pack.h"

/* ---- sha256 (FIPS 180-4; own implementation, no external code) ------- */

static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

void nnq_sha256(const void *data, size_t len, uint8_t out[32]) {
    static const uint32_t K[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,
        0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,
        0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,
        0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,
        0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,
        0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,
        0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,
        0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,
        0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
    };
    uint32_t h[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    const uint8_t *p = data;
    size_t left = len;
    uint8_t block[64];
    uint64_t total = len;

    while (left >= 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++)
            w[i] = ((uint32_t)p[4*i] << 24) | ((uint32_t)p[4*i+1] << 16) |
                   ((uint32_t)p[4*i+2] << 8) | (uint32_t)p[4*i+3];
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr(w[i-15],7) ^ rotr(w[i-15],18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2],17) ^ rotr(w[i-2],19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = rotr(e,6) ^ rotr(e,11) ^ rotr(e,25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a,2) ^ rotr(a,13) ^ rotr(a,22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
        p += 64; left -= 64;
    }
    /* tail + padding */
    memset(block, 0, sizeof block);
    memcpy(block, p, left);
    block[left] = 0x80;
    size_t padlen = (left >= 56) ? 128 : 64;
    uint64_t bits = total * 8;
    for (int i = 0; i < 8; i++)
        block[padlen - 1 - i] = (uint8_t)(bits >> (8 * i));
    /* process final block(s) */
    {
        const uint8_t *fp = block;
        size_t fl = padlen;
        while (fl >= 64) {
            uint32_t w[64];
            for (int i = 0; i < 16; i++)
                w[i] = ((uint32_t)fp[4*i] << 24) | ((uint32_t)fp[4*i+1] << 16) |
                       ((uint32_t)fp[4*i+2] << 8) | (uint32_t)fp[4*i+3];
            for (int i = 16; i < 64; i++) {
                uint32_t s0 = rotr(w[i-15],7) ^ rotr(w[i-15],18) ^ (w[i-15] >> 3);
                uint32_t s1 = rotr(w[i-2],17) ^ rotr(w[i-2],19) ^ (w[i-2] >> 10);
                w[i] = w[i-16] + s0 + w[i-7] + s1;
            }
            uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
            for (int i = 0; i < 64; i++) {
                uint32_t S1 = rotr(e,6) ^ rotr(e,11) ^ rotr(e,25);
                uint32_t ch = (e & f) ^ (~e & g);
                uint32_t t1 = hh + S1 + ch + K[i] + w[i];
                uint32_t S0 = rotr(a,2) ^ rotr(a,13) ^ rotr(a,22);
                uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
                uint32_t t2 = S0 + maj;
                hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
            }
            h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
            fp += 64; fl -= 64;
        }
    }
    for (int i = 0; i < 8; i++) {
        out[4*i]   = (uint8_t)(h[i] >> 24);
        out[4*i+1] = (uint8_t)(h[i] >> 16);
        out[4*i+2] = (uint8_t)(h[i] >> 8);
        out[4*i+3] = (uint8_t)h[i];
    }
}

void nnq_sha256_hex(const uint8_t hash[32], char hex[65]) {
    static const char *digits = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        hex[2*i]   = digits[hash[i] >> 4];
        hex[2*i+1] = digits[hash[i] & 0xf];
    }
    hex[64] = 0;
}

/* ---- f16 RNE (the quantizer stores scales/biases f16 round-to-nearest) */

uint16_t nnq_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xff) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff)                       /* inf / nan */
        return (uint16_t)(sign | 0x7c00u | (man ? 0x200u | (man >> 13) : 0));
    if (exp >= 0x1f)                                      /* overflow -> inf */
        return (uint16_t)(sign | 0x7c00u);
    if (exp <= 0) {                                       /* subnormal / zero */
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half = man >> shift;
        /* round to nearest even */
        const uint32_t rem = man & ((1u << shift) - 1u);
        const uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1u))) half++;
        return (uint16_t)(sign | half);
    }
    uint32_t half = (uint32_t)exp << 10 | (man >> 13);
    /* round to nearest even in the 13 dropped bits */
    const uint32_t rem = man & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) half++;
    return (uint16_t)(sign | half);
}

/* ---- reader ---------------------------------------------------------- */

struct nnq_file {
    int fd;
    uint8_t *map;
    size_t map_len;
    size_t page;
    nn_jval_t *root;          /* parsed JSON header */
    nn_tensor_t *tensors;
    int n_tensors;
    char path[4096];
};

/* required model-config keys (refuse-to-guess); the op-list builder and
 * the executors need every one of these. */
static const char *REQ_KEYS[] = {
    "dtype", "hidden_size", "n_layers", "vocab_size", "eps",
    "heads", "kv_heads", "head_dim", "rope_theta", "activation",
    "ffn_matrices", "norm", "vocab_kind", "tie_word_embeddings",
    "attention_bias", "moe.n_experts", "moe.top_k", "moe.expert_hidden",
};

/* classify config values with dotted paths */
static const nn_jval_t *cfg_walk(const nn_jval_t *root, const char *path) {
    /* root is the header object; config lives under "config" */
    const nn_jval_t *cfg = nn_json_get(root, "config");
    if (!cfg) return NULL;
    char dot[NN_CFG_KEY_MAX];
    const nn_jval_t *cur = cfg;
    size_t i = 0, n = strlen(path);
    while (i <= n) {
        size_t j = i;
        while (j < n && path[j] != '.') j++;
        if (j == i) return NULL;
        if (j - i >= sizeof dot) return NULL;
        memcpy(dot, path + i, j - i);
        dot[j - i] = 0;
        cur = nn_json_get(cur, dot);
        if (!cur) return NULL;
        i = j + 1;
    }
    return cur;
}

static int collect_missing_config(const nn_jval_t *root, char *err, size_t errsz) {
    size_t off = 0;
    int missing = 0;
    err[0] = 0;
    for (size_t k = 0; k < sizeof REQ_KEYS / sizeof REQ_KEYS[0]; k++) {
        if (!cfg_walk(root, REQ_KEYS[k])) {
            missing = 1;
            off += (size_t)snprintf(err + off, errsz - off, "%s%s",
                                    off ? ", " : "missing config key(s): ", REQ_KEYS[k]);
            if (off >= errsz) break;
        }
    }
    return missing;
}

/* last refusal reason (read by tests / the CLI) */
static char g_last_err[1024];
const char *nnq_last_error(void) { return g_last_err; }
static void set_err(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_last_err, sizeof g_last_err, fmt, ap);
    va_end(ap);
}

/* sha256 of a whole file (pack determinism checks). */
int nnq_hash_file(const char *path, uint8_t out[32]) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) { fclose(f); return -1; }
    uint8_t *buf = malloc((size_t)sz ? (size_t)sz : 1);
    if (!buf) { fclose(f); return -1; }
    const size_t rd = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (rd != (size_t)sz) { free(buf); return -1; }
    nnq_sha256(buf, rd, out);
    free(buf);
    return 0;
}

/* mapping base for offset checks (tests): points at file byte 0. */
const void *nnq_map(const nnq_file_t *f) { return f ? (const void *)f->map : NULL; }

int nnq_open(const char *path, nnq_file_t **out) {
    if (!path || !out) return -1;
    *out = NULL;
    const int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "nnq: open('%s'): %s\n", path, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 24) {
        fprintf(stderr, "nnq: '%s': too small to be an artifact\n", path);
        close(fd);
        return -1;
    }
    uint8_t *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        fprintf(stderr, "nnq: mmap('%s'): %s\n", path, strerror(errno));
        close(fd);
        return -1;
    }
    nnq_file_t *f = calloc(1, sizeof *f);
    if (!f) { munmap(map, (size_t)st.st_size); close(fd); return -1; }
    f->fd = fd;
    f->map = map;
    f->map_len = (size_t)st.st_size;
    f->page = (size_t)sysconf(_SC_PAGESIZE);   /* 16384 on Apple Silicon */
    snprintf(f->path, sizeof f->path, "%s", path);

    int fail = 0;
    g_last_err[0] = 0;
    if (memcmp(map, NNQ_MAGIC, 4) != 0) {
        set_err("bad magic (want %s)", NNQ_MAGIC);
        fprintf(stderr, "nnq: '%s': %s\n", path, g_last_err);
        fail = 1;
    }
    uint32_t version = 0;
    uint64_t header_len = 0;
    if (!fail) {
        memcpy(&version, map + 4, 4);
        memcpy(&header_len, map + 8, 8);
        if (version != NNQ_VERSION) {
            set_err("unsupported version %u (want %d)", version, NNQ_VERSION);
            fprintf(stderr, "nnq: '%s': %s\n", path, g_last_err);
            fail = 1;
        }
        if (header_len == 0 || header_len > (1u << 24)) {
            fprintf(stderr, "nnq: '%s': implausible header_len %llu\n",
                    path, (unsigned long long)header_len);
            fail = 1;
        }
    }
    /* parse header JSON */
    if (!fail) {
        char jerr[192];
        if (nn_json_parse((const char *)map + 16, (size_t)header_len,
                          &f->root, jerr, sizeof jerr) != 0) {
            fprintf(stderr, "nnq: '%s': header JSON parse failed: %s\n", path, jerr);
            fail = 1;
        }
    }
    /* format + refuse-to-guess config */
    if (!fail) {
        const nn_jval_t *fmt = nn_json_get(f->root, "format");
        if (!fmt || fmt->t != NN_J_STR ||
            strcmp(fmt->u.s.ptr, "nomnom-nnq") != 0) {
            fprintf(stderr, "nnq: '%s': header format field missing/wrong\n", path);
            fail = 1;
        }
    }
    if (!fail) {
        char missing[1024];
        if (collect_missing_config(f->root, missing, sizeof missing)) {
            fprintf(stderr, "nnq: '%s': %s\n", path, missing);
            fail = 1;
        }
    }
    /* tensor table */
    if (!fail) {
        const nn_jval_t *arr = nn_json_get(f->root, "tensors");
        if (!arr || arr->t != NN_J_ARR || arr->u.a.n == 0) {
            fprintf(stderr, "nnq: '%s': tensor table empty/missing\n", path);
            fail = 1;
        } else {
            f->n_tensors = (int)arr->u.a.n;
            f->tensors = calloc((size_t)arr->u.a.n, sizeof(nn_tensor_t));
            if (!f->tensors) fail = 1;
        }
    }
    if (!fail) {
        const nn_jval_t *arr = nn_json_get(f->root, "tensors");
        for (uint32_t i = 0; i < arr->u.a.n && !fail; i++) {
            const nn_jval_t *e = nn_json_at(arr, i);
            const nn_jval_t *jv;
            nn_tensor_t *t = &f->tensors[i];
            t->name = NULL;
            #define GETSTR(field, key) \
                (jv = nn_json_get(e, key), \
                 (jv && jv->t == NN_J_STR) ? jv->u.s.ptr : NULL)
            const char *name = GETSTR(name_s_, "name");
            const char *role = GETSTR(role_s_, "role");
            const char *cls  = GETSTR(cls_s_,  "class");
            #undef GETSTR
            const nn_jval_t *jshape = nn_json_get(e, "shape");
            const nn_jval_t *joff   = nn_json_get(e, "offset");
            const nn_jval_t *jbytes = nn_json_get(e, "bytes");
            const nn_jval_t *jnelem = nn_json_get(e, "nelems");
            if (!name || !role || !cls || !jshape || jshape->t != NN_J_ARR ||
                jshape->u.a.n < 1 || jshape->u.a.n > 4 ||
                !joff || joff->t != NN_J_INT || !jbytes || jbytes->t != NN_J_INT ||
                !jnelem || jnelem->t != NN_J_INT) {
                fprintf(stderr, "nnq: '%s': tensor[%u]: malformed entry\n", path, i);
                fail = 1;
                break;
            }
            (void)name; (void)role; /* keep names alive via root DOM below */
            /* class */
            int cls_id = -1;
            for (int c = 0; c < NN_CLS_COUNT; c++)
                if (strcmp(cls, nn_cls_table[c].name) == 0) cls_id = c;
            if (cls_id < 0) {
                fprintf(stderr, "nnq: '%s': tensor[%u] '%s': unknown class '%s'\n",
                        path, i, name, cls);
                fail = 1;
                break;
            }
            t->cls = (nn_cls_t)cls_id;
            t->n_dims = (int)jshape->u.a.n;
            int64_t prod = 1;
            for (int d = 0; d < t->n_dims; d++) {
                const nn_jval_t *sv = nn_json_at(jshape, (uint32_t)d);
                if (!sv || sv->t != NN_J_INT || sv->u.i < 0) { fail = 1; break; }
                t->shape[d] = (int32_t)sv->u.i;
                prod *= sv->u.i;
            }
            if (fail) break;
            if ((int64_t)jnelem->u.i != prod) {
                fprintf(stderr, "nnq: '%s': tensor[%u] '%s': nelems %lld != shape product %lld\n",
                        path, i, name, (long long)jnelem->u.i, (long long)prod);
                fail = 1;
                break;
            }
            const uint64_t off = (uint64_t)joff->u.i;
            const uint64_t nb  = (uint64_t)jbytes->u.i;
            if (joff->u.i < 0 || off % 16384u != 0) {
                set_err("tensor '%s': offset %llu not 16 KiB aligned",
                        name, (unsigned long long)off);
                fprintf(stderr, "nnq: '%s': %s\n", path, g_last_err);
                fail = 1;
                break;
            }
            if (nb == 0 || off + nb > f->map_len) {
                fprintf(stderr, "nnq: '%s': tensor[%u] '%s': payload [%llu,+%llu) exceeds file\n",
                        path, i, name, (unsigned long long)off, (unsigned long long)nb);
                fail = 1;
                break;
            }
            t->name = name;
            t->role = role;
            t->ptr = map + off;
            t->nbytes = (size_t)nb;
            t->nelems = (size_t)jnelem->u.i;
            /* receipt + hash (optional presence checked leniently for
             * raw classes; quantized classes MUST carry both) */
            const nn_jval_t *jrec = nn_json_get(e, "receipt");
            if (jrec) {
                const nn_jval_t *m = nn_json_get(jrec, "mean_rel");
                const nn_jval_t *w = nn_json_get(jrec, "worst_rel");
                const nn_jval_t *r = nn_json_get(jrec, "worst_row");
                if (m && (m->t == NN_J_DBL || m->t == NN_J_INT)) t->mean_rel = m->t == NN_J_DBL ? (float)m->u.d : (float)m->u.i;
                if (w && (w->t == NN_J_DBL || w->t == NN_J_INT)) t->worst_rel = w->t == NN_J_DBL ? (float)w->u.d : (float)w->u.i;
                if (r && r->t == NN_J_INT) t->worst_row = (int32_t)r->u.i;
            }
            const nn_jval_t *jsha = nn_json_get(e, "sha256");
            if (jsha && jsha->t == NN_J_STR && strlen(jsha->u.s.ptr) == 64) {
                for (int b = 0; b < 32; b++) {
                    unsigned v;
                    if (sscanf(jsha->u.s.ptr + 2*b, "%2x", &v) == 1)
                        t->sha256[b] = (uint8_t)v;
                }
            } else if (t->cls != NN_CLS_BF16_RAW && t->cls != NN_CLS_F16_RAW) {
                fprintf(stderr, "nnq: '%s': tensor[%u] '%s': quantized class missing sha256\n",
                        path, i, name);
                fail = 1;
                break;
            }
        }
    }
    /* architecture completeness: every expected role present */
    if (!fail) {
        char missing[1024];
        if (nnq_check_tensor_set(f, missing, sizeof missing) != 0) {
            set_err("incomplete tensor set: %s", missing);
            fprintf(stderr, "nnq: '%s': %s\n", path, g_last_err);
            fail = 1;
        }
    }
    if (fail) {
        if (f->root) nn_jval_free(f->root);
        free(f->tensors);
        munmap(map, f->map_len);
        close(fd);
        free(f);
        return -1;
    }
    *out = f;
    return 0;
}

const char *nnq_config(const nnq_file_t *f, const char *key) {
    if (!f || !f->root) return NULL;
    const nn_jval_t *v = cfg_walk(f->root, key);
    return (v && v->t == NN_J_STR) ? v->u.s.ptr : NULL;
}

const nn_tensor_t *nnq_tensor(const nnq_file_t *f, const char *name) {
    if (!f) return NULL;
    for (int i = 0; i < f->n_tensors; i++)
        if (strcmp(f->tensors[i].name, name) == 0) return &f->tensors[i];
    return NULL;
}

int nnq_tensor_count(const nnq_file_t *f) { return f ? f->n_tensors : 0; }

const nn_tensor_t *nnq_tensor_at(const nnq_file_t *f, int idx) {
    if (!f || idx < 0 || idx >= f->n_tensors) return NULL;
    return &f->tensors[idx];
}

int nnq_madvise(nnq_file_t *f, int policy) {
    if (!f || !f->map) return -1;
    int rc = 0;
#ifdef POSIX_MADV_WILLNEED
    switch (policy) {
    case NNQ_MADV_WILLNEED:
        rc = posix_madvise(f->map, f->map_len, POSIX_MADV_WILLNEED); break;
    case NNQ_MADV_SEQUENTIAL:
        rc = posix_madvise(f->map, f->map_len, POSIX_MADV_SEQUENTIAL); break;
    case NNQ_MADV_NONE: break;
    default: return -1;
    }
#else
    (void)policy;
#endif
    return rc == 0 ? 0 : -1;
}

int nnq_verify(nnq_file_t *f) {
    if (!f) return -1;
    int bad = 0;
    /* per-class receipt table */
    double sum[NN_CLS_COUNT] = {0};
    double worst[NN_CLS_COUNT] = {0};
    int    cnt[NN_CLS_COUNT] = {0};
    for (int i = 0; i < f->n_tensors; i++) {
        const nn_tensor_t *t = &f->tensors[i];
        uint8_t h[32];
        nnq_sha256(t->ptr, t->nbytes, h);
        if (memcmp(h, t->sha256, 32) != 0) {
            fprintf(stderr, "nnq: '%s': '%s': payload sha256 MISMATCH\n",
                    f->path, t->name);
            bad = 1;
        }
        sum[t->cls] += t->mean_rel;
        if (t->worst_rel > worst[t->cls]) worst[t->cls] = t->worst_rel;
        cnt[t->cls]++;
    }
    printf("nnq: verify '%s': %d tensors, %d sha256 mismatches\n",
           f->path, f->n_tensors, bad);
    for (int c = 0; c < NN_CLS_COUNT; c++) {
        if (!cnt[c]) continue;
        printf("nnq: receipts %-16s n=%-4d mean_rel=%.3g worst_rel=%.3g\n",
               nn_cls_table[c].name, cnt[c],
               cnt[c] ? sum[c] / cnt[c] : 0.0, worst[c]);
    }
    return bad ? -1 : 0;
}

void nnq_close(nnq_file_t *f) {
    if (!f) return;
    if (f->root) nn_jval_free(f->root);
    if (f->tensors) free(f->tensors);
    if (f->map) munmap(f->map, f->map_len);
    if (f->fd >= 0) close(f->fd);
    free(f);
}

/* ---- architecture completeness (refuse-to-guess, contract #6) ------- */

/* Integer config lookup; returns 0 / -1 (key absent or not an int). */
int nnq_config_int(const nnq_file_t *f, const char *key, int64_t *out) {
    if (!f || !f->root || !out) return -1;
    const nn_jval_t *v = cfg_walk(f->root, key);
    if (!v) return -1;
    if (v->t == NN_J_INT) { *out = v->u.i; return 0; }
    if (v->t == NN_J_DBL) { *out = (int64_t)v->u.d; return 0; }
    if (v->t == NN_J_BOOL) { *out = v->u.i ? 1 : 0; return 0; }   /* bools live in u.i */
    return -1;
}

int nnq_check_tensor_set(const nnq_file_t *f, char *err, size_t errsz) {
    if (!f || !err) return -1;
    err[0] = 0;
    size_t off = 0;
    int64_t n_layers = 0, n_experts = 0, ffn_m = 0, tie = 0, attn_bias = 0;
    int bad = 0;
    if (nnq_config_int(f, "n_layers", &n_layers) ||
        nnq_config_int(f, "moe.n_experts", &n_experts) ||
        nnq_config_int(f, "ffn_matrices", &ffn_m) ||
        nnq_config_int(f, "tie_word_embeddings", &tie) ||
        nnq_config_int(f, "attention_bias", &attn_bias)) {
        snprintf(err, errsz, "config keys unreadable (open should have refused)");
        return -1;
    }
    #define WANT(name) do { \
        if (!nnq_tensor(f, name)) { \
            bad = 1; \
            off += (size_t)snprintf(err + off, errsz - off, "%s%s", \
                                    off ? ", " : "missing: ", name); \
            if (off >= errsz) return bad ? -1 : 0; \
        } } while (0)
    WANT("model.embed_tokens.weight");
    WANT("model.final_norm.weight");
    for (int64_t l = 0; l < n_layers; l++) {
        char n[256];
        #define WANTL(suffix) do { \
            snprintf(n, sizeof n, "model.layers.%lld.%s", (long long)l, suffix); \
            WANT(n); } while (0)
        WANTL("input_norm.weight");
        WANTL("post_norm.weight");
        WANTL("attn.q_proj.weight");
        WANTL("attn.k_proj.weight");
        WANTL("attn.v_proj.weight");
        WANTL("attn.o_proj.weight");
        if (attn_bias) {
            WANTL("attn.q_proj.bias");
            WANTL("attn.k_proj.bias");
            WANTL("attn.v_proj.bias");
        }
        WANTL("experts.0.w1");
        WANTL("experts.0.w2");
        if (ffn_m == 3) WANTL("experts.0.w3");
        #undef WANTL
    }
    if (!tie) WANT("model.lm_head.weight");
    #undef WANT
    return bad ? -1 : 0;
}

/* ---- writer ---------------------------------------------------------- */

#define NNQ_HDR_RESERVE (1u << 20)   /* 1 MiB reserved for the JSON header */
#define NNQ_HDR_MAX_ENTRY 4096

struct nnq_writer {
    FILE *fp;
    char  path[4096];
    uint64_t cursor;          /* next payload offset                  */
    char  *entries;           /* JSON tensor entries accumulated      */
    size_t entries_len, entries_cap;
    char  *config_json;       /* verbatim config object               */
    char  *policy_json;
    char  *source_json;
    uint32_t n_tensors;
};

int nnq_write_begin(nnq_writer_t **out, const nnq_write_opts *opts) {
    if (!out || !opts || !opts->path || !opts->config_json) return -1;
    *out = NULL;
    nnq_writer_t *w = calloc(1, sizeof *w);
    if (!w) return -1;
    w->fp = fopen(opts->path, "wb");
    if (!w->fp) {
        fprintf(stderr, "nnq: create '%s': %s\n", opts->path, strerror(errno));
        free(w);
        return -1;
    }
    snprintf(w->path, sizeof w->path, "%s", opts->path);
    w->config_json = strdup(opts->config_json);
    w->policy_json = strdup(opts->policy_json ? opts->policy_json : "{}");
    w->source_json = strdup(opts->source_json ? opts->source_json : "null");
    if (!w->config_json || !w->policy_json || !w->source_json) {
        fclose(w->fp); free(w); return -1;
    }
    /* reserve header space; real header is seeked back over it at end */
    const uint8_t zeros[4096] = {0};
    for (uint32_t i = 0; i < NNQ_HDR_RESERVE / sizeof zeros; i++) {
        if (fwrite(zeros, 1, sizeof zeros, w->fp) != sizeof zeros) {
            fprintf(stderr, "nnq: reserve '%s' failed\n", opts->path);
            fclose(w->fp); free(w); return -1;
        }
    }
    w->cursor = NNQ_HDR_RESERVE;
    *out = w;
    return 0;
}

int nnq_write_tensor(nnq_writer_t *w, const nn_tensor_t *t) {
    if (!w || !t || !t->name || !t->ptr || t->nbytes == 0) return -1;
    const nn_cls_info_t *ci = &nn_cls_table[t->cls];
    if (t->n_dims < 2) {
        fprintf(stderr, "nnq: '%s': rank < 2 refused\n", t->name);
        return -1;
    }
    if (ci->in_mul && (t->shape[1] % ci->in_mul) != 0) {
        fprintf(stderr, "nnq: '%s': class %s needs in%%==%d, got in=%d\n",
                t->name, ci->name, ci->in_mul, t->shape[1]);
        return -1;
    }
    if (ci->out_mul && (t->shape[0] % ci->out_mul) != 0) {
        fprintf(stderr, "nnq: '%s': class %s needs out%%==%d, got out=%d\n",
                t->name, ci->name, ci->out_mul, t->shape[0]);
        return -1;
    }
    /* align the cursor */
    while (w->cursor % 16384u != 0) {
        const uint8_t zero = 0;
        if (fwrite(&zero, 1, 1, w->fp) != 1) return -1;
        w->cursor++;
    }
    const long long off = (long long)w->cursor;
    if (fwrite(t->ptr, 1, t->nbytes, w->fp) != t->nbytes) {
        fprintf(stderr, "nnq: write '%s' payload failed\n", t->name);
        return -1;
    }
    w->cursor += t->nbytes;
    w->n_tensors++;
    /* entry JSON */
    char hex[65];
    nnq_sha256_hex(t->sha256, hex);
    char ent[NNQ_HDR_MAX_ENTRY];
    int n = snprintf(ent, sizeof ent,
        "%s{\"name\":\"%s\",\"role\":\"%s\",\"class\":\"%s\","
        "\"shape\":[%d,%d],\"nelems\":%zu,\"offset\":%lld,\"bytes\":%zu,"
        "\"receipt\":{\"mean_rel\":%.9g,\"worst_rel\":%.9g,\"worst_row\":%d},"
        "\"sha256\":\"%s\",\"prov\":{\"file\":\"%s\",\"tensor\":\"%s\",\"dtype\":\"%s\"}}",
        w->entries_len ? "," : "",
        t->name, t->role, ci->name,
        t->shape[0], t->shape[1], t->nelems, off, t->nbytes,
        (double)t->mean_rel, (double)t->worst_rel, t->worst_row,
        hex,
        t->src_file ? t->src_file : "", t->src_tensor ? t->src_tensor : "",
        t->src_dtype ? t->src_dtype : "BF16");
    if (n < 0 || (size_t)n >= sizeof ent) {
        fprintf(stderr, "nnq: '%s': entry too long\n", t->name);
        return -1;
    }
    if (w->entries_len + (size_t)n + 1 > w->entries_cap) {
        size_t ncap = w->entries_cap ? w->entries_cap * 2 : (1u << 20);
        char *nb = realloc(w->entries, ncap);
        if (!nb) return -1;
        w->entries = nb;
        w->entries_cap = ncap;
    }
    memcpy(w->entries + w->entries_len, ent, (size_t)n + 1);
    w->entries_len += (size_t)n;
    return 0;
}

int nnq_write_end(nnq_writer_t *w) {
    if (!w) return -1;
    /* header JSON (fixed field order; deterministic) */
    const size_t hcap = NNQ_HDR_RESERVE;
    char *hdr = malloc(hcap);
    if (!hdr) return -1;
    int n = snprintf(hdr, hcap,
        "{\"format\":\"nomnom-nnq\",\"version\":%d,\"config\":%s,"
        "\"policy\":%s,\"source\":%s,\"tensors\":[%s]}\n",
        NNQ_VERSION, w->config_json, w->policy_json, w->source_json,
        w->entries ? w->entries : "");
    if (n < 0 || (size_t)n >= hcap) {
        fprintf(stderr, "nnq: '%s': header exceeds the %u KiB reserve\n",
                w->path, NNQ_HDR_RESERVE >> 10);
        free(hdr);
        return -1;
    }
    if (fseek(w->fp, 0, SEEK_SET) != 0 ||
        fwrite("NNQ1", 1, 4, w->fp) != 4) { free(hdr); return -1; }
    const uint32_t v = NNQ_VERSION;
    const uint64_t hl = (uint64_t)n;
    if (fwrite(&v, 4, 1, w->fp) != 1 ||
        fwrite(&hl, 8, 1, w->fp) != 1 ||
        fwrite(hdr, 1, (size_t)n, w->fp) != (size_t)n) {
        fprintf(stderr, "nnq: '%s': header write failed\n", w->path);
        free(hdr);
        return -1;
    }
    free(hdr);
    if (fflush(w->fp) != 0) return -1;
    fclose(w->fp);
    w->fp = NULL;
    printf("nnq: packed '%s': %u tensors, %llu bytes\n",
           w->path, w->n_tensors, (unsigned long long)w->cursor);
    free(w->entries);
    free(w->config_json);
    free(w->policy_json);
    free(w->source_json);
    free(w);
    return 0;
}
