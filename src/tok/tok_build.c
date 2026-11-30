/* The tiktoken file is the source rather than tokenizer.json: it lists every
 * token's bytes with its rank, rank == id, so no byte-level unescaping or merge
 * table is needed. The BPE merge order follows from the ids (src/tok/tokenizer.h).
 * The added tokens and their special flags come from tokenizer_config.json, the
 * stop ids from generation_config.json. */
#include "tok/tok_build.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "format/fail.h"
#include "format/json_walk.h"
#include "format/map.h"
#include "tok/tokenizer.h"

#define MAX_IDS 4096
#define TEXT_MAX 256

typedef struct {
    uint32_t id[MAX_IDS];
    char text[MAX_IDS][TEXT_MAX];
    int n;
    uint32_t eos[64];
    int n_eos;
    /* per added token */
    unsigned seen;
    int special, flags;
} cfg_t;

static int b64_val(int c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

/* Decodes s[0, n) into out; returns the byte count or -1. */
static long b64_decode(const uint8_t *s, size_t n, uint8_t *out) {
    while (n && s[n - 1] == '=') n--;
    if (n % 4 == 1) return -1;
    long k = 0;
    uint32_t acc = 0;
    for (size_t i = 0; i < n; i++) {
        const int v = b64_val(s[i]);
        if (v < 0) return -1;
        acc = acc << 6 | (uint32_t)v;
        if (i % 4 == 3) {
            out[k++] = (uint8_t)(acc >> 16);
            out[k++] = (uint8_t)(acc >> 8);
            out[k++] = (uint8_t)acc;
            acc = 0;
        }
    }
    if (n % 4 == 2) out[k++] = (uint8_t)(acc >> 4);
    if (n % 4 == 3) {
        out[k++] = (uint8_t)(acc >> 10);
        out[k++] = (uint8_t)(acc >> 2);
    }
    return k;
}

static int jbool(jl_cursor *c, int *v) {
    jl_skip_ws(c);
    const size_t left = (size_t)(c->end - c->p);
    if (left >= 4 && memcmp(c->p, "true", 4) == 0) {
        c->p += 4;
        *v = 1;
        return 0;
    }
    if (left >= 5 && memcmp(c->p, "false", 5) == 0) {
        c->p += 5;
        *v = 0;
        return 0;
    }
    return -1;
}

static int added_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    cfg_t *g = ctx;
    int v;
    if (strcmp(key, "content") == 0) {
        g->seen |= 1;
        return jw_string(c, g->text[g->n], TEXT_MAX) ? nn_fmt_fail(err, errlen, "content is not a short string") : 0;
    }
    if (strcmp(key, "special") == 0) {
        g->seen |= 2;
        return jbool(c, &g->special) ? nn_fmt_fail(err, errlen, "special is not a boolean") : 0;
    }
    if (!strcmp(key, "lstrip") || !strcmp(key, "rstrip") || !strcmp(key, "normalized") || !strcmp(key, "single_word")) {
        if (jbool(c, &v)) return nn_fmt_fail(err, errlen, "%s is not a boolean", key);
        g->flags |= v;
        return 0;
    }
    return jl_skip_value(c) ? nn_fmt_fail(err, errlen, "malformed value for %s", key) : 0;
}

static int added_token(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    cfg_t *g = ctx;
    char *end;
    errno = 0;
    const unsigned long id = strtoul(key, &end, 10);
    if (!*key || *end || errno || id > INT32_MAX) return nn_fmt_fail(err, errlen, "added token id \"%s\"", key);
    if (g->n == MAX_IDS) return nn_fmt_fail(err, errlen, "more than %d added tokens", MAX_IDS);
    g->seen = 0;
    g->special = 0;
    g->flags = 0;
    if (jw_object(c, added_member, g, err, errlen)) return -1;
    if (g->seen != 3) return nn_fmt_fail(err, errlen, "added token %lu needs content and special", id);
    /* the runtime matches added tokens verbatim in raw text and hides them on decode */
    if (!g->special || g->flags)
        return nn_fmt_fail(err, errlen, "added token %lu is not a plain special token (unsupported)", id);
    g->id[g->n++] = (uint32_t)id;
    return 0;
}

static int config_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    if (strcmp(key, "added_tokens_decoder") == 0) return jw_object(c, added_token, ctx, err, errlen);
    return jl_skip_value(c) ? nn_fmt_fail(err, errlen, "malformed value for %s", key) : 0;
}

static int gen_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    cfg_t *g = ctx;
    if (strcmp(key, "eos_token_id") != 0)
        return jl_skip_value(c) ? nn_fmt_fail(err, errlen, "malformed value for %s", key) : 0;
    uint64_t v[64];
    int n = 0;
    if (jl_peek(c) == '[') {
        if (jw_u64_array(c, v, 64, &n)) return nn_fmt_fail(err, errlen, "eos_token_id is not an id list");
    } else if (jw_u64(c, v)) {
        return nn_fmt_fail(err, errlen, "eos_token_id is not an id");
    } else {
        n = 1;
    }
    for (int i = 0; i < n; i++) {
        if (v[i] > INT32_MAX) return nn_fmt_fail(err, errlen, "eos_token_id out of range");
        g->eos[i] = (uint32_t)v[i];
    }
    g->n_eos = n;
    return 0;
}

static int parse_json(const char *dir, const char *file, jw_member_fn fn, cfg_t *g, char *err, size_t errlen) {
    char path[4096], why[256] = "";
    snprintf(path, sizeof path, "%s/%s", dir, file);
    const uint8_t *map;
    size_t size;
    if (nn_map_file(path, &map, &size, why, sizeof why) != 0) return nn_fmt_fail(err, errlen, "%s", why);
    jl_cursor c = {(const char *)map, (const char *)map + size};
    int rc = jw_object(&c, fn, g, why, sizeof why);
    if (rc == 0 && jl_peek(&c) != -1) rc = nn_fmt_fail(why, sizeof why, "trailing bytes");
    nn_unmap_file(map, size);
    return rc ? nn_fmt_fail(err, errlen, "%s: %s", path, why) : 0;
}

/* "<base64> <rank>" per line; ranks must be exactly 0..n-1 in any order. */
static int parse_tiktoken(const char *path,
                          const uint8_t *m,
                          size_t size,
                          uint8_t **arena,
                          uint32_t **offsets,
                          uint32_t *n_tokens,
                          char *err,
                          size_t errlen) {
    uint32_t lines = 0;
    for (size_t i = 0; i < size; i++) lines += m[i] == '\n';
    if (size && m[size - 1] != '\n') lines++;
    uint32_t *len = calloc(lines + 1, sizeof *len);
    uint64_t *at = calloc(lines + 1, sizeof *at);
    uint8_t *raw = malloc(size + 1);
    uint32_t *off = calloc(lines + 1, sizeof *off);
    uint8_t *ar = malloc(size + 1);
    int rc = -1;
    if (!len || !at || !raw || !off || !ar) {
        rc = nn_fmt_fail(err, errlen, "out of memory");
        goto done;
    }
    memset(len, 0xFF, (lines + 1) * sizeof *len);
    size_t p = 0, used = 0;
    for (uint32_t ln = 1; p < size; ln++) {
        size_t e = p;
        while (e < size && m[e] != '\n') e++;
        size_t sp = p;
        while (sp < e && m[sp] != ' ') sp++;
        char num[16];
        const size_t nl = e - sp - (sp < e);
        if (sp == e || nl == 0 || nl >= sizeof num) {
            rc = nn_fmt_fail(err, errlen, "%s:%u: expected \"<base64> <rank>\"", path, ln);
            goto done;
        }
        memcpy(num, m + sp + 1, nl);
        num[nl] = 0;
        char *end;
        const unsigned long rank = strtoul(num, &end, 10);
        const long k = b64_decode(m + p, sp - p, raw + used);
        if (*end || rank >= lines || k <= 0 || len[rank] != UINT32_MAX) {
            rc = nn_fmt_fail(err, errlen, "%s:%u: bad token, rank or duplicate rank", path, ln);
            goto done;
        }
        len[rank] = (uint32_t)k;
        at[rank] = used;
        used += (size_t)k;
        p = e + 1;
    }
    uint32_t pos = 0;
    for (uint32_t r = 0; r < lines; r++) {
        if (len[r] == UINT32_MAX) {
            rc = nn_fmt_fail(err, errlen, "%s: rank %u is missing", path, r);
            goto done;
        }
        off[r] = pos;
        memcpy(ar + pos, raw + at[r], len[r]);
        pos += len[r];
    }
    off[lines] = pos;
    *arena = ar;
    *offsets = off;
    *n_tokens = lines;
    ar = NULL;
    off = NULL;
    rc = 0;
done:
    free(len);
    free(at);
    free(raw);
    free(off);
    free(ar);
    return rc;
}

static int by_id(const void *a, const void *b) {
    const uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return x < y ? -1 : x > y;
}

int nn_tok_build(const char *dir, uint8_t **blob, size_t *blob_len, char *err, size_t errlen) {
    char path[4096], why[256] = "";
    snprintf(path, sizeof path, "%s/tiktoken/tokenizer.model", dir);
    struct stat st;
    if (stat(path, &st) != 0) return errno == ENOENT ? 0 : nn_fmt_fail(err, errlen, "%s: %s", path, strerror(errno));
    cfg_t *g = calloc(1, sizeof *g);
    const uint8_t *map = NULL;
    size_t size = 0;
    uint8_t *arena = NULL;
    uint32_t *offsets = NULL, n_tokens = 0;
    nn_tok_t *t = NULL;
    int rc = -1;
    if (!g) return nn_fmt_fail(err, errlen, "out of memory");
    if (parse_json(dir, "tokenizer_config.json", config_member, g, err, errlen) ||
        parse_json(dir, "generation_config.json", gen_member, g, err, errlen))
        goto done;
    if (g->n_eos == 0) {
        nn_fmt_fail(err, errlen, "%s/generation_config.json has no eos_token_id", dir);
        goto done;
    }
    if (nn_map_file(path, &map, &size, why, sizeof why) != 0) {
        nn_fmt_fail(err, errlen, "%s", why);
        goto done;
    }
    if (parse_tiktoken(path, map, size, &arena, &offsets, &n_tokens, err, errlen)) goto done;
    for (int i = 0; i < g->n; i++) {
        const uint32_t id = g->id[i];
        const size_t n = strlen(g->text[i]);
        if (id >= n_tokens || offsets[id + 1] - offsets[id] != n || memcmp(arena + offsets[id], g->text[i], n) != 0) {
            nn_fmt_fail(err, errlen, "%s: added token %u \"%s\" does not match the tiktoken file", path, id,
                        g->text[i]);
            goto done;
        }
    }
    qsort(g->id, (size_t)g->n, sizeof g->id[0], by_id);
    if (nn_tok_blob_write(arena, offsets, n_tokens, g->id, (uint32_t)g->n, g->eos, (uint32_t)g->n_eos, blob,
                          blob_len)) {
        nn_fmt_fail(err, errlen, "out of memory");
        goto done;
    }
    if (!(t = nn_tok_open(*blob, *blob_len, err, errlen))) {
        free(*blob);
        *blob = NULL;
        goto done;
    }
    rc = 1;
done:
    nn_tok_close(t);
    if (map) nn_unmap_file(map, size);
    free(arena);
    free(offsets);
    free(g);
    return rc;
}
