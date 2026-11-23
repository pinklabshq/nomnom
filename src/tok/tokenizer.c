#include "tok/tokenizer.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EMPTY UINT32_MAX

struct nn_tok {
    const uint8_t *offsets, *special, *eos, *arena;
    uint32_t n_tokens, n_special, n_eos;
    uint32_t *slots; /* open-addressing table of regular token ids keyed by their bytes */
    uint64_t mask;
    uint32_t byte_id[256];
    uint32_t *spec_by_len;  /* special ids, longest first */
    uint8_t spec_first[32]; /* bitmap of the first bytes of special tokens */
    uint8_t *is_special;    /* n_tokens flags */
};

static void fail(char *err, size_t errsz, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void fail(char *err, size_t errsz, const char *fmt, ...) {
    if (!err || !errsz) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errsz, fmt, ap);
    va_end(ap);
}

static uint32_t le32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static void put32(uint8_t *p, uint32_t v) {
    for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i));
}

static uint64_t hash_bytes(const uint8_t *p, size_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ (n * 0xFF51AFD7ED558CCDull);
    while (n >= 8) {
        uint64_t v;
        memcpy(&v, p, 8);
        h = (h ^ v) * 0xC4CEB9FE1A85EC53ull;
        h ^= h >> 29;
        p += 8;
        n -= 8;
    }
    uint64_t v = 0;
    for (size_t i = 0; i < n; i++) v |= (uint64_t)p[i] << (8 * i);
    h = (h ^ v) * 0xC4CEB9FE1A85EC53ull;
    return h ^ h >> 32;
}

static const uint8_t *tok_bytes(const nn_tok_t *t, uint32_t id, size_t *len) {
    const uint32_t a = le32(t->offsets + 4 * (size_t)id), b = le32(t->offsets + 4 * (size_t)id + 4);
    *len = b - a;
    return t->arena + a;
}

static uint32_t lookup(const nn_tok_t *t, const uint8_t *p, size_t n) {
    for (uint64_t i = hash_bytes(p, n) & t->mask;; i = (i + 1) & t->mask) {
        const uint32_t id = t->slots[i];
        if (id == EMPTY) return EMPTY;
        size_t len;
        const uint8_t *b = tok_bytes(t, id, &len);
        if (len == n && memcmp(b, p, n) == 0) return id;
    }
}

int nn_tok_blob_write(const uint8_t *arena,
                      const uint32_t *offsets,
                      uint32_t n_tokens,
                      const uint32_t *special,
                      uint32_t n_special,
                      const uint32_t *eos,
                      uint32_t n_eos,
                      uint8_t **out,
                      size_t *out_len) {
    const uint32_t arena_len = offsets[n_tokens];
    const size_t n = NN_TOK_HEADER + 4 * ((size_t)n_tokens + 1 + n_special + n_eos) + arena_len;
    uint8_t *b = malloc(n), *p = b;
    if (!b) return -1;
    memcpy(p, NN_TOK_MAGIC, 4);
    const uint32_t hdr[] = {NN_TOK_VERSION, n_tokens, n_special, n_eos, arena_len};
    for (int i = 0; i < 5; i++) put32(p + 4 + 4 * i, hdr[i]);
    p += NN_TOK_HEADER;
    for (uint32_t i = 0; i <= n_tokens; i++, p += 4) put32(p, offsets[i]);
    for (uint32_t i = 0; i < n_special; i++, p += 4) put32(p, special[i]);
    for (uint32_t i = 0; i < n_eos; i++, p += 4) put32(p, eos[i]);
    memcpy(p, arena, arena_len);
    *out = b;
    *out_len = n;
    return 0;
}

static int index_tokens(nn_tok_t *t, char *err, size_t errsz) {
    uint64_t cap = 1;
    while (cap < 2 * (uint64_t)t->n_tokens) cap <<= 1;
    t->mask = cap - 1;
    t->slots = malloc(cap * sizeof *t->slots);
    t->is_special = calloc(t->n_tokens, 1);
    t->spec_by_len = malloc(((size_t)t->n_special + 1) * sizeof *t->spec_by_len);
    if (!t->slots || !t->is_special || !t->spec_by_len) {
        fail(err, errsz, "tokenizer: out of memory");
        return -1;
    }
    memset(t->slots, 0xFF, cap * sizeof *t->slots);
    for (uint32_t i = 0; i < t->n_special; i++) {
        const uint32_t id = le32(t->special + 4 * (size_t)i);
        size_t len;
        const uint8_t *b = tok_bytes(t, id, &len);
        t->is_special[id] = 1;
        t->spec_by_len[i] = id;
        t->spec_first[b[0] >> 3] |= (uint8_t)(1u << (b[0] & 7));
    }
    for (uint32_t i = 1; i < t->n_special; i++) {
        const uint32_t id = t->spec_by_len[i];
        size_t len, l2;
        tok_bytes(t, id, &len);
        uint32_t k = i;
        for (; k && (tok_bytes(t, t->spec_by_len[k - 1], &l2), l2 < len); k--)
            t->spec_by_len[k] = t->spec_by_len[k - 1];
        t->spec_by_len[k] = id;
    }
    for (int i = 0; i < 256; i++) t->byte_id[i] = EMPTY;
    for (uint32_t id = 0; id < t->n_tokens; id++) {
        if (t->is_special[id]) continue;
        size_t len;
        const uint8_t *b = tok_bytes(t, id, &len);
        if (len == 0) {
            fail(err, errsz, "tokenizer: token %u is empty", id);
            return -1;
        }
        uint64_t i = hash_bytes(b, len) & t->mask;
        for (; t->slots[i] != EMPTY; i = (i + 1) & t->mask) {
            size_t l2;
            const uint8_t *b2 = tok_bytes(t, t->slots[i], &l2);
            if (l2 == len && memcmp(b2, b, len) == 0) {
                fail(err, errsz, "tokenizer: tokens %u and %u have the same bytes", t->slots[i], id);
                return -1;
            }
        }
        t->slots[i] = id;
        if (len == 1) t->byte_id[b[0]] = id;
    }
    for (int i = 0; i < 256; i++)
        if (t->byte_id[i] == EMPTY) {
            fail(err, errsz, "tokenizer: byte 0x%02x has no token", i);
            return -1;
        }
    return 0;
}

nn_tok_t *nn_tok_open(const void *blob, size_t len, char *err, size_t errsz) {
    const uint8_t *b = blob;
    if (!b || len < NN_TOK_HEADER || memcmp(b, NN_TOK_MAGIC, 4) != 0) {
        fail(err, errsz, "tokenizer: bad magic or blob shorter than its header");
        return NULL;
    }
    if (le32(b + 4) != NN_TOK_VERSION) {
        fail(err, errsz, "tokenizer: version %u, expected %u", le32(b + 4), NN_TOK_VERSION);
        return NULL;
    }
    const uint32_t n_tokens = le32(b + 8), n_special = le32(b + 12), n_eos = le32(b + 16), arena_len = le32(b + 20);
    const uint64_t want = NN_TOK_HEADER + 4 * ((uint64_t)n_tokens + 1 + n_special + n_eos) + arena_len;
    if (want != len) {
        fail(err, errsz, "tokenizer: blob is %zu bytes, its counts need %llu", len, (unsigned long long)want);
        return NULL;
    }
    if (n_tokens < 256 || n_special > n_tokens || n_tokens > INT32_MAX) {
        fail(err, errsz, "tokenizer: %u tokens with %u special", n_tokens, n_special);
        return NULL;
    }
    nn_tok_t *t = calloc(1, sizeof *t);
    if (!t) {
        fail(err, errsz, "tokenizer: out of memory");
        return NULL;
    }
    t->n_tokens = n_tokens;
    t->n_special = n_special;
    t->n_eos = n_eos;
    t->offsets = b + NN_TOK_HEADER;
    t->special = t->offsets + 4 * ((size_t)n_tokens + 1);
    t->eos = t->special + 4 * (size_t)n_special;
    t->arena = t->eos + 4 * (size_t)n_eos;
    const char *bad = NULL;
    uint32_t at = 0;
    if (le32(t->offsets) != 0 || le32(t->offsets + 4 * (size_t)n_tokens) != arena_len)
        bad = "offsets do not span the arena";
    for (uint32_t i = 0; !bad && i < n_tokens; i++)
        if (le32(t->offsets + 4 * (size_t)i) > le32(t->offsets + 4 * (size_t)i + 4)) bad = "offsets decrease", at = i;
    for (uint32_t i = 0; !bad && i < n_special; i++) {
        const uint32_t id = le32(t->special + 4 * (size_t)i);
        if (id >= n_tokens || (i && id <= le32(t->special + 4 * (size_t)i - 4)))
            bad = "special ids out of range or order";
        else if (le32(t->offsets + 4 * (size_t)id) == le32(t->offsets + 4 * (size_t)id + 4))
            bad = "empty special token";
        at = i;
    }
    for (uint32_t i = 0; !bad && i < n_eos; i++)
        if (le32(t->eos + 4 * (size_t)i) >= n_tokens) bad = "eos id out of range", at = i;
    if (bad) {
        fail(err, errsz, "tokenizer: %s (entry %u)", bad, at);
        nn_tok_close(t);
        return NULL;
    }
    if (index_tokens(t, err, errsz) != 0) {
        nn_tok_close(t);
        return NULL;
    }
    return t;
}

void nn_tok_close(nn_tok_t *t) {
    if (!t) return;
    free(t->slots);
    free(t->is_special);
    free(t->spec_by_len);
    free(t);
}

int32_t nn_tok_n_vocab(const nn_tok_t *t) { return (int32_t)t->n_tokens; }

int nn_tok_is_special(const nn_tok_t *t, int32_t id) {
    return id >= 0 && (uint32_t)id < t->n_tokens && t->is_special[id];
}

int nn_tok_is_eos(const nn_tok_t *t, int32_t id) {
    for (uint32_t i = 0; i < t->n_eos; i++)
        if ((int64_t)le32(t->eos + 4 * (size_t)i) == id) return 1;
    return 0;
}

static const char *piece(const nn_tok_t *t, int32_t id, size_t *len) {
    if (id < 0 || (uint32_t)id >= t->n_tokens) return NULL;
    return (const char *)tok_bytes(t, (uint32_t)id, len);
}

typedef struct {
    uint64_t key; /* id of the merged token << 32 | id of its left part */
    uint32_t pos;
} cand_t;

typedef struct {
    int32_t *ids;
    size_t n, cap;
    uint32_t *end, *next, *prev, *id; /* indexed by the byte offset where a symbol starts */
    uint64_t *key;
    cand_t *heap;
    size_t nheap, scap;
    int oom;
} enc_t;

static void emit(enc_t *e, uint32_t id) {
    if (e->n == e->cap) {
        const size_t cap = e->cap ? e->cap * 2 : 256;
        int32_t *p = realloc(e->ids, cap * sizeof *p);
        if (!p) {
            e->oom = 1;
            return;
        }
        e->ids = p;
        e->cap = cap;
    }
    e->ids[e->n++] = (int32_t)id;
}

/* A piece of n bytes starts with n symbols; each merge pushes at most two
 * candidates, so the heap never holds more than 3n. Contents are not kept. */
static int reserve(enc_t *e, size_t n) {
    if (n <= e->scap) return 0;
    size_t cap = e->scap ? e->scap : 64;
    while (cap < n) cap *= 2;
    free(e->end);
    free(e->key);
    free(e->heap);
    e->end = malloc(4 * cap * sizeof *e->end);
    e->key = malloc(cap * sizeof *e->key);
    e->heap = malloc(3 * cap * sizeof *e->heap);
    e->scap = e->end && e->key && e->heap ? cap : 0;
    if (!e->scap) return -1;
    e->next = e->end + cap;
    e->prev = e->next + cap;
    e->id = e->prev + cap;
    return 0;
}

static int cand_less(cand_t a, cand_t b) { return a.key < b.key || (a.key == b.key && a.pos < b.pos); }

static void heap_push(enc_t *e, cand_t c) {
    size_t i = e->nheap++;
    while (i && cand_less(c, e->heap[(i - 1) / 2])) {
        e->heap[i] = e->heap[(i - 1) / 2];
        i = (i - 1) / 2;
    }
    e->heap[i] = c;
}

static cand_t heap_pop(enc_t *e) {
    const cand_t top = e->heap[0], last = e->heap[--e->nheap];
    size_t i = 0;
    for (;;) {
        size_t c = 2 * i + 1;
        if (c >= e->nheap) break;
        if (c + 1 < e->nheap && cand_less(e->heap[c + 1], e->heap[c])) c++;
        if (!cand_less(e->heap[c], last)) break;
        e->heap[i] = e->heap[c];
        i = c;
    }
    if (e->nheap) e->heap[i] = last;
    return top;
}

/* The candidate merge of the symbol at i with its right neighbour. */
static void pair(const nn_tok_t *t, enc_t *e, const uint8_t *s, uint32_t i) {
    e->key[i] = UINT64_MAX;
    const uint32_t j = e->next[i];
    if (j == EMPTY) return;
    const uint32_t m = lookup(t, s + i, e->end[j] - i);
    if (m == EMPTY) return;
    e->key[i] = (uint64_t)m << 32 | e->id[i];
    heap_push(e, (cand_t){e->key[i], i});
}

static void bpe(const nn_tok_t *t, enc_t *e, const uint8_t *s, size_t n) {
    const uint32_t whole = lookup(t, s, n);
    if (whole != EMPTY) {
        emit(e, whole);
        return;
    }
    if (reserve(e, n) != 0) {
        e->oom = 1;
        return;
    }
    for (uint32_t i = 0; i < n; i++) {
        e->end[i] = i + 1;
        e->next[i] = i + 1 < n ? i + 1 : EMPTY;
        e->prev[i] = i ? i - 1 : EMPTY;
        e->id[i] = t->byte_id[s[i]];
    }
    e->nheap = 0;
    for (uint32_t i = 0; i < n; i++) pair(t, e, s, i);
    while (e->nheap) {
        const cand_t c = heap_pop(e);
        const uint32_t i = c.pos;
        if (e->key[i] != c.key) continue;
        const uint32_t j = e->next[i];
        e->id[i] = (uint32_t)(c.key >> 32);
        e->end[i] = e->end[j];
        e->next[i] = e->next[j];
        if (e->next[j] != EMPTY) e->prev[e->next[j]] = i;
        e->key[j] = UINT64_MAX;
        pair(t, e, s, i);
        if (e->prev[i] != EMPTY) pair(t, e, s, e->prev[i]);
    }
    for (uint32_t i = 0; i != EMPTY; i = e->next[i]) emit(e, e->id[i]);
}

static void encode_plain(const nn_tok_t *t, enc_t *e, const uint8_t *s, size_t len) {
    for (size_t p = 0; p < len && !e->oom;) {
        const size_t q = nn_pretok_next(s, len, p);
        bpe(t, e, s + p, q - p);
        p = q;
    }
}

/* Length of the longest special token at s[p], or 0. */
static size_t special_at(const nn_tok_t *t, const uint8_t *s, size_t len, size_t p, uint32_t *id) {
    if (!(t->spec_first[s[p] >> 3] >> (s[p] & 7) & 1)) return 0;
    for (uint32_t i = 0; i < t->n_special; i++) {
        size_t n;
        const uint8_t *b = tok_bytes(t, t->spec_by_len[i], &n);
        if (n <= len - p && memcmp(s + p, b, n) == 0) {
            *id = t->spec_by_len[i];
            return n;
        }
    }
    return 0;
}

static size_t utf8_valid_prefix(const uint8_t *s, size_t len) {
    size_t i = 0;
    while (i < len) {
        const uint8_t c = s[i];
        if (c < 0x80) {
            i++;
            continue;
        }
        size_t n;
        uint32_t lo = 0x80, hi = 0xBF;
        if (c >= 0xC2 && c <= 0xDF) n = 2;
        else if (c >= 0xE0 && c <= 0xEF) {
            n = 3;
            if (c == 0xE0) lo = 0xA0;
            if (c == 0xED) hi = 0x9F;
        } else if (c >= 0xF0 && c <= 0xF4) {
            n = 4;
            if (c == 0xF0) lo = 0x90;
            if (c == 0xF4) hi = 0x8F;
        } else return i;
        if (len - i < n || s[i + 1] < lo || s[i + 1] > hi) return i;
        for (size_t k = 2; k < n; k++)
            if ((s[i + k] & 0xC0) != 0x80) return i;
        i += n;
    }
    return i;
}

int nn_tok_encode(const nn_tok_t *t, const char *text, size_t len, int32_t **ids, size_t *n, char *err, size_t errsz) {
    const uint8_t *s = (const uint8_t *)text;
    if (len >= UINT32_MAX) {
        fail(err, errsz, "tokenizer: text of %zu bytes exceeds the limit", len);
        return -1;
    }
    const size_t bad = utf8_valid_prefix(s, len);
    if (bad != len) {
        fail(err, errsz, "tokenizer: invalid UTF-8 at byte %zu", bad);
        return -1;
    }
    enc_t e = {.cap = len / 4 + 16};
    e.ids = malloc(e.cap * sizeof *e.ids);
    e.oom = !e.ids;
    size_t seg = 0;
    for (size_t p = 0; p < len && !e.oom;) {
        uint32_t id;
        const size_t k = special_at(t, s, len, p, &id);
        if (!k) {
            p++;
            continue;
        }
        encode_plain(t, &e, s + seg, p - seg);
        emit(&e, id);
        p += k;
        seg = p;
    }
    if (!e.oom) encode_plain(t, &e, s + seg, len - seg);
    free(e.end);
    free(e.key);
    free(e.heap);
    if (e.oom) {
        free(e.ids);
        fail(err, errsz, "tokenizer: out of memory");
        return NN_TOK_ENOMEM;
    }
    *ids = e.ids;
    *n = e.n;
    return 0;
}

int nn_tok_decode(
    const nn_tok_t *t, const int32_t *ids, size_t n, char **out, size_t *out_len, char *err, size_t errsz) {
    size_t total = 0, len;
    for (size_t i = 0; i < n; i++) {
        if (!piece(t, ids[i], &len)) {
            fail(err, errsz, "tokenizer: id %d at %zu is out of range", ids[i], i);
            return -1;
        }
        total += len;
    }
    char *b = malloc(total + 1);
    if (!b) {
        fail(err, errsz, "tokenizer: out of memory");
        return NN_TOK_ENOMEM;
    }
    total = 0;
    for (size_t i = 0; i < n; i++) {
        const char *p = piece(t, ids[i], &len);
        memcpy(b + total, p, len);
        total += len;
    }
    b[total] = 0;
    *out = b;
    *out_len = total;
    return 0;
}

struct nn_detok {
    const nn_tok_t *t;
    int render_special;
    char *buf;
    size_t n, cap, emitted; /* buf[0, emitted) was returned by the previous call */
};

nn_detok_t *nn_detok_new(const nn_tok_t *t) {
    nn_detok_t *d = calloc(1, sizeof *d);
    if (d) d->t = t;
    return d;
}

void nn_detok_set_render_special(nn_detok_t *d, int on) { d->render_special = on; }

void nn_detok_free(nn_detok_t *d) {
    if (!d) return;
    free(d->buf);
    free(d);
}

/* Bytes at the end of buf that start a UTF-8 sequence still missing continuation bytes. */
static size_t incomplete_tail(const uint8_t *b, size_t n) {
    for (size_t k = 1; k <= 3 && k <= n; k++) {
        const uint8_t c = b[n - k];
        if ((c & 0xC0) == 0x80) continue;
        const size_t need = c >= 0xF0 && c <= 0xF4 ? 4 : c >= 0xE0 && c < 0xF0 ? 3 : c >= 0xC2 && c < 0xE0 ? 2 : 1;
        return need > k ? k : 0;
    }
    return 0;
}

static void detok_emit(nn_detok_t *d, size_t keep, const char **text, size_t *len) {
    const size_t n = d->n - keep;
    *text = NULL;
    *len = n;
    if (!n) return;
    /* buf holds the returned bytes, a NUL, then the withheld tail after it */
    memmove(d->buf + n + 1, d->buf + n, keep);
    d->buf[n] = 0;
    d->emitted = n + 1;
    d->n = n + 1 + keep;
    *text = d->buf;
}

static int detok_append(nn_detok_t *d, const char *p, size_t len) {
    if (d->emitted) {
        memmove(d->buf, d->buf + d->emitted, d->n - d->emitted);
        d->n -= d->emitted;
        d->emitted = 0;
    }
    if (d->n + len + 2 > d->cap) {
        size_t cap = d->cap ? d->cap : 64;
        while (cap < d->n + len + 2) cap *= 2;
        char *nb = realloc(d->buf, cap);
        if (!nb) return -1;
        d->buf = nb;
        d->cap = cap;
    }
    memcpy(d->buf + d->n, p, len);
    d->n += len;
    return 0;
}

int nn_detok_push(nn_detok_t *d, int32_t id, const char **text, size_t *len) {
    size_t n;
    const char *p = piece(d->t, id, &n);
    *text = NULL;
    *len = 0;
    if (!p || (nn_tok_is_special(d->t, id) && !d->render_special)) {
        p = "";
        n = 0;
    }
    if (detok_append(d, p, n) != 0) return NN_TOK_ENOMEM;
    detok_emit(d, incomplete_tail((const uint8_t *)d->buf, d->n), text, len);
    return 0;
}

int nn_detok_flush(nn_detok_t *d, const char **text, size_t *len) {
    *text = NULL;
    *len = 0;
    if (detok_append(d, "", 0) != 0) return NN_TOK_ENOMEM;
    detok_emit(d, 0, text, len);
    return 0;
}
