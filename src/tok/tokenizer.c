/* tok - byte-level BPE tokenizer. See tokenizer.h. */
#include "tokenizer.h"
#include "unicode_tables.h"

#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#define TOK1_MAGIC 0x314b4f54u   /* 'TOK1' little-endian */

/* ---- error helper ------------------------------------------------------ */

static void terr(char *err, size_t errsz, const char *fmt, ...) {
    if (!err || !errsz) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errsz, fmt, ap);
    va_end(ap);
}

/* ---- binary16 / byte-unicode tables ------------------------------------- */

/* GPT-2 byte <-> printable-unicode mapping */
static unsigned int byte_to_cp[256];
static int          cp_to_byte[0x300];   /* mapped cps live in 0x21..0xFF, 0x100..0x143 */

static void build_byte_tables(void) {
    static int built = 0;
    if (built) return;
    built = 1;
    int n = 0;
    for (int b = 0; b < 256; b++) {
        unsigned int cp;
        if ((b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)) {
            cp = (unsigned int)b;
        } else {
            cp = 256u + (unsigned int)n;
            n++;
        }
        byte_to_cp[b] = cp;
        if (cp < 0x300) cp_to_byte[cp] = b + 1;   /* +1: 0 means unmapped */
    }
}

/* utf8-encode cp into out (1-4 bytes), returns count */
static int utf8_enc(unsigned int cp, unsigned char *out) {
    if (cp < 0x80) { out[0] = (unsigned char)cp; return 1; }
    if (cp < 0x800) { out[0] = 0xC0 | (cp >> 6); out[1] = 0x80 | (cp & 63); return 2; }
    if (cp < 0x10000) { out[0] = 0xE0 | (cp >> 12); out[1] = 0x80 | ((cp >> 6) & 63); out[2] = 0x80 | (cp & 63); return 3; }
    out[0] = 0xF0 | (cp >> 18); out[1] = 0x80 | ((cp >> 12) & 63); out[2] = 0x80 | ((cp >> 6) & 63); out[3] = 0x80 | (cp & 63); return 4;
}

/* utf8-decode one cp; returns byte count (0 on invalid), *cp set */
static int utf8_dec(const unsigned char *p, size_t maxlen, unsigned int *cp) {
    if (maxlen == 0) return 0;
    unsigned char c = p[0];
    if (c < 0x80) { *cp = c; return 1; }
    int n; unsigned int v;
    if ((c & 0xE0) == 0xC0) { n = 2; v = c & 0x1Fu; }
    else if ((c & 0xF0) == 0xE0) { n = 3; v = c & 0x0Fu; }
    else if ((c & 0xF8) == 0xF0) { n = 4; v = c & 0x07u; }
    else return 0;
    if ((size_t)n > maxlen) return 0;
    for (int i = 1; i < n; i++) {
        if ((p[i] & 0xC0) != 0x80) return 0;
        v = (v << 6) | (p[i] & 63);
    }
    *cp = v;
    return n;
}

/* ---- unicode category lookup -------------------------------------------- */

static int ut_lookup(const nn_ut_range_t *tab, int n, unsigned int cp) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (cp < tab[mid].lo) hi = mid - 1;
        else if (cp > tab[mid].hi) lo = mid + 1;
        else return 1;
    }
    return 0;
}

static int is_letter(unsigned int cp) { return ut_lookup(nn_ut_L, NN_UT_L_RANGES, cp); }
static int is_number(unsigned int cp) { return ut_lookup(nn_ut_N, NN_UT_N_RANGES, cp); }
static int is_ws(unsigned int cp)     { return ut_lookup(nn_ut_WS, NN_UT_WS_RANGES, cp); }

/* ---- tokenizer struct + blob load --------------------------------------- */

struct nn_tok {
    const unsigned char *blob; size_t blob_len;
    int64_t n_vocab;
    int64_t n_ids;
    const char **vocab;                    /* id-ordered strings (arena) */
    int64_t n_merges;
    const uint32_t *merge_l, *merge_r;     /* blob pointers */
    int32_t *merge_mid;                    /* merged token id per rank */
    uint32_t *rslots;                      /* (l,r) -> rank+1 */
    size_t rmask;
    int64_t n_added;
    const uint32_t *added_ids, *added_special, *added_off, *added_len;
    int32_t bos_id;
    int32_t eos_ids[8];
    int n_eos;
    uint32_t pre_tokenizer, byte_level, chat_template;
    const char *blob_arena;
    int32_t byte_token_id[256];
};

/* token string -> id hash (open addressing over the id space) */
struct idhash { uint32_t mask; uint32_t *slot; const char **str; const nn_tok_t *tok; };
static struct idhash idh;

static uint64_t str_hash(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= (unsigned char)s[i]; h *= 1099511628211ull; }
    return h;
}

static void idh_put(nn_tok_t *t, const char *s, size_t n, int32_t id) {
    (void)t;
    uint32_t h = (uint32_t)(str_hash(s, n) & idh.mask);
    for (uint32_t p = 0; p <= idh.mask; p++) {
        uint32_t *sl = &idh.slot[(h + p) & idh.mask];
        if (*sl == 0) { *sl = (uint32_t)id + 1; idh.str[id] = s; return; }
    }
}

static int32_t idh_get(const nn_tok_t *t, const char *s, size_t n) {
    (void)t;
    uint32_t h = (uint32_t)(str_hash(s, n) & idh.mask);
    for (uint32_t p = 0; p <= idh.mask; p++) {
        uint32_t v = idh.slot[(h + p) & idh.mask];
        if (v == 0) return -1;
        const char *cand = idh.str[v - 1];
        if (strlen(cand) == n && memcmp(cand, s, n) == 0) return (int32_t)v - 1;
    }
    return -1;
}

static uint64_t pair_hash(uint32_t l, uint32_t r) {
    uint64_t x = ((uint64_t)l << 32) | r;
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return x;
}

static uint32_t pair_rank(const nn_tok_t *t, uint32_t l, uint32_t r) {
    uint32_t h = (uint32_t)(pair_hash(l, r) & t->rmask);
    for (uint32_t p = 0; p <= t->rmask; p++) {
        uint32_t v = t->rslots[(h + p) & t->rmask];
        if (v == 0) return 0xFFFFFFFFu;
        if (t->merge_l[v - 1] == l && t->merge_r[v - 1] == r) return v - 1;
    }
    return 0xFFFFFFFFu;
}

int nn_tok_load(nn_tok_t **out, const void *blob, size_t len, char *err, size_t errsz) {
    *out = NULL;
    build_byte_tables();
    const unsigned char *b = blob;
    if (len < 64) { terr(err, errsz, "tokenizer blob too small"); return -1; }
    uint32_t magic, version, kind, pre_tok, byte_level, chat_tmpl;
    memcpy(&magic, b, 4); memcpy(&version, b + 4, 4); memcpy(&kind, b + 8, 4);
    memcpy(&pre_tok, b + 12, 4); memcpy(&byte_level, b + 16, 4); memcpy(&chat_tmpl, b + 20, 4);
    if (magic != TOK1_MAGIC) { terr(err, errsz, "tokenizer blob: bad magic"); return -1; }
    if (version != 1) { terr(err, errsz, "tokenizer blob: version %u != 1", version); return -1; }
    (void)kind;

    nn_tok_t *t = calloc(1, sizeof *t);
    if (!t) { terr(err, errsz, "out of memory"); return -1; }
    t->blob = b; t->blob_len = len;
    t->pre_tokenizer = pre_tok;
    t->byte_level = byte_level;
    t->chat_template = chat_tmpl;

    size_t o = 24;
    int32_t bos; memcpy(&bos, b + o, 4); o += 4;
    t->bos_id = bos;
    uint32_t n_eos; memcpy(&n_eos, b + o, 4); o += 4;
    t->n_eos = (int)n_eos > 8 ? 8 : (int)n_eos;
    for (int i = 0; i < t->n_eos; i++) { int32_t e; memcpy(&e, b + o, 4); o += 4; t->eos_ids[i] = e; }

    uint32_t n_vocab, n_merges, n_added, tmpl_len;
    memcpy(&n_vocab, b + o, 4); o += 4;
    memcpy(&n_merges, b + o, 4); o += 4;
    memcpy(&n_added, b + o, 4); o += 4;
    memcpy(&tmpl_len, b + o, 4); o += 4;
    t->n_vocab = n_vocab;
    t->n_merges = n_merges;
    t->n_added = n_added;

    t->merge_l = (const uint32_t *)(b + o); o += (size_t)n_merges * 8;
    t->merge_r = t->merge_l + n_merges;
    t->added_ids = (const uint32_t *)(b + o); o += (size_t)n_added * 16;
    t->added_special = t->added_ids + n_added;
    t->added_off = t->added_special + n_added;
    t->added_len = t->added_off + n_added;

    uint32_t arena_len; memcpy(&arena_len, b + o, 4); o += 4;
    t->blob_arena = (const char *)(b + o + tmpl_len);
    if (o + (size_t)tmpl_len + (size_t)arena_len > len) { terr(err, errsz, "tokenizer blob: truncated"); free(t); return -1; }

    /* vocab strings + token->id hash */
    size_t hbits = 18;
    while ((size_t)(1ull << hbits) < (size_t)n_vocab * 2) hbits++;
    idh.mask = (size_t)(1ull << hbits) - 1;
    idh.slot = calloc(idh.mask + 1, 4);
    idh.str = calloc((size_t)n_vocab + (size_t)n_added + 8, sizeof(char *));
    idh.tok = t;
    t->vocab = malloc((size_t)n_vocab * sizeof(char *));
    const char *ap = t->blob_arena;
    for (uint32_t i = 0; i < n_vocab; i++) {
        t->vocab[i] = ap;
        size_t slen = strlen(ap);
        if ((size_t)(ap - t->blob_arena) + slen + 1 > arena_len) { terr(err, errsz, "tokenizer blob: arena overrun"); return -1; }
        idh_put(t, ap, slen, (int32_t)i);
        ap += slen + 1;
    }

    /* merges: rank lookup + merged id */
    t->rmask = (size_t)(1ull << 19) - 1;
    t->rslots = calloc(t->rmask + 1, 4);
    t->merge_mid = malloc((size_t)n_merges * sizeof(int32_t));
    for (uint32_t i = 0; i < n_merges; i++) {
        uint32_t l = t->merge_l[i], r = t->merge_r[i];
        if (l >= n_vocab || r >= n_vocab) { terr(err, errsz, "tokenizer blob: merge id out of range"); return -1; }
        uint32_t h = (uint32_t)(pair_hash(l, r) & t->rmask);
        uint32_t p = 0;
        while (t->rslots[(h + p) & t->rmask] != 0) p++;
        t->rslots[(h + p) & t->rmask] = i + 1;
        char buf[1024];
        snprintf(buf, sizeof buf, "%s%s", t->vocab[l], t->vocab[r]);
        t->merge_mid[i] = idh_get(t, buf, strlen(buf));
        if (t->merge_mid[i] < 0) { terr(err, errsz, "tokenizer blob: merged token missing from vocab (rank %u: %s + %s)", i, t->vocab[l], t->vocab[r]); return -1; }
    }

    /* added tokens: register by content and extend the id->string table */
    int64_t max_aid = -1;
    for (int64_t i = 0; i < t->n_added; i++) {
        int64_t aid = t->added_ids[i];
        if (aid >= t->n_vocab && aid > max_aid) max_aid = aid;
        idh_put(t, t->blob_arena + t->added_off[i], t->added_len[i], t->added_ids[i]);
    }
    t->n_ids = t->n_vocab;
    if (max_aid >= t->n_vocab) {
        int64_t newn = max_aid + 1;
        t->vocab = realloc(t->vocab, (size_t)newn * sizeof(char *));
        for (int64_t id2 = t->n_vocab; id2 < newn; id2++) t->vocab[id2] = "";
        for (int64_t i = 0; i < t->n_added; i++) {
            int64_t aid = t->added_ids[i];
            if (aid >= t->n_vocab) t->vocab[aid] = t->blob_arena + t->added_off[i];
        }
        t->n_ids = newn;
    }

    /* single-byte token ids */
    for (int b2 = 0; b2 < 256; b2++) {
        unsigned char mbuf[8];
        int mn = utf8_enc(byte_to_cp[b2], mbuf);
        t->byte_token_id[b2] = idh_get(t, (const char *)mbuf, (size_t)mn);
    }
    *out = t;
    return 0;
}

void nn_tok_free(nn_tok_t *t) {
    if (!t) return;
    free(t->vocab);
    free(t->merge_mid);
    free(t->rslots);
    free(idh.slot);
    free(idh.str);
    memset(&idh, 0, sizeof idh);
    free(t);
}

int32_t nn_tok_bos(const nn_tok_t *t) { return t->bos_id; }
int32_t nn_tok_eos(const nn_tok_t *t) { return t->n_eos ? t->eos_ids[0] : -1; }
int nn_tok_is_eos(const nn_tok_t *t, int32_t id) {
    for (int i = 0; i < t->n_eos; i++) if (t->eos_ids[i] == id) return 1;
    return 0;
}

/* ---- pre-tokenizer: Qwen2 regex, hand-implemented ----------------------- */

/* decode the next codepoint; returns byte count (1 for invalid) */
static int next_cp(const unsigned char *p, size_t maxlen, unsigned int *cp) {
    unsigned int v; int n = utf8_dec(p, maxlen, &v);
    if (n == 0) { *cp = p[0]; return 1; }
    *cp = v;
    return n;
}


/* whitespace run [i, j); byte positions */
static size_t ws_run(const unsigned char *s, size_t len, size_t i) {
    size_t j = i;
    while (j < len) {
        unsigned int cp; int n = utf8_dec(s + j, len - j, &cp);
        if (n == 0 || !is_ws(cp)) break;
        j += (size_t)n;
    }
    return j;
}

/* the Qwen2 split: at position i return the match length in bytes (0 = no match) */
static size_t qwen2_match_at(const unsigned char *s, size_t len, size_t i) {
    unsigned int cp; int cn = next_cp(s + i, len - i, &cp);

    /* 1. contraction: 's 't 're 've 'm 'll 'd (case-insensitive) */
    if (cp == '\'') {
        static const char *su[] = { "s", "t", "re", "ve", "m", "ll", "d" };
        for (int k = 0; k < 7; k++) {
            size_t sl = strlen(su[k]);
            if (i + 1 + sl > len) continue;
            int ok = 1;
            for (size_t q = 0; q < sl; q++) {
                unsigned char c = s[i + 1 + q];
                if (c >= 'A' && c <= 'Z') c += 32;
                if (c != su[k][q]) { ok = 0; break; }
            }
            if (ok) return 1 + sl;
        }
    }

    /* 2. [^\r\n\p{L}\p{N}]?\p{L}+ */
    {
        size_t p = i;
        unsigned int c2; int n2 = next_cp(s + p, len - p, &c2);
        if (!(c2 == '\r' || c2 == '\n' || is_letter(c2) || is_number(c2))) {
            p += (size_t)n2;
        }
        size_t q2 = p;
        unsigned int c3; int n3;
        while (q2 < len) {
            n3 = next_cp(s + q2, len - q2, &c3);
            if (!is_letter(c3)) break;
            q2 += (size_t)n3;
        }
        if (q2 > p) return q2 - i;
    }

    /* 3. \p{N} */
    if (is_number(cp)) return (size_t)cn;

    /* 4. ?[^\s\p{L}\p{N}]+[\r\n]* */
    {
        size_t p = i;
        if (cp == ' ') p += 1;
        size_t q2 = p;
        unsigned int c2; int n2;
        while (q2 < len) {
            n2 = next_cp(s + q2, len - q2, &c2);
            if (is_ws(c2) || is_letter(c2) || is_number(c2)) break;
            q2 += (size_t)n2;
        }
        if (q2 > p) {
            while (q2 < len && (s[q2] == '\r' || s[q2] == '\n')) q2++;
            return q2 - i;
        }
    }

    /* whitespace alternatives need a run */
    size_t j = ws_run(s, len, i);
    if (j > i) {
        /* 5. \s*[\r\n]+ : match the run prefix ending at the last \r/\n */
        for (size_t k = j; k > i; k--) {
            if (s[k - 1] == '\r' || s[k - 1] == '\n') return k - i;
        }
        /* 6. \s+(?!\S) */
        if (j == len) return j - i;
        if (j - i > 1) return j - 1 - i;
        /* 7. \s+ */
        return j - i;
    }
    return 0;
}

/* ---- encode --------------------------------------------------------------- */

/* BPE one chunk: bytes -> ids (byte tokens) -> rank merges */
static int bpe_chunk(nn_tok_t *t, const unsigned char *bytes, size_t n,
                     int32_t **out_ids, size_t *out_n, char *err, size_t errsz) {
    if (n == 0) { *out_ids = NULL; *out_n = 0; return 0; }
    int32_t *syms = malloc((size_t)n * sizeof(int32_t));
    size_t nsym = n;
    for (size_t i = 0; i < n; i++) syms[i] = t->byte_token_id[bytes[i]];
    if (syms[0] < 0) { free(syms); terr(err, errsz, "byte token missing from vocab"); return -1; }
    for (size_t i = 1; i < n; i++)
        if (syms[i] < 0) { free(syms); terr(err, errsz, "byte token missing from vocab"); return -1; }

    while (nsym >= 2) {
        uint32_t best_rank = 0xFFFFFFFFu; size_t best_i = 0; int found = 0;
        for (size_t i = 0; i + 1 < nsym; i++) {
            uint32_t rk = pair_rank(t, (uint32_t)syms[i], (uint32_t)syms[i + 1]);
            if (rk != 0xFFFFFFFFu && (!found || rk < best_rank)) { best_rank = rk; best_i = i; found = 1; }
        }
        if (!found) break;
        int32_t merged = t->merge_mid[best_rank];
        syms[best_i] = merged;
        for (size_t i = best_i + 1; i + 1 < nsym; i++) syms[i] = syms[i + 1];
        nsym--;
    }
    *out_ids = syms;
    *out_n = nsym;
    return 0;
}

/* longest added-token match at position i; returns length (0 = none), *id set */
static size_t added_match(const nn_tok_t *t, const unsigned char *s, size_t len, size_t i, int32_t *id) {
    size_t best_len = 0; int32_t best_id = -1;
    for (int64_t a = 0; a < t->n_added; a++) {
        size_t alen = t->added_len[a];
        if (alen == 0 || alen > len - i) continue;
        if (alen <= best_len) continue;
        if (memcmp(s + i, t->blob_arena + t->added_off[a], alen) == 0) { best_len = alen; best_id = t->added_ids[a]; }
    }
    *id = best_id;
    return best_len;
}

int nn_tok_encode(const nn_tok_t *t, const char *text, size_t len,
                  int32_t **out_ids, size_t *out_n, char *err, size_t errsz) {
    *out_ids = NULL; *out_n = 0;
    int32_t *ids = malloc((len + 1) * sizeof(int32_t) * 4 + 64);
    size_t n = 0;
    size_t i = 0;
    int rc = 0;
    while (i < len) {
        int32_t aid;
        size_t alen = added_match(t, (const unsigned char *)text, len, i, &aid);
        if (alen > 0) { ids[n++] = aid; i += alen; continue; }
        size_t mlen = qwen2_match_at((const unsigned char *)text, len, i);
        if (mlen == 0) mlen = 1;    /* safety: consume one byte */
        /* byte-level map then BPE the chunk */
        int32_t *chunk_ids = NULL; size_t chunk_n = 0;
        if (bpe_chunk((nn_tok_t *)t, (const unsigned char *)text + i, mlen, &chunk_ids, &chunk_n, err, errsz) != 0) { rc = -1; break; }
        memcpy(ids + n, chunk_ids, chunk_n * sizeof(int32_t));
        n += chunk_n;
        free(chunk_ids);
        i += mlen;
    }
    if (rc == 0) { *out_ids = ids; *out_n = n; } else free(ids);
    return rc;
}

/* ---- decode ---------------------------------------------------------------- */

int nn_tok_decode(const nn_tok_t *t, const int32_t *ids, size_t n,
                  unsigned char **out, size_t *out_len, char *err, size_t errsz) {
    unsigned char *buf = malloc((size_t)n * 8 + 64);
    size_t len = 0;
    for (size_t i = 0; i < n; i++) {
        int32_t id = ids[i];
        if (id < 0 || id >= t->n_ids || !t->vocab[id]) { terr(err, errsz, "decode: id %lld out of range", (long long)id); free(buf); return -1; }
        const char *tok = t->vocab[id];
        for (const char *p = tok; *p; ) {
            unsigned int cp; int cn = utf8_dec((const unsigned char *)p, strlen(p), &cp);
            if (cn == 0) break;
            int byte = (cp < 0x300) ? cp_to_byte[cp] : 0;
            if (byte == 0) break;   /* not a mapped char: stop (should not happen) */
            buf[len++] = (unsigned char)(byte - 1);
            p += cn;
        }
    }
    *out = buf; *out_len = len;
    return 0;
}

/* ---- streaming detokenizer -------------------------------------------------- */

struct nn_detok {
    const nn_tok_t *t;
    unsigned char *buf; size_t len, cap;
    size_t emitted;
};

nn_detok_t *nn_detok_new(const nn_tok_t *t) {
    nn_detok_t *d = calloc(1, sizeof *d);
    d->t = t;
    d->cap = 256; d->buf = malloc(d->cap + 8);
    return d;
}

/* advance emitted past all complete UTF-8 sequences; NUL-terminate */
static void detok_advance(nn_detok_t *d) {
    size_t i = d->emitted;
    while (i < d->len) {
        unsigned char c = d->buf[i];
        size_t need;
        if (c < 0x80) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else { i++; continue; }            /* stray byte: emit as-is */
        if (i + need > d->len) break;      /* incomplete tail: withhold */
        int ok = 1;
        for (size_t k = 1; k < need; k++)
            if ((d->buf[i + k] & 0xC0) != 0x80) { ok = 0; break; }
        if (!ok) { i++; continue; }
        i += need;
    }
    d->emitted = i;
    d->buf[d->len] = 0;
}

const char *nn_detok_push(nn_detok_t *d, int32_t id, size_t *out_len) {
    size_t prev_emitted = d->emitted;
    if (id < 0 || id >= d->t->n_ids || !d->t->vocab[id]) { if (out_len) *out_len = 0; return NULL; }
    const char *tok = d->t->vocab[id];
    for (const char *p = tok; *p; ) {
        unsigned int cp; int cn = utf8_dec((const unsigned char *)p, strlen(p), &cp);
        if (cn == 0) break;
        int byte = (cp < 0x300) ? cp_to_byte[cp] : 0;
        if (byte == 0) break;
        if (d->len + 8 > d->cap) { d->cap *= 2; d->buf = realloc(d->buf, d->cap + 8); }
        d->buf[d->len++] = (unsigned char)(byte - 1);
        p += cn;
    }
    detok_advance(d);
    if (d->emitted == prev_emitted) { if (out_len) *out_len = 0; return NULL; }
    if (out_len) *out_len = d->emitted - prev_emitted;
    return (const char *)d->buf + prev_emitted;
}

const char *nn_detok_flush(nn_detok_t *d, size_t *out_len) {
    if (d->emitted == d->len) { if (out_len) *out_len = 0; return NULL; }
    const char *tail = (const char *)d->buf + d->emitted;
    if (out_len) *out_len = d->len - d->emitted;
    d->emitted = d->len;
    return tail;
}

void nn_detok_free(nn_detok_t *d) { free(d->buf); free(d); }

/* ---- chatml ------------------------------------------------------------------ */

static char *sappend(char *buf, size_t *len, size_t *cap, const char *s) {
    size_t sl = strlen(s);
    while (*len + sl + 1 > *cap) { *cap *= 2; buf = realloc(buf, *cap); }
    memcpy(buf + *len, s, sl + 1);
    *len += sl;
    return buf;
}

char *nn_chat_render_chatml(const char *system_prompt,
                            const char *const *roles, const char *const *contents, size_t n) {
    size_t cap = 4096, len = 0;
    char *buf = malloc(cap); buf[0] = 0;
    buf = sappend(buf, &len, &cap, "<|im_start|>system\n");
    buf = sappend(buf, &len, &cap, system_prompt ? system_prompt : "You are a helpful assistant.");
    buf = sappend(buf, &len, &cap, "<|im_end|>\n");
    for (size_t i = 0; i < n; i++) {
        buf = sappend(buf, &len, &cap, "<|im_start|>");
        buf = sappend(buf, &len, &cap, roles[i]);
        buf = sappend(buf, &len, &cap, "\n");
        buf = sappend(buf, &len, &cap, contents[i]);
        buf = sappend(buf, &len, &cap, "<|im_end|>\n");
    }
    buf = sappend(buf, &len, &cap, "<|im_start|>assistant\n");
    return buf;
}
