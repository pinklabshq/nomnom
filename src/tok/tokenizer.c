/* tok - byte-level BPE tokenizer. See tokenizer.h. */
#include "tokenizer.h"
#include "unicode_tables.h"

#include <stdarg.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#define TOK1_MAGIC 0x314b4f54u
#define NO_RANK    0xFFFFFFFFu
#define RAW_BYTE   0x80000000u

static void terr(char *err, size_t errsz, const char *fmt, ...) {
    if (!err || !errsz) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errsz, fmt, ap);
    va_end(ap);
}

/* ---- UTF-8 ------------------------------------------------------------------ */

static int utf8_enc(uint32_t cp, unsigned char *out) {
    if (cp < 0x80) { out[0] = (unsigned char)cp; return 1; }
    if (cp < 0x800) { out[0] = (unsigned char)(0xC0 | (cp >> 6)); out[1] = (unsigned char)(0x80 | (cp & 63)); return 2; }
    if (cp < 0x10000) {
        out[0] = (unsigned char)(0xE0 | (cp >> 12)); out[1] = (unsigned char)(0x80 | ((cp >> 6) & 63));
        out[2] = (unsigned char)(0x80 | (cp & 63)); return 3;
    }
    out[0] = (unsigned char)(0xF0 | (cp >> 18)); out[1] = (unsigned char)(0x80 | ((cp >> 12) & 63));
    out[2] = (unsigned char)(0x80 | ((cp >> 6) & 63)); out[3] = (unsigned char)(0x80 | (cp & 63)); return 4;
}

/* returns the byte count (0 on invalid/truncated), *cp set */
static int utf8_dec(const unsigned char *p, size_t maxlen, uint32_t *cp) {
    if (maxlen == 0) return 0;
    unsigned char c = p[0];
    if (c < 0x80) { *cp = c; return 1; }
    int n; uint32_t v;
    if ((c & 0xE0) == 0xC0) { n = 2; v = c & 0x1Fu; }
    else if ((c & 0xF0) == 0xE0) { n = 3; v = c & 0x0Fu; }
    else if ((c & 0xF8) == 0xF0) { n = 4; v = c & 0x07u; }
    else return 0;
    if ((size_t)n > maxlen) return 0;
    for (int i = 1; i < n; i++) {
        if ((p[i] & 0xC0) != 0x80) return 0;
        v = (v << 6) | (p[i] & 63u);
    }
    if (v < (n == 2 ? 0x80u : n == 3 ? 0x800u : 0x10000u) || v > 0x10FFFFu || (v >= 0xD800u && v <= 0xDFFFu)) return 0;
    *cp = v;
    return n;
}

/* invalid bytes decode as themselves and consume one byte */
static int next_cp(const unsigned char *p, size_t maxlen, uint32_t *cp) {
    int n = utf8_dec(p, maxlen, cp);
    if (n == 0) { *cp = p[0]; return 1; }
    return n;
}

/* ---- unicode tables ---------------------------------------------------------- */

static int ut_lookup(const nn_ut_range_t *tab, int n, uint32_t cp) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (cp < tab[mid].lo) hi = mid - 1;
        else if (cp > tab[mid].hi) lo = mid + 1;
        else return 1;
    }
    return 0;
}

static int is_letter(uint32_t cp) { return cp < 0x80 ? ((cp | 32) >= 'a' && (cp | 32) <= 'z') : ut_lookup(nn_ut_L, NN_UT_L_RANGES, cp); }
static int is_number(uint32_t cp) { return cp < 0x80 ? (cp >= '0' && cp <= '9') : ut_lookup(nn_ut_N, NN_UT_N_RANGES, cp); }
static int is_ws(uint32_t cp)     { return cp < 0x80 ? (cp == ' ' || (cp >= 9 && cp <= 13)) : ut_lookup(nn_ut_WS, NN_UT_WS_RANGES, cp); }

static uint8_t ccc_of(uint32_t cp) {
    if (cp < 0x300) return 0;
    int lo = 0, hi = NN_UT_CCC_RANGES - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (cp < nn_ut_CCC[mid].lo) hi = mid - 1;
        else if (cp > nn_ut_CCC[mid].hi) lo = mid + 1;
        else return nn_ut_CCC[mid].ccc;
    }
    return 0;
}

static const uint32_t *decomp_of(uint32_t cp, int *n) {
    int lo = 0, hi = NN_UT_DECOMP_ENTRIES - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (cp < nn_ut_DECOMP[mid].cp) hi = mid - 1;
        else if (cp > nn_ut_DECOMP[mid].cp) lo = mid + 1;
        else { *n = nn_ut_DECOMP[mid].len; return nn_ut_DECOMP_DATA + nn_ut_DECOMP[mid].off; }
    }
    return NULL;
}

static uint32_t compose_pair(uint32_t a, uint32_t b) {
    if (a >= 0x1100 && a < 0x1113 && b >= 0x1161 && b < 0x1176)
        return 0xAC00 + ((a - 0x1100) * 21 + (b - 0x1161)) * 28;
    if (a >= 0xAC00 && a < 0xD7A4 && (a - 0xAC00) % 28 == 0 && b > 0x11A7 && b < 0x11C3)
        return a + (b - 0x11A7);
    int lo = 0, hi = NN_UT_COMP_PAIRS - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        const nn_ut_comp_t *e = &nn_ut_COMP[mid];
        if (a < e->a || (a == e->a && b < e->b)) hi = mid - 1;
        else if (a > e->a || (a == e->a && b > e->b)) lo = mid + 1;
        else return e->c;
    }
    return 0;
}

/* ---- NFC --------------------------------------------------------------------- */

/* 0: s is already NFC (nothing written). 1: *out (malloc'd) holds NFC(s). */
static int nfc(const unsigned char *s, size_t len, unsigned char **out, size_t *out_len) {
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t w; memcpy(&w, s + i, 8);
        if (w & 0x8080808080808080ull) break;
        i += 8;
    }
    while (i < len && s[i] < 0x80) i++;
    if (i == len) return 0;

    int slow = 0;
    for (size_t j = i; j < len && !slow; ) {
        uint32_t cp; int k = utf8_dec(s + j, len - j, &cp);
        if (k == 0) { j++; continue; }
        if (cp >= 0x300 && ut_lookup(nn_ut_NFC_SLOW, NN_UT_NFC_SLOW_RANGES, cp)) slow = 1;
        j += (size_t)k;
    }
    if (!slow) return 0;

    uint32_t *cps = malloc((len * 4 + 4) * sizeof(uint32_t));
    uint8_t *cc = malloc(len * 4 + 4);
    size_t n = 0;
    for (size_t j = 0; j < len; ) {
        uint32_t cp; int k = utf8_dec(s + j, len - j, &cp);
        if (k == 0) { cps[n] = RAW_BYTE | s[j]; cc[n++] = 0; j++; continue; }
        j += (size_t)k;
        if (cp >= 0xAC00 && cp < 0xD7A4) {
            uint32_t si = cp - 0xAC00;
            cps[n] = 0x1100 + si / 588; cc[n++] = 0;
            cps[n] = 0x1161 + (si % 588) / 28; cc[n++] = 0;
            if (si % 28) { cps[n] = 0x11A7 + si % 28; cc[n++] = 0; }
            continue;
        }
        int dn; const uint32_t *d = cp >= 0xC0 ? decomp_of(cp, &dn) : NULL;
        if (d) for (int q = 0; q < dn; q++) { cps[n] = d[q]; cc[n++] = ccc_of(d[q]); }
        else { cps[n] = cp; cc[n++] = ccc_of(cp); }
    }

    for (size_t a = 0; a < n; ) {
        if (cc[a] == 0) { a++; continue; }
        size_t b = a;
        while (b < n && cc[b] != 0) b++;
        for (size_t x = a + 1; x < b; x++) {
            uint32_t vc = cps[x]; uint8_t vk = cc[x]; size_t y = x;
            while (y > a && cc[y - 1] > vk) { cps[y] = cps[y - 1]; cc[y] = cc[y - 1]; y--; }
            cps[y] = vc; cc[y] = vk;
        }
        a = b;
    }

    size_t w = 0;
    if (n) {
        size_t starter_pos = 0; uint32_t starter = cps[0];
        int last_cc = cc[0] ? 256 : 0;
        w = 1;
        for (size_t r = 1; r < n; r++) {
            uint32_t ch = cps[r]; int chc = cc[r];
            uint32_t comp = ((starter | ch) & RAW_BYTE) ? 0 : compose_pair(starter, ch);
            if (comp && (last_cc < chc || last_cc == 0)) { cps[starter_pos] = comp; starter = comp; continue; }
            if (chc == 0) { starter_pos = w; starter = ch; }
            last_cc = chc;
            cps[w++] = ch;
        }
    }

    unsigned char *o = malloc(w * 4 + 1);
    size_t ol = 0;
    for (size_t r = 0; r < w; r++) {
        if (cps[r] & RAW_BYTE) o[ol++] = (unsigned char)(cps[r] & 0xFF);
        else ol += (size_t)utf8_enc(cps[r], o + ol);
    }
    free(cps); free(cc);
    *out = o; *out_len = ol;
    return 1;
}

/* ---- tokenizer struct ---------------------------------------------------------- */

typedef struct { uint32_t l, r, rank, mid; } rank_entry_t;

struct nn_tok {
    int64_t n_vocab, n_ids;
    const char **vocab;                 /* mapped strings per id (blob arena) */
    int64_t n_merges;
    const uint32_t *merge_l, *merge_r;
    rank_entry_t *rtab; size_t rmask;
    int64_t n_added;
    const uint32_t *added_ids, *added_special, *added_off, *added_len;
    int32_t *added_order;               /* added indices, longest first */
    int32_t bos_id;
    int32_t eos_ids[8];
    int n_eos;
    uint32_t pre_tokenizer, byte_level, chat_template;
    const char *blob_arena;
    const char *template_text; uint32_t template_len;
    int32_t byte_token_id[256];
    unsigned char *pieces; uint32_t *piece_off;
    uint8_t *special;
    uint32_t *idh_slot; size_t idh_mask;
    uint32_t byte_to_cp[256];
    int cp_to_byte[0x300];
};

static void build_byte_tables(nn_tok_t *t) {
    int n = 0;
    for (int b = 0; b < 256; b++) {
        uint32_t cp;
        if ((b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)) cp = (uint32_t)b;
        else cp = 256u + (uint32_t)n++;
        t->byte_to_cp[b] = cp;
        t->cp_to_byte[cp] = b + 1;
    }
}

static uint64_t str_hash(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= (unsigned char)s[i]; h *= 1099511628211ull; }
    return h;
}

static int32_t idh_get(const nn_tok_t *t, const char *s, size_t n) {
    uint32_t h = (uint32_t)(str_hash(s, n) & t->idh_mask);
    for (size_t p = 0; p <= t->idh_mask; p++) {
        uint32_t v = t->idh_slot[(h + p) & t->idh_mask];
        if (v == 0) return -1;
        const char *cand = t->vocab[v - 1];
        if (strncmp(cand, s, n) == 0 && cand[n] == 0) return (int32_t)v - 1;
    }
    return -1;
}

static void idh_put(nn_tok_t *t, int32_t id) {
    const char *s = t->vocab[id];
    size_t n = strlen(s);
    if (idh_get(t, s, n) >= 0) return;
    uint32_t h = (uint32_t)(str_hash(s, n) & t->idh_mask);
    for (size_t p = 0; p <= t->idh_mask; p++) {
        uint32_t *sl = &t->idh_slot[(h + p) & t->idh_mask];
        if (*sl == 0) { *sl = (uint32_t)id + 1; return; }
    }
}

static uint64_t pair_hash(uint32_t l, uint32_t r) {
    uint64_t x = ((uint64_t)l << 32) | r;
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return x;
}

static const rank_entry_t *pair_lookup(const nn_tok_t *t, uint32_t l, uint32_t r) {
    size_t h = (size_t)(pair_hash(l, r) & t->rmask);
    for (;;) {
        const rank_entry_t *e = &t->rtab[h];
        if (e->rank == NO_RANK) return NULL;
        if (e->l == l && e->r == r) return e;
        h = (h + 1) & t->rmask;
    }
}

/* decoded bytes of one token string; falls back to the raw string when a
 * char is outside the byte map (HF ByteLevel decoder semantics) */
static size_t piece_bytes(const nn_tok_t *t, const char *s, unsigned char *out) {
    size_t n = 0, sl = strlen(s);
    for (size_t i = 0; i < sl; ) {
        uint32_t cp; int k = utf8_dec((const unsigned char *)s + i, sl - i, &cp);
        int b = (k && cp < 0x300) ? t->cp_to_byte[cp] : 0;
        if (b == 0) { memcpy(out, s, sl); return sl; }
        out[n++] = (unsigned char)(b - 1);
        i += (size_t)k;
    }
    return n;
}

int nn_tok_load(nn_tok_t **out, const void *blob, size_t len, char *err, size_t errsz) {
    *out = NULL;
    const unsigned char *b = blob;
    if (len < 64) { terr(err, errsz, "tokenizer blob too small"); return -1; }
    uint32_t magic, version, kind, pre_tok, byte_level, chat_tmpl;
    memcpy(&magic, b, 4); memcpy(&version, b + 4, 4); memcpy(&kind, b + 8, 4);
    memcpy(&pre_tok, b + 12, 4); memcpy(&byte_level, b + 16, 4); memcpy(&chat_tmpl, b + 20, 4);
    if (magic != TOK1_MAGIC) { terr(err, errsz, "tokenizer blob: bad magic"); return -1; }
    if (version != 1) { terr(err, errsz, "tokenizer blob: version %u != 1", version); return -1; }
    if (kind != 0 || byte_level != 1) {
        /* pre_tokenizer 0 = QWEN2, 1 = GPT2_BYTELEVEL, 2 = LLAMA3, 3 = SPM;
         * all byte-level BPE variants share the merge/vocab decode path */
        terr(err, errsz, "tokenizer blob: unsupported kind=%u pre_tokenizer=%u byte_level=%u", kind, pre_tok, byte_level);
        return -1;
    }

    nn_tok_t *t = calloc(1, sizeof *t);
    if (!t) { terr(err, errsz, "out of memory"); return -1; }
    build_byte_tables(t);
    t->pre_tokenizer = pre_tok;
    t->byte_level = byte_level;
    t->chat_template = chat_tmpl;

    size_t o = 24;
    int32_t bos; memcpy(&bos, b + o, 4); o += 4;
    t->bos_id = bos;
    uint32_t n_eos; memcpy(&n_eos, b + o, 4); o += 4;
    t->n_eos = (int)n_eos > 8 ? 8 : (int)n_eos;
    if ((uint64_t)o + (uint64_t)n_eos * 4 > len) { terr(err, errsz, "tokenizer blob: truncated eos list"); nn_tok_free(t); return -1; }
    for (uint32_t i = 0; i < n_eos; i++) { int32_t e; memcpy(&e, b + o, 4); o += 4; if ((int)i < t->n_eos) t->eos_ids[i] = e; }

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

    if (o + 4 > len) { terr(err, errsz, "tokenizer blob: truncated"); nn_tok_free(t); return -1; }
    uint32_t arena_len; memcpy(&arena_len, b + o, 4); o += 4;
    t->template_text = (const char *)(b + o); t->template_len = tmpl_len;
    t->blob_arena = (const char *)(b + o + tmpl_len);
    if (o + (size_t)tmpl_len + (size_t)arena_len > len) { terr(err, errsz, "tokenizer blob: truncated"); nn_tok_free(t); return -1; }

    int64_t n_ids = n_vocab;
    for (uint32_t i = 0; i < n_added; i++) {
        if ((size_t)t->added_off[i] + t->added_len[i] >= arena_len) { terr(err, errsz, "tokenizer blob: added token outside arena"); nn_tok_free(t); return -1; }
        if ((int64_t)t->added_ids[i] + 1 > n_ids) n_ids = (int64_t)t->added_ids[i] + 1;
    }
    if (n_ids > (1 << 24)) { terr(err, errsz, "tokenizer blob: vocab too large (%lld)", (long long)n_ids); nn_tok_free(t); return -1; }
    t->n_ids = n_ids;
    t->vocab = malloc((size_t)n_ids * sizeof(char *));
    t->special = calloc((size_t)n_ids, 1);
    if (!t->vocab || !t->special) { terr(err, errsz, "out of memory"); nn_tok_free(t); return -1; }
    const char *ap = t->blob_arena;
    for (uint32_t i = 0; i < n_vocab; i++) {
        size_t slen = strnlen(ap, arena_len - (size_t)(ap - t->blob_arena));
        if ((size_t)(ap - t->blob_arena) + slen >= arena_len) { terr(err, errsz, "tokenizer blob: arena overrun"); nn_tok_free(t); return -1; }
        t->vocab[i] = ap;
        ap += slen + 1;
    }
    for (int64_t i = n_vocab; i < n_ids; i++) t->vocab[i] = "";
    for (uint32_t i = 0; i < n_added; i++) {
        t->vocab[t->added_ids[i]] = t->blob_arena + t->added_off[i];
        t->special[t->added_ids[i]] = t->added_special[i] ? 1 : 0;
    }

    size_t hbits = 16;
    while ((size_t)(1ull << hbits) < (size_t)n_ids * 2) hbits++;
    t->idh_mask = (size_t)(1ull << hbits) - 1;
    t->idh_slot = calloc(t->idh_mask + 1, sizeof(uint32_t));
    if (!t->idh_slot) { terr(err, errsz, "out of memory"); nn_tok_free(t); return -1; }
    for (int64_t i = 0; i < n_ids; i++) if (t->vocab[i][0]) idh_put(t, (int32_t)i);

    size_t rbits = 12;
    while ((size_t)(1ull << rbits) * 3 < (size_t)n_merges * 5) rbits++;
    t->rmask = (size_t)(1ull << rbits) - 1;
    t->rtab = malloc((t->rmask + 1) * sizeof(rank_entry_t));
    if (!t->rtab) { terr(err, errsz, "out of memory"); nn_tok_free(t); return -1; }
    for (size_t i = 0; i <= t->rmask; i++) t->rtab[i].rank = NO_RANK;
    char cat[2048];
    for (uint32_t i = 0; i < n_merges; i++) {
        uint32_t l = t->merge_l[i], r = t->merge_r[i];
        if (l >= n_vocab || r >= n_vocab) { terr(err, errsz, "tokenizer blob: merge id out of range"); nn_tok_free(t); return -1; }
        size_t ll = strlen(t->vocab[l]), rl = strlen(t->vocab[r]);
        if (ll + rl >= sizeof cat) { terr(err, errsz, "tokenizer blob: merge string too long"); nn_tok_free(t); return -1; }
        memcpy(cat, t->vocab[l], ll); memcpy(cat + ll, t->vocab[r], rl);
        int32_t mid = idh_get(t, cat, ll + rl);
        if (mid < 0) { terr(err, errsz, "tokenizer blob: merged token missing from vocab (rank %u: %s + %s)", i, t->vocab[l], t->vocab[r]); nn_tok_free(t); return -1; }
        size_t h = (size_t)(pair_hash(l, r) & t->rmask);
        while (t->rtab[h].rank != NO_RANK) h = (h + 1) & t->rmask;
        t->rtab[h].l = l; t->rtab[h].r = r; t->rtab[h].rank = i; t->rtab[h].mid = (uint32_t)mid;
    }

    for (int b2 = 0; b2 < 256; b2++) {
        unsigned char mbuf[8];
        int mn = utf8_enc(t->byte_to_cp[b2], mbuf);
        t->byte_token_id[b2] = idh_get(t, (const char *)mbuf, (size_t)mn);
        if (t->byte_token_id[b2] < 0) { terr(err, errsz, "tokenizer blob: byte token 0x%02X missing from vocab", b2); nn_tok_free(t); return -1; }
    }

    size_t total = 0;
    for (int64_t i = 0; i < n_ids; i++) total += strlen(t->vocab[i]);
    t->pieces = malloc(total + 1);
    t->piece_off = malloc(((size_t)n_ids + 1) * sizeof(uint32_t));
    if (!t->pieces || !t->piece_off) { terr(err, errsz, "out of memory"); nn_tok_free(t); return -1; }
    size_t po = 0;
    for (int64_t i = 0; i < n_ids; i++) {
        t->piece_off[i] = (uint32_t)po;
        po += piece_bytes(t, t->vocab[i], t->pieces + po);
    }
    t->piece_off[n_ids] = (uint32_t)po;

    t->added_order = malloc(((size_t)n_added + 1) * sizeof(int32_t));
    if (!t->added_order) { terr(err, errsz, "out of memory"); nn_tok_free(t); return -1; }
    for (uint32_t i = 0; i < n_added; i++) {
        uint32_t j = i;
        while (j > 0 && t->added_len[t->added_order[j - 1]] < t->added_len[i]) { t->added_order[j] = t->added_order[j - 1]; j--; }
        t->added_order[j] = (int32_t)i;
    }

    *out = t;
    return 0;
}

void nn_tok_free(nn_tok_t *t) {
    if (!t) return;
    free(t->vocab);
    free(t->special);
    free(t->rtab);
    free(t->idh_slot);
    free(t->pieces);
    free(t->piece_off);
    free(t->added_order);
    free(t);
}

int32_t nn_tok_n_vocab(const nn_tok_t *t) { return (int32_t)t->n_ids; }
int nn_tok_id_is_special(const nn_tok_t *t, int32_t id) { return id >= 0 && id < t->n_ids && t->special[id]; }
const char *nn_tok_piece(const nn_tok_t *t, int32_t id, size_t *len) {
    if (id < 0 || id >= t->n_ids) { if (len) *len = 0; return NULL; }
    if (len) *len = t->piece_off[id + 1] - t->piece_off[id];
    return (const char *)t->pieces + t->piece_off[id];
}
int32_t nn_tok_bos(const nn_tok_t *t) { return t->bos_id; }
int32_t nn_tok_eos(const nn_tok_t *t) { return t->n_eos ? t->eos_ids[0] : -1; }
int nn_tok_is_eos(const nn_tok_t *t, int32_t id) {
    for (int i = 0; i < t->n_eos; i++) if (t->eos_ids[i] == id) return 1;
    return 0;
}
uint32_t nn_tok_chat_template(const nn_tok_t *t) { return t->chat_template; }

/* ---- pre-tokenizer: Qwen2 regex, hand-implemented ------------------------------ */

/* end of the whitespace run starting at i */
static size_t ws_run(const unsigned char *s, size_t len, size_t i) {
    while (i < len) {
        uint32_t cp; int n = utf8_dec(s + i, len - i, &cp);
        if (n == 0 || !is_ws(cp)) break;
        i += (size_t)n;
    }
    return i;
}

/* (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 * returns the match length in bytes at position i (0 = no match) */
static size_t qwen2_match_at(const unsigned char *s, size_t len, size_t i) {
    uint32_t cp; int cn = next_cp(s + i, len - i, &cp);

    if (cp == '\'' && i + 1 < len) {
        unsigned char c1 = s[i + 1] | 32;
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (i + 2 < len) {
            unsigned char c2 = s[i + 2] | 32;
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
    }

    {
        size_t p = i;
        if (!(cp == '\r' || cp == '\n' || is_letter(cp) || is_number(cp))) p += (size_t)cn;
        size_t q = p;
        while (q < len) {
            uint32_t c3; int n3 = next_cp(s + q, len - q, &c3);
            if (!is_letter(c3)) break;
            q += (size_t)n3;
        }
        if (q > p) return q - i;
    }

    if (is_number(cp)) return (size_t)cn;

    {
        size_t p = i + (cp == ' ' ? 1 : 0);
        size_t q = p;
        while (q < len) {
            uint32_t c2; int n2 = next_cp(s + q, len - q, &c2);
            if (is_ws(c2) || is_letter(c2) || is_number(c2)) break;
            q += (size_t)n2;
        }
        if (q > p) {
            while (q < len && (s[q] == '\r' || s[q] == '\n')) q++;
            return q - i;
        }
    }

    size_t j = ws_run(s, len, i);
    if (j > i) {
        for (size_t k = j; k > i; k--)
            if (s[k - 1] == '\r' || s[k - 1] == '\n') return k - i;
        if (j == len) return j - i;
        size_t last = j - 1;
        while (last > i && (s[last] & 0xC0) == 0x80) last--;
        if (last > i) return last - i;
        return j - i;
    }
    return 0;
}

/* ---- BPE ------------------------------------------------------------------------- */

typedef struct { int32_t *v; size_t n, cap; } idvec_t;

static int idvec_reserve(idvec_t *o, size_t extra) {
    if (o->n + extra <= o->cap) return 0;
    size_t nc = o->cap ? o->cap * 2 : 64;
    while (nc < o->n + extra) nc *= 2;
    int32_t *nv = realloc(o->v, nc * sizeof(int32_t));
    if (!nv) return -1;
    o->v = nv; o->cap = nc;
    return 0;
}

typedef struct { uint32_t rank, pos, mid; } merge_t;

static int merge_less(const merge_t *a, const merge_t *b) {
    return a->rank != b->rank ? a->rank < b->rank : a->pos < b->pos;
}

static void heap_push(merge_t *h, size_t *n, merge_t m) {
    size_t i = (*n)++;
    while (i > 0) {
        size_t p = (i - 1) / 2;
        if (!merge_less(&m, &h[p])) break;
        h[i] = h[p]; i = p;
    }
    h[i] = m;
}

static merge_t heap_pop(merge_t *h, size_t *n) {
    merge_t top = h[0];
    (*n)--;
    if (*n == 0) return top;
    merge_t last = h[*n];
    size_t i = 0;
    for (;;) {
        size_t l = 2 * i + 1, r = l + 1, c = i;
        const merge_t *cv = &last;
        if (l < *n && merge_less(&h[l], cv)) { c = l; cv = &h[l]; }
        if (r < *n && merge_less(&h[r], cv)) c = r;
        if (c == i) break;
        h[i] = h[c]; i = c;
    }
    h[i] = last;
    return top;
}

/* HF Word::merge_all: min-heap on (rank, pos) with stale-entry checks */
static int bpe_chunk(const nn_tok_t *t, const unsigned char *bytes, size_t n, idvec_t *out) {
    if (n == 1) {
        if (idvec_reserve(out, 1)) return -1;
        out->v[out->n++] = t->byte_token_id[bytes[0]];
        return 0;
    }
    int32_t sid[128], sprev[128], snext[128];
    merge_t sheap[3 * 128];
    int32_t *id = sid, *prev = sprev, *next = snext;
    merge_t *heap = sheap;
    if (n > 128) {
        id = malloc(n * 3 * sizeof(int32_t)); prev = id + n; next = prev + n;
        heap = malloc(3 * n * sizeof(merge_t));
        if (!id || !heap) { free(id); free(heap); return -1; }
    }
    size_t hn = 0;
    for (size_t i = 0; i < n; i++) {
        id[i] = t->byte_token_id[bytes[i]];
        prev[i] = (int32_t)i - 1;
        next[i] = i + 1 < n ? (int32_t)i + 1 : -1;
    }
    for (size_t i = 0; i + 1 < n; i++) {
        const rank_entry_t *e = pair_lookup(t, (uint32_t)id[i], (uint32_t)id[i + 1]);
        if (e) heap_push(heap, &hn, (merge_t){ e->rank, (uint32_t)i, e->mid });
    }
    while (hn) {
        merge_t top = heap_pop(heap, &hn);
        size_t p = top.pos;
        if (id[p] < 0 || next[p] < 0) continue;
        size_t q = (size_t)next[p];
        const rank_entry_t *e = pair_lookup(t, (uint32_t)id[p], (uint32_t)id[q]);
        if (!e || e->mid != top.mid) continue;
        id[p] = (int32_t)top.mid;
        id[q] = -1;
        next[p] = next[q];
        if (next[q] >= 0) prev[next[q]] = (int32_t)p;
        if (prev[p] >= 0) {
            e = pair_lookup(t, (uint32_t)id[prev[p]], (uint32_t)id[p]);
            if (e) heap_push(heap, &hn, (merge_t){ e->rank, (uint32_t)prev[p], e->mid });
        }
        if (next[p] >= 0) {
            e = pair_lookup(t, (uint32_t)id[p], (uint32_t)id[next[p]]);
            if (e) heap_push(heap, &hn, (merge_t){ e->rank, (uint32_t)p, e->mid });
        }
    }
    int rc = idvec_reserve(out, n);
    if (rc == 0)
        for (int32_t i = 0; i >= 0; i = next[i]) out->v[out->n++] = id[i];
    if (n > 128) { free(id); free(heap); }
    return rc;
}

static int encode_segment(const nn_tok_t *t, const unsigned char *s, size_t len, idvec_t *out) {
    unsigned char *norm = NULL; size_t nlen = 0;
    if (nfc(s, len, &norm, &nlen)) { s = norm; len = nlen; }
    int rc = 0;
    for (size_t i = 0; i < len && rc == 0; ) {
        size_t m = qwen2_match_at(s, len, i);
        if (m == 0) { uint32_t cp; m = (size_t)next_cp(s + i, len - i, &cp); }
        rc = bpe_chunk(t, s + i, m, out);
        i += m;
    }
    free(norm);
    return rc;
}

/* leftmost-longest added token at or after `from`; returns its length (0 = none) */
static size_t added_find(const nn_tok_t *t, const unsigned char *s, size_t len, size_t from,
                         size_t *at, int32_t *id) {
    if (t->n_added == 0) return 0;
    for (size_t i = from; i < len; i++) {
        for (int64_t k = 0; k < t->n_added; k++) {
            int32_t a = t->added_order[k];
            size_t alen = t->added_len[a];
            if (alen == 0 || alen > len - i) continue;
            const char *as = t->blob_arena + t->added_off[a];
            if ((unsigned char)as[0] == s[i] && memcmp(as, s + i, alen) == 0) {
                *at = i; *id = (int32_t)t->added_ids[a];
                return alen;
            }
        }
    }
    return 0;
}

int nn_tok_encode(const nn_tok_t *t, const char *text, size_t len, int add_special,
                  int32_t **out_ids, size_t *out_n, char *err, size_t errsz) {
    *out_ids = NULL; *out_n = 0;
    idvec_t out = { NULL, 0, 0 };
    int rc = idvec_reserve(&out, len + 16);
    if (rc == 0 && add_special && t->bos_id >= 0) out.v[out.n++] = t->bos_id;
    const unsigned char *s = (const unsigned char *)text;
    size_t pos = 0;
    while (rc == 0 && pos < len) {
        size_t at = len; int32_t aid = -1;
        size_t alen = added_find(t, s, len, pos, &at, &aid);
        if (at > pos) rc = encode_segment(t, s + pos, at - pos, &out);
        if (rc == 0 && alen) { rc = idvec_reserve(&out, 1); if (rc == 0) out.v[out.n++] = aid; }
        pos = at + alen;
    }
    if (rc != 0) { free(out.v); terr(err, errsz, "encode: out of memory"); return -1; }
    *out_ids = out.v; *out_n = out.n;
    return 0;
}

/* ---- decode ------------------------------------------------------------------------ */

int nn_tok_decode(const nn_tok_t *t, const int32_t *ids, size_t n,
                  unsigned char **out, size_t *out_len, char *err, size_t errsz) {
    size_t total = 0;
    for (size_t i = 0; i < n; i++) {
        if (ids[i] < 0 || ids[i] >= t->n_ids) { terr(err, errsz, "decode: id %d out of range", ids[i]); return -1; }
        total += t->piece_off[ids[i] + 1] - t->piece_off[ids[i]];
    }
    unsigned char *buf = malloc(total + 1);
    if (!buf) { terr(err, errsz, "out of memory"); return -1; }
    size_t len = 0;
    for (size_t i = 0; i < n; i++) {
        size_t pl = t->piece_off[ids[i] + 1] - t->piece_off[ids[i]];
        memcpy(buf + len, t->pieces + t->piece_off[ids[i]], pl);
        len += pl;
    }
    buf[len] = 0;
    *out = buf; *out_len = len;
    return 0;
}

/* ---- streaming detokenizer ---------------------------------------------------------- */

struct nn_detok {
    const nn_tok_t *t;
    unsigned char pend[4]; size_t npend;
    unsigned char *out; size_t out_cap;
    int render_special;
};

nn_detok_t *nn_detok_new(const nn_tok_t *t) {
    nn_detok_t *d = calloc(1, sizeof *d);
    if (!d) return NULL;
    d->t = t;
    d->out_cap = 256;
    d->out = malloc(d->out_cap);
    if (!d->out) { free(d); return NULL; }
    return d;
}

void nn_detok_set_render_special(nn_detok_t *d, int on) { d->render_special = on; }

/* length of the prefix of buf that ends on a UTF-8 boundary; a truncated
 * trailing sequence (at most 3 bytes) is withheld, stray bytes pass through */
static size_t complete_prefix(const unsigned char *buf, size_t len) {
    size_t i = 0;
    while (i < len) {
        unsigned char c = buf[i];
        size_t need;
        if (c < 0x80) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else { i++; continue; }
        if (i + need > len) {
            size_t k = i + 1;
            while (k < len && (buf[k] & 0xC0) == 0x80) k++;
            if (k == len) return i;
            i++; continue;
        }
        int ok = 1;
        for (size_t k = 1; k < need; k++)
            if ((buf[i + k] & 0xC0) != 0x80) { ok = 0; break; }
        i += ok ? need : 1;
    }
    return len;
}

const char *nn_detok_push(nn_detok_t *d, int32_t id, size_t *out_len) {
    if (out_len) *out_len = 0;
    if (id < 0 || id >= d->t->n_ids) return NULL;
    if (d->t->special[id] && !d->render_special) return NULL;
    size_t plen;
    const char *piece = nn_tok_piece(d->t, id, &plen);
    size_t total = d->npend + plen;
    if (total + 1 > d->out_cap) {
        while (total + 1 > d->out_cap) d->out_cap *= 2;
        d->out = realloc(d->out, d->out_cap);
    }
    memcpy(d->out, d->pend, d->npend);
    memcpy(d->out + d->npend, piece, plen);
    size_t k = complete_prefix(d->out, total);
    d->npend = total - k;
    memcpy(d->pend, d->out + k, d->npend);
    d->out[k] = 0;
    if (k == 0) return NULL;
    if (out_len) *out_len = k;
    return (const char *)d->out;
}

const char *nn_detok_flush(nn_detok_t *d, size_t *out_len) {
    if (out_len) *out_len = 0;
    if (d->npend == 0) return NULL;
    memcpy(d->out, d->pend, d->npend);
    d->out[d->npend] = 0;
    if (out_len) *out_len = d->npend;
    d->npend = 0;
    return (const char *)d->out;
}

void nn_detok_free(nn_detok_t *d) {
    if (!d) return;
    free(d->out);
    free(d);
}
