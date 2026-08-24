/* Byte-level BPE tokenizer - M1.
 *
 * Merge keys are BYTES, not codepoints (CJK/emoji/ZWJ correctness follows
 * from this alone). Ranks come from a tiktoken-format file: one line per
 * token of "<base64-of-bytes> <rank>". Added tokens get ids appended AFTER
 * the merge ranks (n_ranks + k in registration order).
 *
 * The merge loop reproduces tiktoken's rule exactly:
 *   repeatedly find the adjacent pair whose concatenation has the LOWEST
 *   rank; ties break to the LEFTMOST pair; stop when no pair has a rank.
 * Segments only ever grow through a merge whose pair-rank existed, so every
 * final segment's own rank is guaranteed present.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#include "nomnom/nomnom.h"

#define TOK_ERR_APPEND(err, errsz, ...) \
    do { size_t _n = strlen(err); if (_n + 1 < (errsz)) snprintf((err) + _n, (errsz) - _n, __VA_ARGS__); } while (0)

struct nn_tok {
    /* merge ranks: open addressing over raw bytes */
    uint32_t      *slots;        /* entry = idx+1 into tok_bytes/tok_lens/ranks */
    size_t         slot_mask;
    unsigned char *tok_arena;    /* all token bytes */
    size_t         arena_cap;
    uint32_t      *tok_off;      /* offset per token id */
    uint32_t      *tok_len;
    int64_t       *rank_of;      /* rank per token id */
    size_t         n_tokens;     /* == n_ranks for pure merges */
    int64_t        max_rank;

    /* added tokens, ids appended after ranks (explicit per-token ids:
     * real encodings are appended-after-ranks without being contiguous) */
    unsigned char *sp_bytes;
    size_t        *sp_off;
    uint32_t      *sp_len;
    int32_t       *sp_id;
    size_t         n_special;
    size_t         sp_cap;
};

static uint64_t fnv1a(const unsigned char *s, size_t n) {
    uint64_t h = 14695981039346656037ull;
    size_t i;
    for (i = 0; i < n; i++) { h ^= (uint64_t)s[i]; h *= 1099511628211ull; }
    return h;
}

size_t nn_tok_n_ranks(const nn_tok_t *t)    { return t ? t->n_tokens : 0; }
size_t nn_tok_n_special(const nn_tok_t *t)  { return t ? t->n_special : 0; }

void nn_tok_free(nn_tok_t *t) {
    if (!t) return;
    free(t->slots);
    free(t->tok_arena);
    free(t->tok_off);
    free(t->tok_len);
    free(t->rank_of);
    free(t->sp_bytes);
    free(t->sp_off);
    free(t->sp_len);
    free(t->sp_id);
    free(t);
}

/* strict base64 decoder; returns byte count or -1 */
long nn_b64_decode(const char *in, size_t n, unsigned char *out) {
    signed char tab[256];
    size_t i;
    size_t o = 0;
    uint32_t acc = 0;
    int nb = 0;
    memset(tab, -1, sizeof tab);
    for (i = 0; i < 64; i++) {
        static const char A[] =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        tab[(unsigned char)A[i]] = (signed char)i;
    }
    tab[(unsigned char)'='] = -2;
    for (i = 0; i < n; i++) {
        const signed char v = tab[(unsigned char)in[i]];
        if (v == -1) return -1;
        if (v == -2) continue;              /* padding; final length checked below */
        acc = (acc << 6) | (uint32_t)v;
        nb += 6;
        if (nb >= 8) {
            nb -= 8;
            out[o++] = (unsigned char)((acc >> nb) & 0xFFu);
        }
    }
    if (nb >= 6) return -1;                 /* dangling bits => malformed */
    return (long)o;
}

int nn_tok_load(nn_tok_t **out, const char *ranks_path, char *err, size_t errsz) {
    int fd = -1;
    struct stat sb;
    char *buf = NULL;
    nn_tok_t *t = NULL;
    size_t line_begin = 0, i;
    size_t arena_cap = 0, arena_used = 0;
    long dec_len;

    if (errsz) err[0] = '\0';
    *out = NULL;
    if (!ranks_path) { snprintf(err, errsz, "nn_tok_load: no ranks path"); return -1; }

    fd = open(ranks_path, O_RDONLY);
    if (fd < 0) { snprintf(err, errsz, "cannot open ranks '%s': %s", ranks_path, strerror(errno)); return -1; }
    if (fstat(fd, &sb) != 0) { snprintf(err, errsz, "fstat '%s': %s", ranks_path, strerror(errno)); close(fd); return -1; }
    buf = malloc((size_t)sb.st_size + 2);
    if (!buf) { close(fd); snprintf(err, errsz, "out of memory reading ranks"); return -1; }
    if (read(fd, buf, (size_t)sb.st_size) != sb.st_size) {
        snprintf(err, errsz, "short read on '%s'", ranks_path);
        free(buf); close(fd); return -1;
    }
    close(fd);
    buf[sb.st_size] = '\n';
    buf[sb.st_size + 1] = '\0';

    t = calloc(1, sizeof *t);
    if (!t) { free(buf); snprintf(err, errsz, "out of memory"); return -1; }

    /* pass 1: count lines and total decoded size so tables are exact */
    {
        size_t n_lines = 0;
        for (i = 0; i <= (size_t)sb.st_size; i++) {
            if (buf[i] == '\n') {
                const size_t llen = i - line_begin;
                if (llen > 0) {
                    unsigned char tmp[512];
                    long dl;
                    char *tab_pos = memchr(buf + line_begin, '\t', llen);
                    char *sp_pos = memchr(buf + line_begin, ' ', llen);
                    char *sep = tab_pos ? tab_pos : sp_pos;
                    if (!sep) { snprintf(err, errsz, "'%s' line %zu: missing separator", ranks_path, n_lines + 1); goto fail; }
                    dl = nn_b64_decode(buf + line_begin, (size_t)(sep - (buf + line_begin)), tmp);
                    if (dl < 0 || dl == 0) { snprintf(err, errsz, "'%s' line %zu: bad base64", ranks_path, n_lines + 1); goto fail; }
                    n_lines++;
                    arena_cap += (size_t)dl + 1;
                }
                line_begin = i + 1;
            }
        }
        t->n_tokens = n_lines;
    }

    t->tok_arena = malloc(arena_cap ? arena_cap : 1);
    t->tok_off = malloc((t->n_tokens ? t->n_tokens : 1) * sizeof *t->tok_off);
    t->tok_len = malloc((t->n_tokens ? t->n_tokens : 1) * sizeof *t->tok_len);
    t->rank_of = malloc((t->n_tokens ? t->n_tokens : 1) * sizeof *t->rank_of);
    {
        size_t nslots = 16;
        while (nslots < t->n_tokens * 2 + 16) nslots <<= 1;
        t->slot_mask = nslots - 1;
        t->slots = calloc(nslots, sizeof *t->slots);
    }
    if (!t->tok_arena || !t->tok_off || !t->tok_len || !t->rank_of || !t->slots) {
        snprintf(err, errsz, "out of memory building tokenizer");
        goto fail;
    }

    /* pass 2: materialize tokens + ranks */
    {
        size_t idx = 0;
        line_begin = 0;
        for (i = 0; i <= (size_t)sb.st_size && idx < t->n_tokens; i++) {
            if (buf[i] != '\n') continue;
            {
                const size_t llen = i - line_begin;
                if (llen > 0) {
                    char *base = buf + line_begin;
                    char *tab_pos = memchr(base, '\t', llen);
                    char *sp_pos = memchr(base, ' ', llen);
                    char *sep = tab_pos ? tab_pos : sp_pos;
                    int64_t rank = 0;
                    const size_t b64len = (size_t)(sep - base);
                    const char *rp = sep + 1;
                    int neg = 0;

                    while (*rp == ' ' || *rp == '\t') rp++;
                    if (*rp == '-') { neg = 1; rp++; }
                    if (*rp < '0' || *rp > '9') { snprintf(err, errsz, "'%s': bad rank literal near line %zu", ranks_path, idx + 1); goto fail; }
                    for (; *rp >= '0' && *rp <= '9'; rp++) rank = rank * 10 + (*rp - '0');
                    if (neg) rank = -rank;

                    dec_len = nn_b64_decode(base, b64len, t->tok_arena + arena_used);
                    if (dec_len <= 0) { snprintf(err, errsz, "'%s': bad base64 near line %zu", ranks_path, idx + 1); goto fail; }
                    t->tok_off[idx] = (uint32_t)arena_used;
                    t->tok_len[idx] = (uint32_t)dec_len;
                    t->rank_of[idx] = rank;
                    if (rank > t->max_rank) t->max_rank = rank;
                    arena_used += (size_t)dec_len;
                    idx++;
                }
                line_begin = i + 1;
            }
        }
        if (idx != t->n_tokens) { snprintf(err, errsz, "'%s': line count changed between passes", ranks_path); goto fail; }
    }

    /* hash insert with duplicate detection */
    {
        size_t k;
        for (k = 0; k < t->n_tokens; k++) {
            uint64_t h = fnv1a(t->tok_arena + t->tok_off[k], t->tok_len[k]);
            for (;;) {
                uint32_t slot = (uint32_t)(h & t->slot_mask);
                uint32_t ent = t->slots[slot];
                if (ent == 0) { t->slots[slot] = (uint32_t)(k + 1); break; }
                {
                    const uint32_t j = ent - 1;
                    if (t->tok_len[j] == t->tok_len[k] &&
                        memcmp(t->tok_arena + t->tok_off[j], t->tok_arena + t->tok_off[k], t->tok_len[k]) == 0) {
                        TOK_ERR_APPEND(err, errsz, "'%s': duplicate token bytes at line %zu", ranks_path, k + 1);
                        goto fail;
                    }
                }
                h++;
            }
        }
    }

    free(buf);
    *out = t;
    return 0;

fail:
    free(buf);
    nn_tok_free(t);
    return -1;
}

static long tok_lookup(const nn_tok_t *t, const unsigned char *b, size_t len) {
    uint64_t h;
    if (!t || len == 0) return -1;
    h = fnv1a(b, len);
    for (;;) {
        uint32_t slot = (uint32_t)(h & t->slot_mask);
        uint32_t ent = t->slots[slot];
        if (ent == 0) return -1;
        {
            const uint32_t j = ent - 1;
            if (t->tok_len[j] == len && memcmp(t->tok_arena + t->tok_off[j], b, len) == 0)
                return t->rank_of[j];
        }
        h++;
    }
}

int nn_tok_add_special(nn_tok_t *t, const unsigned char *bytes, size_t len, int32_t id) {
    if (!t || !bytes || len == 0 || len > 256) return -1;
    if ((size_t)id < t->n_tokens) return -1;                /* must sit AFTER all ranks */
    if (tok_lookup(t, bytes, len) >= 0) return -1;          /* collides with a rank */
    {
        size_t k;
        for (k = 0; k < t->n_special; k++) {
            if (t->sp_id[k] == id) return -1;
            if (t->sp_len[k] == len && memcmp(t->sp_bytes + t->sp_off[k], bytes, len) == 0) return -1;
        }
    }
    if (t->n_special == t->sp_cap) {
        size_t ncap = t->sp_cap ? t->sp_cap * 2 : 8;
        unsigned char *nb = realloc(t->sp_bytes, ncap * 257);
        size_t *no = realloc(t->sp_off, ncap * sizeof *no);
        uint32_t *nl = realloc(t->sp_len, ncap * sizeof *nl);
        int32_t *ni = realloc(t->sp_id, ncap * sizeof *ni);
        if (!nb || !no || !nl || !ni) {
            free(nb); free(no); free(nl); free(ni);
            return -1;
        }
        t->sp_bytes = nb; t->sp_off = no; t->sp_len = nl; t->sp_id = ni; t->sp_cap = ncap;
    }
    {
        const size_t prev = t->n_special ? t->sp_off[t->n_special - 1] + t->sp_len[t->n_special - 1] : 0;
        memcpy(t->sp_bytes + prev, bytes, len);
        t->sp_off[t->n_special] = prev;
        t->sp_len[t->n_special] = (uint32_t)len;
        t->sp_id[t->n_special] = id;
        t->n_special++;
    }
    return 0;
}

/* Longest added token matching at position 0 of b (tiktoken's special
 * splitting prefers the longer alternative). Returns index or -1. */
static long special_match(const nn_tok_t *t, const unsigned char *b, size_t len) {
    size_t k, best_len = 0;
    long best = -1;
    for (k = 0; k < t->n_special; k++)
        if (t->sp_len[k] >= best_len && t->sp_len[k] <= len &&
            memcmp(t->sp_bytes + t->sp_off[k], b, t->sp_len[k]) == 0) {
            best = (long)k;
            best_len = t->sp_len[k];
        }
    return best;
}

/* Core BPE over [start,end). Emits ids into out; returns count or -1. */
static long bpe_merge(const nn_tok_t *t, const unsigned char *piece, size_t len,
                      int32_t *out, size_t out_cap) {
    /* segment start offsets; segments are [starts[i], starts[i+1]) */
    size_t *starts;
    size_t nseg;
    size_t i;
    long emitted = 0;

    if (len == 0) return 0;
    if (len == 1) {
        const long r = tok_lookup(t, piece, 1);
        if (r < 0) return -1;
        if (out_cap < 1) return -1;
        out[0] = (int32_t)r;
        return 1;
    }

    starts = malloc((len + 1) * sizeof *starts);
    if (!starts) return -1;

    /* boundaries: len+1 marks, len single-byte segments initially */
    nseg = len + 1;
    for (i = 0; i <= len; i++) starts[i] = i;
    for (;;) {
        long best_rank = -1;
        size_t best_i = 0;
        int found = 0;
        for (i = 0; i + 2 < nseg; i++) {
            const long r = tok_lookup(t, piece + starts[i], starts[i + 2] - starts[i]);
            if (r >= 0 && (!found || r < best_rank)) { best_rank = r; best_i = i; found = 1; }
        }
        if (!found) break;
        /* merge segments best_i, best_i+1: drop boundary best_i+1 */
        for (i = best_i + 1; i + 1 < nseg; i++) starts[i] = starts[i + 1];
        nseg--;
    }

    for (i = 0; i + 1 < nseg; i++) {
        const size_t slen = starts[i + 1] - starts[i];
        const long r = tok_lookup(t, piece + starts[i], slen);
        if (r < 0) { free(starts); return -1; }  /* cannot happen; loud anyway */
        if ((size_t)emitted >= out_cap) { free(starts); return -1; }
        out[emitted++] = (int32_t)r;
    }
    free(starts);
    return emitted;
}

int nn_tok_encode(const nn_tok_t *t, const unsigned char *bytes, size_t len,
                  int32_t **out_ids, size_t *out_n, char *err, size_t errsz) {
    int32_t *ids = NULL;
    size_t nid = 0;
    size_t pos = 0;

    if (errsz) err[0] = '\0';
    *out_ids = NULL;
    *out_n = 0;
    if (!t) { snprintf(err, errsz, "encode: tokenizer not loaded"); return -1; }
    /* worst case: every byte its own token (+ specials can't exceed that) */
    ids = malloc((len ? len : 1) * sizeof *ids);
    if (!ids) { snprintf(err, errsz, "out of memory encoding"); return -1; }

    while (pos < len) {
        const long sm = special_match(t, bytes + pos, len - pos);
        if (sm >= 0) {
            ids[nid++] = t->sp_id[sm];
            pos += t->sp_len[sm];
            continue;
        }
        /* next special-token boundary, else end of input */
        {
            size_t end = len;
            size_t scan;
            for (scan = pos + 1; scan < len; scan++) {
                if (special_match(t, bytes + scan, len - scan) >= 0) { end = scan; break; }
            }
            {
                const long got = bpe_merge(t, bytes + pos, end - pos, ids + nid, len - nid);
                if (got < 0) {
                    snprintf(err, errsz, "encode: unmergeable span at offset %zu "
                             "(byte-level ranks must cover all 256 single bytes)", pos);
                    free(ids);
                    return -1;
                }
                nid += (size_t)got;
                pos = end;
            }
        }
    }
    *out_ids = ids;
    *out_n = nid;
    return 0;
}

int nn_tok_decode(const nn_tok_t *t, const int32_t *ids, size_t n,
                  unsigned char **out_bytes, size_t *out_len, char *err, size_t errsz) {
    size_t total = 0, i;
    unsigned char *buf;
    size_t off = 0;

    if (errsz) err[0] = '\0';
    *out_bytes = NULL;
    *out_len = 0;
    if (!t) { snprintf(err, errsz, "decode: tokenizer not loaded"); return -1; }

#define SP_ID_AT(t_, sk_) ((t_)->sp_id[sk_])
    for (i = 0; i < n; i++) {
        const int32_t id = ids[i];
        if (id < 0) { snprintf(err, errsz, "decode: negative id %d at position %zu", id, i); return -1; }
        if ((size_t)id < t->n_tokens) total += t->tok_len[id];
        else {
            size_t sk;
            long found = -1;
            for (sk = 0; sk < t->n_special; sk++)
                if (SP_ID_AT(t, sk) == id) { found = (long)sk; break; }
            if (found < 0) { snprintf(err, errsz, "decode: unknown id %d at position %zu", id, i); return -1; }
            total += t->sp_len[found];
        }
    }
    buf = malloc(total ? total : 1);
    if (!buf) { snprintf(err, errsz, "out of memory decoding"); return -1; }
    for (i = 0; i < n; i++) {
        const int32_t id32 = ids[i];
        if ((size_t)id32 < t->n_tokens) {
            const size_t id = (size_t)id32;
            memcpy(buf + off, t->tok_arena + t->tok_off[id], t->tok_len[id]);
            off += t->tok_len[id];
        } else {
            size_t sk;
            long found = -1;
            for (sk = 0; sk < t->n_special; sk++)
                if (SP_ID_AT(t, sk) == id32) { found = (long)sk; break; }
            memcpy(buf + off, t->sp_bytes + t->sp_off[found], t->sp_len[found]);
            off += t->sp_len[found];
        }
    }
    *out_bytes = buf;
    *out_len = total;
    return 0;
}
