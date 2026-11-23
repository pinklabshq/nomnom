/* The o200k pre-tokenizer regex (docs/inkling2.md §7), matched by hand:
 *
 *   A1 [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
 *   A2 [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
 *   A3 \p{N}{1,3}
 *   A4  ?[^\s\p{L}\p{N}]+[\r\n/]*
 *   A5 \s*[\r\n]+
 *   A6 \s+(?!\S)
 *   A7 \s+
 *
 * Each alternative returns the end a backtracking engine settles on; the first
 * alternative that matches wins. Below, UP is the class of A1's starred set,
 * LO the class of its plus set and P the optional prefix. */
#include "tok/tokenizer.h"
#include "tok/unicode_tables.h"

enum {
    F_UP = 1 << NN_UC_LU | 1 << NN_UC_LT | 1 << NN_UC_LM | 1 << NN_UC_LO | 1 << NN_UC_M,
    F_LO = 1 << NN_UC_LL | 1 << NN_UC_LM | 1 << NN_UC_LO | 1 << NN_UC_M,
    F_LETTER = 1 << NN_UC_LU | 1 << NN_UC_LT | 1 << NN_UC_LM | 1 << NN_UC_LO | 1 << NN_UC_LL,
};

typedef struct {
    const uint8_t *s;
    size_t len;
} text_t;

static uint32_t decode(const text_t *t, size_t i, size_t *next) {
    const uint8_t *p = t->s + i;
    if (p[0] < 0x80) {
        *next = i + 1;
        return p[0];
    }
    if (p[0] < 0xE0) {
        *next = i + 2;
        return (uint32_t)(p[0] & 0x1F) << 6 | (p[1] & 0x3F);
    }
    if (p[0] < 0xF0) {
        *next = i + 3;
        return (uint32_t)(p[0] & 0x0F) << 12 | (uint32_t)(p[1] & 0x3F) << 6 | (p[2] & 0x3F);
    }
    *next = i + 4;
    return (uint32_t)(p[0] & 0x07) << 18 | (uint32_t)(p[1] & 0x3F) << 12 | (uint32_t)(p[2] & 0x3F) << 6 | (p[3] & 0x3F);
}

static int uclass(uint32_t cp) {
    return nn_ut_stage2[(uint32_t)nn_ut_stage1[cp / NN_UT_BLOCK] * NN_UT_BLOCK + cp % NN_UT_BLOCK];
}

/* Class of the code point at i (NN_UC_OTHER past the end), *next past it. */
static int cls_at(const text_t *t, size_t i, size_t *next, uint32_t *cp) {
    if (i >= t->len) {
        *next = i;
        *cp = 0;
        return -1;
    }
    *cp = decode(t, i, next);
    return uclass(*cp);
}

static int in(int c, unsigned mask) { return c >= 0 && (mask >> c & 1u); }
static int is_nl(uint32_t cp) { return cp == '\r' || cp == '\n'; }
static int is_p(int c, uint32_t cp) { return c >= 0 && !in(c, F_LETTER) && c != NN_UC_N && !is_nl(cp); }

/* End of a maximal run of code points whose class is in mask, from i. */
static size_t run(const text_t *t, size_t i, unsigned mask) {
    size_t nx;
    uint32_t cp;
    while (in(cls_at(t, i, &nx, &cp), mask)) i = nx;
    return i;
}

/* (?i:'s|'t|'re|'ve|'m|'ll|'d)? at i. U+017F folds to 's' under (?i). */
static size_t contraction(const text_t *t, size_t i) {
    if (i >= t->len || t->s[i] != '\'') return i;
    size_t a, b;
    uint32_t c1, c2;
    if (cls_at(t, i + 1, &a, &c1) < 0) return i;
    if (c1 == 0x17F) c1 = 's';
    if (c1 < 0x80) c1 |= 0x20;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return a;
    if (cls_at(t, a, &b, &c2) < 0 || c2 >= 0x80) return i;
    c2 |= 0x20;
    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return b;
    return i;
}

/* UP* LO+ from s, or 0 when it cannot match. UP* backs off to the last
 * position whose code point is also in LO. */
static size_t a1_body(const text_t *t, size_t s) {
    size_t i = s, nx, last = 0;
    int have = 0;
    uint32_t cp;
    int c;
    while (in(c = cls_at(t, i, &nx, &cp), F_UP)) {
        if (in(c, F_LO)) {
            last = i;
            have = 1;
        }
        i = nx;
    }
    if (in(c, F_LO)) return run(t, i, F_LO);
    if (!have) return 0;
    cls_at(t, last, &nx, &cp);
    return nx;
}

static size_t a2_body(const text_t *t, size_t s) {
    size_t e = run(t, s, F_UP);
    return e == s ? 0 : run(t, e, F_LO);
}

static size_t letters(const text_t *t, size_t pos, size_t (*body)(const text_t *, size_t)) {
    size_t nx, e;
    uint32_t cp;
    const int c = cls_at(t, pos, &nx, &cp);
    if (is_p(c, cp) && (e = body(t, nx))) return contraction(t, e);
    if ((e = body(t, pos))) return contraction(t, e);
    return 0;
}

size_t nn_pretok_next(const uint8_t *s, size_t len, size_t pos) {
    const text_t t = {s, len};
    size_t nx, e;
    uint32_t cp;
    const int c = cls_at(&t, pos, &nx, &cp);
    if ((e = letters(&t, pos, a1_body))) return e;
    if ((e = letters(&t, pos, a2_body))) return e;
    if (c == NN_UC_N) {
        e = nx;
        for (int k = 1; k < 3 && in(cls_at(&t, e, &nx, &cp), 1u << NN_UC_N); k++) e = nx;
        return e;
    }
    /* A4: [^\s\p{L}\p{N}] is P minus whitespace plus \r\n, which are whitespace anyway */
    size_t q = pos;
    if (cp == ' ') {
        size_t n2;
        uint32_t cp2;
        const int c2 = cls_at(&t, nx, &n2, &cp2);
        if (is_p(c2, cp2) && c2 != NN_UC_WS) q = nx;
    }
    {
        size_t n2;
        uint32_t cp2;
        int c2 = cls_at(&t, q, &n2, &cp2);
        if (is_p(c2, cp2) && c2 != NN_UC_WS) {
            e = q;
            while (is_p(c2, cp2) && c2 != NN_UC_WS) {
                e = n2;
                c2 = cls_at(&t, e, &n2, &cp2);
            }
            while (e < len && (s[e] == '\r' || s[e] == '\n' || s[e] == '/')) e++;
            return e;
        }
    }
    /* only whitespace can start here: A5, A6, A7 */
    size_t w = pos, last_nl = 0;
    int nl = 0, nw = 0;
    while (cls_at(&t, w, &nx, &cp) == NN_UC_WS) {
        if (is_nl(cp)) {
            last_nl = nx;
            nl = 1;
        }
        w = nx;
        nw++;
    }
    if (nl) return last_nl;
    if (w == len || nw == 1) return w;
    size_t prev = pos;
    for (size_t i = pos; i < w; i = nx) {
        prev = i;
        cls_at(&t, i, &nx, &cp);
    }
    return prev;
}
