/* ngram - CPU prompt-lookup drafter: open-addressed hash index over every n-gram of the token history,
 * each slot keeping its two most recent starts so a suffix can draft from the latest earlier one. */
#include "sample/ngram.h"

#include <stdlib.h>
#include <string.h>

#define NO_POS UINT32_MAX

typedef struct {
    uint64_t hash;
    uint32_t latest;
    uint32_t prev;
    int32_t len;
} slot_t;

struct nn_ngram {
    int min_n;
    int max_n;
    int32_t *hist;
    size_t len;
    size_t cap;
    slot_t *tab;
    size_t tab_cap;
    size_t tab_count;
    double *acc_num, *acc_fail;
    double *acc_den;
};

static uint64_t hash_run(const int32_t *ids, int n) {
    uint64_t h = 0x9e3779b97f4a7c15ull ^ (uint64_t)n * 0xbf58476d1ce4e5b9ull;
    for (int i = 0; i < n; i++) {
        h ^= (uint64_t)(uint32_t)ids[i];
        h *= 0x100000001b3ull;
        h ^= h >> 29;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ull;
    h ^= h >> 33;
    return h;
}

static int tab_reserve(nn_ngram_t *g, size_t need) {
    size_t cap = g->tab_cap ? g->tab_cap : 256;
    while (need > cap - cap / 4 - 1) {
        if (cap > SIZE_MAX / 2) return -1;
        cap *= 2;
    }
    if (cap == g->tab_cap) return 0;
    slot_t *nt = calloc(cap, sizeof *nt);
    if (!nt) return -1;
    const size_t mask = cap - 1;
    for (size_t i = 0; i < g->tab_cap; i++) {
        const slot_t *s = &g->tab[i];
        if (!s->len) continue;
        size_t j = (size_t)s->hash & mask;
        while (nt[j].len) j = (j + 1) & mask;
        nt[j] = *s;
    }
    free(g->tab);
    g->tab = nt;
    g->tab_cap = cap;
    return 0;
}

static int tab_put(nn_ngram_t *g, uint64_t h, int len, size_t pos, const int32_t *key) {
    if (tab_reserve(g, g->tab_count + 1)) return -1;
    const size_t mask = g->tab_cap - 1;
    size_t j = (size_t)h & mask;
    for (;;) {
        slot_t *s = &g->tab[j];
        if (!s->len) {
            s->hash = h;
            s->len = len;
            s->latest = (uint32_t)pos;
            s->prev = NO_POS;
            g->tab_count++;
            return 0;
        }
        if (s->hash == h && s->len == len && memcmp(g->hist + s->latest, key, (size_t)len * sizeof *key) == 0) {
            if (s->latest != pos) {
                s->prev = s->latest;
                s->latest = (uint32_t)pos;
            }
            return 0;
        }
        j = (j + 1) & mask;
    }
}

static const slot_t *tab_get(const nn_ngram_t *g, uint64_t h, int len, const int32_t *key) {
    if (!g->tab_cap) return NULL;
    const size_t mask = g->tab_cap - 1;
    size_t j = (size_t)h & mask;
    for (;;) {
        const slot_t *s = &g->tab[j];
        if (!s->len) return NULL;
        if (s->hash == h && s->len == len && memcmp(g->hist + s->latest, key, (size_t)len * sizeof *key) == 0) return s;
        j = (j + 1) & mask;
    }
}

nn_ngram_t *nn_ngram_new(int min_n, int max_n) {
    if (min_n <= 0) min_n = 2;
    if (max_n <= 0) max_n = 8;
    if (min_n > max_n) return NULL;

    nn_ngram_t *g = calloc(1, sizeof *g);
    if (!g) return NULL;
    g->min_n = min_n;
    g->max_n = max_n;

    const size_t nstat = (size_t)max_n + 1;
    g->acc_num = malloc(nstat * sizeof *g->acc_num);
    g->acc_den = malloc(nstat * sizeof *g->acc_den);
    g->acc_fail = malloc(nstat * sizeof *g->acc_fail);
    if (!g->acc_num || !g->acc_den || !g->acc_fail) {
        nn_ngram_free(g);
        return NULL;
    }
    for (size_t i = 0; i < nstat; i++) {
        g->acc_num[i] = 0.5;
        g->acc_den[i] = 1.0;
        g->acc_fail[i] = 0.5;
    }
    return g;
}

void nn_ngram_free(nn_ngram_t *g) {
    if (!g) return;
    free(g->hist);
    free(g->tab);
    free(g->acc_num);
    free(g->acc_fail);
    free(g->acc_den);
    free(g);
}

void nn_ngram_reset(nn_ngram_t *g) {
    if (!g) return;
    g->len = 0;
    g->tab_count = 0;
    if (g->tab_cap) memset(g->tab, 0, g->tab_cap * sizeof *g->tab);
}

int nn_ngram_push(nn_ngram_t *g, const int32_t *ids, size_t n) {
    if (!g || (!ids && n > 0)) return -1;
    if (n == 0) return 0;
    if (n >= NO_POS - g->len) return -1;

    const size_t old = g->len;
    const size_t nl = old + n;

    if (nl > g->cap) {
        size_t cap = g->cap ? g->cap : 64;
        while (cap < nl) {
            if (cap > SIZE_MAX / 2) return -1;
            cap *= 2;
        }
        if (cap > SIZE_MAX / sizeof *g->hist) return -1;
        int32_t *p = realloc(g->hist, cap * sizeof *p);
        if (!p) return -1;
        g->hist = p;
        g->cap = cap;
    }

    memcpy(g->hist + old, ids, n * sizeof *ids);
    g->len = nl;

    for (size_t t = old; t < nl; t++) {
        const size_t have = t + 1;
        int top = g->max_n;
        if ((size_t)top > have) top = (int)have;
        for (int len = g->min_n; len <= top; len++) {
            const size_t start = have - (size_t)len;
            if (tab_put(g, hash_run(g->hist + start, len), len, start, g->hist + start)) return -1;
        }
    }
    return 0;
}

int nn_ngram_draft(const nn_ngram_t *g, int32_t *out, int max_draft, int *match_len) {
    if (match_len) *match_len = 0;
    if (!g || g->len < (size_t)g->min_n) return 0;

    int top = g->max_n;
    if ((size_t)top > g->len) top = (int)g->len;
    for (int len = top; len >= g->min_n; len--) {
        const size_t suf = g->len - (size_t)len;
        const int32_t *key = g->hist + suf;
        const slot_t *s = tab_get(g, hash_run(key, len), len, key);
        if (!s || s->prev == NO_POS || s->prev >= suf) continue;
        if (match_len) *match_len = len;
        if (max_draft <= 0 || !out) return 0;
        const size_t avail = g->len - (s->prev + (size_t)len);
        const size_t k = (size_t)max_draft < avail ? (size_t)max_draft : avail;
        memcpy(out, g->hist + s->prev + (size_t)len, k * sizeof *out);
        return (int)k;
    }
    return 0;
}

void nn_ngram_truncate(nn_ngram_t *g, size_t n) {
    if (!g || n >= g->len) return;
    g->len = n;
    g->tab_count = 0;
    if (g->tab_cap) memset(g->tab, 0, g->tab_cap * sizeof *g->tab);
    if (n == 0) return;

    for (size_t s = 0; s < n; s++) {
        const size_t rest = n - s;
        int top = g->max_n;
        if ((size_t)top > rest) top = (int)rest;
        for (int len = g->min_n; len <= top; len++) {
            tab_put(g, hash_run(g->hist + s, len), len, s, g->hist + s);
        }
    }
}

void nn_ngram_record(nn_ngram_t *g, int match_len, int drafted, int accepted) {
    if (!g || match_len < 0 || match_len > g->max_n || drafted < 0 || accepted < 0 || accepted > drafted) return;
    g->acc_num[match_len] = 0.9 * g->acc_num[match_len] + (double)accepted;
    g->acc_den[match_len] = 0.9 * g->acc_den[match_len] + (double)drafted;
    g->acc_fail[match_len] = 0.9 * g->acc_fail[match_len] + (accepted < drafted ? 1.0 : 0.0);
}

double nn_ngram_next_rate(const nn_ngram_t *g, int match_len) {
    if (!g || match_len < 0 || match_len > g->max_n) return 0.5;
    const double d = g->acc_num[match_len] + g->acc_fail[match_len];
    return d > 0.0 ? g->acc_num[match_len] / d : 0.5;
}

double nn_ngram_accept_rate(const nn_ngram_t *g, int match_len) {
    if (!g || match_len < 0 || match_len > g->max_n) return 0.5;
    return g->acc_den[match_len] > 0.0 ? g->acc_num[match_len] / g->acc_den[match_len] : 0.5;
}
