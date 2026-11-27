/* ngram - CPU prompt-lookup drafter: an online suffix automaton over the token history. Each state
 * remembers the two most recent end positions the matcher has seen for it, so a repeated suffix can
 * draft what followed its latest earlier occurrence. */
#include "sample/ngram.h"

#include "sample/ngram_internal.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

static size_t bucket_for(int match_len) {
    if (match_len <= 8) return (size_t)match_len;
    if (match_len <= 11) return 9;
    if (match_len <= 16) return 10;
    return 11;
}

static double bucket_prior(size_t b) {
    if (b <= 9) return 0.5;
    if (b == 10) return 0.8;
    return 0.9;
}

static uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

static uint64_t trans_hash(uint32_t state, int32_t token) {
    return mix64((((uint64_t)state) << 32) | (uint32_t)token);
}

static void trans_wipe(nn_ngram_trans_t *tab, size_t cap) {
    memset(tab, 0xff, cap * sizeof *tab);
}

static void raw_insert(nn_ngram_trans_t *tab, size_t cap, const nn_ngram_trans_t *e) {
    const size_t mask = cap - 1;
    size_t j = (size_t)trans_hash(e->state, e->token) & mask;
    while (tab[j].state != NN_NGRAM_NO_STATE) j = (j + 1) & mask;
    tab[j].state = e->state;
    tab[j].token = e->token;
    tab[j].to = e->to;
    tab[j].next_out = NN_NGRAM_NO_ENT;
}

static int trans_reserve(nn_ngram_t *g, size_t need) {
    size_t cap = g->tab_cap ? g->tab_cap : 256;
    while (need > cap - cap / 4 - 1) {
        if (cap > SIZE_MAX / 2) return -1;
        cap *= 2;
    }
    if (cap == g->tab_cap) return 0;
    if (cap > UINT32_MAX || cap > SIZE_MAX / sizeof(nn_ngram_trans_t)) return -1;

    nn_ngram_trans_t *nt = malloc(cap * sizeof *nt);
    if (!nt) return -1;
    trans_wipe(nt, cap);
    for (size_t i = 0; i < g->tab_cap; i++) {
        if (g->tab[i].state != NN_NGRAM_NO_STATE) raw_insert(nt, cap, &g->tab[i]);
    }
    for (size_t i = 0; i < g->nst; i++) g->st[i].out_head = NN_NGRAM_NO_ENT;
    for (size_t j = 0; j < cap; j++) {
        if (nt[j].state == NN_NGRAM_NO_STATE) continue;
        const uint32_t s = nt[j].state;
        nt[j].next_out = g->st[s].out_head;
        g->st[s].out_head = (uint32_t)j;
    }
    free(g->tab);
    g->tab = nt;
    g->tab_cap = cap;
    return 0;
}

static uint32_t trans_find(const nn_ngram_t *g, uint32_t state, int32_t token) {
    if (!g->tab_cap) return NN_NGRAM_NO_ENT;
    const size_t mask = g->tab_cap - 1;
    size_t j = (size_t)trans_hash(state, token) & mask;
    for (;;) {
        const nn_ngram_trans_t *e = &g->tab[j];
        if (e->state == NN_NGRAM_NO_STATE) return NN_NGRAM_NO_ENT;
        if (e->state == state && e->token == token) return (uint32_t)j;
        j = (j + 1) & mask;
    }
}

static void trans_insert(nn_ngram_t *g, uint32_t state, int32_t token, uint32_t to) {
    const size_t mask = g->tab_cap - 1;
    size_t j = (size_t)trans_hash(state, token) & mask;
    while (g->tab[j].state != NN_NGRAM_NO_STATE) j = (j + 1) & mask;
    nn_ngram_trans_t *e = &g->tab[j];
    e->state = state;
    e->token = token;
    e->to = to;
    e->next_out = g->st[state].out_head;
    g->st[state].out_head = (uint32_t)j;
}

static int state_reserve(nn_ngram_t *g, size_t need) {
    if (need <= g->st_cap) return 0;
    size_t cap = g->st_cap ? g->st_cap : 64;
    while (cap < need) {
        if (cap > SIZE_MAX / 2) return -1;
        cap *= 2;
    }
    if (cap > SIZE_MAX / sizeof(nn_ngram_state_t)) return -1;
    nn_ngram_state_t *p = realloc(g->st, cap * sizeof *p);
    if (!p) return -1;
    memset(p + g->st_cap, 0, (cap - g->st_cap) * sizeof *p);
    g->st = p;
    g->st_cap = cap;
    return 0;
}

static int hist_reserve(nn_ngram_t *g, size_t need) {
    if (need <= g->cap) return 0;
    size_t cap = g->cap ? g->cap : 64;
    while (cap < need) {
        if (cap > SIZE_MAX / 2) return -1;
        cap *= 2;
    }
    if (cap > SIZE_MAX / sizeof(int32_t)) return -1;
    int32_t *p = realloc(g->hist, cap * sizeof *p);
    if (!p) return -1;
    g->hist = p;
    g->cap = cap;
    return 0;
}

static void sam_clear(nn_ngram_t *g) {
    if (g->tab_cap) trans_wipe(g->tab, g->tab_cap);
    g->nst = 1;
    g->st[0].len = 0;
    g->st[0].link = -1;
    g->st[0].pos = NN_NGRAM_NO_POS;
    g->st[0].prev = NN_NGRAM_NO_POS;
    g->st[0].out_head = NN_NGRAM_NO_ENT;
    g->last = 0;
    g->mstate = 0;
    g->mlen = 0;
    g->src = NN_NGRAM_NO_POS;
    g->src_prev = NN_NGRAM_NO_POS;
}

static uint32_t state_new(nn_ngram_t *g, uint32_t len, int32_t link, uint32_t pos, uint32_t prev) {
    const uint32_t v = (uint32_t)g->nst++;
    nn_ngram_state_t *s = &g->st[v];
    s->len = len;
    s->link = link;
    s->pos = pos;
    s->prev = prev;
    s->out_head = NN_NGRAM_NO_ENT;
    return v;
}

static void sam_extend(nn_ngram_t *g, int32_t token, uint32_t pos, uint32_t *split_q, uint32_t *split_clone) {
    *split_q = NN_NGRAM_NO_STATE;
    *split_clone = NN_NGRAM_NO_STATE;

    const uint32_t cur = state_new(g, g->st[g->last].len + 1, 0, pos, NN_NGRAM_NO_POS);
    int32_t p = (int32_t)g->last;
    while (p >= 0 && trans_find(g, (uint32_t)p, token) == NN_NGRAM_NO_ENT) {
        trans_insert(g, (uint32_t)p, token, cur);
        p = g->st[p].link;
    }
    if (p < 0) {
        g->st[cur].link = 0;
    } else {
        const uint32_t q = g->tab[trans_find(g, (uint32_t)p, token)].to;
        if (g->st[p].len + 1 == g->st[q].len) {
            g->st[cur].link = (int32_t)q;
        } else {
            const uint32_t clone = state_new(g, g->st[p].len + 1, g->st[q].link, g->st[q].pos, g->st[q].prev);
            for (uint32_t ti = g->st[q].out_head; ti != NN_NGRAM_NO_ENT; ti = g->tab[ti].next_out)
                trans_insert(g, clone, g->tab[ti].token, g->tab[ti].to);
            while (p >= 0) {
                const uint32_t ti = trans_find(g, (uint32_t)p, token);
                if (ti == NN_NGRAM_NO_ENT || g->tab[ti].to != q) break;
                g->tab[ti].to = clone;
                p = g->st[p].link;
            }
            g->st[q].link = (int32_t)clone;
            g->st[cur].link = (int32_t)clone;
            *split_q = q;
            *split_clone = clone;
        }
    }
    g->last = cur;
}

static void sam_push_token(nn_ngram_t *g, int32_t token, uint32_t pos) {
    uint32_t v = g->mstate;
    uint32_t len = g->mlen;
    uint32_t ti = trans_find(g, v, token);
    while (v != 0 && ti == NN_NGRAM_NO_ENT) {
        v = (uint32_t)g->st[v].link;
        len = g->st[v].len;
        ti = trans_find(g, v, token);
    }
    if (ti != NN_NGRAM_NO_ENT) {
        v = g->tab[ti].to;
        len++;
    } else {
        v = 0;
        len = 0;
    }

    uint32_t split_q, split_clone;
    sam_extend(g, token, pos, &split_q, &split_clone);
    if (split_clone != NN_NGRAM_NO_STATE && v == split_q && len <= g->st[split_clone].len) v = split_clone;

    g->mstate = v;
    g->mlen = len;
    if (!len) {
        g->src = NN_NGRAM_NO_POS;
        g->src_prev = NN_NGRAM_NO_POS;
        return;
    }
    nn_ngram_state_t *s = &g->st[v];
    g->src = s->pos;
    g->src_prev = s->prev;
    if (s->pos != pos) {
        s->prev = s->pos;
        s->pos = pos;
    }
    /* the matched suffix's shorter suffixes end here too: refresh the nearest ones, so a later shorter
     * match drafts from this occurrence rather than an older one */
    int32_t u = s->link;
    for (int k = 0; k < NN_NGRAM_REFRESH && u > 0 && g->st[u].pos != pos; k++) {
        g->st[u].prev = g->st[u].pos;
        g->st[u].pos = pos;
        u = g->st[u].link;
    }
}

static void sam_rebuild(nn_ngram_t *g) {
    const size_t n = g->len;
    sam_clear(g);
    for (size_t i = 0; i < n; i++) sam_push_token(g, g->hist[i], (uint32_t)i);
}

nn_ngram_t *nn_ngram_new(int min_n, int max_n) {
    if (min_n <= 0) min_n = 2;
    if (max_n > 0 && min_n > max_n) return NULL;

    nn_ngram_t *g = calloc(1, sizeof *g);
    if (!g) return NULL;
    g->min_n = min_n;
    g->max_n = max_n;
    for (size_t i = 0; i < NN_NGRAM_NSTAT; i++) {
        const double p = bucket_prior(i);
        g->acc_num[i] = p;
        g->acc_den[i] = 1.0;
        g->acc_fail[i] = 1.0 - p;
    }

    g->st_cap = 4;
    g->st = calloc(g->st_cap, sizeof *g->st);
    if (!g->st) {
        free(g);
        return NULL;
    }
    sam_clear(g);
    return g;
}

void nn_ngram_free(nn_ngram_t *g) {
    if (!g) return;
    free(g->hist);
    free(g->st);
    free(g->tab);
    free(g);
}

void nn_ngram_reset(nn_ngram_t *g) {
    if (!g) return;
    g->len = 0;
    sam_clear(g);
}

int nn_ngram_push(nn_ngram_t *g, const int32_t *ids, size_t n) {
    if (!g || (!ids && n > 0)) return -1;
    if (n == 0) return 0;
    if (n >= NN_NGRAM_NO_POS - g->len) return -1;

    const size_t old = g->len;
    const size_t nl = old + n;
    if (nl > (SIZE_MAX - 2) / 2 || nl > (SIZE_MAX - 4) / 3) return -1;
    const size_t need_states = 2 * nl + 2;
    const size_t need_trans = 3 * nl + 4;
    if (need_states > INT32_MAX || need_trans >= UINT32_MAX) return -1;
    if (hist_reserve(g, nl) || state_reserve(g, need_states) || trans_reserve(g, need_trans)) return -1;

    memcpy(g->hist + old, ids, n * sizeof *ids);
    g->len = nl;
    for (size_t i = old; i < nl; i++) sam_push_token(g, g->hist[i], (uint32_t)i);
    return 0;
}

int nn_ngram_draft(const nn_ngram_t *g, int32_t *out, int max_draft, int *match_len) {
    if (match_len) *match_len = 0;
    if (!g || g->mlen < (uint32_t)g->min_n || g->src == NN_NGRAM_NO_POS || (size_t)g->src >= g->len) return 0;

    uint32_t shown = g->mlen;
    if (shown > (uint32_t)INT_MAX) shown = (uint32_t)INT_MAX;
    if (g->max_n > 0 && shown > (uint32_t)g->max_n) shown = (uint32_t)g->max_n;
    if (match_len) *match_len = (int)shown;
    if (max_draft <= 0 || !out) return 0;

    uint32_t src = g->src;
    size_t avail = g->len - ((size_t)src + 1);
    if ((size_t)max_draft > avail && g->src_prev != NN_NGRAM_NO_POS && g->src_prev < src) {
        const size_t prev_avail = g->len - ((size_t)g->src_prev + 1);
        if (prev_avail > avail) {
            src = g->src_prev;
            avail = prev_avail;
        }
    }
    const size_t k = (size_t)max_draft < avail ? (size_t)max_draft : avail;
    memcpy(out, g->hist + src + 1, k * sizeof *out);
    return (int)k;
}

void nn_ngram_truncate(nn_ngram_t *g, size_t n) {
    if (!g || n >= g->len) return;
    g->len = n;
    sam_rebuild(g);
}

void nn_ngram_record(nn_ngram_t *g, int match_len, int drafted, int accepted) {
    if (!g || match_len < 0 || drafted < 0 || accepted < 0 || accepted > drafted) return;
    const size_t b = bucket_for(match_len);
    g->acc_num[b] = 0.9 * g->acc_num[b] + (double)accepted;
    g->acc_den[b] = 0.9 * g->acc_den[b] + (double)drafted;
    g->acc_fail[b] = 0.9 * g->acc_fail[b] + (accepted < drafted ? 1.0 : 0.0);
}

void nn_ngram_refuse(nn_ngram_t *g, int match_len) {
    if (!g || match_len < 0) return;
    const size_t b = bucket_for(match_len);
    const double p = bucket_prior(b);
    g->acc_num[b] = 0.9 * g->acc_num[b] + 0.1 * p;
    g->acc_den[b] = 0.9 * g->acc_den[b] + 0.1;
    g->acc_fail[b] = 0.9 * g->acc_fail[b] + 0.1 * (1.0 - p);
}

double nn_ngram_next_rate(const nn_ngram_t *g, int match_len) {
    if (!g || match_len < 0) return 0.5;
    const size_t b = bucket_for(match_len);
    const double d = g->acc_num[b] + g->acc_fail[b];
    return d > 0.0 ? g->acc_num[b] / d : 0.5;
}

double nn_ngram_accept_rate(const nn_ngram_t *g, int match_len) {
    if (!g || match_len < 0) return 0.5;
    const size_t b = bucket_for(match_len);
    return g->acc_den[b] > 0.0 ? g->acc_num[b] / g->acc_den[b] : 0.5;
}
