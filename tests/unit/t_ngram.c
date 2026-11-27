/* t_ngram - the prompt-lookup drafter against a brute-force suffix search on random token streams:
 * edge cases, long copies, occurrence recency (including suffixes a longer match refreshed), truncation, clone
 * correctness, acceptance buckets and the decline recovery. */
#include "sample/ngram.h"

#include "sample/ngram_internal.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "check.h"

static uint64_t g_rng;

static uint32_t rnd(void) {
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(g_rng >> 33);
}

#define REF_BASE 0x100000001b3ull

static uint64_t ref_hash(const uint64_t *pref, const uint64_t *powb, size_t start, size_t len) {
    return pref[start + len] - pref[start] * powb[len];
}

static int ref_has_len(const int32_t *h, const uint64_t *pref, const uint64_t *powb, size_t L, size_t len) {
    if (!len) return 1;
    if (len >= L) return 0;
    const size_t suffix = L - len;
    const uint64_t want = ref_hash(pref, powb, suffix, len);
    const size_t last_end = L - 1;
    for (size_t end = len - 1; end < last_end; end++) {
        const size_t start = end - len + 1;
        if (ref_hash(pref, powb, start, len) == want &&
            memcmp(h + start, h + suffix, len * sizeof *h) == 0)
            return 1;
    }
    return 0;
}

static size_t ref_longest(const int32_t *h, const uint64_t *pref, const uint64_t *powb, size_t L) {
    size_t lo = 0, hi = L;
    while (hi - lo > 1) {
        const size_t mid = lo + (hi - lo) / 2;
        if (ref_has_len(h, pref, powb, L, mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static int ref_occurs_end(const int32_t *h, size_t L, size_t len, size_t end) {
    if (!len || end + 1 < len || end >= L - 1) return 0;
    return memcmp(h + end - len + 1, h + L - len, len * sizeof *h) == 0;
}

static int ref_draft_valid(const int32_t *h, size_t L, size_t len, const int32_t *out, int n, int max_draft) {
    if (!len) return n == 0;
    if (max_draft <= 0) return n == 0;
    const size_t suffix = L - len;
    const size_t last_end = L - 1;
    for (size_t end = len - 1; end < last_end; end++) {
        const size_t start = end - len + 1;
        if (memcmp(h + start, h + suffix, len * sizeof *h) != 0) continue;
        const size_t avail = L - (end + 1);
        const size_t want = (size_t)max_draft < avail ? (size_t)max_draft : avail;
        if ((size_t)n == want && memcmp(out, h + end + 1, (size_t)n * sizeof *out) == 0) return 1;
    }
    return 0;
}

static int close_enough(double a, double b) {
    return fabs(a - b) <= 1e-12;
}

static void test_edges(void) {
    int32_t out[16];
    int ml = -1;

    CHECK(nn_ngram_new(5, 3) == NULL, "min_n above a positive max_n is rejected");
    nn_ngram_t *g = nn_ngram_new(2, 8);
    CHECK(g != NULL, "new(2, 8)");
    CHECK(nn_ngram_draft(g, out, 16, &ml) == 0 && ml == 0, "empty history drafts nothing and matches nothing");
    CHECK(nn_ngram_push(g, NULL, 0) == 0, "push of zero tokens is a no-op");
    CHECK(nn_ngram_draft(g, out, 16, &ml) == 0 && ml == 0, "zero-token push leaves the history empty");

    const int32_t one = 7;
    CHECK(nn_ngram_push(g, &one, 1) == 0, "push one token");
    CHECK(nn_ngram_draft(g, out, 16, &ml) == 0 && ml == 0, "history shorter than min_n drafts nothing");
    CHECK(nn_ngram_push(g, &one, 1) == 0, "push the token again");
    CHECK(nn_ngram_draft(g, out, 16, &ml) == 0 && ml == 0, "a one-token repeat is below min_n");
    nn_ngram_free(g);

    const int32_t a[] = {1, 2, 3, 4, 1, 2, 3};
    g = nn_ngram_new(2, 3);
    CHECK(nn_ngram_push(g, a, sizeof a / sizeof a[0]) == 0, "push the overlapping fixture");
    ml = -1;
    CHECK(nn_ngram_draft(g, out, 10, &ml) == 4 && ml == 3 && out[0] == 4 && out[3] == 3,
          "the overlapping fixture copies the four tokens after its earlier occurrence");
    ml = -1;
    CHECK(nn_ngram_draft(g, out, 2, &ml) == 2 && ml == 3 && out[0] == 4 && out[1] == 1,
          "max_draft 2 truncates the copy and still reports match_len 3");
    ml = -1;
    CHECK(nn_ngram_draft(g, out, 0, &ml) == 0 && ml == 3, "max_draft 0 copies nothing but reports match_len 3");
    CHECK(nn_ngram_draft(g, NULL, 0, &ml) == 0 && ml == 3, "max_draft 0 tolerates a NULL output");
    nn_ngram_free(g);

    const int32_t b[] = {1, 2, 1, 2, 3, 1, 2};
    g = nn_ngram_new(2, 4);
    CHECK(nn_ngram_push(g, b, sizeof b / sizeof b[0]) == 0, "push the near-the-end fixture");
    ml = -1;
    CHECK(nn_ngram_draft(g, out, 3, &ml) == 3 && ml == 2 && out[0] == 3 && out[1] == 1 && out[2] == 2,
          "match at the very end copies only the tokens that follow it");
    nn_ngram_free(g);

    const int32_t c[] = {1, 2, 3};
    g = nn_ngram_new(2, 3);
    CHECK(nn_ngram_push(g, c, sizeof c / sizeof c[0]) == 0, "push a history with no repeat");
    CHECK(nn_ngram_draft(g, out, 8, &ml) == 0 && ml == 0, "no earlier occurrence drafts nothing");
    nn_ngram_free(g);

    const int32_t d[] = {0, 1, 2, 3, 9, 0, 1, 2, 3};
    g = nn_ngram_new(0, 0);
    CHECK(g != NULL, "new(0, 0) takes the uncapped defaults");
    CHECK(nn_ngram_push(g, d, sizeof d / sizeof d[0]) == 0, "push the default-config fixture");
    ml = -1;
    CHECK(nn_ngram_draft(g, out, 8, &ml) == 5 && ml == 4 && out[0] == 9 && out[4] == 3,
          "defaults find the 4-token match");
    nn_ngram_free(g);
}

static void test_long_copy(void) {
    int32_t h[80], out[40];
    for (int i = 0; i < 40; i++) {
        h[i] = 100 + i;
        h[40 + i] = 100 + i;
    }

    nn_ngram_t *g = nn_ngram_new(0, 0);
    CHECK(nn_ngram_push(g, h, 80) == 0, "push two copies of a 40-token run");
    int ml = -1;
    const int n = nn_ngram_draft(g, out, 40, &ml);
    CHECK(n == 40 && ml >= 40 && memcmp(out, h, 40 * sizeof *out) == 0,
          "uncapped drafting reports and copies a 40-token match (n=%d, match=%d)", n, ml);
    nn_ngram_free(g);

    g = nn_ngram_new(2, 8);
    CHECK(nn_ngram_push(g, h, 80) == 0, "push the long run into a capped drafter");
    ml = -1;
    const int capped = nn_ngram_draft(g, out, 40, &ml);
    CHECK(capped == 40 && ml == 8 && memcmp(out, h, 40 * sizeof *out) == 0,
          "a positive max_n caps the report but drafting uses the true occurrence (n=%d, match=%d)", capped, ml);
    nn_ngram_free(g);
}

static void test_latest_occurrence(void) {
    const int32_t h[] = {1, 2, 3, 10, 9, 1, 2, 3, 20, 8, 1, 2, 3};
    int32_t out[8];
    nn_ngram_t *g = nn_ngram_new(2, 0);
    CHECK(nn_ngram_push(g, h, sizeof h / sizeof h[0]) == 0, "push three occurrences with different continuations");
    int ml = -1;
    const int n = nn_ngram_draft(g, out, 4, &ml);
    CHECK(n == 4 && ml == 3 && out[0] == 20 && out[1] == 8 && out[2] == 1 && out[3] == 2,
          "the draft follows the most recent earlier occurrence (n=%d, match=%d, first=%d)", n, ml, out[0]);
    nn_ngram_free(g);
}

static void test_prev_fallback(void) {
    const int32_t h[] = {1, 1, 1, 1, 9, 8, 1, 1, 1, 1, 1};
    int32_t out[8];
    nn_ngram_t *g = nn_ngram_new(1, 0);
    CHECK(nn_ngram_push(g, h, sizeof h / sizeof h[0]) == 0, "push a repeating tail pattern with an older occurrence");
    int ml = -1;
    const int n = nn_ngram_draft(g, out, 5, &ml);
    CHECK(n == 5 && ml == 4 && out[0] == 9 && out[1] == 8 && out[2] == 1 && out[3] == 1 && out[4] == 1,
          "the previous occurrence supplies more continuation than the overlapping latest one (n=%d, match=%d)", n,
          ml);
    nn_ngram_free(g);
}

static void test_clone_random(void) {
    enum { N = 2000 };
    static int32_t h[N], out[64];
    static uint64_t pref[N + 1], powb[N + 1];
    powb[0] = 1;
    for (int i = 1; i <= N; i++) powb[i] = powb[i - 1] * REF_BASE;

    int bad = 0, checks = 0, recency = 0;
    for (int vocab = 3; vocab <= 5; vocab++) {
        g_rng = 0x9e3779b97f4a7c15ull ^ (uint64_t)vocab * 0x100000001b3ull;
        nn_ngram_t *g = nn_ngram_new(1, 0);
        pref[0] = 0;
        uint32_t prev_state = NN_NGRAM_NO_STATE;
        size_t L = 0;
        for (int i = 0; i < N; i++) {
            h[i] = (int32_t)(rnd() % (uint32_t)vocab);
            pref[i + 1] = pref[i] * REF_BASE + (uint32_t)h[i] + 0x9e3779b9u;
            if (nn_ngram_push(g, h + i, 1) != 0) {
                if (bad < 5) printf("FAIL - clone random: push failed at vocab=%d i=%d\n", vocab, i);
                bad++;
                break;
            }
            L++;
            const int max_draft = i % 11 == 0 ? 0 : 1 + (int)(rnd() % 37);
            int gm = -1;
            const int gn = nn_ngram_draft(g, out, max_draft, &gm);
            const size_t want_len = ref_longest(h, pref, powb, L);
            checks++;
            if ((size_t)gm != want_len) {
                if (bad < 5)
                    printf("FAIL - clone random: vocab=%d i=%d match=%d want=%zu\n", vocab, i, gm, want_len);
                bad++;
            } else if (!ref_draft_valid(h, L, want_len, out, gn, max_draft)) {
                if (bad < 5)
                    printf("FAIL - clone random: vocab=%d i=%d draft n=%d len=%d does not follow an occurrence\n",
                           vocab, i, gn, gm);
                bad++;
            } else if (want_len && !ref_occurs_end(h, L, want_len, g->src)) {
                if (bad < 5)
                    printf("FAIL - clone random: vocab=%d i=%d source=%u is not an occurrence of len=%zu\n", vocab, i,
                           g->src, want_len);
                bad++;
            } else if (want_len && g->src_prev != NN_NGRAM_NO_POS &&
                       (g->src_prev >= g->src || !ref_occurs_end(h, L, want_len, g->src_prev))) {
                if (bad < 5)
                    printf("FAIL - clone random: vocab=%d i=%d previous source=%u is invalid for len=%zu\n", vocab, i,
                           g->src_prev, want_len);
                bad++;
            }
            if (prev_state != NN_NGRAM_NO_STATE && g->mstate == prev_state && g->mlen) {
                recency++;
                if (g->src != L - 2) {
                    if (bad < 5)
                        printf("FAIL - clone random: vocab=%d i=%d source=%u want previous end %zu\n", vocab, i,
                               g->src, L - 2);
                    bad++;
                }
            }
            prev_state = g->mstate;
        }
        nn_ngram_free(g);
    }
    CHECK(bad == 0 && recency > 0,
          "random small alphabets match brute force through clone splits (%d bad, %d checks, %d recency)", bad, checks,
          recency);
}

static int same_draft(const nn_ngram_t *a, const nn_ngram_t *b, int max_draft) {
    int32_t da[64], db[64];
    int ma = -1, mb = -1;
    const int na = nn_ngram_draft(a, da, max_draft, &ma);
    const int nb = nn_ngram_draft(b, db, max_draft, &mb);
    return na == nb && ma == mb && (na <= 0 || memcmp(da, db, (size_t)na * sizeof *da) == 0);
}

static void test_truncate_fresh(void) {
    enum { BASE = 420, EXTRA = 140 };
    static int32_t h[BASE + EXTRA];
    static const size_t cuts[] = {0, 1, 2, 17, BASE / 2, BASE - 1};
    int bad = 0, checks = 0;

    for (int seed = 0; seed < 3; seed++) {
        g_rng = 0x123456789abcdefull ^ (uint64_t)seed * 0x9e3779b97f4a7c15ull;
        for (int i = 0; i < BASE + EXTRA; i++) h[i] = (int32_t)(rnd() % 5);
        for (size_t ci = 0; ci < sizeof cuts / sizeof cuts[0]; ci++) {
            const size_t cut = cuts[ci];
            nn_ngram_t *g = nn_ngram_new(1, 0);
            nn_ngram_t *fresh = nn_ngram_new(1, 0);
            if (nn_ngram_push(g, h, BASE) != 0 || nn_ngram_push(fresh, h, cut) != 0) bad++;
            nn_ngram_truncate(g, cut);
            const int mds[] = {0, 1, 17, 43};
            for (size_t mi = 0; mi < sizeof mds / sizeof mds[0]; mi++) {
                if (!same_draft(g, fresh, mds[mi])) bad++;
                checks++;
            }
            for (int step = 0; step < EXTRA; step++) {
                if (nn_ngram_push(g, h + cut + step, 1) != 0 || nn_ngram_push(fresh, h + cut + step, 1) != 0) bad++;
                if (!same_draft(g, fresh, step % 29)) {
                    if (bad < 5)
                        printf("FAIL - truncate fresh: seed=%d cut=%zu step=%d\n", seed, cut, step);
                    bad++;
                }
                checks++;
            }
            nn_ngram_free(fresh);
            nn_ngram_free(g);
        }
    }
    CHECK(bad == 0, "truncate equals a fresh drafter over the same prefix (%d bad, %d checks)", bad, checks);
}

static void test_accept(void) {
    nn_ngram_t *g = nn_ngram_new(2, 8);
    int bad = 0;
    for (int len = 0; len <= 11; len++)
        bad += !close_enough(nn_ngram_accept_rate(g, len), 0.5) || !close_enough(nn_ngram_next_rate(g, len), 0.5);
    for (int len = 12; len <= 16; len++)
        bad += !close_enough(nn_ngram_accept_rate(g, len), 0.8) || !close_enough(nn_ngram_next_rate(g, len), 0.8);
    bad += !close_enough(nn_ngram_accept_rate(g, 17), 0.9) || !close_enough(nn_ngram_next_rate(g, 1000), 0.9);
    CHECK(bad == 0, "bucket priors are 0.5 through 11, 0.8 for 12..16 and 0.9 for 17+");
    CHECK(nn_ngram_accept_rate(g, -1) == 0.5 && nn_ngram_next_rate(g, -2) == 0.5,
          "negative rate lengths return the neutral prior");

    nn_ngram_record(g, 9, 4, 3);
    const double n9 = 0.9 * 0.5 + 3.0, d9 = 0.9 * 1.0 + 4.0, f9 = 0.9 * 0.5 + 1.0;
    CHECK(close_enough(nn_ngram_accept_rate(g, 9), n9 / d9) && close_enough(nn_ngram_accept_rate(g, 11), n9 / d9) &&
              close_enough(nn_ngram_next_rate(g, 10), n9 / (n9 + f9)),
          "lengths 9..11 share one acceptance bucket");
    CHECK(nn_ngram_accept_rate(g, 8) == 0.5 && nn_ngram_accept_rate(g, 12) == 0.8,
          "the 9..11 bucket does not leak into its neighbors");

    nn_ngram_record(g, 13, 10, 8);
    const double n13 = 0.9 * 0.8 + 8.0, d13 = 0.9 * 1.0 + 10.0;
    const double f13 = 0.9 * 0.2 + 1.0;
    CHECK(close_enough(nn_ngram_accept_rate(g, 12), n13 / d13) && close_enough(nn_ngram_accept_rate(g, 16), n13 / d13) &&
              close_enough(nn_ngram_next_rate(g, 14), n13 / (n13 + f13)),
          "lengths 12..16 share one acceptance bucket");

    nn_ngram_record(g, 40, 2, 1);
    const double n40 = 0.9 * 0.9 + 1.0, d40 = 0.9 * 1.0 + 2.0, f40 = 0.9 * 0.1 + 1.0;
    CHECK(close_enough(nn_ngram_accept_rate(g, 17), n40 / d40) &&
              close_enough(nn_ngram_accept_rate(g, 1000), n40 / d40) &&
              close_enough(nn_ngram_next_rate(g, 40), n40 / (n40 + f40)),
          "every length from 17 up shares one acceptance bucket");

    nn_ngram_t *h = nn_ngram_new(2, 8);
    double num = 0.5, den = 1.0;
    for (int i = 0; i < 500; i++) {
        nn_ngram_record(h, 5, 10, 8);
        num = 0.9 * num + 8.0;
        den = 0.9 * den + 10.0;
    }
    CHECK(fabs(nn_ngram_accept_rate(h, 5) - 0.8) <= 1e-9, "the estimate converges to accepted/drafted (%.17g)",
          nn_ngram_accept_rate(h, 5));
    CHECK(close_enough(nn_ngram_accept_rate(h, 5), num / den), "the decayed sums match a reference recurrence");

    const double before = nn_ngram_accept_rate(h, 5);
    nn_ngram_record(h, -1, 1, 1);
    nn_ngram_record(h, 5, 1, 2);
    CHECK(nn_ngram_accept_rate(h, 5) == before, "negative lengths and accepted-above-drafted records are ignored");
    nn_ngram_reset(h);
    CHECK(close_enough(nn_ngram_accept_rate(h, 5), before), "reset keeps the acceptance statistics");
    nn_ngram_free(h);
    nn_ngram_free(g);
}

static void test_ancestor_refresh(void) {
    /* "1 2" occurs three times; the third time inside the longer match "7 1 2", which refreshes the
     * shorter suffix too, so a later bare "1 2" drafts what followed the third occurrence */
    const int32_t h[] = {9, 1, 2, 30, 8, 7, 1, 2, 40, 5, 7, 1, 2, 41, 6, 1, 2};
    int32_t out[4];
    nn_ngram_t *g = nn_ngram_new(2, 0);
    CHECK(nn_ngram_push(g, h, sizeof h / sizeof h[0]) == 0, "push three occurrences of a suffix");
    int ml = -1;
    const int n = nn_ngram_draft(g, out, 1, &ml);
    CHECK(n == 1 && ml == 2 && out[0] == 41,
          "a shorter match drafts from the occurrence a longer match last saw (n=%d, match=%d, first=%d)", n, ml,
          out[0]);
    nn_ngram_free(g);
}

static void test_refuse(void) {
    nn_ngram_t *g = nn_ngram_new(2, 0);
    nn_ngram_record(g, 20, 7, 0);
    const double low = nn_ngram_next_rate(g, 20);
    CHECK(low < 0.5, "one full miss at a long match drops its bucket below one half (%.3f)", low);
    double prev = low;
    int rising = 1;
    for (int i = 0; i < 40; i++) {
        nn_ngram_refuse(g, 20);
        const double r = nn_ngram_next_rate(g, 20);
        rising &= r > prev;
        prev = r;
    }
    CHECK(rising && fabs(prev - 0.9) < 0.02, "declined drafts relax the 17+ bucket toward its 0.9 prior (%.3f)", prev);
    nn_ngram_record(g, 4, 3, 3);
    nn_ngram_record(g, 4, 3, 3);
    const double high = nn_ngram_next_rate(g, 4);
    for (int i = 0; i < 60; i++) nn_ngram_refuse(g, 4);
    CHECK(high > 0.8 && fabs(nn_ngram_next_rate(g, 4) - 0.5) < 0.01,
          "and a short bucket toward 0.5, from above as well (%.3f -> %.3f)", high, nn_ngram_next_rate(g, 4));
    const double other = nn_ngram_next_rate(g, 12);
    nn_ngram_refuse(g, 20);
    nn_ngram_refuse(g, -1);
    CHECK(nn_ngram_next_rate(g, 12) == other, "a decline touches only its own bucket");
    nn_ngram_free(g);
}

static void test_reset(void) {
    int32_t h[240], out[16];
    int ml = -1;
    nn_ngram_t *g = nn_ngram_new(2, 0);
    for (int i = 0; i < 200; i++) h[i] = i % 3;
    nn_ngram_push(g, h, 200);
    nn_ngram_reset(g);
    CHECK(nn_ngram_draft(g, out, 16, &ml) == 0 && ml == 0, "reset leaves nothing to draft from");

    g_rng = 77;
    for (int i = 0; i < 240; i++) {
        h[i] = (int32_t)(rnd() % 3);
        nn_ngram_push(g, h + i, 1);
    }
    nn_ngram_reset(g);
    CHECK(nn_ngram_draft(g, out, 16, &ml) == 0 && ml == 0, "a second reset drops the replacement stream too");
    nn_ngram_free(g);
}

int main(int argc, char **argv) {
    (void)argv;
    if (argc > 1) return 2;
    test_edges();
    test_long_copy();
    test_latest_occurrence();
    test_prev_fallback();
    test_clone_random();
    test_truncate_fresh();
    test_accept();
    test_ancestor_refresh();
    test_refuse();
    test_reset();
    printf(g_fail ? "FAILED %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
