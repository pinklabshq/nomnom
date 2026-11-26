/* t_ngram - the prompt-lookup drafter against a brute-force suffix search on random token streams:
 * edge cases, repeated pushes, truncation, and the decayed per-match-length acceptance estimate. */
#include "sample/ngram.h"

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

static int ref_draft(const int32_t *h, size_t L, int min_n, int max_n, int32_t *out, int max_draft, int *match_len) {
    *match_len = 0;
    int top = max_n;
    if ((size_t)top > L) top = (int)L;
    for (int len = top; len >= min_n; len--) {
        const size_t ulen = (size_t)len;
        const size_t suf = L - ulen;
        size_t best = SIZE_MAX;
        for (size_t p = 0; p < suf; p++)
            if (memcmp(h + p, h + suf, ulen * sizeof *h) == 0) best = p;
        if (best == SIZE_MAX) continue;
        *match_len = len;
        if (max_draft <= 0) return 0;
        const size_t avail = L - (best + ulen);
        const size_t k = (size_t)max_draft < avail ? (size_t)max_draft : avail;
        memcpy(out, h + best + ulen, k * sizeof *out);
        return (int)k;
    }
    return 0;
}

static int
check_one(const nn_ngram_t *g, const int32_t *h, size_t L, int min_n, int max_n, int max_draft, const char *label) {
    int32_t got[128], want[128];
    if (max_draft > (int)(sizeof got / sizeof got[0])) max_draft = (int)(sizeof got / sizeof got[0]);
    int gm = -1, wm = -1;
    const int gn = nn_ngram_draft(g, got, max_draft, &gm);
    const int wn = ref_draft(h, L, min_n, max_n, want, max_draft, &wm);
    if (gn == wn && gm == wm && (gn <= 0 || memcmp(got, want, (size_t)gn * sizeof *got) == 0)) return 1;
    printf("FAIL - %s: L=%zu min_n=%d max_n=%d max_draft=%d got n=%d match=%d want n=%d match=%d\n", label, L, min_n,
           max_n, max_draft, gn, gm, wn, wm);
    if (gn > 0) {
        printf("       got :");
        for (int i = 0; i < gn; i++) printf(" %d", got[i]);
        printf("\n");
    }
    if (wn > 0) {
        printf("       want:");
        for (int i = 0; i < wn; i++) printf(" %d", want[i]);
        printf("\n");
    }
    return 0;
}

static void test_edges(void) {
    int32_t out[16];
    int ml = -1;

    nn_ngram_t *g = nn_ngram_new(2, 8);
    CHECK(g != NULL, "new(2, 8)");
    CHECK(nn_ngram_draft(g, out, 16, &ml) == 0 && ml == 0, "empty history drafts nothing and matches nothing");
    CHECK(nn_ngram_push(g, NULL, 0) == 0, "push of zero tokens is a no-op");
    CHECK(nn_ngram_draft(g, out, 16, &ml) == 0 && ml == 0, "zero-token push leaves the history empty");

    const int32_t one = 7;
    CHECK(nn_ngram_push(g, &one, 1) == 0, "push one token");
    CHECK(nn_ngram_draft(g, out, 16, &ml) == 0 && ml == 0, "history shorter than min_n drafts nothing");
    CHECK(nn_ngram_push(g, &one, 1) == 0, "push the token again");
    CHECK(nn_ngram_draft(g, out, 16, &ml) == 0 && ml == 0, "no earlier occurrence below min_n");
    nn_ngram_free(g);

    const int32_t a[] = {1, 2, 3, 4, 1, 2, 3};
    g = nn_ngram_new(2, 3);
    CHECK(nn_ngram_push(g, a, sizeof a / sizeof a[0]) == 0, "push the overlapping fixture");
    CHECK(nn_ngram_draft(g, out, 10, &ml) == 4 && ml == 3, "longest suffix match copies 4 of the 10 asked (%d, %d)",
          nn_ngram_draft(g, out, 10, &ml), ml);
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
    CHECK(nn_ngram_draft(g, out, 100, &ml) == 3 && ml == 2 && out[0] == 3 && out[1] == 1 && out[2] == 2,
          "match at the very end copies only the tokens that follow it");
    nn_ngram_free(g);

    const int32_t c[] = {1, 2, 3};
    g = nn_ngram_new(2, 3);
    CHECK(nn_ngram_push(g, c, sizeof c / sizeof c[0]) == 0, "push a history with no repeat");
    CHECK(nn_ngram_draft(g, out, 8, &ml) == 0 && ml == 0, "no earlier occurrence drafts nothing");
    nn_ngram_free(g);

    const int32_t d[] = {0, 1, 2, 3, 9, 0, 1, 2, 3};
    g = nn_ngram_new(0, 0);
    CHECK(g != NULL, "new(0, 0) takes the 2 and 8 defaults");
    CHECK(nn_ngram_push(g, d, sizeof d / sizeof d[0]) == 0, "push the default-config fixture");
    ml = -1;
    CHECK(nn_ngram_draft(g, out, 8, &ml) == 5 && ml == 4 && out[0] == 9 && out[4] == 3,
          "defaults find the 4-token match");
    nn_ngram_free(g);
}

static void test_random(void) {
    enum { MAXL = 5000 };
    static int32_t h[MAXL];
    static const int vocab[] = {2, 3, 16};
    static const int cfgs[][2] = {{2, 2}, {2, 8}, {1, 4}, {3, 8}};
    int bad = 0, checks = 0, pushes = 0;

    for (size_t vi = 0; vi < sizeof vocab / sizeof vocab[0]; vi++) {
        for (int seed = 0; seed < 8; seed++) {
            for (size_t ci = 0; ci < sizeof cfgs / sizeof cfgs[0]; ci++) {
                const int mn = cfgs[ci][0], mx = cfgs[ci][1];
                nn_ngram_t *g = nn_ngram_new(mn, mx);
                g_rng = 0x9e3779b97f4a7c15ull ^ (uint64_t)vi * 0x100000001b3ull ^ (uint64_t)seed * 7919u ^
                        (uint64_t)ci * 104729u;
                size_t L = 0;
                while (L < MAXL) {
                    size_t chunk = 1 + rnd() % 13;
                    if (chunk > MAXL - L) chunk = MAXL - L;
                    for (size_t i = 0; i < chunk; i++) h[L + i] = (int32_t)(rnd() % (uint32_t)vocab[vi]);
                    if (nn_ngram_push(g, h + L, chunk) != 0) {
                        printf("FAIL - push failed at L=%zu\n", L);
                        bad++;
                    }
                    pushes++;
                    L += chunk;
                    if (L < 40 || rnd() % 5 == 0 || L == MAXL) {
                        const int md = checks % 9 == 0 ? 0 : checks % 5 == 0 ? 1 : 32;
                        if (!check_one(g, h, L, mn, mx, md, "random")) bad++;
                        checks++;
                    }
                }
                const int mds[] = {0, 1, 7, 64};
                for (size_t mi = 0; mi < sizeof mds / sizeof mds[0]; mi++) {
                    if (!check_one(g, h, L, mn, mx, mds[mi], "random final")) bad++;
                    checks++;
                }
                nn_ngram_free(g);
            }
        }
    }
    CHECK(bad == 0, "random streams match brute force (%d bad, %d checks, %d pushes)", bad, checks, pushes);
}

static void test_truncate(void) {
    enum { MAXL = 3000 };
    static int32_t h[MAXL];
    static const int cfgs[][2] = {{2, 8}, {1, 3}, {3, 5}};
    int bad = 0, checks = 0;

    for (int seed = 0; seed < 8; seed++) {
        for (size_t ci = 0; ci < sizeof cfgs / sizeof cfgs[0]; ci++) {
            const int mn = cfgs[ci][0], mx = cfgs[ci][1];
            nn_ngram_t *g = nn_ngram_new(mn, mx);
            g_rng = 0x123456789abcdefull ^ (uint64_t)seed * 0x9e3779b97f4a7c15ull ^ (uint64_t)ci * 40503u;
            size_t L = 0;
            while (L < 2000) {
                size_t chunk = 1 + rnd() % 11;
                if (chunk > 2000 - L) chunk = 2000 - L;
                for (size_t i = 0; i < chunk; i++) h[L + i] = (int32_t)(rnd() % 5);
                if (nn_ngram_push(g, h + L, chunk) != 0) bad++;
                L += chunk;
            }
            for (int rep = 0; rep < 40; rep++) {
                const size_t n = (size_t)(rnd() % (uint32_t)(L + 1));
                nn_ngram_truncate(g, n);
                L = n;
                const int mds[] = {0, 1, 17};
                for (size_t mi = 0; mi < sizeof mds / sizeof mds[0]; mi++) {
                    if (!check_one(g, h, L, mn, mx, mds[mi], "after truncate")) bad++;
                    checks++;
                }
                nn_ngram_truncate(g, L + 3);
                if (!check_one(g, h, L, mn, mx, 17, "after longer truncate")) bad++;
                checks++;

                size_t chunk = 1 + rnd() % 17;
                if (chunk > MAXL - L) chunk = MAXL - L;
                for (size_t i = 0; i < chunk; i++) h[L + i] = (int32_t)(rnd() % 5);
                if (chunk > 0 && nn_ngram_push(g, h + L, chunk) != 0) bad++;
                L += chunk;
                if (!check_one(g, h, L, mn, mx, 9, "after re-push")) bad++;
                checks++;
            }
            nn_ngram_truncate(g, 0);
            if (!check_one(g, h, 0, mn, mx, 9, "truncate to empty")) bad++;
            checks++;
            nn_ngram_free(g);
        }
    }
    CHECK(bad == 0, "truncate and re-push keep the index consistent (%d bad, %d checks)", bad, checks);
}

static void test_accept(void) {
    nn_ngram_t *g = nn_ngram_new(2, 8);
    CHECK(nn_ngram_accept_rate(g, 2) == 0.5, "accept rate starts at the 0.5 prior");
    CHECK(nn_ngram_accept_rate(g, 0) == 0.5 && nn_ngram_accept_rate(g, 8) == 0.5, "every length starts at 0.5");

    nn_ngram_record(g, 2, 4, 3);
    const double num1 = 0.9 * 0.5 + 3.0, den1 = 0.9 * 1.0 + 4.0;
    CHECK(fabs(nn_ngram_accept_rate(g, 2) - num1 / den1) <= 1e-15, "one record follows 0.9 * prior + counts");
    CHECK(nn_ngram_accept_rate(g, 3) == 0.5, "recording one match length leaves the others at 0.5");

    double num = 0.5, den = 1.0;
    for (int i = 0; i < 50; i++) {
        const int drafted = 1 + i % 9, accepted = (i * 7) % (drafted + 1);
        nn_ngram_record(g, 5, drafted, accepted);
        num = 0.9 * num + accepted;
        den = 0.9 * den + drafted;
    }
    CHECK(fabs(nn_ngram_accept_rate(g, 5) - num / den) <= 1e-12, "a record sequence matches the decayed sums");
    CHECK(nn_ngram_accept_rate(g, 2) == num1 / den1, "other lengths keep their own sums");

    for (int i = 0; i < 500; i++) nn_ngram_record(g, 4, 10, 8);
    CHECK(fabs(nn_ngram_accept_rate(g, 4) - 0.8) <= 1e-9, "the estimate converges to accepted/drafted (%.17g)",
          nn_ngram_accept_rate(g, 4));

    CHECK(nn_ngram_next_rate(g, 7) == 0.5, "the next-draft rate starts at 0.5");
    nn_ngram_record(g, 7, 8, 8);
    CHECK(fabs(nn_ngram_next_rate(g, 7) - (0.9 * 0.5 + 8) / (0.9 * 0.5 + 8 + 0.9 * 0.5)) <= 1e-15,
          "a fully accepted window counts its drafts and no rejection");
    nn_ngram_record(g, 7, 8, 2);
    const double nn7 = 0.9 * (0.9 * 0.5 + 8) + 2, nf7 = 0.9 * 0.9 * 0.5 + 1;
    CHECK(fabs(nn_ngram_next_rate(g, 7) - nn7 / (nn7 + nf7)) <= 1e-15, "a rejected window adds one rejection");

    nn_ngram_t *h = nn_ngram_new(2, 8);
    nn_ngram_record(h, 6, 0, 0);
    CHECK(nn_ngram_accept_rate(h, 6) == 0.5, "a zero-drafted record keeps the prior ratio");
    nn_ngram_record(h, 7, 3, 2);
    const double before = nn_ngram_accept_rate(h, 6);
    nn_ngram_record(h, 99, 1, 1);
    nn_ngram_record(h, -1, 1, 1);
    CHECK(nn_ngram_accept_rate(h, 6) == before, "out-of-range lengths are ignored");
    CHECK(nn_ngram_accept_rate(h, -1) == 0.5 && nn_ngram_accept_rate(h, 99) == 0.5,
          "out-of-range rates return the 0.5 prior");

    nn_ngram_push(h, NULL, 0);
    nn_ngram_reset(h);
    CHECK(nn_ngram_accept_rate(h, 7) == nn_ngram_accept_rate(h, 7), "reset keeps the acceptance statistics");
    CHECK(fabs(nn_ngram_accept_rate(h, 7) - (0.9 * 0.5 + 2.0) / (0.9 * 1.0 + 3.0)) <= 1e-15,
          "the recorded rate survives reset");
    nn_ngram_free(h);
    nn_ngram_free(g);
}

static void test_reset(void) {
    nn_ngram_t *g = nn_ngram_new(2, 8);
    int32_t h[400], out[16];
    int m = -1;
    for (int i = 0; i < 200; i++) h[i] = i % 3;
    nn_ngram_push(g, h, 200);
    nn_ngram_reset(g);
    CHECK(nn_ngram_draft(g, out, 16, &m) == 0 && m == 0, "reset leaves nothing to draft from");
    g_rng = 77;
    int bad = 0;
    for (int i = 0; i < 400; i++) {
        h[i] = (int32_t)(rnd() % 3);
        nn_ngram_push(g, h + i, 1);
        bad += !check_one(g, h, (size_t)i + 1, 2, 8, 16, "after reset");
    }
    CHECK(bad == 0, "drafts after reset match brute force over the new stream only");
    nn_ngram_record(g, 3, 1, 2);
    CHECK(nn_ngram_accept_rate(g, 3) == 0.5, "a record with more accepted than drafted is ignored");
    nn_ngram_free(g);
}

int main(int argc, char **argv) {
    (void)argv;
    if (argc > 1) return 2;
    test_edges();
    test_random();
    test_truncate();
    test_accept();
    test_reset();
    printf(g_fail ? "FAILED %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
