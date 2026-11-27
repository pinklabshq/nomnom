/* t_spec_plan - greedy and sampled speculative verify token accounting; the row-cost table; the
 * single-stream draft gate; and the shared-step draft split, against brute force. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "sample/spec.h"

#include "check.h"

static int same(const nn_spec_plan_t *p, const int32_t *ids, int n) {
    if (p->n != n) return 0;
    for (int i = 0; i < n; i++)
        if (p->tok[i] != ids[i]) return 0;
    return 1;
}

typedef struct {
    const int32_t *ids;
    const int *stop;
    int at, rows[NN_SPEC_MAX_ROWS];
} script_t;

static int script_pick(void *user, int row, int32_t *tok, int *done) {
    script_t *s = user;
    s->rows[s->at++] = row;
    *tok = s->ids[row];
    *done = s->stop ? s->stop[row] : 0;
    return 0;
}

static int rows_are(const script_t *s, const int *rows, int n) {
    if (s->at != n) return 0;
    for (int i = 0; i < n; i++)
        if (s->rows[i] != rows[i]) return 0;
    return 1;
}

static int fail_pick(void *user, int row, int32_t *tok, int *done) {
    (void)user;
    (void)row;
    *tok = 55;
    *done = 0;
    return -7;
}

/* expected accepted drafts of d drafts each accepted with chance p given the ones before it */
static double expect_acc(double p, int d) {
    double e = 0, pk = 1;
    for (int k = 0; k < d; k++) e += pk *= p;
    return e;
}

int main(void) {
    const int32_t drafts[] = {11, 12, 13};
    {
        const int32_t pick[] = {40, 41, 42, 43};
        nn_spec_plan_t p;
        nn_spec_plan_greedy(&p, drafts, 3, pick);
        CHECK(p.accepted == 0 && p.drafted == 3 && same(&p, (const int32_t[]){40}, 1),
              "rejection at the first draft emits only the bonus");
    }
    {
        const int32_t pick[] = {11, 12, 42, 43};
        nn_spec_plan_t p;
        nn_spec_plan_greedy(&p, drafts, 3, pick);
        CHECK(p.accepted == 2 && same(&p, (const int32_t[]){11, 12, 42}, 3),
              "a mid-run rejection emits the accepted prefix and its bonus");
    }
    {
        const int32_t pick[] = {11, 12, 13, 44};
        nn_spec_plan_t p;
        nn_spec_plan_greedy(&p, drafts, 3, pick);
        CHECK(p.accepted == 3 && same(&p, (const int32_t[]){11, 12, 13, 44}, 4),
              "full acceptance emits every draft and the last row's bonus");
    }
    {
        const int32_t ids[] = {40, 41, 42, 43};
        script_t sc = {ids, NULL, 0, {0}};
        nn_spec_plan_t p;
        int done = -1;
        CHECK(nn_spec_plan_sampled(&p, drafts, 3, script_pick, &sc, &done) == 0 && p.accepted == 0 &&
                  p.drafted == 3 && same(&p, (const int32_t[]){40}, 1) && done == 0 &&
                  rows_are(&sc, (const int[]){0}, 1),
              "sampled rejection at the first draft emits only the sampled token");
    }
    {
        const int32_t ids[] = {11, 12, 13, 44};
        script_t sc = {ids, NULL, 0, {0}};
        nn_spec_plan_t p;
        int done = -1;
        CHECK(nn_spec_plan_sampled(&p, drafts, 3, script_pick, &sc, &done) == 0 && p.accepted == 3 &&
                  same(&p, (const int32_t[]){11, 12, 13, 44}, 4) && done == 0 &&
                  rows_are(&sc, (const int[]){0, 1, 2, 3}, 4),
              "sampled full acceptance emits every draft and the bonus in row order");
    }
    {
        const int32_t ids[] = {11, 12, 13, 44};
        const int stop[] = {0, 1, 0, 0};
        script_t sc = {ids, stop, 0, {0}};
        nn_spec_plan_t p;
        int done = -1;
        CHECK(nn_spec_plan_sampled(&p, drafts, 3, script_pick, &sc, &done) == 0 && p.accepted == 2 &&
                  same(&p, (const int32_t[]){11, 12}, 2) && done == 1 && rows_are(&sc, (const int[]){0, 1}, 2),
              "done inside an accepted sampled run stops emission there");
    }
    {
        const int32_t ids[] = {11, 42, 13, 44};
        script_t sc = {ids, NULL, 0, {0}};
        nn_spec_plan_t p;
        int done = -1;
        CHECK(nn_spec_plan_sampled(&p, drafts, 3, script_pick, &sc, &done) == 0 && p.accepted == 1 &&
                  same(&p, (const int32_t[]){11, 42}, 2) && rows_are(&sc, (const int[]){0, 1}, 2),
              "sampled picks never continue past the first mismatch");
    }
    {
        nn_spec_plan_t p;
        CHECK(nn_spec_plan_sampled(&p, drafts, 3, fail_pick, NULL, NULL) == -7 && p.n == 1 && p.tok[0] == 55,
              "a sampled token stays in the plan when pushing it fails");
    }
    CHECK(fabsf(nn_spec_step_cost(1) - 1.0f) < 1e-6f && fabsf(nn_spec_step_cost(2) - 1.44f) < 1e-6f &&
              fabsf(nn_spec_step_cost(3) - 1.69f) < 1e-6f && fabsf(nn_spec_step_cost(4) - 1.89f) < 1e-6f &&
              fabsf(nn_spec_step_cost(6) - 2.39f) < 1e-6f && fabsf(nn_spec_step_cost(8) - 2.70f) < 1e-6f,
          "the measured row-cost table is exact at rows 1, 2, 3, 4, 6 and 8");
    CHECK(fabsf(nn_spec_step_cost(12) - 3.88f) < 1e-6f && fabsf(nn_spec_step_cost(16) - 4.49f) < 1e-6f,
          "and at rows 12 and 16");
    CHECK(fabsf(nn_spec_step_cost(5) - 2.14f) < 1e-6f && fabsf(nn_spec_step_cost(7) - 2.545f) < 1e-6f &&
              fabsf(nn_spec_step_cost(20) - 5.1f) < 1e-5f,
          "row costs interpolate between measurements and extrapolate past row count 8");
    CHECK(nn_spec_pick_drafts(7, 0.0, 0.0f) == 0 && nn_spec_pick_drafts(0, 0.9, 0.5f) == 0,
          "no drafts are verified when none can be accepted or none are available");
    CHECK(nn_spec_pick_drafts(15, 0.99, 0.5f) == 15, "a near-certain draft run verifies every draft");
    {
        const int n = nn_spec_pick_drafts(15, 0.6, 0.5f);
        double e = 0, pk = 1, best = 0;
        int want = 0;
        for (int k = 1; k <= 15; k++) {
            pk *= 0.6;
            e += pk;
            const double v = (1 + e) / nn_spec_step_cost(k + 1);
            if (e >= 0.5 && v > 1 && v > best) best = v, want = k;
        }
        CHECK(n == want && n > 0 && n < 15, "a middling rate picks the best expected tokens per cost (%d, want %d)", n,
              want);
    }
    CHECK(nn_spec_pick_drafts(15, 0.3, 0.5f) == 0, "a low rate pays for no verify step");
    CHECK(nn_spec_pick_drafts(3, 0.6, 2.0f) == 0, "the accepted-draft minimum still applies");

    int one_same = 1;
    for (int a = 0; a <= 15; a++)
        for (int pi = 0; pi <= 20; pi++)
            for (int mi = 0; mi < 3; mi++) {
                const double p = pi / 20.0;
                const float mins[3] = {0.0f, 0.5f, 2.0f};
                int d = -1;
                nn_spec_pick_batch(&a, &p, 1, mins[mi], &d);
                one_same &= d == nn_spec_pick_drafts(a, p, mins[mi]);
            }
    CHECK(one_same, "one stream's batch pick equals nn_spec_pick_drafts");

    uint64_t lcg = 12345;
    int exact = 1, feasible = 1, trials = 0;
    for (int t = 0; t < 400; t++) {
        const int n = 1 + t % 4;
        int avail[4];
        double p[4];
        for (int i = 0; i < n; i++) {
            lcg = lcg * 6364136223846793005ull + 1442695040888963407ull;
            avail[i] = (int)(lcg >> 60) % 7;
            p[i] = (double)((lcg >> 20) & 1023) / 1023.0;
        }
        const float mins[3] = {0.0f, 0.5f, 1.2f};
        const float min_acc = mins[t % 3];
        int got[4];
        nn_spec_pick_batch(avail, p, n, min_acc, got);
        double bestv = (double)n / nn_spec_step_cost(n), gotv = -1;
        int d[4] = {0};
        for (;;) {
            int rows = n, ok = 1;
            double tokens = n;
            for (int i = 0; i < n; i++) {
                const double e = expect_acc(p[i], d[i]);
                if (d[i] && e < min_acc) ok = 0;
                rows += d[i];
                tokens += e;
            }
            if (ok && rows <= NN_SPEC_MAX_ROWS) {
                const double v = tokens / nn_spec_step_cost(rows);
                if (v > bestv) bestv = v;
                if (!memcmp(d, got, (size_t)n * sizeof *d)) gotv = v;
            }
            int i = 0;
            while (i < n && ++d[i] > avail[i]) d[i++] = 0;
            if (i == n) break;
        }
        int none = 1;
        for (int i = 0; i < n; i++) none &= got[i] == 0;
        if (none) gotv = (double)n / nn_spec_step_cost(n);
        feasible &= gotv >= 0;
        exact &= fabs(gotv - bestv) <= 1e-12;
        trials++;
    }
    CHECK(feasible && exact, "the batch pick is the best split over %d brute-forced cases", trials);
    {
        const int avail[4] = {15, 15, 15, 15};
        const double p[4] = {0.97, 0.97, 0.97, 0.97};
        int got[4];
        nn_spec_pick_batch(avail, p, 4, 0.5f, got);
        CHECK(got[0] + got[1] + got[2] + got[3] == NN_SPEC_MAX_ROWS - 4 && got[0] == 3 && got[3] == 3,
              "near-certain streams share the row cap evenly (%d %d %d %d)", got[0], got[1], got[2], got[3]);
        const int one[2] = {1, 6};
        const double pp[2] = {0.45, 0.9};
        int g2[2];
        nn_spec_pick_batch(one, pp, 2, 0.5f, g2);
        CHECK(g2[0] == 0 && g2[1] > 0, "a stream whose drafts cannot reach the minimum verifies none (%d %d)", g2[0],
              g2[1]);
    }
    printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
