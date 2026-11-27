/* spec - speculative verify planning and the adaptive row-cost gate. Greedy's plan is the accepted draft
 * prefix followed by the target model's own bonus token; costs are relative to one decode step. */
#include "sample/spec.h"

#include <math.h>

void nn_spec_plan_greedy(nn_spec_plan_t *out, const int32_t *drafts, int n, const int32_t *pick) {
    int a = 0;
    while (a < n && pick[a] == drafts[a]) a++;
    out->n = 0;
    for (int i = 0; i < a; i++) out->tok[out->n++] = drafts[i];
    out->tok[out->n++] = pick[a];
    out->drafted = n;
    out->accepted = a;
}

int nn_spec_plan_sampled(nn_spec_plan_t *out,
                         const int32_t *drafts,
                         int n,
                         nn_spec_sampled_pick_t pick,
                         void *user,
                         int *done) {
    if (!out || !pick || n < 0 || n >= NN_SPEC_MAX_ROWS) return 1;
    *out = (nn_spec_plan_t){.drafted = n};
    if (done) *done = 0;
    for (int row = 0;; row++) {
        int32_t t = -1;
        int d = 0;
        const int rc = pick(user, row, &t, &d);
        if (t < 0) return rc ? rc : 1;
        out->tok[out->n++] = t;
        const int match = row < n && t == drafts[row];
        out->accepted += match;
        if (done) *done = d;
        if (rc || d || row == n || !match) return rc;
    }
}

float nn_spec_step_cost(int rows) {
    static const struct {
        int rows;
        float cost;
    } tab[] = {{2, 1.44f}, {3, 1.69f}, {4, 1.89f}, {6, 2.39f}, {8, 2.70f}, {12, 3.88f}, {16, 4.49f}};
    if (rows <= 1) return 1.0f;
    if (rows <= tab[0].rows) return tab[0].cost;
    const int nt = (int)(sizeof tab / sizeof tab[0]);
    for (int i = 1; i < nt; i++) {
        if (rows <= tab[i].rows) {
            const float span = (float)(tab[i].rows - tab[i - 1].rows);
            return tab[i - 1].cost + (tab[i].cost - tab[i - 1].cost) * (rows - tab[i - 1].rows) / span;
        }
    }
    return tab[nt - 2].cost + (tab[nt - 1].cost - tab[nt - 2].cost) * (rows - tab[nt - 2].rows) /
                                  (float)(tab[nt - 1].rows - tab[nt - 2].rows);
}

int nn_spec_pick_drafts(int avail, double p, float min_accepted) {
    int best = 0;
    double best_v = 1.0, e = 0.0, pk = 1.0;
    for (int n = 1; n <= avail; n++) {
        pk *= p;
        e += pk;
        if (e < (double)min_accepted) continue;
        const double v = (1.0 + e) / (double)nn_spec_step_cost(n + 1);
        if (v > best_v) {
            best_v = v;
            best = n;
        }
    }
    return best;
}

void nn_spec_pick_batch(const int *avail, const double *p, int n, float min_accepted, int *drafted) {
    enum { M = NN_SPEC_MAX_ROWS };
    /* best[i][m]: the most expected accepted drafts streams 0..i-1 yield with m drafts in all; take[i][m]:
     * stream i-1's share of that best. A stream's count must yield min_accepted or be zero. */
    double best[M + 1][M + 1];
    int take[M + 1][M + 1];
    const int room = M - n;
    for (int m = 0; m <= room; m++) best[0][m] = m ? -1.0 : 0.0;
    for (int i = 1; i <= n; i++) {
        for (int m = 0; m <= room; m++) {
            best[i][m] = best[i - 1][m];
            take[i][m] = 0;
            double e = 0.0, pk = 1.0;
            for (int d = 1; d <= avail[i - 1] && d <= m; d++) {
                pk *= p[i - 1];
                e += pk;
                if (e < (double)min_accepted || best[i - 1][m - d] < 0.0) continue;
                if (best[i - 1][m - d] + e > best[i][m]) {
                    best[i][m] = best[i - 1][m - d] + e;
                    take[i][m] = d;
                }
            }
        }
    }
    int pick = 0;
    double pick_v = (double)n / (double)nn_spec_step_cost(n);
    for (int m = 1; m <= room; m++) {
        if (best[n][m] < 0.0) continue;
        const double v = ((double)n + best[n][m]) / (double)nn_spec_step_cost(n + m);
        if (v > pick_v) {
            pick_v = v;
            pick = m;
        }
    }
    for (int i = n; i >= 1; i--) {
        drafted[i - 1] = take[i][pick];
        pick -= take[i][pick];
    }
}
