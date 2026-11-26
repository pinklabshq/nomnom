/* spec - greedy speculative verify planning and the adaptive row-cost gate. The plan is the accepted
 * draft prefix followed by the target model's own bonus token; costs are relative to one decode step. */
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

int nn_spec_verify_pays(int rows, int drafted, double rate, float min_accepted) {
    const double accepted = rate * drafted;
    return accepted >= min_accepted && 1.0 + accepted > (double)nn_spec_step_cost(rows);
}

void nn_spec_trim_drafts(int *drafted, const double *rate, int n, float min_accepted) {
    int total = n;
    for (int i = 0; i < n; i++) total += drafted[i];
    while (total > NN_SPEC_MAX_ROWS) {
        int worst = -1;
        double worst_marg = 0;
        for (int i = 0; i < n; i++) {
            if (!drafted[i]) continue;
            const double marg = pow(rate[i], drafted[i]);
            if (worst < 0 || marg < worst_marg || (marg == worst_marg && drafted[i] > drafted[worst])) {
                worst = i;
                worst_marg = marg;
            }
        }
        if (worst < 0) break;
        drafted[worst]--;
        total--;
        if (drafted[worst] &&
            !nn_spec_verify_pays(drafted[worst] + 1, drafted[worst], rate[worst], min_accepted)) {
            total -= drafted[worst];
            drafted[worst] = 0;
        }
    }
}
