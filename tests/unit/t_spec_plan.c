/* t_spec_plan - greedy speculative verify emits the accepted draft prefix and the target model's bonus token. */
#include <math.h>
#include <stdio.h>

#include "sample/spec.h"

#include "check.h"

static int same(const nn_spec_plan_t *p, const int32_t *ids, int n) {
    if (p->n != n) return 0;
    for (int i = 0; i < n; i++)
        if (p->tok[i] != ids[i]) return 0;
    return 1;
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
    CHECK(fabsf(nn_spec_step_cost(1) - 1.0f) < 1e-6f && fabsf(nn_spec_step_cost(2) - 1.44f) < 1e-6f &&
              fabsf(nn_spec_step_cost(3) - 1.69f) < 1e-6f && fabsf(nn_spec_step_cost(4) - 1.89f) < 1e-6f &&
              fabsf(nn_spec_step_cost(6) - 2.39f) < 1e-6f && fabsf(nn_spec_step_cost(8) - 2.70f) < 1e-6f,
          "the measured row-cost table is exact at rows 1, 2, 3, 4, 6 and 8");
    CHECK(fabsf(nn_spec_step_cost(12) - 3.88f) < 1e-6f && fabsf(nn_spec_step_cost(16) - 4.49f) < 1e-6f,
          "and at rows 12 and 16");
    CHECK(fabsf(nn_spec_step_cost(5) - 2.14f) < 1e-6f && fabsf(nn_spec_step_cost(7) - 2.545f) < 1e-6f &&
              fabsf(nn_spec_step_cost(20) - 5.1f) < 1e-5f,
          "row costs interpolate between measurements and extrapolate past row count 8");
    CHECK(nn_spec_verify_pays(4, 3, 0.5, 0.5f) && !nn_spec_verify_pays(4, 2, 0.4, 0.5f) &&
              nn_spec_verify_pays(2, 1, 0.5, 0.5f),
          "the gate compares expected emitted tokens with the row cost");
    CHECK(!nn_spec_verify_pays(2, 1, (double)nn_spec_step_cost(2) - 1.0, 0) && !nn_spec_verify_pays(2, 1, 0.4, 0.5f) &&
              nn_spec_verify_pays(2, 1, 0.45, 0.44f),
          "the gate requires strictly more than cost and at least the accepted-draft minimum");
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
    printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
