/* t_kl - the KL reference arithmetic in apps/nomnom/kl.c: log-sum-exp and top-k with ties against
 * numpy values and brute force, the top-k lower bound on KL(ref || new) including the tail term, the
 * exact-zero self comparison and the quantile index rule. */
#include "../../apps/nomnom/kl.c"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "check.h"

/* LCG shared with the numpy reference: s = s * 6364136223846793005 + 1442695040888963407 mod 2^64,
 * value = ((s >> 40) / 2^24) * 20 - 10 stored as float32. */
static uint64_t g_lcg;

static uint64_t lcg_next(void) {
    g_lcg = g_lcg * 6364136223846793005ull + 1442695040888963407ull;
    return g_lcg;
}

static void lcg_seed(uint64_t s) { g_lcg = s; }

static float lcg_val(void) { return (float)((double)(lcg_next() >> 40) / 16777216.0 * 20.0 - 10.0); }

static void make_rows(int V, float *r, float *n) {
    lcg_seed(1);
    for (int i = 0; i < V; i++) r[i] = lcg_val();
    lcg_seed(2);
    for (int i = 0; i < V; i++) {
        const float p = 0.3f * lcg_val();
        n[i] = r[i] + p;
    }
}

/* lse and kl_div for V = 1000, R seeded 1, N = R + 0.3 * (seed 2), all in float64 with numpy:
 * lse(x) = max + log(sum exp(x - max)), top-k by descending value with ties to the lower index,
 * kl from the formula in kl.h, and the exact full KL over all 1000 positions. */
#define REF_LSE_R 13.920333781491399
#define REF_LSE_N 15.013883692055801
#define REF_FULL_KL 1.1130497966063793

static const int g_ks[] = {1, 8, 64, 1000};
static const double g_kl[] = {
    0.033375514166315901,
    0.18533074895415594,
    0.76443505248053567,
    1.113049796606379,
};

static void test_numpy(void) {
    enum { V = 1000 };
    float r[V], n[V];
    make_rows(V, r, n);
    const double lse_r = kl_lse(r, V), lse_n = kl_lse(n, V);
    CHECK(fabs(lse_r - REF_LSE_R) <= 1e-12 * fabs(REF_LSE_R), "lse(R) %.17g", lse_r);
    CHECK(fabs(lse_n - REF_LSE_N) <= 1e-12 * fabs(REF_LSE_N), "lse(N) %.17g", lse_n);

    int32_t ids[V];
    float vals[V];
    double prev = -1.0;
    for (size_t j = 0; j < sizeof g_ks / sizeof g_ks[0]; j++) {
        const int k = g_ks[j];
        kl_topk(r, V, k, ids, vals);
        double pt;
        const double got = kl_div(ids, vals, k, lse_r, n, lse_n, &pt);
        CHECK(fabs(got - g_kl[j]) <= 1e-10, "kl_div k=%d %.17g matches numpy", k, got);
        CHECK(got >= prev, "kl_div nondecreasing at k=%d (%.17g after %.17g)", k, got, prev);
        prev = got;
    }

    kl_topk(r, V, V, ids, vals);
    double pt;
    const double full = kl_div(ids, vals, V, lse_r, n, lse_n, &pt);
    CHECK(fabs(full - REF_FULL_KL) <= 1e-10, "k=V equals the full KL (%.17g)", full);
}

static void test_self(void) {
    enum { V = 1000 };
    float r[V];
    lcg_seed(1);
    for (int i = 0; i < V; i++) r[i] = lcg_val();
    const double lse = kl_lse(r, V);
    int32_t ids[V];
    float vals[V];
    for (size_t j = 0; j < sizeof g_ks / sizeof g_ks[0]; j++) {
        const int k = g_ks[j];
        kl_topk(r, V, k, ids, vals);
        double pt1, pt2;
        const double a = kl_div(ids, vals, k, lse, r, lse, &pt1);
        const double b = kl_div(ids, vals, k, lse, r, lse, &pt2);
        CHECK(a == 0.0 && b == 0.0, "self comparison at k=%d is exactly zero", k);
        CHECK(pt1 == pt2, "self p_tail at k=%d is stable (%.17g)", k, pt1);
    }
}

static void brute_topk(const float *x, int n, int k, int32_t *ids, float *vals) {
    char *used = calloc((size_t)n, 1);
    for (int j = 0; j < k; j++) {
        int best = -1;
        for (int i = 0; i < n; i++) {
            if (used[i]) continue;
            if (best < 0 || x[i] > x[best]) best = i;
        }
        used[best] = 1;
        ids[j] = best;
        vals[j] = x[best];
    }
    free(used);
}

static void test_topk_ties(void) {
    const float x[] = {1, 3, 3, 2, 3, 0};
    int32_t ids[6];
    float vals[6];
    kl_topk(x, 6, 4, ids, vals);
    CHECK(ids[0] == 1 && ids[1] == 2 && ids[2] == 4 && ids[3] == 3, "k=4 tie ids %d %d %d %d", ids[0], ids[1], ids[2],
          ids[3]);
    CHECK(vals[0] == 3 && vals[1] == 3 && vals[2] == 3 && vals[3] == 2, "k=4 tie vals");
    kl_topk(x, 6, 6, ids, vals);
    const int32_t want[] = {1, 2, 4, 3, 0, 5};
    int ok = 1;
    for (int i = 0; i < 6; i++) ok &= ids[i] == want[i];
    CHECK(ok, "k=V full descending order with ties to the lower index");
}

static void test_topk_brute(void) {
    enum { V = 5000 };
    static float x[V];
    static int32_t got_ids[V], want_ids[V];
    static float got_vals[V], want_vals[V];
    static const int ks[] = {1, 7, 64, 5000};
    lcg_seed(7);
    for (int i = 0; i < V; i++) x[i] = (float)((int)((lcg_next() >> 32) % 50) - 25) * 0.25f;
    for (size_t j = 0; j < sizeof ks / sizeof ks[0]; j++) {
        const int k = ks[j];
        kl_topk(x, V, k, got_ids, got_vals);
        brute_topk(x, V, k, want_ids, want_vals);
        int ok = 1;
        for (int i = 0; i < k; i++) ok &= got_ids[i] == want_ids[i] && got_vals[i] == want_vals[i];
        CHECK(ok, "quantized 5000-row top-%d matches brute force", k);
    }
}

static void test_tail(void) {
    const float ref[] = {logf(0.4f), logf(0.2f), logf(0.2f), logf(0.2f)};
    const float nw[] = {logf(0.4f), logf(0.4f), logf(0.1f), logf(0.1f)};
    int32_t ids[2];
    float vals[2];
    kl_topk(ref, 4, 2, ids, vals);
    const double lse_r = kl_lse(ref, 4), lse_n = kl_lse(nw, 4);
    double pt;
    const double got = kl_div(ids, vals, 2, lse_r, nw, lse_n, &pt);
    CHECK(ids[0] == 0 && ids[1] == 1, "tail case reference top-2 are ids 0 and 1");

    double pr[4], qr[4];
    for (int i = 0; i < 4; i++) {
        pr[i] = exp((double)ref[i] - lse_r);
        qr[i] = exp((double)nw[i] - lse_n);
    }
    const double want = pr[0] * log(pr[0] / qr[0]) + pr[1] * log(pr[1] / qr[1]) +
                        (pr[2] + pr[3]) * log((pr[2] + pr[3]) / (qr[2] + qr[3]));
    CHECK(fabs(got - want) <= 1e-12, "tail term matches the direct 4-way KL (%.17g vs %.17g)", got, want);
    CHECK(fabs(pt - (pr[2] + pr[3])) <= 1e-12, "p_tail is the remaining reference mass (%.17g)", pt);
    CHECK(pt > 0.3 && pt < 0.5, "reference top-2 holds about half the mass");
}

static void test_quantile(void) {
    const double src[] = {5, 1, 4, 2, 3};
    double v[5];
    memcpy(v, src, sizeof v);
    CHECK(kl_quantile(v, 5, 0.0) == 1.0, "q=0 is the minimum");
    CHECK(kl_quantile(v, 5, 0.5) == 3.0, "q=0.5 is the middle");
    CHECK(kl_quantile(v, 5, 1.0) == 5.0, "q=1 is the maximum");
    CHECK(kl_quantile(v, 5, 0.9) == 5.0, "q=0.9 rounds up to the last element");
    CHECK(kl_quantile(v, 5, 0.25) == 2.0, "q=0.25 rounds down to the second element");
}

int main(int argc, char **argv) {
    (void)argv;
    if (argc > 1) return 2;
    test_numpy();
    test_self();
    test_topk_ties();
    test_topk_brute();
    test_tail();
    test_quantile();
    printf(g_fail ? "FAILED %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
