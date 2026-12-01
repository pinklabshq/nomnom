/* t_budget - the memory budget plan: the request parser, Full versus expert cache on realistic Macs,
 * the floor, the cap at the checkpoint's expert bytes, and the error messages' numbers. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "model/budget.h"

#include "check.h"

#define DENSE 2300000000ull
#define EMBED 926000000ull
#define EXPERTS 15670000000ull
#define CTX 300000000ull
#define SCRATCH 400000000ull
#define RESERVE (1024ull << 20)
#define FIXED (DENSE + CTX + SCRATCH)
#define NEED_FULL (FIXED + EMBED + EXPERTS)
#define LITE_CACHE ((uint64_t)(0.45 * (double)EXPERTS))
#define BALANCED_CACHE ((uint64_t)(0.65 * (double)EXPERTS))

#define TIER(t) ((nn_budget_req_t){(t), 0})
#define GBREQ(gb) ((nn_budget_req_t){NN_BUDGET_GB, (gb)})

static nn_budget_in_t mac(uint64_t ws, uint64_t avail) {
    return (nn_budget_in_t){ws, avail, RESERVE, DENSE, EMBED, EXPERTS, CTX, SCRATCH};
}

typedef struct {
    const char *what;
    uint64_t ws, avail;
    nn_budget_req_t req;
    int full;
    uint64_t cache;
} plan_case_t;

static const plan_case_t CASES[] = {
    {"48 GB Mac auto is Full", 38000000000ull, 40000000000ull, TIER(NN_BUDGET_AUTO), 1, EXPERTS},
    {"24 GB Mac auto caches the room", 16000000000ull, 18000000000ull, TIER(NN_BUDGET_AUTO), 0, 16000000000ull - FIXED},
    {"24 GB Mac with the wired limit raised is Full", 21504ull << 20, 20ull << 30, TIER(NN_BUDGET_AUTO), 1, EXPERTS},
    {"24 GB Mac with the limit raised but 20 GB free caches every expert", 21500000000ull, 20000000000ull,
     TIER(NN_BUDGET_AUTO), 0, EXPERTS},
    {"16 GB Mac auto caches", 10700000000ull, 11000000000ull, TIER(NN_BUDGET_AUTO), 0,
     (11000000000ull - RESERVE) - FIXED},
    {"16 GB Mac with 11 GiB free fits lite", 11450000000ull, 11ull << 30, TIER(NN_BUDGET_LITE), 0, LITE_CACHE},
    {"a GB request past the expert bytes on a big Mac is Full", 38000000000ull, 40000000000ull, GBREQ(16000000000ull),
     1, EXPERTS},
    {"balanced fits the 24 GB Mac", 16000000000ull, 18000000000ull, TIER(NN_BUDGET_BALANCED), 0, BALANCED_CACHE},
    {"lite fits the 24 GB Mac", 16000000000ull, 18000000000ull, TIER(NN_BUDGET_LITE), 0, LITE_CACHE},
    {"a GB request is capped at the expert bytes", 25000000000ull, 20500000000ull, GBREQ(16000000000ull), 0, EXPERTS},
    {"auto is capped at the expert bytes when only the embedding spills", 25000000000ull, 20500000000ull,
     TIER(NN_BUDGET_AUTO), 0, EXPERTS},
    {"Full exactly at the limit", NEED_FULL, 40000000000ull, TIER(NN_BUDGET_AUTO), 1, EXPERTS},
};

typedef struct {
    const char *s;
    int ok;
    nn_budget_tier_t tier;
    uint64_t bytes;
} parse_case_t;

static const parse_case_t PARSES[] = {
    {"auto", 1, NN_BUDGET_AUTO, 0},
    {"full", 1, NN_BUDGET_FULL, 0},
    {"balanced", 1, NN_BUDGET_BALANCED, 0},
    {"lite", 1, NN_BUDGET_LITE, 0},
    {"6", 1, NN_BUDGET_GB, 6000000000ull},
    {"7.5", 1, NN_BUDGET_GB, 7500000000ull},
    {"0.5", 1, NN_BUDGET_GB, 500000000ull},
    {"6.25", 1, NN_BUDGET_GB, 6250000000ull},
    {"0007", 1, NN_BUDGET_GB, 7000000000ull},
    {"", 0, 0, 0},
    {" ", 0, 0, 0},
    {"0", 0, 0, 0},
    {"0.0", 0, 0, 0},
    {"-1", 0, 0, 0},
    {"+1", 0, 0, 0},
    {"6GB", 0, 0, 0},
    {"6 ", 0, 0, 0},
    {" 6", 0, 0, 0},
    {"nan", 0, 0, 0},
    {"inf", 0, 0, 0},
    {"Infinity", 0, 0, 0},
    {"1e9", 0, 0, 0},
    {"AUTO", 0, 0, 0},
    {"auto ", 0, 0, 0},
    {"auto2", 0, 0, 0},
    {"7.5.5", 0, 0, 0},
    {".5", 0, 0, 0},
    {"6.", 0, 0, 0},
    {"6.1234567891", 0, 0, 0},
    {"6.0000000000", 1, NN_BUDGET_GB, 6000000000ull},
    {"6.1234567890", 1, NN_BUDGET_GB, 6123456789ull},
    {"99999999999999999999999", 0, 0, 0},
};

/* a failing plan must set a message naming every gb value and the literal, when given */
static void
check_err(const char *what, nn_budget_in_t in, nn_budget_req_t req, const uint64_t *gb, size_t n, const char *literal) {
    nn_budget_t got;
    char err[512] = "";
    const int rc = nn_budget_plan(&in, &req, &got, err, sizeof err);
    CHECK(rc == NN_E_UNSUPPORTED, "%s: rc %d, want %d", what, rc, NN_E_UNSUPPORTED);
    CHECK(err[0] != 0, "%s: sets an error message", what);
    for (size_t i = 0; i < n; i++) {
        char want[32];
        snprintf(want, sizeof want, "%.2f GB", (double)gb[i] / 1e9);
        CHECK(strstr(err, want) != NULL, "%s: names %s: %s", what, want, err);
    }
    if (literal) CHECK(strstr(err, literal) != NULL, "%s: names \"%s\": %s", what, literal, err);
}

int main(void) {
    for (size_t i = 0; i < sizeof CASES / sizeof *CASES; i++) {
        const plan_case_t *t = &CASES[i];
        const nn_budget_in_t in = mac(t->ws, t->avail);
        nn_budget_t got;
        char err[512] = "";
        const int rc = nn_budget_plan(&in, &t->req, &got, err, sizeof err);
        CHECK(rc == NN_OK, "%s: rc %d (%s)", t->what, rc, err[0] ? err : "no message");
        if (rc != NN_OK) continue;
        CHECK(got.full == t->full, "%s: full %d, want %d", t->what, got.full, t->full);
        CHECK(got.cache == t->cache, "%s: cache %llu bytes, want %llu", t->what, (unsigned long long)got.cache,
              (unsigned long long)t->cache);
        CHECK(got.tier == t->req.tier, "%s: tier %d, want %d", t->what, (int)got.tier, (int)t->req.tier);
        const double want_share = t->full ? 1.0 : (double)t->cache / (double)EXPERTS;
        CHECK(fabs(got.share - want_share) <= 1e-12, "%s: share %.6f, want %.6f", t->what, got.share, want_share);
    }

    const nn_budget_in_t m24 = mac(16000000000ull, 18000000000ull);
    const nn_budget_in_t m16 = mac(10700000000ull, 11000000000ull);
    const uint64_t lim24 = 16000000000ull;
    const uint64_t lim16 = 11000000000ull - RESERVE;
    check_err("full past the GPU limit", m24, TIER(NN_BUDGET_FULL), (const uint64_t[]){NEED_FULL, lim24}, 2,
              "sudo sysctl iogpu.wired_limit_mb=");
    check_err("full past free memory", mac(25000000000ull, 18000000000ull), TIER(NN_BUDGET_FULL),
              (const uint64_t[]){NEED_FULL, 18000000000ull - RESERVE}, 2, "close other apps");
    check_err("a GB request above the room", m24, GBREQ(14000000000ull),
              (const uint64_t[]){14000000000ull, FIXED + 14000000000ull, lim24}, 3, NULL);
    check_err("a 3 GB request below the floor", m24, GBREQ(3000000000ull),
              (const uint64_t[]){18000000000ull, FIXED + NN_BUDGET_FLOOR + RESERVE, FIXED + LITE_CACHE + RESERVE}, 3,
              "close other apps");
    check_err("lite on the 16 GB Mac", m16, TIER(NN_BUDGET_LITE),
              (const uint64_t[]){LITE_CACHE, FIXED + LITE_CACHE, lim16}, 3, NULL);
    check_err("balanced on the 16 GB Mac", m16, TIER(NN_BUDGET_BALANCED),
              (const uint64_t[]){BALANCED_CACHE, FIXED + BALANCED_CACHE, lim16}, 3, NULL);
    check_err("auto with apps open is below the floor", mac(10700000000ull, 6000000000ull), TIER(NN_BUDGET_AUTO),
              (const uint64_t[]){6000000000ull, FIXED + NN_BUDGET_FLOOR + RESERVE, FIXED + LITE_CACHE + RESERVE}, 3,
              "close other apps");
    check_err("auto on an 8 GB Mac is below the floor", mac(5300000000ull, 6000000000ull), TIER(NN_BUDGET_AUTO),
              (const uint64_t[]){5300000000ull, FIXED + NN_BUDGET_FLOOR}, 2, "macOS lets the GPU use");
    check_err("auto with less free memory than the reserve", mac(10700000000ull, 1000000000ull), TIER(NN_BUDGET_AUTO),
              (const uint64_t[]){1000000000ull, FIXED + LITE_CACHE + RESERVE}, 2, "close other apps");

    for (size_t i = 0; i < sizeof PARSES / sizeof *PARSES; i++) {
        const parse_case_t *t = &PARSES[i];
        nn_budget_req_t req = {NN_BUDGET_GB, 12345}; /* a stale value must not pass for a rejected string */
        const int rc = nn_budget_parse(t->s, &req);
        CHECK((rc == 0) == t->ok, "parse \"%s\": rc %d, want %s", t->s, rc, t->ok ? "0" : "-1");
        if (t->ok)
            CHECK(req.tier == t->tier && req.bytes == t->bytes, "parse \"%s\": tier %d, %llu bytes", t->s,
                  (int)req.tier, (unsigned long long)req.bytes);
    }

    CHECK(nn_mem_available() > 0, "available memory reads nonzero (%llu bytes)",
          (unsigned long long)nn_mem_available());

    printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
