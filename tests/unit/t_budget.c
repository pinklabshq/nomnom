/* t_budget - the memory budget plan: the request parser, Full versus an expert cache sized by the GPU
 * working set and the RAM the running apps leave on realistic Macs, the floor, the cap at the checkpoint's expert bytes, the error
 * messages' numbers and the startup description. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "model/budget.h"

#include "check.h"

#define DENSE 2296000000ull /* non-expert weights; cache mode pages the input embedding */
#define EMBED 930000000ull  /* the input embedding, resident only in Full mode */
#define EXPERTS 15670000000ull
#define CTX 300000000ull
#define SCRATCH 400000000ull        /* Full mode: prefill scratch plus the rollback capture */
#define SCRATCH_CACHED 900000000ull /* cache mode: the longer chunk's scratch */
#define STAGE 8000000ull
#define FIXED (DENSE + CTX + SCRATCH)
#define CACHE_FIXED (DENSE + CTX + SCRATCH_CACHED + STAGE)
#define NEED_FULL (FIXED + EMBED + EXPERTS)
#define LITE_CACHE ((uint64_t)(0.45 * (double)EXPERTS))
#define BALANCED_CACHE ((uint64_t)(0.65 * (double)EXPERTS))
#define GIB (1ull << 30)
#define HEAD (512ull << 20) /* the plan's margin beside other GPU users */
#define WS8 5726623744ull
#define WS16 11453251584ull
#define WS24 19069526016ull
#define WS24_RAISED (21504ull << 20)
#define WS48 38654705664ull

#define TIER(t) ((nn_budget_req_t){(t), 0})
#define GBREQ(gb) ((nn_budget_req_t){NN_BUDGET_GB, (gb)})

/* Metal's default working set is about two thirds of RAM on 8-16 GB Macs and three quarters above */
static nn_budget_in_t mac(uint64_t ram_gib, uint64_t ws) {
    return (nn_budget_in_t){.ws = ws,
                            .ram = ram_gib * GIB,
                            .dense = DENSE,
                            .embed = EMBED,
                            .experts = EXPERTS,
                            .ctx = CTX,
                            .scratch = SCRATCH,
                            .scratch_cached = SCRATCH_CACHED,
                            .embed_stage = STAGE};
}

static nn_budget_in_t busy(nn_budget_in_t in, uint64_t gpu_used) {
    in.gpu_used = gpu_used;
    return in;
}

static nn_budget_in_t mem_in_use(nn_budget_in_t in, uint64_t held, uint64_t anon) {
    in.held = held;
    in.apps = anon;
    return in;
}

/* a 24 GB Mac with a browser, an editor and chat apps open: 3.33 GB wired, 1.21 GB in the compressor,
 * 10.1 GB of app memory */
#define BUSY_HELD 4540000000ull
#define BUSY_APPS 10100000000ull
#define BUSY_ROOM 14569191040ull /* 24 GiB - 4.54 GB - 10.1 GB / 2 - 1.5 GiB */

typedef struct {
    const char *what;
    uint64_t ram_gib, ws;
    nn_budget_req_t req;
    int full;
    uint64_t cache;
} plan_case_t;

static const plan_case_t CASES[] = {
    {"48 GB Mac auto is Full", 48, WS48, TIER(NN_BUDGET_AUTO), 1, EXPERTS},
    {"24 GB Mac at the default limit caches the room", 24, WS24, TIER(NN_BUDGET_AUTO), 0, WS24 - HEAD - CACHE_FIXED},
    {"24 GB Mac with the wired limit raised is Full", 24, WS24_RAISED, TIER(NN_BUDGET_AUTO), 1, EXPERTS},
    {"16 GB Mac auto caches the room", 16, WS16, TIER(NN_BUDGET_AUTO), 0, WS16 - HEAD - CACHE_FIXED},
    {"16 GB Mac fits lite", 16, WS16, TIER(NN_BUDGET_LITE), 0, LITE_CACHE},
    {"24 GB Mac fits lite", 24, WS24, TIER(NN_BUDGET_LITE), 0, LITE_CACHE},
    {"24 GB Mac fits balanced", 24, WS24, TIER(NN_BUDGET_BALANCED), 0, BALANCED_CACHE},
    {"a GB request past the expert bytes on a big Mac is Full", 48, WS48, GBREQ(16000000000ull), 1, EXPERTS},
    {"Full exactly at the limit", 24, NEED_FULL + HEAD, TIER(NN_BUDGET_AUTO), 1, EXPERTS},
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
    for (size_t i = 0; i < n; i++) {
        char want[32];
        snprintf(want, sizeof want, "%.2f GB", (double)gb[i] / 1e9);
        CHECK(strstr(err, want) != NULL, "%s: names %s: %s", what, want, err);
    }
    if (literal) CHECK(strstr(err, literal) != NULL, "%s: names \"%s\": %s", what, literal, err);
}

static void check_desc(const char *what, nn_budget_in_t in, nn_budget_req_t req, const char *first, const char *hint) {
    nn_budget_t b;
    char err[512] = "", d[256];
    const int rc = nn_budget_plan(&in, &req, &b, err, sizeof err);
    CHECK(rc == NN_OK, "%s: plans (%s)", what, err);
    if (rc != NN_OK) return;
    CHECK(nn_budget_describe(&b, d, sizeof d) == 0, "%s: describes", what);
    CHECK(strncmp(d, first, strlen(first)) == 0, "%s: starts \"%s\": %s", what, first, d);
    if (hint) CHECK(strstr(d, hint) != NULL, "%s: names \"%s\": %s", what, hint, d);
    else CHECK(strchr(d, '\n') == NULL, "%s: no second line: %s", what, d);
    char tiny[8];
    CHECK(nn_budget_describe(&b, tiny, sizeof tiny) == -1 && tiny[0] == 0, "%s: a short buffer fails cleanly", what);
}

static void tiny_layers(nn_budget_layer_t x[24]) {
    for (int i = 0; i < 24; i++) {
        const int loop = i >= 6 && i < 18;
        const int mx = i >= 20;
        x[i] = (nn_budget_layer_t){.xfmt = mx ? NN_QFMT_MXFP8 : NN_QFMT_NVFP4,
                                   .bytes = loop ? 100
                                            : mx ? 400
                                                 : 200,
                                   .slot_bytes = mx ? 64 : 32};
    }
}

static void check_split(void) {
    nn_budget_layer_t x[24];
    tiny_layers(x);
    uint8_t resident[24];
    nn_budget_split_t sp;

    nn_budget_resident_layers(x, 24, 6, 18, 4, 2200, resident, &sp);
    int n = 0;
    for (int i = 0; i < 24; i++) n += resident[i] != 0;
    CHECK(n == 0 && sp.nresident == 0 && sp.pool_bytes == 2200,
          "split: a pool at exactly half the experts keeps every layer streamed");

    nn_budget_resident_layers(x, 24, 6, 18, 4, 2400, resident, &sp);
    int want = 1;
    for (int i = 0; i < 24; i++) {
        const int should = i >= 6 && i < 10;
        want &= resident[i] == should;
    }
    CHECK(want && sp.nresident == 4 && sp.resident_bytes == 400 && sp.pool_bytes == 2000 && sp.streamed_bytes == 4000,
          "split: loop layers first to exactly half of the remaining stream (got %d, %llu/%llu)", sp.nresident,
          (unsigned long long)sp.resident_bytes, (unsigned long long)sp.pool_bytes);

    nn_budget_resident_layers(x, 24, 6, 18, 4, 3600, resident, &sp);
    want = 1;
    for (int i = 0; i < 24; i++) {
        const int should = i < 20;
        want &= resident[i] == should;
    }
    CHECK(want && sp.nresident == 20 && sp.streamed_bytes == 1600 && sp.pool_bytes == 800,
          "split: every NVFP4 layer precedes the MXFP8 layers");

    nn_budget_resident_layers(x, 24, 6, 18, 4, 4400, resident, &sp);
    want = 1;
    for (int i = 0; i < 24; i++) want &= resident[i] != 0;
    CHECK(want && sp.nresident == 24 && sp.pool_bytes == 0 && sp.streamed_bytes == 0,
          "split: when every layer fits there is no streamed pool");

    x[6].bytes = 1000;
    x[7].bytes = 10;
    nn_budget_resident_layers(x, 24, 6, 18, 4, 3000, resident, &sp);
    n = 0;
    for (int i = 0; i < 24; i++) n += resident[i] != 0;
    CHECK(n == 0 && sp.nresident == 0, "split: the first layer that cannot be added stops the order");

    nn_budget_layer_t two[2] = {
        {.xfmt = NN_QFMT_NVFP4, .bytes = 100, .slot_bytes = 1000},
        {.xfmt = NN_QFMT_MXFP8, .bytes = 100, .slot_bytes = 1000},
    };
    uint8_t r2[2];
    nn_budget_split_t s2;
    nn_budget_resident_layers(two, 2, 0, 1, 1, 1050, r2, &s2);
    CHECK(!r2[0] && !r2[1] && s2.nresident == 0, "split: adding a layer may not leave the pool under its format floor");
    nn_budget_layer_t three[3] = {
        {.xfmt = NN_QFMT_NVFP4, .bytes = 100, .slot_bytes = 1000},
        {.xfmt = NN_QFMT_MXFP8, .bytes = 100, .slot_bytes = 1000},
        {.xfmt = NN_QFMT_MXFP8, .bytes = 1000, .slot_bytes = 1000},
    };
    uint8_t r3[3];
    nn_budget_split_t s3;
    nn_budget_resident_layers(three, 3, 0, 1, 1, 1100, r3, &s3);
    CHECK(r3[0] && !r3[1] && !r3[2] && s3.pool_bytes == 1000 && s3.floor_bytes == 1000,
          "split: the floor of a fully resident format leaves the pool");

    const uint64_t mb = 1ull << 20;
    nn_budget_layer_t seg[2] = {
        {.xfmt = NN_QFMT_NVFP4, .bytes = 100, .slot_bytes = 100 * mb},
        {.xfmt = NN_QFMT_NVFP4, .bytes = 100, .slot_bytes = 100 * mb},
    };
    nn_budget_resident_layers(seg, 2, 0, 1, 3, 100 + 330 * mb, r2, &s2);
    CHECK(!r2[0] && !r2[1], "split: the floor rounds slots into whole 256 MB segments (356 MB for three 100 MB slots)");

    const nn_budget_t b = {.cache = 7050000000ull,
                           .tier = NN_BUDGET_LITE,
                           .dense = 2300000000ull,
                           .xsplit = 1,
                           .x = {.nresident = 6, .pool_bytes = 4600000000ull}};
    char d[160];
    CHECK(nn_budget_describe(&b, d, sizeof d) == 0 &&
              !strcmp(d, "memory: lite, 7.05 GB of experts: 6 layers resident, 4.60 GB pool, 2.30 GB dense"),
          "split: description names resident layers and the pool: %s", d);
}

/* Compact precision: the four MXFP8-derived layers are resident NVFP4 and part of dense, so the split
 * never streams them, counts them as resident, and leaves them out of Full's expert bytes. */
static void check_compact(void) {
    nn_budget_layer_t x[24];
    tiny_layers(x);
    for (int i = 20; i < 24; i++)
        x[i] = (nn_budget_layer_t){.xfmt = NN_QFMT_NVFP4, .bytes = 300, .slot_bytes = 0, .fixed = 1};
    uint8_t resident[24];
    nn_budget_split_t sp;
    const uint64_t want = 2200, fixed = 4 * 300;
    nn_budget_resident_layers(x, 24, 6, 18, 4, want, resident, &sp);
    uint64_t streamed = 0, rnf = 0;
    int nfix = 0, nres = 0;
    for (int i = 0; i < 24; i++) {
        const int f = i >= 20;
        nfix += f && resident[i];
        nres += !f && resident[i];
        if (f) {
            CHECK(resident[i], "compact: fixed layer %d is resident", i);
        } else if (resident[i]) {
            rnf += x[i].bytes;
        } else {
            streamed += x[i].bytes;
        }
    }
    CHECK(nfix == 4 && sp.nresident == 4 + nres && sp.streamed_bytes == streamed &&
              sp.resident_bytes == fixed + rnf && sp.pool_bytes == want - rnf,
          "compact: the split streams no fixed layer (nresident %d, streamed %llu, resident %llu, pool %llu)",
          sp.nresident, (unsigned long long)sp.streamed_bytes, (unsigned long long)sp.resident_bytes,
          (unsigned long long)sp.pool_bytes);

    /* a plan over that split: Full counts the compact dense bytes and the streamable experts */
    const uint64_t dense = DENSE + fixed, experts = EXPERTS - 4 * 400;
    nn_budget_in_t in = mac(48, WS48);
    in.dense = dense;
    in.embed = 0;
    in.embed_stage = 0;
    in.experts = experts;
    in.compact_saving = EMBED + 4 * 400 - fixed;
    in.xlayers = x;
    in.n_xlayers = 24;
    in.loop_start = 6;
    in.loop_end = 18;
    in.xE = 4;
    nn_budget_t b;
    char err[256] = "";
    CHECK(nn_budget_plan(&in, &TIER(NN_BUDGET_AUTO), &b, err, sizeof err) == NN_OK && b.full &&
              b.dense == dense && b.experts == experts && b.weight_bytes == dense + experts &&
              b.compact_saving == in.compact_saving,
          "compact: Full adds the compact dense bytes to the streamable experts (dense %llu, experts %llu)",
          (unsigned long long)b.dense, (unsigned long long)b.experts);

    const nn_budget_req_t lite = TIER(NN_BUDGET_LITE);
    CHECK(nn_budget_plan(&in, &lite, &b, err, sizeof err) == NN_OK && !b.full && b.xsplit && b.x.nresident >= 4 &&
              b.x.pool_bytes == (b.x.streamed_bytes ? b.cache - (b.x.resident_bytes - fixed) : 0),
          "compact: a cache plan keeps the fixed layers out of the pool (nresident %d, pool %llu)",
          b.x.nresident, (unsigned long long)b.x.pool_bytes);
}

int main(void) {
    check_split();
    check_compact();
    for (size_t i = 0; i < sizeof CASES / sizeof *CASES; i++) {
        const plan_case_t *t = &CASES[i];
        const nn_budget_in_t in = mac(t->ram_gib, t->ws);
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
        CHECK(got.dense == DENSE && got.weight_bytes == DENSE + EMBED + EXPERTS && got.full_bytes == NEED_FULL,
              "%s: byte split", t->what);
    }

    const nn_budget_in_t m24 = mac(24, WS24), m16 = mac(16, WS16);
    {
        /* a cache plan pays the longer chunk's scratch, so its pool shrinks by exactly that much */
        nn_budget_in_t in = m24;
        const nn_budget_req_t req = TIER(NN_BUDGET_AUTO);
        nn_budget_t short_chunk, long_chunk;
        char err[256];
        in.scratch_cached = SCRATCH;
        CHECK(nn_budget_plan(&in, &req, &short_chunk, err, sizeof err) == NN_OK, "scratch: short chunk plans");
        in.scratch_cached = SCRATCH_CACHED;
        CHECK(nn_budget_plan(&in, &req, &long_chunk, err, sizeof err) == NN_OK, "scratch: long chunk plans");
        CHECK(long_chunk.cache == short_chunk.cache - (SCRATCH_CACHED - SCRATCH),
              "a cache plan charges the longer prefill scratch (cache %llu, want %llu)",
              (unsigned long long)long_chunk.cache,
              (unsigned long long)(short_chunk.cache - (SCRATCH_CACHED - SCRATCH)));
    }
    check_err("full past the default limit on 24 GB", m24, TIER(NN_BUDGET_FULL),
              (const uint64_t[]){NEED_FULL, WS24 - HEAD}, 2, "sudo sysctl iogpu.wired_limit_mb=19456");
    check_err("full on a 16 GB Mac, which cannot raise the limit that far", m16, TIER(NN_BUDGET_FULL),
              (const uint64_t[]){NEED_FULL}, 1, "more than this 16 GB Mac can give the GPU");
    check_err("balanced on the 16 GB Mac", m16, TIER(NN_BUDGET_BALANCED),
              (const uint64_t[]){BALANCED_CACHE, CACHE_FIXED + BALANCED_CACHE, WS16 - HEAD}, 3, "use auto");
    check_err("a GB request above the room", m24, GBREQ(16000000000ull),
              (const uint64_t[]){16000000000ull, CACHE_FIXED + 16000000000ull, WS24 - HEAD}, 3, NULL);
    check_err("a 3 GB request is below the minimum", m24, GBREQ(3000000000ull), (const uint64_t[]){3000000000ull}, 1,
              "below the 4.00 GB minimum");
    check_err("auto on an 8 GB Mac is below the floor", mac(8, WS8), TIER(NN_BUDGET_AUTO),
              (const uint64_t[]){WS8 - HEAD, CACHE_FIXED + NN_BUDGET_FLOOR}, 2, "smallest expert cache");
    check_err("other apps' GPU memory counts: full at the raised limit with 3 GB in use elsewhere",
              busy(mac(24, WS24_RAISED), 3000000000ull), TIER(NN_BUDGET_FULL), (const uint64_t[]){NEED_FULL}, 1,
              "beside what other apps hold");
    check_err("other apps' RAM counts: full at the raised limit on a busy Mac",
              mem_in_use(mac(24, WS24_RAISED), BUSY_HELD, BUSY_APPS), TIER(NN_BUDGET_FULL),
              (const uint64_t[]){NEED_FULL, BUSY_ROOM, 2 * (NEED_FULL - BUSY_ROOM)}, 3, "close apps");
    check_err("full at the default limit on a busy Mac also needs the limit raised",
              mem_in_use(mac(24, WS24), BUSY_HELD, BUSY_APPS), TIER(NN_BUDGET_FULL),
              (const uint64_t[]){NEED_FULL, BUSY_ROOM, 2 * (NEED_FULL - BUSY_ROOM)}, 3, "and raise the GPU wired limit");
    check_err("balanced at the raised limit on a busier Mac names the apps",
              mem_in_use(mac(24, WS24_RAISED), BUSY_HELD, 13000000000ull), TIER(NN_BUDGET_BALANCED),
              (const uint64_t[]){BALANCED_CACHE, CACHE_FIXED + BALANCED_CACHE, 13119191040ull,
                                 2 * (CACHE_FIXED + BALANCED_CACHE - 13119191040ull)},
              4, "close apps");
    check_err("auto below the floor on a busy 16 GB Mac names the apps",
              mem_in_use(mac(16, WS16), 3000000000ull, 11500000000ull), TIER(NN_BUDGET_AUTO),
              (const uint64_t[]){6819256448ull, CACHE_FIXED + NN_BUDGET_FLOOR,
                                 2 * (CACHE_FIXED + NN_BUDGET_FLOOR - 6819256448ull)},
              3, "close apps");
    {
        nn_budget_t b;
        char err[256] = "";
        const nn_budget_in_t in = mem_in_use(mac(24, WS24_RAISED), BUSY_HELD, BUSY_APPS);
        const nn_budget_req_t req = TIER(NN_BUDGET_AUTO);
        const int rc = nn_budget_plan(&in, &req, &b, err, sizeof err);
        CHECK(rc == NN_OK && !b.full && b.cache == BUSY_ROOM - CACHE_FIXED && !b.raise_mb,
              "auto on a busy Mac at the raised limit caches what its RAM leaves, with no sysctl hint (cache %llu, "
              "want %llu, raise %llu)",
              (unsigned long long)b.cache, (unsigned long long)(BUSY_ROOM - CACHE_FIXED),
              (unsigned long long)b.raise_mb);
        const nn_budget_in_t quiet = mem_in_use(mac(24, WS24_RAISED), 2500000000ull, 3000000000ull);
        CHECK(nn_budget_plan(&quiet, &req, &b, err, sizeof err) == NN_OK && b.full,
              "auto on a quiet Mac at the raised limit is Full");
        const nn_budget_in_t dflt = mem_in_use(mac(24, WS24), BUSY_HELD, BUSY_APPS);
        CHECK(nn_budget_plan(&dflt, &req, &b, err, sizeof err) == NN_OK && !b.raise_mb,
              "no sysctl hint when the raised limit would not fit beside the apps running");
    }

    check_desc("an explicit tier on a Mac where Full fits has no sysctl line", mac(48, WS48), TIER(NN_BUDGET_LITE),
               "memory: lite, 7.05 GB expert cache", NULL);
    {
        nn_budget_t b;
        char err[256], d[80];
        const nn_budget_in_t in = m24;
        const nn_budget_req_t req = TIER(NN_BUDGET_AUTO);
        CHECK(nn_budget_plan(&in, &req, &b, err, sizeof err) == NN_OK && b.raise_mb &&
                  nn_budget_describe(&b, d, sizeof d) == -1 && d[0] == 0,
              "a buffer that holds the first line but not the sysctl line fails cleanly");
    }
    {
        nn_model_t *m = NULL;
        const nn_open_opts_t oo = {.memory = "nope"};
        CHECK(nn_model_open("/nonexistent", &oo, &m) == NN_E_ARG && !m && strstr(nn_last_error(), "nope"),
              "nn_model_open rejects a bad memory setting before touching the checkpoint: %s", nn_last_error());
    }
    check_desc("Full", mac(48, WS48), TIER(NN_BUDGET_AUTO), "memory: full, all experts resident (18.90 GB)", NULL);
    check_desc("24 GB auto names the raised limit", m24, TIER(NN_BUDGET_AUTO),
               "memory: auto, 15.03 GB expert cache (96%", "sudo sysctl iogpu.wired_limit_mb=19456");
    check_desc("the raised limit covers what other apps hold", busy(m24, 2000000000ull), TIER(NN_BUDGET_AUTO),
               "memory: auto, 13.03 GB expert cache", "sudo sysctl iogpu.wired_limit_mb=21504");
    check_desc("16 GB auto has no sysctl line: the limit cannot rise that far", m16, TIER(NN_BUDGET_AUTO),
               "memory: auto, 7.41 GB expert cache (47% of experts), 2.30 GB dense", NULL);
    check_desc("a GB setting", m24, GBREQ(6000000000ull), "memory: 6.00 GB expert cache (38% of experts)",
               "sudo sysctl");

    for (size_t i = 0; i < sizeof PARSES / sizeof *PARSES; i++) {
        const parse_case_t *t = &PARSES[i];
        nn_budget_req_t req = {NN_BUDGET_GB, 12345}; /* a stale value must not pass for a rejected string */
        const int rc = nn_budget_parse(t->s, &req);
        CHECK((rc == 0) == t->ok, "parse \"%s\": rc %d, want %s", t->s, rc, t->ok ? "0" : "-1");
        if (t->ok)
            CHECK(req.tier == t->tier && req.bytes == t->bytes, "parse \"%s\": tier %d, %llu bytes", t->s,
                  (int)req.tier, (unsigned long long)req.bytes);
    }

    printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
