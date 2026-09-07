/* t_exec - the executor against itself: the GEMM prefill path must agree with
 * the decode path, the concurrent encoder with the serial one, trim must be
 * exact, and steady-state decoding must not allocate. Skips when no artifact
 * is present (set NN_Q4, default ~/models/nomnom/qwen15-q4.nnq). */
#include "nomnom/nomnom.h"

#include <malloc/malloc.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (cond) printf("ok   - %s\n", msg); \
    else { printf("FAIL - %s\n", msg); g_fail++; } \
} while (0)

#define NGEN 24

static int exists(const char *p) { struct stat st; return p && stat(p, &st) == 0; }

static const char *artifact(void) {
    static char buf[512];
    const char *env = getenv("NN_Q4");
    if (exists(env)) return env;
    const char *home = getenv("HOME") ? getenv("HOME") : "";
    snprintf(buf, sizeof buf, "%s/models/nomnom/qwen15-q4.nnq", home);
    if (exists(buf)) return buf;
    snprintf(buf, sizeof buf, "%s/models/nnq/qwen15-q4.nnq", home);
    return exists(buf) ? buf : NULL;
}

typedef struct { int32_t ids[512]; int n; } gen_t;

static int collect(void *user, int32_t id, const char *text, size_t len) {
    (void)text; (void)len;
    gen_t *g = user;
    if (id >= 0 && g->n < 512) g->ids[g->n++] = id;
    return 0;
}

/* prefill `n` prompt ids, capture the last-row logits, then greedy-continue */
static void run(nn_model_t *m, const int32_t *ids, size_t n, float *logits, int64_t vocab, gen_t *g) {
    nn_ctx_t *c = nn_ctx_new(m, 0);
    if (nn_prefill(c, ids, n, 0) != NN_OK) { printf("FAIL - prefill: %s\n", nn_last_error()); g_fail++; nn_ctx_free(c); return; }
    if (logits) memcpy(logits, nn_logits(c), (size_t)vocab * 4);
    nn_gen_params_t p = { 0 };
    p.top_p = 1.0f; p.rep_penalty = 1.0f; p.max_tokens = NGEN; p.ignore_eos = 1;
    g->n = 0;
    if (nn_generate(c, NULL, 0, &p, collect, g) != NN_OK) { printf("FAIL - generate: %s\n", nn_last_error()); g_fail++; }
    nn_ctx_free(c);
}

static void diff(const char *what, const float *a, const float *b, int64_t n, double tol) {
    double worst = 0; int64_t wi = 0;
    for (int64_t i = 0; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > worst) { worst = d; wi = i; }
    }
    printf("%-52s max |Δ| = %.3e at %lld (tol %.0e)\n", what, worst, (long long)wi, tol);
    if (worst > tol) g_fail++;
}

static int same_ids(const gen_t *a, const gen_t *b) {
    if (a->n != b->n) return 0;
    for (int i = 0; i < a->n; i++) if (a->ids[i] != b->ids[i]) return 0;
    return 1;
}

int main(void) {
    const char *path = artifact();
    if (!path) { printf("SKIP - no .nnq artifact (set NN_Q4)\n"); return 0; }
    printf("artifact: %s\n", path);

    nn_open_opts_t o = { 0 };
    o.ctx = 1024;
    nn_model_t *m = NULL;
    if (nn_model_open(path, &o, &m) != NN_OK) { printf("FAIL - open: %s\n", nn_last_error()); return 1; }
    const int64_t V = nn_model_vocab(m);

    /* a prompt long enough to cross a chunk boundary at --chunk 128 */
    const char *text = "The history of computing spans several centuries. Charles Babbage designed the "
                       "Analytical Engine, and Ada Lovelace wrote the first algorithm for it. Alan Turing "
                       "formalized computation, and the transistor made it small enough to sit on a desk.";
    int32_t *ids = NULL; size_t n = 0;
    if (nn_tokenize(m, text, strlen(text), 0, &ids, &n) != NN_OK) { printf("FAIL - tokenize\n"); return 1; }
    printf("prompt: %zu tokens\n", n);

    float *l_chunked = malloc((size_t)V * 4), *l_serial = malloc((size_t)V * 4), *l_small = malloc((size_t)V * 4);
    gen_t g_chunked = { {0}, 0 }, g_serial = { {0}, 0 }, g_small = { {0}, 0 }, g_tmp = { {0}, 0 };

    run(m, ids, n, l_chunked, V, &g_chunked);
    nn_model_close(m);

    o.prefill_serial = 1;
    if (nn_model_open(path, &o, &m) != NN_OK) { printf("FAIL - reopen serial prefill: %s\n", nn_last_error()); return 1; }
    run(m, ids, n, l_serial, V, &g_serial);
    nn_model_close(m);

    o.prefill_serial = 0; o.chunk = 32;
    if (nn_model_open(path, &o, &m) != NN_OK) { printf("FAIL - reopen chunk 32: %s\n", nn_last_error()); return 1; }
    run(m, ids, n, l_small, V, &g_small);

    diff("prefill GEMM vs token-by-token: last-row logits", l_chunked, l_serial, V, 1e-1);
    CHECK(same_ids(&g_chunked, &g_serial), "prefill GEMM and token-by-token agree on 24 greedy ids");
    diff("prefill chunk 32 vs 512: last-row logits", l_chunked, l_small, V, 2e-3);
    CHECK(same_ids(&g_chunked, &g_small), "chunked prefill is chunk-size invariant (24 greedy ids)");

    /* trim: decode, rewind, decode different tokens, then rewind to the original */
    {
        nn_ctx_t *c = nn_ctx_new(m, 0);
        nn_gen_params_t p = { 0 };
        p.top_p = 1.0f; p.rep_penalty = 1.0f; p.max_tokens = NGEN; p.ignore_eos = 1;
        g_tmp.n = 0;
        nn_generate(c, ids, n, &p, collect, &g_tmp);
        const int64_t pos_after = nn_ctx_pos(c);
        CHECK(pos_after == (int64_t)n + NGEN - 1, "position after N generated tokens is prompt + N - 1");
        CHECK(nn_ctx_trim(c, pos_after - (int64_t)n + 1) == NN_OK && nn_ctx_pos(c) == (int64_t)n - 1, "trim back to the prompt");
        gen_t again = { {0}, 0 };
        nn_generate(c, ids + n - 1, 1, &p, collect, &again);
        CHECK(again.n == g_tmp.n, "re-generating after trim produces the same token count");
        int same = 1;
        for (int i = 0; i < again.n && i < g_tmp.n; i++) if (again.ids[i] != g_tmp.ids[i]) same = 0;
        CHECK(same, "re-generating after trim reproduces the same ids");
        CHECK(nn_ctx_trim(c, 100000) != NN_OK, "trim past the start is refused");
        nn_ctx_free(c);
    }

    /* stats and steady-state allocation behaviour */
    {
        nn_ctx_t *c = nn_ctx_new(m, 0);
        nn_gen_params_t p = { 0 };
        p.top_p = 1.0f; p.rep_penalty = 1.0f; p.max_tokens = 8; p.ignore_eos = 1;
        g_tmp.n = 0;
        nn_generate(c, ids, n, &p, collect, &g_tmp);
        malloc_statistics_t before, after;
        malloc_zone_statistics(malloc_default_zone(), &before);
        p.max_tokens = 64;
        g_tmp.n = 0;
        nn_generate(c, NULL, 0, &p, collect, &g_tmp);
        malloc_zone_statistics(malloc_default_zone(), &after);
        const long dblocks = (long)after.blocks_in_use - (long)before.blocks_in_use;
        printf("       64 decode tokens: %+ld live malloc blocks, %+ld bytes\n", dblocks,
               (long)after.size_in_use - (long)before.size_in_use);
        CHECK(dblocks <= 8, "steady-state decode does not grow the heap");

        const nn_stats_t *st = nn_stats(c);
        printf("       dispatches/token %d, barriers/token %d, cb/token %d, gpu %.2f ms/token, idle %.0f us\n",
               st->dispatches_per_token, st->barriers_per_token, st->cb_per_token,
               st->gpu_ms_per_token, st->gpu_idle_us_per_token);
        CHECK(st->cb_per_token == 1, "one command buffer per decode token");
        CHECK(st->dispatches_per_token > 0 && st->dispatches_per_token <= 260, "dispatches/token within the design budget");
        CHECK(st->barriers_per_token <= st->dispatches_per_token, "barriers <= dispatches");
        CHECK(st->kv_touched_bytes < st->kv_reserved_bytes, "the KV slab is touched lazily");
        CHECK(st->arena_bytes <= 32 * 1000 * 1000, "arena <= 32 MB at ctx 1024");
        nn_ctx_free(c);
    }

    /* refusals name the cause */
    {
        nn_ctx_t *c = nn_ctx_new(m, 0);
        int32_t bad = (int32_t)V + 5;
        CHECK(nn_prefill(c, &bad, 1, 0) == NN_E_ARG && strstr(nn_last_error(), "out of range"), "an out-of-range id is refused by name");
        int32_t *big = calloc(4096, 4);
        int rc = nn_prefill(c, big, 4096, 0);
        CHECK(rc == NN_E_CTX && strstr(nn_last_error(), "positions"), "a prompt longer than the context is refused by name");
        printf("       %s\n", nn_last_error());
        free(big);
        nn_ctx_free(c);
    }

    free(l_chunked); free(l_serial); free(l_small); free(ids);
    nn_model_close(m);
    printf(g_fail ? "t_exec: FAILED %d\n" : "t_exec: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
