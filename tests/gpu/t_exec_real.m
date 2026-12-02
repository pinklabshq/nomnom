/* t_exec_real - the real Inkling-2-Mini checkpoint against reference logits for a 19-token chat prompt.
 *
 * Teacher-forces the fixture ids twice, once as a batched prefill with every row's logits and once
 * as one token then 18 decode steps, and requires a logit error of at most MAX_ABS. The fixtures
 * come from tools/ref/dump_fixtures.py on the same weights; the engine's f32 summation order
 * differs from the reference's, which the 48 visits amplify into logit differences of a few units.
 * The decode steps must match the fixture's top-1 token at
 * every position. Batched prefill sums in yet another order, so it must match wherever the
 * fixture's top-1 leads the runner-up by more than TIE_MARGIN; near ties are reported. Then greedy
 * generation after the batched prompt against generation after a token-by-token prompt (chunk 1):
 * bf16-level differences may flip a later token, so the first MIN_SAME tokens must agree and the
 * divergence point is reported. Multi-row steps (nn_exec_step_rows) run the prompt as consecutive rows and as
 * rows of three contexts, held as the batched prompt; then 8 consecutive rows from position LONG_POS, where the
 * global visits cross the 1024 keys after which they take the split path, against 8 decode steps from the same
 * state. Paths: NOMNOM_INKLING_DIR (default ~/models/inkling-2-mini)
 * and NOMNOM_INKLING_FIXTURES (default ~/models/fixtures/chat19). Exits 77 when either is missing or the
 * model does not fit the GPU working set. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gpu/gpu_test.h"
#include "model/exec.h"
#include "nomnom/nomnom.h"

#define MAX_ABS 6.0
#define TIE_MARGIN 1.0
#define MAX_T 64

#define LONG_POS 1020
#define LONG_ROWS 8

#define N_GEN 12
#define N_GEN_LONG 32
#define MIN_SAME 16

static int fails;

/* v[0] counts the ids stored at v + 1 */
static int collect(void *user, int32_t id, const char *text, size_t len) {
    (void)text;
    (void)len;
    int32_t *v = user;
    if (id >= 0 && v[0] < N_GEN_LONG) v[1 + v[0]++] = id;
    return 0;
}

static void path_or(char *out, size_t n, const char *env, const char *rel) {
    const char *v = getenv(env), *home = getenv("HOME");
    if (v && *v) snprintf(out, n, "%s", v);
    else snprintf(out, n, "%s/%s", home ? home : "", rel);
}

typedef struct {
    int miss, tied_miss, n; /* tied_miss: misses where the fixture leads by at most TIE_MARGIN */
    double worst, sum;
} score_t;

static void score(score_t *s, const float *got, const float *want, int64_t Vu) {
    double mx = 0, second = -INFINITY;
    const int32_t g = nn_argmax(got, Vu), w = nn_argmax(want, Vu);
    for (int64_t i = 0; i < Vu; i++) {
        mx = fmax(mx, fabs((double)got[i] - (double)want[i]));
        if (i != w) second = fmax(second, (double)want[i]);
    }
    const double lead = (double)want[w] - second;
    if (g != w)
        printf("  position %d: engine top-1 %d (%.3f, fixture %.3f), fixture top-1 %d (%.3f, engine %.3f), fixture "
               "lead %.3f\n",
               s->n, g, got[g], want[g], w, want[w], got[w], lead);
    s->miss += g != w;
    s->tied_miss += g != w && lead <= TIE_MARGIN;
    s->worst = fmax(s->worst, mx);
    s->sum += mx;
    s->n++;
}

/* ties: misses at near ties are allowed */
static void report(const char *name, const score_t *s, int ties) {
    const int ok = s->miss - (ties ? s->tied_miss : 0) == 0 && s->worst <= MAX_ABS;
    printf("%s %s: top-1 misses %d of %d (%d where the fixture leads by <= %.1f), max |dlogit| %.3f, mean of "
           "per-position max %.3f\n",
           ok ? "ok  " : "FAIL", name, s->miss, s->n, s->tied_miss, TIE_MARGIN, s->worst, s->sum / s->n);
    if (!ok) fails++;
}

/* greedy generation of N_GEN_LONG tokens after the prompt with the given prefill chunk; 0 on success */
static int generate(const char *model, int chunk, const int32_t *ids, int T, int32_t *out) {
    const nn_open_opts_t oo = {.ctx = MAX_T, .chunk = chunk, .memory = "full"};
    const nn_gen_params_t gp = {.max_tokens = N_GEN_LONG, .ignore_eos = 1};
    nn_model_t *m = NULL;
    if (nn_model_open(model, &oo, &m) != NN_OK) return -1;
    nn_ctx_t *c = nn_ctx_new(m);
    out[0] = 0;
    const int rc = c ? nn_generate(c, ids, (size_t)T, &gp, collect, out) : -1;
    nn_ctx_free(c);
    nn_model_close(m);
    return rc != NN_OK || out[0] != N_GEN_LONG;
}

/* the multi-row checks of the header comment, with every expert resident (xcache 0) or xcache bytes of
 * cache-mode expert memory; 0 when they could run */
/* cache-mode expert memory: a third of the expert bytes, so most streamed visits evict */
#define POOL (6ull << 30)

static int run_rows(const char *model, const int32_t *ids, int T, const float *want, int64_t Vu, uint64_t xcache) {
    char err[512];
    nn_exec_model_t *m = NULL;
    nn_exec_ctx_t *c[3] = {NULL};
    int rc = nn_exec_model_open(&m, model, LONG_POS + 2 * LONG_ROWS, 0, xcache, NN_PRECISION_OFFICIAL, err, sizeof err);
    if (rc == NN_OK && xcache)
        printf("multi-row checks with %.0f GB of cache-mode expert memory:\n", (double)xcache / (1u << 30));
    for (int i = 0; rc == NN_OK && i < 3; i++) rc = nn_exec_ctx_new(&c[i], m, err, sizeof err);
    float *lg = malloc((size_t)LONG_ROWS * (size_t)Vu * 4), *dec = malloc((size_t)(LONG_ROWS + 1) * (size_t)Vu * 4);
    nn_exec_row_t rows[LONG_ROWS];

    score_t s = {0};
    for (int t0 = 0; rc == NN_OK && t0 < T; t0 += LONG_ROWS) {
        const int R = T - t0 < LONG_ROWS ? T - t0 : LONG_ROWS;
        for (int i = 0; i < R; i++) rows[i] = (nn_exec_row_t){c[0], ids[t0 + i]};
        rc = nn_exec_step_rows(m, rows, R, lg, NULL, err, sizeof err);
        for (int i = 0; rc == NN_OK && i < R; i++)
            score(&s, lg + (size_t)i * (size_t)Vu, want + (size_t)(t0 + i) * (size_t)Vu, Vu);
    }
    if (rc == NN_OK) report("multi-row steps of consecutive prompt tokens", &s, 1);

    static const int at[3] = {5, 12, 16};
    score_t s3 = {0};
    for (int i = 0; rc == NN_OK && i < 3; i++) {
        nn_exec_ctx_reset(c[i]);
        rc = nn_exec_prefill(c[i], ids, (size_t)at[i], NN_CHUNK_MAX, NULL, err, sizeof err);
    }
    for (int step = 0; rc == NN_OK && step < 3; step++) {
        for (int i = 0; i < 3; i++) rows[i] = (nn_exec_row_t){c[i], ids[at[i] + step]};
        rc = nn_exec_step_rows(m, rows, 3, lg, NULL, err, sizeof err);
        for (int i = 0; rc == NN_OK && i < 3; i++)
            score(&s3, lg + (size_t)i * (size_t)Vu, want + (size_t)(at[i] + step) * (size_t)Vu, Vu);
    }
    if (rc == NN_OK) report("multi-row steps of three contexts", &s3, 1);

    /* the same LONG_POS synthetic tokens into two contexts; decode steps in one, rows in the other */
    int32_t *pre = malloc((LONG_POS + LONG_ROWS + 1) * 4);
    for (int i = 0; i < LONG_POS + LONG_ROWS + 1; i++) pre[i] = 1000 + (int32_t)((uint32_t)i * 2654435761u % 50000u);
    for (int i = 0; rc == NN_OK && i < 2; i++) {
        nn_exec_ctx_reset(c[i]);
        rc = nn_exec_prefill(c[i], pre, LONG_POS, NN_CHUNK_MAX, NULL, err, sizeof err);
    }
    if (rc == NN_OK) rc = nn_exec_run(c[0], pre + LONG_POS, LONG_ROWS + 1, dec, err, sizeof err);
    for (int i = 0; i < LONG_ROWS; i++) rows[i] = (nn_exec_row_t){c[1], pre[LONG_POS + i]};
    if (rc == NN_OK) rc = nn_exec_step_rows(m, rows, LONG_ROWS, lg, NULL, err, sizeof err);
    score_t sl = {0};
    for (int i = 0; rc == NN_OK && i < LONG_ROWS; i++)
        score(&sl, lg + (size_t)i * (size_t)Vu, dec + (size_t)i * (size_t)Vu, Vu);
    /* then that context in a step beside another */
    nn_exec_ctx_reset(c[2]);
    rows[0] = (nn_exec_row_t){c[2], ids[0]};
    rows[1] = (nn_exec_row_t){c[1], pre[LONG_POS + LONG_ROWS]};
    if (rc == NN_OK) rc = nn_exec_step_rows(m, rows, 2, lg, NULL, err, sizeof err);
    if (rc == NN_OK) {
        score(&sl, lg + (size_t)Vu, dec + (size_t)LONG_ROWS * (size_t)Vu, Vu);
        report("multi-row steps across 1024 keys against decode steps", &sl, 1);
    } else {
        printf("FAIL multi-row steps: %s\n", err);
        fails++;
    }
    free(pre);
    free(lg);
    free(dec);
    for (int i = 0; i < 3; i++) nn_exec_ctx_free(c[i]);
    nn_exec_model_close(m);
    return rc != NN_OK;
}

int main(void) {
    char model[1024], fx[1024], meta[1100];
    path_or(model, sizeof model, "NOMNOM_INKLING_DIR", "models/inkling-2-mini");
    path_or(fx, sizeof fx, "NOMNOM_INKLING_FIXTURES", "models/fixtures/chat19");
    snprintf(meta, sizeof meta, "%s/meta.txt", fx);
    if (access(model, R_OK) != 0 || access(meta, R_OK) != 0) {
        printf("skip: %s or %s is missing\n", model, meta);
        return 77;
    }
    FILE *f = fopen(meta, "r");
    char key[64];
    long v;
    int T = 0;
    int64_t Vu = 0;
    while (f && fscanf(f, "%63s %ld", key, &v) == 2) {
        if (!strcmp(key, "T")) T = (int)v;
        else if (!strcmp(key, "Vu")) Vu = v;
    }
    if (f) fclose(f);
    if (T < 1 || T > MAX_T || Vu < 1) {
        printf("FAIL: %s has no usable T / Vu\n", meta);
        return 1;
    }
    int32_t *ids = gt_slurp(fx, "ids.i32", (size_t)T * 4);
    float *want = gt_slurp(fx, "logits.f32", (size_t)T * (size_t)Vu * 4);
    if (!ids || !want) return 1;

    nn_model_t *m = NULL;
    const nn_open_opts_t oo = {.ctx = MAX_T, .memory = "full"};
    const int orc = nn_model_open(model, &oo, &m);
    if (orc == NN_E_UNSUPPORTED) {
        printf("full model does not fit (%s); running the internal checks in cache mode\n", nn_last_error());
        const int bad = run_rows(model, ids, T, want, Vu, POOL);
        free(ids);
        free(want);
        printf("t_exec_real: %s\n", fails || bad ? "FAILED" : "cache-mode checks passed");
        return fails || bad ? 1 : 0;
    }
    if (orc != NN_OK) {
        printf("FAIL: open %s: %s\n", model, nn_last_error());
        return 1;
    }
    if (nn_model_vocab(m) != Vu) {
        printf("FAIL: vocabulary %lld, fixture %lld\n", (long long)nn_model_vocab(m), (long long)Vu);
        return 1;
    }
    nn_ctx_t *c = nn_ctx_new(m);
    if (!c || nn_prefill(c, ids, (size_t)T, 1) != NN_OK) {
        printf("FAIL: prefill: %s\n", nn_last_error());
        return 1;
    }
    score_t rows = {0}, steps = {0};
    for (int t = 0; t < T; t++) score(&rows, nn_logits_row(c, (size_t)t), want + (size_t)t * (size_t)Vu, Vu);
    report("batched prompt rows", &rows, 1);

    nn_ctx_reset(c);
    for (int t = 0; t < T; t++) {
        const int rc = t == 0 ? nn_prefill(c, ids, 1, 0) : nn_decode_step(c, ids[t]);
        if (rc != NN_OK) {
            printf("FAIL decode steps: position %d: %s\n", t, nn_last_error());
            return 1;
        }
        score(&steps, nn_logits(c), want + (size_t)t * (size_t)Vu, Vu);
    }
    report("decode steps", &steps, 0);

    /* greedy generation (the GPU picks the tokens, one step runs ahead) against argmax decode steps */
    int32_t got[1 + N_GEN_LONG] = {0}, want_ids[N_GEN];
    const nn_gen_params_t gp = {.max_tokens = N_GEN, .ignore_eos = 1};
    nn_ctx_reset(c);
    const int grc = nn_generate(c, ids, (size_t)T, &gp, collect, got);
    const int64_t gpos = nn_ctx_pos(c);
    nn_ctx_reset(c);
    int same = grc == NN_OK && got[0] == N_GEN && nn_prefill(c, ids, (size_t)T, 0) == NN_OK;
    for (int i = 0; same && i < N_GEN; i++) {
        want_ids[i] = nn_argmax(nn_logits(c), Vu);
        same = want_ids[i] == got[1 + i] && (i + 1 == N_GEN || nn_decode_step(c, want_ids[i]) == NN_OK);
    }
    same &= gpos == nn_ctx_pos(c);
    printf("%s greedy generation of %d tokens equals argmax decode steps\n", same ? "ok  " : "FAIL", N_GEN);
    if (!same) fails++;

    nn_ctx_free(c);
    nn_model_close(m);

    int32_t batched[1 + N_GEN_LONG], serial[1 + N_GEN_LONG];
    if (generate(model, 0, ids, T, batched) || generate(model, 1, ids, T, serial)) {
        printf("FAIL generation of %d tokens: %s\n", N_GEN_LONG, nn_last_error());
        return 1;
    }
    int n_same = 0;
    while (n_same < N_GEN_LONG && batched[1 + n_same] == serial[1 + n_same]) n_same++;
    printf("%s greedy generation after a batched prompt equals it after a token-by-token prompt for %d of %d tokens",
           n_same >= MIN_SAME ? "ok  " : "FAIL", n_same, N_GEN_LONG);
    if (n_same < N_GEN_LONG)
        printf(" (token %d: %d batched, %d token by token)", n_same, batched[1 + n_same], serial[1 + n_same]);
    printf("\n");
    if (n_same < MIN_SAME) fails++;
    run_rows(model, ids, T, want, Vu, 0);
    run_rows(model, ids, T, want, Vu, POOL);
    free(ids);
    free(want);
    printf("t_exec_real: %s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
