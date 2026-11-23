/* t_exec_real - the real q4 Inkling-2-Mini against reference logits for a 19-token chat prompt.
 *
 * Teacher-forces the fixture ids twice, once as a prompt with every row's logits and once as one
 * token then 18 decode steps, and requires at every position the fixture's top-1 token and a logit
 * error of at most MAX_ABS. The fixtures come from tools/ref/dump_fixtures.py on the same weights;
 * the engine's f32 summation order differs from the reference's, which the 48 visits amplify into
 * logit differences of a few units. Paths: NOMNOM_INKLING_Q4 (default ~/models/inkling-2-mini-q4.nnq)
 * and NOMNOM_Q4_FIXTURES (default ~/models/fixtures/q4_chat19). Exits 77 when either is missing. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "nomnom/nomnom.h"

#define MAX_ABS 6.0
#define MAX_T 64

#define N_GEN 12

static int fails;

static int collect(void *user, int32_t id, const char *text, size_t len) {
    (void)text;
    (void)len;
    int32_t *v = user;
    if (id >= 0 && v[0] < N_GEN) v[1 + v[0]++] = id;
    return 0;
}

static void *slurp(const char *dir, const char *name, size_t want) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    void *p = malloc(want ? want : 1);
    const size_t got = fread(p, 1, want, f);
    const int extra = fgetc(f) != EOF;
    fclose(f);
    if (got != want || extra) {
        fprintf(stderr, "%s: expected %zu bytes\n", path, want);
        free(p);
        return NULL;
    }
    return p;
}

static void path_or(char *out, size_t n, const char *env, const char *rel) {
    const char *v = getenv(env), *home = getenv("HOME");
    if (v && *v) snprintf(out, n, "%s", v);
    else snprintf(out, n, "%s/%s", home ? home : "", rel);
}

typedef struct {
    int miss, n;
    double worst, sum;
} score_t;

static void score(score_t *s, const float *got, const float *want, int64_t Vu) {
    double mx = 0;
    for (int64_t i = 0; i < Vu; i++) mx = fmax(mx, fabs((double)got[i] - (double)want[i]));
    const int32_t g = nn_argmax(got, Vu), w = nn_argmax(want, Vu);
    if (g != w)
        printf("  position %d: engine top-1 %d (%.3f, fixture %.3f), fixture top-1 %d (%.3f, engine %.3f)\n", s->n, g,
               got[g], want[g], w, want[w], got[w]);
    s->miss += g != w;
    s->worst = fmax(s->worst, mx);
    s->sum += mx;
    s->n++;
}

static void report(const char *name, const score_t *s) {
    const int ok = s->miss == 0 && s->worst <= MAX_ABS;
    printf("%s %s: top-1 misses %d of %d, max |dlogit| %.3f, mean of per-position max %.3f\n", ok ? "ok  " : "FAIL",
           name, s->miss, s->n, s->worst, s->sum / s->n);
    if (!ok) fails++;
}

int main(void) {
    char model[1024], fx[1024], meta[1100];
    path_or(model, sizeof model, "NOMNOM_INKLING_Q4", "models/inkling-2-mini-q4.nnq");
    path_or(fx, sizeof fx, "NOMNOM_Q4_FIXTURES", "models/fixtures/q4_chat19");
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
    int32_t *ids = slurp(fx, "ids.i32", (size_t)T * 4);
    float *want = slurp(fx, "logits.f32", (size_t)T * (size_t)Vu * 4);
    if (!ids || !want) return 1;

    nn_model_t *m = NULL;
    const nn_open_opts_t oo = {.ctx = MAX_T};
    if (nn_model_open(model, &oo, &m) != NN_OK) {
        printf("FAIL: open %s: %s\n", model, nn_last_error());
        return 1;
    }
    if (nn_model_vocab(m) != Vu) {
        printf("FAIL: vocabulary %lld, fixture %lld\n", (long long)nn_model_vocab(m), (long long)Vu);
        return 1;
    }
    nn_ctx_t *c = nn_ctx_new(m, 0);
    if (!c || nn_prefill(c, ids, (size_t)T, -1) != NN_OK) {
        printf("FAIL: prefill: %s\n", nn_last_error());
        return 1;
    }
    score_t rows = {0}, steps = {0};
    for (int t = 0; t < T; t++) score(&rows, nn_logits_row(c, (size_t)t), want + (size_t)t * (size_t)Vu, Vu);
    report("prompt rows", &rows);

    nn_ctx_reset(c);
    for (int t = 0; t < T; t++) {
        const int rc = t == 0 ? nn_prefill(c, ids, 1, 0) : nn_decode_step(c, ids[t]);
        if (rc != NN_OK) {
            printf("FAIL decode steps: position %d: %s\n", t, nn_last_error());
            return 1;
        }
        score(&steps, nn_logits(c), want + (size_t)t * (size_t)Vu, Vu);
    }
    report("decode steps", &steps);

    /* greedy generation (the GPU picks the tokens, one step runs ahead) against argmax decode steps */
    int32_t got[1 + N_GEN] = {0}, want_ids[N_GEN];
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
    free(ids);
    free(want);
    printf("t_exec_real: %s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
