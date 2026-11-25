/* t_rollback - nn_exec_ctx_rollback (kv_ring_rows) after consecutive multi-row steps on the tiny q4 checkpoint.
 * The checkpoint is make_tiny's with a 1024-row sliding window, so positions 1020..1026 cross both
 * the local ring wrap and the global visits' split path. Each case runs k rows, rolls back to
 * p + j, continues with teacher-forced decode steps, and compares every logit bit with a context
 * that ran only the first j rows. Exits 77 when the Python reference is unavailable. */
#import <Metal/Metal.h>

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gpu/gpu_test.h"
#include "model/exec.h"

#define PY ".venv/bin/python"
#define CTX 1088
#define BASE_POS 1020
#define CONTINUE 3

static int fails;

static void expect(const char *name, int ok, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void expect(const char *name, int ok, const char *fmt, ...) {
    printf("%-52s %s  ", name, ok ? "ok  " : "FAIL");
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
    if (!ok) fails++;
}

static int sh(const char *cmd) {
    const int rc = system(cmd);
    if (rc != 0) fprintf(stderr, "command failed (%d): %s\n", rc, cmd);
    return rc;
}

static int sh_out(const char *cmd, char *out, size_t n) {
    FILE *p = popen(cmd, "r");
    if (!p) return -1;
    const size_t got = fread(out, 1, n - 1, p);
    out[got] = 0;
    return pclose(p);
}

static int32_t tok_at(int64_t pos, int salt) { return (int32_t)((pos * 131 + salt * 29 + 17) % 499 + 1); }

/* the tiny checkpoint with a 1024-row local window, converted q4 beside it */
static int prepare(const char *build, char *nnq, size_t nn) {
    char hash[128], dir[1100], ckpt[1200], cli[1100], cmd[4096];
    if (sh_out("cat tools/ref/*.py | shasum -a 256", hash, sizeof hash) != 0 || strlen(hash) < 16) return -1;
    hash[16] = 0;
    snprintf(dir, sizeof dir, "%s/fixtures/rollback_tiny/%s", build, hash);
    snprintf(ckpt, sizeof ckpt, "%s/ckpt", dir);
    snprintf(nnq, nn, "%s/model.nnq", dir);
    snprintf(cli, sizeof cli, "%s/nomnom", build);
    if (access(cli, X_OK) != 0) {
        fprintf(stderr, "t_rollback: CLI %s not built\n", cli);
        return -1;
    }
    if (access(nnq, R_OK) == 0) return 0;
    printf("generating the rollback checkpoint in %s\n", ckpt);
    snprintf(cmd, sizeof cmd,
             "rm -rf '%s' && mkdir -p '%s' && " PY
             " tools/ref/make_tiny.py --out '%s' --window 1024 --no-check >/dev/null && "
             "'%s' convert '%s' -o '%s' --quant q4 >/dev/null",
             ckpt, ckpt, ckpt, cli, ckpt, nnq);
    return sh(cmd);
}

/* a and b at position p, both copies of one advanced context so every state bit is the same */
static int pair_at(nn_exec_model_t *m,
                   nn_exec_ctx_t *base,
                   int64_t p,
                   nn_exec_ctx_t **a,
                   nn_exec_ctx_t **b,
                   char *err,
                   size_t errlen) {
    *a = *b = NULL;
    nn_exec_ctx_t *at = NULL;
    int rc = nn_exec_ctx_new(&at, m, err, errlen);
    if (rc == NN_OK) rc = nn_exec_ctx_copy(at, base, err, errlen);
    while (rc == NN_OK && nn_exec_ctx_pos(at) < p) {
        const int64_t pos = nn_exec_ctx_pos(at);
        int32_t ids[16];
        const int n = (int)((p - pos) < 16 ? (p - pos) : 16);
        for (int i = 0; i < n; i++) ids[i] = tok_at(pos + i, 0);
        rc = nn_exec_run(at, ids, (size_t)n, NULL, err, errlen);
    }
    if (rc == NN_OK) rc = nn_exec_ctx_new(a, m, err, errlen);
    if (rc == NN_OK) rc = nn_exec_ctx_copy(*a, at, err, errlen);
    if (rc == NN_OK) rc = nn_exec_ctx_new(b, m, err, errlen);
    if (rc == NN_OK) rc = nn_exec_ctx_copy(*b, at, err, errlen);
    nn_exec_ctx_free(at);
    if (rc != NN_OK) {
        nn_exec_ctx_free(*a);
        nn_exec_ctx_free(*b);
        *a = *b = NULL;
    }
    return rc;
}

/* continuation after rollback against a context that never ran rows j..k-1 */
static void case_rb(nn_exec_model_t *m, nn_exec_ctx_t *base, int64_t p, int k, int j, int twice) {
    char err[512], name[128];
    nn_exec_ctx_t *a = NULL, *b = NULL;
    int rc = pair_at(m, base, p, &a, &b, err, sizeof err);
    if (rc != NN_OK) {
        expect("rollback: pair at position", 0, "%s", err);
        return;
    }
    nn_exec_row_t rows[NN_ROWS_MAX];
    for (int i = 0; i < k; i++) rows[i] = (nn_exec_row_t){a, tok_at(p + i, 0)};
    rc = nn_exec_step_rows(m, rows, k, NULL, NULL, err, sizeof err);
    if (rc == NN_OK && twice) rc = nn_exec_ctx_rollback(a, p + j + 2, err, sizeof err);
    if (rc == NN_OK) rc = nn_exec_ctx_rollback(a, p + j, err, sizeof err);
    for (int i = 0; rc == NN_OK && i < j; i++) rows[i] = (nn_exec_row_t){b, tok_at(p + i, 0)};
    if (rc == NN_OK && j) rc = nn_exec_step_rows(m, rows, j, NULL, NULL, err, sizeof err);
    snprintf(name, sizeof name, "rollback p=%lld k=%d j=%d%s position", (long long)p, k, j,
             twice ? " repeated" : "");
    const int posok = rc == NN_OK && nn_exec_ctx_pos(a) == p + j && nn_exec_ctx_pos(b) == p + j;
    expect(name, posok, "%s", rc != NN_OK ? err : posok ? "" : "position mismatch");

    const size_t V = (size_t)nn_exec_model_info(m)->vocab;
    float *la = malloc(V * 4), *lb = malloc(V * 4);
    int same = rc == NN_OK;
    for (int q = 0; same && q < CONTINUE; q++) {
        int32_t tok = tok_at(p + j + q, 1);
        rc = nn_exec_run(a, &tok, 1, la, err, sizeof err);
        if (rc == NN_OK) rc = nn_exec_run(b, &tok, 1, lb, err, sizeof err);
        same = rc == NN_OK && !memcmp(la, lb, V * 4);
    }
    snprintf(name, sizeof name, "rollback p=%lld k=%d j=%d%s logits bit-identical", (long long)p, k, j,
             twice ? " repeated" : "");
    expect(name, same, "%s", rc != NN_OK ? err : "");
    if (rc == NN_OK && !same) {
        int64_t first = -1;
        double maxabs = 0;
        for (size_t i = 0; i < V; i++) {
            if (!memcmp(&la[i], &lb[i], 4)) continue;
            if (first < 0) first = (int64_t)i;
            maxabs = fmax(maxabs, fabs((double)la[i] - lb[i]));
        }
        printf("    first %lld maxabs %.9g la %.9g lb %.9g\n", (long long)first, maxabs, la[first], lb[first]);
    }
    free(la);
    free(lb);
    nn_exec_ctx_free(a);
    nn_exec_ctx_free(b);
}

int main(int argc, char **argv) {
    (void)argc;
    if (access(PY, X_OK) != 0 || access("tools/ref/make_tiny.py", R_OK) != 0) {
        printf("t_rollback: no Python reference (%s, tools/ref); skipped\n", PY);
        return 77;
    }
    char build[1024], nnq[1200];
    snprintf(build, sizeof build, "%s", argv[0]);
    for (int up = 0; up < 2; up++) {
        char *sl = strrchr(build, '/');
        if (sl) *sl = 0;
        else snprintf(build, sizeof build, ".");
    }
    if (prepare(build, nnq, sizeof nnq) != 0) return 1;

    char err[512];
    nn_exec_model_t *m = NULL;
    nn_exec_ctx_t *base = NULL, *base_small = NULL;
    int rc = nn_exec_model_open(&m, nnq, CTX, 0, err, sizeof err);
    if (rc == NN_OK) rc = nn_exec_ctx_new(&base, m, err, sizeof err);
    if (rc == NN_OK) rc = nn_exec_ctx_new(&base_small, m, err, sizeof err);
    int32_t *ids = malloc((size_t)BASE_POS * 4);
    for (int i = 0; i < BASE_POS; i++) ids[i] = tok_at(i, 0);
    if (rc == NN_OK) rc = nn_exec_prefill(base, ids, BASE_POS, 256, NULL, err, sizeof err);
    if (rc == NN_OK) rc = nn_exec_prefill(base_small, ids, 24, 24, NULL, err, sizeof err);
    free(ids);
    if (rc != NN_OK) {
        expect("rollback: model and base context", 0, "%s", err);
        nn_exec_ctx_free(base);
        nn_exec_ctx_free(base_small);
        nn_exec_model_close(m);
        return 1;
    }

    case_rb(m, base_small, 24, 2, 0, 0);
    case_rb(m, base_small, 24, 2, 1, 0);
    case_rb(m, base_small, 24, 2, 2, 0);
    case_rb(m, base_small, 24, 5, 3, 0);
    case_rb(m, base, 1020, 8, 4, 0);
    case_rb(m, base, 1021, 8, 0, 0);
    case_rb(m, base, 1022, 8, 2, 1);
    case_rb(m, base, 1023, 8, 7, 0);
    case_rb(m, base, 1024, 6, 3, 0);
    case_rb(m, base, 1025, 4, 1, 0);
    case_rb(m, base, 1026, 8, 8, 0);

    nn_exec_ctx_free(base);
    nn_exec_ctx_free(base_small);
    nn_exec_model_close(m);
    printf("t_rollback: %s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
