/* t_spec - greedy speculative decoding on tiny q4 checkpoints. Planted and repetitive prompts make the
 * prompt-lookup drafter draft; exact output is required at widths 2 to 4, while width 8 is a numerics
 * probe. A zero unembedding makes acceptance, rejection and stops inside a verify run deterministic, and
 * the random checkpoint checks long generations across the 1024-row local ring. Exits 77 when the Python
 * reference is unavailable. */
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gpu/gpu_test.h"
#include "model/exec.h"
#include "nomnom/nomnom.h"

#define PY ".venv/bin/python"
#define CTX 1120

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

/* the tiny checkpoints with a 1024-row local window, in t_rollback's fixture directory */
static int prepare(const char *build, const char *kind, const char *quant, char *nnq, size_t nn) {
    char hash[128], dir[1100], ckpt[1200], cli[1100], cmd[4096];
    if (sh_out("cat tools/ref/*.py | shasum -a 256", hash, sizeof hash) != 0 || strlen(hash) < 16) return -1;
    hash[16] = 0;
    snprintf(dir, sizeof dir, "%s/fixtures/rollback_tiny/%s/%s", build, hash,
             !strcmp(kind, "zero") ? "w1024_zero" : "w1024");
    snprintf(ckpt, sizeof ckpt, "%s/ckpt", dir);
    snprintf(nnq, nn, "%s/%s", dir, !strcmp(quant, "native") ? "native.nnq" : "model.nnq");
    snprintf(cli, sizeof cli, "%s/nomnom", build);
    if (access(cli, X_OK) != 0) {
        fprintf(stderr, "t_spec: CLI %s not built\n", cli);
        return -1;
    }
    if (access(nnq, R_OK) == 0) return 0;
    if (access(ckpt, R_OK) != 0) {
        printf("generating the %s speculative checkpoint in %s\n", kind, ckpt);
        snprintf(cmd, sizeof cmd,
                 "rm -rf '%s' && mkdir -p '%s' && " PY
                 " tools/ref/make_tiny.py --out '%s' --window 1024 --no-check%s >/dev/null",
                 ckpt, ckpt, ckpt, !strcmp(kind, "zero") ? " --zero-unembed" : "");
        if (sh(cmd) != 0) return -1;
    }
    snprintf(cmd, sizeof cmd, "'%s' convert '%s' -o '%s' --quant %s >/dev/null", cli, ckpt, nnq, quant);
    return sh(cmd);
}

static nn_model_t *open_knob_opts(const char *path, int spec, const char *w, const char *min) {
    unsetenv("NOMNOM_EXP_SPEC");
    unsetenv("NOMNOM_EXP_SPEC_W");
    unsetenv("NOMNOM_EXP_SPEC_MIN");
    if (spec) setenv("NOMNOM_EXP_SPEC", "1", 1);
    if (w) setenv("NOMNOM_EXP_SPEC_W", w, 1);
    if (min) setenv("NOMNOM_EXP_SPEC_MIN", min, 1);
    const nn_open_opts_t o = {.ctx = CTX, .chunk = 1};
    nn_model_t *m = NULL;
    if (nn_model_open(path, &o, &m) != NN_OK) fprintf(stderr, "open %s: %s\n", path, nn_last_error());
    unsetenv("NOMNOM_EXP_SPEC");
    unsetenv("NOMNOM_EXP_SPEC_W");
    unsetenv("NOMNOM_EXP_SPEC_MIN");
    return m;
}

static nn_model_t *open_knob(const char *path, int spec) { return open_knob_opts(path, spec, NULL, NULL); }
static nn_model_t *open_knob_min(const char *path, int spec, const char *min) {
    return open_knob_opts(path, spec, NULL, min);
}
static nn_model_t *open_fp8(const char *path, int spec) {
    setenv("NOMNOM_EXP_KV_FP8", "1", 1);
    nn_model_t *m = open_knob(path, spec);
    unsetenv("NOMNOM_EXP_KV_FP8");
    return m;
}

typedef struct {
    int32_t ids[256];
    int n, stop_after;
} rec_t;

static int record(void *user, int32_t id, const char *text, size_t len) {
    (void)text;
    (void)len;
    rec_t *r = user;
    if (id >= 0 && r->n < 256) r->ids[r->n++] = id;
    return r->stop_after && id >= 0 && r->n == r->stop_after;
}

typedef struct {
    int64_t steps, drafted, accepted, plain, gen;
} delta_t;

static int one_gen(nn_ctx_t *c, const int32_t *prompt, int n, int max, int stop_after, rec_t *r, delta_t *d) {
    const nn_stats_t before = *nn_stats(c);
    memset(r, 0, sizeof *r);
    r->stop_after = stop_after;
    nn_gen_params_t gp = {.max_tokens = max, .ignore_eos = 1};
    nn_ctx_reset(c);
    const int rc = nn_generate(c, prompt, (size_t)n, &gp, record, r);
    const nn_stats_t after = *nn_stats(c);
    *d = (delta_t){after.spec_steps - before.spec_steps, after.spec_drafted - before.spec_drafted,
                   after.spec_accepted - before.spec_accepted, after.spec_plain - before.spec_plain,
                   after.gen_tokens - before.gen_tokens};
    return rc;
}

typedef struct {
    int same, ra, rb;
} cmp_t;

static cmp_t measure_gen(nn_ctx_t *plain,
                         nn_ctx_t *spec,
                         const int32_t *prompt,
                         int n,
                         int max,
                         int stop_after,
                         const char *name,
                         delta_t *ds) {
    rec_t a, b;
    delta_t da;
    const int ra = one_gen(plain, prompt, n, max, stop_after, &a, &da);
    const int rb = one_gen(spec, prompt, n, max, stop_after, &b, ds);
    int same = ra == rb && a.n == b.n;
    int mismatch = a.n == b.n ? -1 : a.n < b.n ? a.n : b.n;
    for (int i = 0; i < a.n && i < b.n; i++) {
        if (a.ids[i] != b.ids[i]) {
            same = 0;
            if (mismatch < 0) mismatch = i;
            break;
        }
    }
    same = same && nn_ctx_pos(plain) == nn_ctx_pos(spec) && da.gen == ds->gen;
    printf("%-52s info  plain %d tokens pos %lld, spec %d tokens pos %lld, verify %lld drafted %lld "
           "accepted %lld plain %lld gen %lld/%lld ids",
           name, a.n, (long long)nn_ctx_pos(plain), b.n, (long long)nn_ctx_pos(spec), (long long)ds->steps,
           (long long)ds->drafted, (long long)ds->accepted, (long long)ds->plain, (long long)da.gen,
           (long long)ds->gen);
    for (int i = 0; i < a.n && i < 12; i++) printf(" %d", a.ids[i]);
    if (!same && mismatch >= 0 && mismatch < a.n && mismatch < b.n)
        printf(" first-mismatch %d plain %d spec %d", mismatch, a.ids[mismatch], b.ids[mismatch]);
    printf("\n");
    return (cmp_t){same, ra, rb};
}

static void compare_gen(nn_ctx_t *plain,
                        nn_ctx_t *spec,
                        const int32_t *prompt,
                        int n,
                        int max,
                        int stop_after,
                        const char *name,
                        delta_t *ds) {
    const cmp_t r = measure_gen(plain, spec, prompt, n, max, stop_after, name, ds);
    expect(name, r.same, "rc %d/%d", r.ra, r.rb);
}

/* plants the first token's [5, token] suffix earlier in the prompt, growing the planted set until the
 * token belongs to it, so the first speculative step of every width has drafts even when generation is not
 * repetitive */
static int drafting_prompt(nn_ctx_t *plain, int32_t *ids) {
    int ys[24], nys = 1;
    ys[0] = 1;
    for (int it = 0; it < 24; it++) {
        for (int i = 0; i < 16; i++) ids[i] = 20 + (i * 37) % 450;
        for (int j = 0; j < nys; j++) {
            const int at = 16 + 8 * j;
            ids[at] = 5;
            ids[at + 1] = ys[j];
            for (int i = 0; i < 6; i++) ids[at + 2 + i] = 11 + i;
        }
        const int n = 16 + 8 * nys + 1;
        ids[n - 1] = 5;
        rec_t r;
        delta_t d;
        const int rc = one_gen(plain, ids, n, 1, 0, &r, &d);
        if (rc != NN_OK || !r.n) return -1;
        for (int i = 0; i < nys; i++)
            if (r.ids[0] == ys[i]) return n;
        if (nys == 24) return -1;
        ys[nys++] = r.ids[0];
    }
    return -1;
}

/* Repeats one greedy continuation of the random model until that repetition itself gives the n-gram
 * drafter an accepted draft. Returns the prompt length, or -1. */
static int continuation_prompt(nn_ctx_t *plain, nn_ctx_t *spec, int32_t *ids, delta_t *ds) {
    for (int attempt = 0; attempt < 48; attempt++) {
        int32_t seed[8];
        for (int i = 0; i < 8; i++) seed[i] = (int32_t)((attempt * 73 + i * 41 + 19) % 499 + 1);
        rec_t cont;
        delta_t dd;
        if (one_gen(plain, seed, 8, 24, 0, &cont, &dd) != NN_OK || cont.n < 8) continue;
        int n = 0;
        for (int rep = 0; rep < 3; rep++)
            for (int i = 0; i < cont.n; i++) ids[n++] = cont.ids[i];
        const cmp_t r = measure_gen(plain, spec, ids, n, 64, 0, "random: repeated greedy continuation probe", ds);
        if (r.ra == NN_OK && r.rb == NN_OK && r.same && ds->accepted > 0) return n;
    }
    return -1;
}

static void fill_pattern(int32_t *ids, int n, int period, int nonzero) {
    for (int i = 0; i < n; i++) ids[i] = nonzero ? (int32_t)(i % period + 1) : 0;
}

static int32_t tok_at(int64_t pos, int salt) { return (int32_t)((pos * 131 + salt * 29 + 17) % 499 + 1); }

/* consecutive rows against the same rows token by token; logits may differ by summation order, picks may not */
static void numerics(nn_exec_model_t *m, int64_t p, int k, int require_picks) {
    char err[512], name[128];
    nn_exec_ctx_t *base = NULL, *a = NULL, *b = NULL;
    int rc = nn_exec_ctx_new(&base, m, err, sizeof err);
    int32_t *ids = malloc((size_t)(p + k) * sizeof *ids);
    for (int i = 0; i < p + k; i++) ids[i] = tok_at(i, 0);
    if (rc == NN_OK) rc = nn_exec_prefill(base, ids, (size_t)p, 256, NULL, err, sizeof err);
    if (rc == NN_OK) rc = nn_exec_ctx_new(&a, m, err, sizeof err);
    if (rc == NN_OK) rc = nn_exec_ctx_copy(a, base, err, sizeof err);
    if (rc == NN_OK) rc = nn_exec_ctx_new(&b, m, err, sizeof err);
    if (rc == NN_OK) rc = nn_exec_ctx_copy(b, base, err, sizeof err);
    const size_t V = (size_t)nn_exec_model_info(m)->vocab;
    float *la = malloc((size_t)k * V * sizeof *la), *lb = malloc((size_t)k * V * sizeof *lb);
    int32_t pick[NN_ROWS_MAX] = {0};
    nn_exec_row_t rows[NN_ROWS_MAX];
    for (int i = 0; i < k; i++) rows[i] = (nn_exec_row_t){a, ids[p + i]};
    if (rc == NN_OK) rc = nn_exec_step_rows(m, rows, k, la, pick, err, sizeof err);
    if (rc == NN_OK) rc = nn_exec_run(b, ids + p, (size_t)k, lb, err, sizeof err);
    int bitdiff = 0, pickbad = 0;
    for (int r = 0; rc == NN_OK && r < k; r++) {
        bitdiff += memcmp(la + (size_t)r * V, lb + (size_t)r * V, V * sizeof *la) != 0;
        pickbad += pick[r] != nn_argmax(lb + (size_t)r * V, (int64_t)V);
    }
    snprintf(name, sizeof name, "multi-row picks p=%lld k=%d", (long long)p, k);
    printf("%-52s info  %d of %d rows differ in logits bits, %d pick mismatches\n", name, bitdiff, k, pickbad);
    expect(name, rc == NN_OK && (!require_picks || !pickbad), "%s", rc == NN_OK ? "" : err);
    free(lb);
    free(la);
    free(ids);
    nn_exec_ctx_free(b);
    nn_exec_ctx_free(a);
    nn_exec_ctx_free(base);
}

int main(int argc, char **argv) {
    (void)argc;
    if (access(PY, X_OK) != 0 || access("tools/ref/make_tiny.py", R_OK) != 0) {
        printf("t_spec: no Python reference (%s, tools/ref); skipped\n", PY);
        return 77;
    }
    char build[1024], random_nnq[1200], zero_nnq[1200], native_nnq[1200];
    snprintf(build, sizeof build, "%s", argv[0]);
    for (int up = 0; up < 2; up++) {
        char *sl = strrchr(build, '/');
        if (sl) *sl = 0;
        else snprintf(build, sizeof build, ".");
    }
    if (prepare(build, "random", "q4", random_nnq, sizeof random_nnq) != 0 ||
        prepare(build, "zero", "q4", zero_nnq, sizeof zero_nnq) != 0 ||
        prepare(build, "random", "native", native_nnq, sizeof native_nnq) != 0)
        return 1;

    nn_model_t *rp = open_knob(random_nnq, 0), *rs = open_knob(random_nnq, 1);
    nn_model_t *r2 = open_knob_opts(random_nnq, 1, "2", "0");
    nn_model_t *r3 = open_knob_opts(random_nnq, 1, "3", "0");
    nn_model_t *r4 = open_knob_opts(random_nnq, 1, "4", "0");
    nn_model_t *r8 = open_knob_opts(random_nnq, 1, "8", "0");
    nn_model_t *zp = open_knob(zero_nnq, 0), *zs = open_knob_opts(zero_nnq, 1, "4", NULL);
    nn_model_t *zm = open_knob_min(zero_nnq, 1, "16");
    nn_model_t *zw = open_knob_opts(zero_nnq, 1, "3", NULL);
    nn_model_t *rn = open_knob(native_nnq, 1);
    nn_ctx_t *rc0 = rp ? nn_ctx_new(rp) : NULL, *rc1 = rs ? nn_ctx_new(rs) : NULL;
    nn_ctx_t *rw2 = r2 ? nn_ctx_new(r2) : NULL, *rw3 = r3 ? nn_ctx_new(r3) : NULL;
    nn_ctx_t *rw4 = r4 ? nn_ctx_new(r4) : NULL, *rw8 = r8 ? nn_ctx_new(r8) : NULL;
    nn_ctx_t *zc0 = zp ? nn_ctx_new(zp) : NULL, *zc1 = zs ? nn_ctx_new(zs) : NULL;
    nn_ctx_t *zc2 = zm ? nn_ctx_new(zm) : NULL, *zc3 = zw ? nn_ctx_new(zw) : NULL;
    nn_ctx_t *rcn = rn ? nn_ctx_new(rn) : NULL;
    if (!rc0 || !rc1 || !rw2 || !rw3 || !rw4 || !rw8 || !zc0 || !zc1 || !zc2 || !zc3 || !rcn) {
        expect("spec: open models and contexts", 0, "%s", nn_last_error());
        return 1;
    }

    int32_t *prompt = malloc(1030 * sizeof *prompt);
    delta_t d;

    fill_pattern(prompt, 64, 4, 1);
    compare_gen(rc0, rc1, prompt, 64, 96, 0, "random: repetitive generation is token-identical", &d);

    const int dn = drafting_prompt(rc0, prompt);
    expect("random: a prompt can seed the first draft", dn > 0, "n %d", dn);
    if (dn > 0) {
        compare_gen(rc0, rw2, prompt, dn, 64, 0, "random: SPEC_W=2 output is token-identical", &d);
        expect("random: SPEC_W=2 runs a verify step", d.steps > 0, "verify %lld", (long long)d.steps);
        compare_gen(rc0, rw3, prompt, dn, 64, 0, "random: SPEC_W=3 output is token-identical", &d);
        expect("random: SPEC_W=3 runs a verify step", d.steps > 0, "verify %lld", (long long)d.steps);
        compare_gen(rc0, rw4, prompt, dn, 64, 0, "random: SPEC_W=4 output is token-identical", &d);
        expect("random: SPEC_W=4 runs a verify step", d.steps > 0, "verify %lld", (long long)d.steps);
        delta_t d8;
        const cmp_t wide = measure_gen(rc0, rw8, prompt, dn, 64, 0, "random: SPEC_W=8 numerics probe", &d8);
        printf("%-52s info  output %s, verify %lld drafted %lld accepted %lld\n", "random: SPEC_W=8 divergence report",
               wide.same ? "identical" : "DIVERGED", (long long)d8.steps, (long long)d8.drafted,
               (long long)d8.accepted);
        expect("random: SPEC_W=8 probe completes", wide.ra == NN_OK && wide.rb == NN_OK, "rc %d/%d", wide.ra, wide.rb);
        expect("random: SPEC_W=8 runs a verify step", d8.steps > 0, "verify %lld", (long long)d8.steps);
    }

    const int cn = continuation_prompt(rc0, rw4, prompt, &d);
    expect("random: repeated continuation accepts drafts", cn > 0, "prompt %d", cn);
    if (cn > 0) {
        compare_gen(rc0, rw2, prompt, cn, 64, 0, "random: accepted continuation is exact at SPEC_W=2", &d);
        expect("random: SPEC_W=2 accepts a continuation draft", d.accepted > 0, "accepted %lld", (long long)d.accepted);
        compare_gen(rc0, rw3, prompt, cn, 64, 0, "random: accepted continuation is exact at SPEC_W=3", &d);
        expect("random: SPEC_W=3 accepts a continuation draft", d.accepted > 0, "accepted %lld", (long long)d.accepted);
        compare_gen(rc0, rw4, prompt, cn, 64, 0, "random: accepted continuation is exact at SPEC_W=4", &d);
        expect("random: generation continues after accepted drafts", d.accepted > 0 && d.gen > d.accepted,
               "accepted %lld gen %lld", (long long)d.accepted, (long long)d.gen);
    }

    setenv("NOMNOM_EXP_TOPK_MIN_W", "0.3", 1);
    nn_model_t *pp = open_knob(random_nnq, 0), *ps = open_knob(random_nnq, 1);
    unsetenv("NOMNOM_EXP_TOPK_MIN_W");
    nn_ctx_t *pc0 = pp ? nn_ctx_new(pp) : NULL, *pc1 = ps ? nn_ctx_new(ps) : NULL;
    if (pc0 && pc1) {
        const int pn = drafting_prompt(pc0, prompt);
        expect("pruned: a prompt can seed the first draft", pn > 0, "n %d", pn);
        if (pn > 0) {
            compare_gen(pc0, pc1, prompt, pn, 64, 0, "pruned: SPEC output is token-identical", &d);
            expect("pruned: SPEC runs a verify step", d.steps > 0, "verify %lld", (long long)d.steps);
        }
    } else {
        expect("pruned: open models and contexts", 0, "%s", nn_last_error());
    }
    nn_ctx_free(pc1);
    nn_ctx_free(pc0);
    nn_model_close(ps);
    nn_model_close(pp);

    fill_pattern(prompt, 64, 4, 1);
    rec_t nr;
    delta_t nd;
    const int nrc = one_gen(rcn, prompt, 64, 32, 0, &nr, &nd);
    expect("native: SPEC uses only plain steps", nrc == NN_OK && nd.steps == 0 && nd.plain > 0,
           "rc %d verify %lld plain %lld", nrc, (long long)nd.steps, (long long)nd.plain);

    fill_pattern(prompt, 1030, 8, 1);
    compare_gen(rc0, rc1, prompt, 1030, 80, 0, "random: exact across the local-ring wrap", &d);
    expect("random: a rejected first draft runs in a verify step", d.steps > 0 && d.drafted > 0 && d.accepted == 0,
           "verify %lld drafted %lld accepted %lld", (long long)d.steps, (long long)d.drafted, (long long)d.accepted);

    nn_model_t *fp = open_fp8(random_nnq, 0), *fsp = open_fp8(random_nnq, 1);
    nn_ctx_t *fc0 = fp ? nn_ctx_new(fp) : NULL, *fc1 = fsp ? nn_ctx_new(fsp) : NULL;
    if (!fc0 || !fc1) {
        expect("fp8: open models and contexts", 0, "%s", nn_last_error());
    } else {
        fill_pattern(prompt, 64, 4, 1);
        compare_gen(fc0, fc1, prompt, 64, 96, 0, "fp8: repetitive generation is token-identical", &d);
        const int fdn = drafting_prompt(fc0, prompt);
        expect("fp8: a prompt can seed the first draft", fdn > 0, "n %d", fdn);
        if (fdn > 0) {
            compare_gen(fc0, fc1, prompt, fdn, 64, 0, "fp8: SPEC output is token-identical", &d);
            expect("fp8: SPEC runs a verify step", d.steps > 0, "verify %lld", (long long)d.steps);
        }
        fill_pattern(prompt, 1030, 8, 1);
        compare_gen(fc0, fc1, prompt, 1030, 80, 0, "fp8: SPEC is token-identical across the local-ring wrap", &d);
        expect("fp8: a rejected first draft runs in a verify step", d.steps > 0 && d.drafted > 0 && d.accepted == 0,
               "verify %lld drafted %lld accepted %lld", (long long)d.steps, (long long)d.drafted,
               (long long)d.accepted);
    }
    nn_ctx_free(fc1);
    nn_ctx_free(fc0);
    nn_model_close(fsp);
    nn_model_close(fp);

    fill_pattern(prompt, 32, 4, 0);
    compare_gen(zc0, zc1, prompt, 32, 32, 0, "zero: full acceptance is token-identical", &d);
    expect("zero: drafts are fully accepted", d.drafted > 0 && d.accepted == d.drafted, "drafted %lld accepted %lld",
           (long long)d.drafted, (long long)d.accepted);

    fill_pattern(prompt, 32, 2, 1);
    compare_gen(zc0, zc1, prompt, 32, 16, 0, "zero: an unmatched prompt suffix is token-identical", &d);

    const int32_t partial[] = {5, 0, 0, 0, 7, 8, 5, 0};
    compare_gen(zc0, zc1, partial, 8, 3, 0, "zero: partial acceptance is token-identical", &d);
    expect("zero: at the 0.5 prior the gate verifies one of three drafts", d.steps == 1 && d.drafted == 1 && d.accepted == 1,
           "verify %lld drafted %lld accepted %lld", (long long)d.steps, (long long)d.drafted, (long long)d.accepted);
    compare_gen(zc0, zc1, partial, 8, 2, 0, "zero: max_tokens stops inside partial acceptance", &d);
    expect("zero: the stopped step still verifies its draft",
           d.steps == 1 && d.drafted == 1 && d.accepted == 1, "verify %lld drafted %lld accepted %lld",
           (long long)d.steps, (long long)d.drafted, (long long)d.accepted);
    compare_gen(zc0, zc2, partial, 8, 3, 0, "zero: SPEC_MIN can suppress every draft", &d);
    expect("zero: SPEC_MIN suppresses drafting", d.steps == 0 && d.drafted == 0, "verify %lld drafted %lld",
           (long long)d.steps, (long long)d.drafted);

    const int32_t full3[] = {5, 0, 0, 0, 0, 7, 8, 5, 0};
    compare_gen(zc0, zc3, full3, 9, 4, 0, "zero: SPEC_W caps a fully accepted run", &d);
    expect("zero: SPEC_W=3 verifies at most two drafts a step", d.steps > 0 && d.drafted <= 2 * d.steps,
           "verify %lld drafted %lld accepted %lld", (long long)d.steps, (long long)d.drafted, (long long)d.accepted);

    fill_pattern(prompt, 32, 4, 0);
    compare_gen(zc0, zc1, prompt, 32, 4, 0, "zero: max_tokens lands inside a verify run", &d);
    compare_gen(zc0, zc1, prompt, 32, 16, 4, "zero: callback stops inside a verify run", &d);
    free(prompt);

    char err[512];
    nn_exec_model_t *xm = NULL;
    if (nn_exec_model_open(&xm, random_nnq, CTX, 0, err, sizeof err) == NN_OK) {
        numerics(xm, 24, 4, 1);
        numerics(xm, 1020, 4, 1);
        numerics(xm, 1020, 8, 0);
        nn_exec_model_close(xm);
    } else {
        expect("multi-row numerics model", 0, "%s", err);
    }
    setenv("NOMNOM_EXP_KV_FP8", "1", 1);
    nn_exec_model_t *fm = NULL;
    const int frc = nn_exec_model_open(&fm, random_nnq, CTX, 0, err, sizeof err);
    unsetenv("NOMNOM_EXP_KV_FP8");
    if (frc == NN_OK) {
        numerics(fm, 24, 4, 1);
        numerics(fm, 1024, 4, 1);
        nn_exec_model_close(fm);
    } else {
        expect("fp8 multi-row numerics model", 0, "%s", err);
    }

    nn_ctx_free(rcn);
    nn_ctx_free(zc3);
    nn_ctx_free(zc2);
    nn_ctx_free(zc1);
    nn_ctx_free(zc0);
    nn_ctx_free(rw8);
    nn_ctx_free(rw4);
    nn_ctx_free(rw3);
    nn_ctx_free(rw2);
    nn_ctx_free(rc1);
    nn_ctx_free(rc0);
    nn_model_close(rn);
    nn_model_close(zw);
    nn_model_close(zm);
    nn_model_close(zs);
    nn_model_close(zp);
    nn_model_close(r8);
    nn_model_close(r4);
    nn_model_close(r3);
    nn_model_close(r2);
    nn_model_close(rs);
    nn_model_close(rp);
    printf("t_spec: %s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
