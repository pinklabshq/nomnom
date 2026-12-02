/* t_spec - greedy and sampled speculative decoding on tiny checkpoints. Planted and repetitive prompts
 * make the prompt-lookup drafter draft; exact greedy output is required at widths 2 to 4, while width 8 is
 * a numerics probe. A zero unembedding makes acceptance, rejection and stops inside a verify run
 * deterministic and makes sampled output exactly comparable with plain sampling. The random checkpoint
 * checks long generations across the 1024-row local ring. A window wider than the fused attention's
 * keys refuses multi-row steps; its greedy nn_generate must equal the token-by-token reference and undo
 * the step queued behind a callback stop. Exits 77 when the Python reference is unavailable. */
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "api/gen.h"
#include "api/spec.h"
#include "api/test_hooks.h"
#include "gpu/gpu_test.h"
#include "model/exec.h"
#include "model/weights.h"
#include "model/xcache.h"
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

/* the tiny checkpoints with the given local window, in t_rollback's fixture directory */
static int prepare(const char *build, const char *kind, int window, char *out, size_t on) {
    char hash[128], dir[1100], ckpt[1200], cmd[4096];
    if (sh_out("cat tools/ref/*.py | shasum -a 256", hash, sizeof hash) != 0 || strlen(hash) < 16) return -1;
    hash[16] = 0;
    snprintf(dir, sizeof dir, "%s/fixtures/rollback_tiny/%s/w%d%s", build, hash, window,
             !strcmp(kind, "zero") ? "_zero" : "");
    snprintf(ckpt, sizeof ckpt, "%s/ckpt", dir);
    if (access(ckpt, R_OK) != 0) {
        printf("generating the %s speculative checkpoint in %s\n", kind, ckpt);
        snprintf(cmd, sizeof cmd,
                 "rm -rf '%s' && mkdir -p '%s' && " PY
                 " tools/ref/make_tiny.py --out '%s' --window %d --no-check%s >/dev/null",
                 ckpt, ckpt, ckpt, window, !strcmp(kind, "zero") ? " --zero-unembed" : "");
        if (sh(cmd) != 0) return -1;
    }
    snprintf(out, on, "%s", ckpt);
    return 0;
}

static nn_model_t *open_model(const char *path) {
    const nn_open_opts_t o = {.ctx = CTX, .chunk = 1};
    nn_model_t *m = NULL;
    if (nn_model_open(path, &o, &m) != NN_OK) fprintf(stderr, "open %s: %s\n", path, nn_last_error());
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

/* Plain reference generation. nn_generate is speculative whenever the model can verify rows, so the
 * comparisons need this token-by-token loop rather than a second engine mode. */
static int generate_plain_test(nn_model_t *m,
                               nn_ctx_t *c,
                               const int32_t *prompt,
                               size_t n,
                               const nn_gen_params_t *p,
                               nn_token_cb_t cb,
                               void *user) {
    nn_gen_t *g = NULL;
    int rc = nn_gen_new(&g, m, p, cb, user);
    if (rc != NN_OK) return rc;
    if (n) rc = nn_prefill(c, prompt, n, 0);
    else if (!nn_logits(c)) rc = NN_E_ARG;
    while (rc == NN_OK) {
        const int32_t id = nn_gen_pick(g, nn_logits(c));
        int done = 0;
        rc = nn_gen_push(g, id, &done);
        if (rc != NN_OK || done) break;
        rc = nn_decode_step(c, id);
    }
    rc = nn_gen_end(g, rc);
    nn_gen_free(g);
    return rc;
}

typedef struct {
    nn_ctx_t *c;
    nn_model_t *m;
    int width; /* 0: the plain reference loop */
    float min_accepted;
} gen_cfg_t;

static gen_cfg_t gen_cfgs[24];
static int n_gen_cfgs;

static void gen_cfg(nn_ctx_t *c, nn_model_t *m, int width, float min_accepted) {
    if (n_gen_cfgs < (int)(sizeof gen_cfgs / sizeof gen_cfgs[0]))
        gen_cfgs[n_gen_cfgs++] = (gen_cfg_t){c, m, width, min_accepted};
}

static const gen_cfg_t *gen_cfg_of(nn_ctx_t *c) {
    for (int i = 0; i < n_gen_cfgs; i++)
        if (gen_cfgs[i].c == c) return gen_cfgs + i;
    return NULL;
}

static int one_gen_params(
    nn_ctx_t *c, const int32_t *prompt, int n, const nn_gen_params_t *gp, int stop_after, rec_t *r, delta_t *d) {
    const nn_stats_t before = *nn_stats(c);
    memset(r, 0, sizeof *r);
    r->stop_after = stop_after;
    nn_ctx_reset(c);
    const gen_cfg_t *cfg = gen_cfg_of(c);
    const int rc = cfg && !cfg->width ? generate_plain_test(cfg->m, c, prompt, (size_t)n, gp, record, r)
                   : cfg ? nn_generate_spec_cfg(c, prompt, (size_t)n, gp, record, r, cfg->width, cfg->min_accepted)
                         : nn_generate(c, prompt, (size_t)n, gp, record, r);
    const nn_stats_t after = *nn_stats(c);
    *d = (delta_t){after.spec_steps - before.spec_steps, after.spec_drafted - before.spec_drafted,
                   after.spec_accepted - before.spec_accepted, after.spec_plain - before.spec_plain,
                   after.gen_tokens - before.gen_tokens};
    return rc;
}

static int one_gen(nn_ctx_t *c, const int32_t *prompt, int n, int max, int stop_after, rec_t *r, delta_t *d) {
    nn_gen_params_t gp = {.max_tokens = max, .ignore_eos = 1};
    return one_gen_params(c, prompt, n, &gp, stop_after, r, d);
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

static int same_rec(const rec_t *a, const rec_t *b) {
    if (a->n != b->n) return 0;
    for (int i = 0; i < a->n; i++)
        if (a->ids[i] != b->ids[i]) return 0;
    return 1;
}

/* Sampled generation with and without speculation on the zero checkpoint, whose logits are exactly zero
 * on every path: every seed tried must give token-identical output, and seeds are tried in order until
 * three of them had drafts accepted, so the accept path is exercised. */
static void compare_sampled_zero(
    nn_ctx_t *plain, nn_ctx_t *spec, const int32_t *prompt, int n, nn_gen_params_t gp, const char *name) {
    int same = 1, rcs = 1, hits = 0, tried = 0;
    int64_t steps = 0, drafted = 0, accepted = 0;
    gp.max_tokens = 64;
    gp.ignore_eos = 1;
    for (uint64_t seed = 1; seed <= 64 && hits < 3; seed++, tried++) {
        gp.seed = seed;
        rec_t a, b;
        delta_t da, db;
        const int ra = one_gen_params(plain, prompt, n, &gp, 0, &a, &da);
        const int rb = one_gen_params(spec, prompt, n, &gp, 0, &b, &db);
        rcs &= ra == NN_OK && rb == NN_OK;
        same &= same_rec(&a, &b) && nn_ctx_pos(plain) == nn_ctx_pos(spec) && da.gen == db.gen;
        steps += db.steps;
        drafted += db.drafted;
        accepted += db.accepted;
        hits += db.accepted > 0;
    }
    printf("%-52s info  %d seeds, verify %lld drafted %lld accepted %lld\n", name, tried, (long long)steps,
           (long long)drafted, (long long)accepted);
    expect(name, rcs && same, "%d seeds token-identical", tried);
    char vname[128];
    snprintf(vname, sizeof vname, "%s: drafts accepted", name);
    expect(vname, hits == 3, "%d of %d seeds accepted drafts", hits, tried);
}

typedef struct {
    nn_ctx_t *c;
    nn_gen_t *g;
    nn_spec_t *sp;
    rec_t rec;
    int32_t tok;
    int done;
    int64_t pos, gen;
} bstream_t;

/* ns concurrent generations through nn_spec_gen_step_batch, against both single-stream references */
static void batch_case(nn_model_t *bm,
                       nn_ctx_t *plain,
                       nn_ctx_t *spec,
                       const int32_t *prompt,
                       int n,
                       int max,
                       int width,
                       float min_accepted,
                       int ns,
                       const char *name) {
    rec_t pr, sr;
    delta_t pd, sd;
    const int ra = one_gen(plain, prompt, n, max, 0, &pr, &pd);
    const int rb = one_gen(spec, prompt, n, max, 0, &sr, &sd);
    int same = ra == rb && same_rec(&pr, &sr) && nn_ctx_pos(plain) == nn_ctx_pos(spec) && pd.gen == sd.gen;

    bstream_t b[4] = {0};
    nn_gen_params_t gp[4] = {0};
    nn_stats_t before[4] = {0};
    int rc = NN_OK, ready = 0;
    for (int i = 0; i < ns; i++) {
        b[i].c = nn_ctx_new(bm);
        if (!b[i].c) rc = NN_E_IO;
        if (rc == NN_OK) rc = nn_prefill(b[i].c, prompt, (size_t)n, 0);
        gp[i] = (nn_gen_params_t){.max_tokens = max, .ignore_eos = 1};
        if (rc == NN_OK) rc = nn_gen_new(&b[i].g, bm, &gp[i], record, &b[i].rec);
        if (rc == NN_OK) rc = nn_spec_new_cfg(&b[i].sp, bm, prompt, (size_t)n, width, min_accepted);
        if (rc == NN_OK && !b[i].sp) rc = NN_E_UNSUPPORTED;
        if (rc != NN_OK) break;
        before[i] = *nn_stats(b[i].c);
        const int32_t first = nn_gen_pick(b[i].g, nn_logits(b[i].c));
        rc = nn_gen_push(b[i].g, first, &b[i].done);
        if (rc == NN_OK) nn_spec_push(b[i].sp, first);
        b[i].tok = first;
        ready++;
    }
    while (rc == NN_OK) {
        nn_spec_t *sps[4];
        nn_ctx_t *cs[4];
        nn_gen_t *gs[4];
        int32_t last[4], next[4];
        int done[4], rcs[4], idx[4], na = 0;
        for (int i = 0; i < ns; i++)
            if (!b[i].done) {
                sps[na] = b[i].sp;
                cs[na] = b[i].c;
                gs[na] = b[i].g;
                last[na] = b[i].tok;
                idx[na] = i;
                na++;
            }
        if (!na) break;
        const int brc = nn_spec_gen_step_batch(sps, cs, gs, last, next, done, rcs, na);
        if (brc != NN_OK) {
            rc = brc;
            break;
        }
        for (int q = 0; q < na; q++) {
            bstream_t *x = &b[idx[q]];
            if (rcs[q] != NN_OK && rc == NN_OK) rc = rcs[q];
            if (done[q] || rcs[q] != NN_OK) x->done = 1;
            else x->tok = next[q];
        }
    }
    int64_t steps = 0, drafted = 0, accepted = 0;
    for (int i = 0; i < ready; i++) {
        const int erc = nn_gen_end(b[i].g, rc);
        if (rc == NN_OK) rc = erc;
        const nn_stats_t after = *nn_stats(b[i].c);
        steps += after.spec_steps - before[i].spec_steps;
        drafted += after.spec_drafted - before[i].spec_drafted;
        accepted += after.spec_accepted - before[i].spec_accepted;
        b[i].pos = nn_ctx_pos(b[i].c);
        b[i].gen = after.gen_tokens - before[i].gen_tokens;
    }
    same = same && ready == ns;
    for (int i = 0; i < ready; i++)
        same = same && same_rec(&b[i].rec, &sr) && b[i].pos == nn_ctx_pos(spec) && b[i].gen == sd.gen;
    printf("%-52s info  batch %d streams rc %d, verify %lld drafted %lld accepted %lld\n", name, ns, rc,
           (long long)steps, (long long)drafted, (long long)accepted);
    expect(name, same && rc == NN_OK, "references rc %d/%d", ra, rb);
    char vname[128];
    snprintf(vname, sizeof vname, "%s: verify steps have drafts", name);
    expect(vname, steps > 0 && drafted > 0, "verify %lld drafted %lld", (long long)steps, (long long)drafted);
    for (int i = 0; i < ns; i++) {
        nn_spec_free(b[i].sp);
        nn_gen_free(b[i].g);
        nn_ctx_free(b[i].c);
    }
}

/* two greedy and two sampled streams share one speculative batch, with one greedy stream's spec NULL;
 * on the zero checkpoint every stream must match its own single-stream no-speculation generation exactly */
static void mixed_batch_case(nn_model_t *bm,
                             nn_ctx_t *plain,
                             const int32_t *prompt,
                             int n,
                             int max,
                             int width,
                             float min_accepted,
                             const char *name) {
    nn_gen_params_t gp[4] = {
        {.max_tokens = max, .ignore_eos = 1},
        {.max_tokens = max, .ignore_eos = 1},
        {.temp = 1.0f, .max_tokens = max, .ignore_eos = 1, .seed = 36781},
        {.temp = 0.8f,
         .rep_penalty = 1.3f,
         .freq_penalty = 0.4f,
         .presence_penalty = 0.2f,
         .penalty_last_n = 64,
         .max_tokens = max,
         .ignore_eos = 1,
         .seed = 175848},
    };
    rec_t want[4];
    delta_t wd[4];
    int64_t want_pos[4], want_gen[4];
    int refs = 1;
    for (int i = 0; i < 4; i++) {
        refs &= one_gen_params(plain, prompt, n, &gp[i], 0, &want[i], &wd[i]) == NN_OK;
        want_pos[i] = nn_ctx_pos(plain);
        want_gen[i] = wd[i].gen;
    }

    bstream_t b[4] = {0};
    nn_stats_t before[4] = {0};
    int rc = NN_OK, ready = 0;
    for (int i = 0; i < 4; i++) {
        b[i].c = nn_ctx_new(bm);
        if (!b[i].c) rc = NN_E_IO;
        if (rc == NN_OK) rc = nn_prefill(b[i].c, prompt, (size_t)n, 0);
        if (rc == NN_OK) rc = nn_gen_new(&b[i].g, bm, &gp[i], record, &b[i].rec);
        if (i != 1 && rc == NN_OK) rc = nn_spec_new_cfg(&b[i].sp, bm, prompt, (size_t)n, width, min_accepted);
        if (i != 1 && rc == NN_OK && !b[i].sp) rc = NN_E_UNSUPPORTED;
        if (rc != NN_OK) break;
        before[i] = *nn_stats(b[i].c);
        const int32_t first = nn_gen_pick(b[i].g, nn_logits(b[i].c));
        rc = nn_gen_push(b[i].g, first, &b[i].done);
        if (rc == NN_OK) nn_spec_push(b[i].sp, first);
        b[i].tok = first;
        ready++;
    }
    while (rc == NN_OK) {
        nn_spec_t *sps[4];
        nn_ctx_t *cs[4];
        nn_gen_t *gs[4];
        int32_t last[4], next[4];
        int done[4], rcs[4], idx[4], na = 0;
        for (int i = 0; i < 4; i++)
            if (!b[i].done) {
                sps[na] = b[i].sp;
                cs[na] = b[i].c;
                gs[na] = b[i].g;
                last[na] = b[i].tok;
                idx[na] = i;
                na++;
            }
        if (!na) break;
        const int brc = nn_spec_gen_step_batch(sps, cs, gs, last, next, done, rcs, na);
        if (brc != NN_OK) {
            rc = brc;
            break;
        }
        for (int q = 0; q < na; q++) {
            bstream_t *x = &b[idx[q]];
            if (rcs[q] != NN_OK && rc == NN_OK) rc = rcs[q];
            if (done[q] || rcs[q] != NN_OK) x->done = 1;
            else x->tok = next[q];
        }
    }
    int64_t steps = 0, drafted = 0, accepted = 0;
    int same = refs && ready == 4;
    for (int i = 0; i < ready; i++) {
        const int erc = nn_gen_end(b[i].g, rc);
        if (rc == NN_OK) rc = erc;
        const nn_stats_t after = *nn_stats(b[i].c);
        steps += after.spec_steps - before[i].spec_steps;
        drafted += after.spec_drafted - before[i].spec_drafted;
        accepted += after.spec_accepted - before[i].spec_accepted;
        b[i].pos = nn_ctx_pos(b[i].c);
        b[i].gen = after.gen_tokens - before[i].gen_tokens;
        same = same && same_rec(&b[i].rec, &want[i]) && b[i].pos == want_pos[i] && b[i].gen == want_gen[i];
    }
    printf("%-52s info  rc %d, verify %lld drafted %lld accepted %lld\n", name, rc, (long long)steps,
           (long long)drafted, (long long)accepted);
    expect(name, same && rc == NN_OK, "refs %d ready %d", refs, ready);
    char vname[128];
    snprintf(vname, sizeof vname, "%s: drafts accepted", name);
    expect(vname, steps > 0 && drafted > 0 && accepted > 0, "verify %lld drafted %lld accepted %lld", (long long)steps,
           (long long)drafted, (long long)accepted);
    for (int i = 0; i < 4; i++) {
        nn_spec_free(b[i].sp);
        nn_gen_free(b[i].g);
        nn_ctx_free(b[i].c);
    }
}

/* streams reaching max_tokens inside an accepted run finish independently while the rest of the batch continues */
static void batch_limits_case(
    nn_model_t *bm, nn_ctx_t *plain, const int32_t *prompt, int n, int width, float min_accepted, const char *name) {
    static const int maxs[3] = {2, 4, 8};
    rec_t want[3];
    delta_t dd;
    int64_t want_pos[3];
    int rc = NN_OK;
    for (int i = 0; i < 3; i++) {
        if (rc == NN_OK) rc = one_gen(plain, prompt, n, maxs[i], 0, &want[i], &dd);
        want_pos[i] = nn_ctx_pos(plain);
    }

    bstream_t b[3] = {0};
    nn_gen_params_t gp[3] = {0};
    nn_stats_t before[3] = {0};
    int ready = 0, first = 0, first_drafted = 0, first_accepted = 0, steps = 0;
    for (int i = 0; i < 3; i++) {
        b[i].c = nn_ctx_new(bm);
        if (!b[i].c) rc = NN_E_IO;
        if (rc == NN_OK) rc = nn_prefill(b[i].c, prompt, (size_t)n, 0);
        gp[i] = (nn_gen_params_t){.max_tokens = maxs[i], .ignore_eos = 1};
        if (rc == NN_OK) rc = nn_gen_new(&b[i].g, bm, &gp[i], record, &b[i].rec);
        if (rc == NN_OK) rc = nn_spec_new_cfg(&b[i].sp, bm, prompt, (size_t)n, width, min_accepted);
        if (rc == NN_OK && !b[i].sp) rc = NN_E_UNSUPPORTED;
        if (rc != NN_OK) break;
        before[i] = *nn_stats(b[i].c);
        const int32_t tok = nn_gen_pick(b[i].g, nn_logits(b[i].c));
        rc = nn_gen_push(b[i].g, tok, &b[i].done);
        if (rc == NN_OK) nn_spec_push(b[i].sp, tok);
        b[i].tok = tok;
        ready++;
    }
    while (rc == NN_OK) {
        nn_spec_t *sps[3];
        nn_ctx_t *cs[3];
        nn_gen_t *gs[3];
        int32_t last[3], next[3];
        int done[3], rcs[3], idx[3], na = 0;
        for (int i = 0; i < 3; i++)
            if (!b[i].done) {
                sps[na] = b[i].sp;
                cs[na] = b[i].c;
                gs[na] = b[i].g;
                last[na] = b[i].tok;
                idx[na] = i;
                na++;
            }
        if (!na) break;
        const int brc = nn_spec_gen_step_batch(sps, cs, gs, last, next, done, rcs, na);
        if (brc != NN_OK) {
            rc = brc;
            break;
        }
        steps++;
        for (int q = 0; q < na; q++) {
            bstream_t *x = &b[idx[q]];
            if (rcs[q] != NN_OK && rc == NN_OK) rc = rcs[q];
            if (done[q] || rcs[q] != NN_OK) x->done = 1;
            else x->tok = next[q];
            if (steps == 1) {
                first_drafted += (int)(nn_stats(x->c)->spec_drafted - before[idx[q]].spec_drafted);
                first_accepted += (int)(nn_stats(x->c)->spec_accepted - before[idx[q]].spec_accepted);
            }
        }
        if (steps == 1) first = b[0].done && !b[1].done && !b[2].done;
    }
    int same = ready == 3 && rc == NN_OK && first && first_drafted == 3 && first_accepted == 3;
    for (int i = 0; i < ready; i++) {
        const int erc = nn_gen_end(b[i].g, rc);
        if (rc == NN_OK) rc = erc;
        same = same && same_rec(&b[i].rec, &want[i]) && nn_ctx_pos(b[i].c) == want_pos[i];
    }
    printf("%-52s info  rc %d, first %d drafted %d accepted %d steps %d\n", name, rc, first, first_drafted,
           first_accepted, steps);
    expect(name, same && rc == NN_OK, "ready %d first %d drafted %d accepted %d", ready, first, first_drafted,
           first_accepted);
    for (int i = 0; i < 3; i++) {
        nn_spec_free(b[i].sp);
        nn_gen_free(b[i].g);
        nn_ctx_free(b[i].c);
    }
}

/* four identical width-16 streams would take 64 rows uncapped; repeated full-row verifies teach the
 * gate to ask for 15 drafts each, so the shared 16-row step must trim them to 12 drafts in all */
static void row_cap_case(nn_model_t *bm, int width, float min_accepted, const char *name) {
    int32_t prompt[31];
    int np = 0;
    for (int i = 0; i < 8; i++) prompt[np++] = i + 1;
    for (int i = 0; i < 15; i++) prompt[np++] = 0;
    for (int i = 0; i < 8; i++) prompt[np++] = i + 1;

    nn_ctx_t *c[4] = {0};
    nn_spec_t *sp[4] = {0};
    nn_stats_t before[4] = {0};
    int rc = NN_OK, ready = 0;
    for (int i = 0; i < 4; i++) {
        c[i] = nn_ctx_new(bm);
        if (!c[i]) rc = NN_E_IO;
        if (rc == NN_OK) rc = nn_prefill(c[i], prompt, (size_t)np, 0);
        if (rc == NN_OK) rc = nn_spec_new_cfg(&sp[i], bm, prompt, (size_t)np, width, min_accepted);
        if (rc == NN_OK && !sp[i]) rc = NN_E_UNSUPPORTED;
        if (rc != NN_OK) break;
        before[i] = *nn_stats(c[i]);
        ready++;
    }

    int32_t last[4] = {0};
    nn_spec_emit_t e[4];
    int64_t want[4] = {np, np, np, np};
    int drafted = 0, each = 1, positions = 1;
    int64_t plan_drafted = 0, plan_accepted = 0;
    for (int round = 0; rc == NN_OK && round < 6; round++) {
        rc = nn_spec_step_batch(sp, c, last, e, 4);
        if (rc != NN_OK) break;
        if (round == 5) {
            for (int i = 0; i < 4; i++) {
                drafted += e[i].plan.drafted;
                each &= e[i].plan.drafted > 0;
            }
        }
        for (int i = 0; i < 4 && rc == NN_OK; i++) {
            plan_drafted += e[i].plan.drafted;
            plan_accepted += e[i].plan.accepted;
            rc = nn_spec_finish(c[i], &e[i], e[i].plan.n);
            want[i] += e[i].plan.n;
        }
    }
    int64_t stat_drafted = 0, stat_accepted = 0;
    for (int i = 0; i < ready; i++) {
        positions &= nn_ctx_pos(c[i]) == want[i];
        stat_drafted += nn_stats(c[i])->spec_drafted - before[i].spec_drafted;
        stat_accepted += nn_stats(c[i])->spec_accepted - before[i].spec_accepted;
    }
    printf("%-52s info  rc %d, final verify drafts %d across 4 streams\n", name, rc, drafted);
    expect(name,
           ready == 4 && rc == NN_OK && drafted == NN_ROWS_MAX - 4 && each && positions &&
               stat_drafted == plan_drafted && stat_accepted == plan_accepted,
           "ready %d drafts %d each %d positions %d stats %lld/%lld", ready, drafted, each, positions,
           (long long)stat_accepted, (long long)stat_drafted);
    for (int i = 0; i < 4; i++) {
        nn_spec_free(sp[i]);
        nn_ctx_free(c[i]);
    }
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

static void fill_pattern(int32_t *ids, int n, int period, int nonzero);

/* drafting_prompt's fixed-point search at a position that crosses the 1024-row local ring. */
static int drafting_prompt_long(nn_ctx_t *plain, int32_t *ids, int n) {
    int ys[24], nys = 1;
    ys[0] = 1;
    for (int it = 0; it < 24; it++) {
        fill_pattern(ids, n, 8, 1);
        for (int j = 0; j < nys; j++) {
            const int at = 16 + 8 * j;
            ids[at] = 5;
            ids[at + 1] = ys[j];
            for (int i = 0; i < 6; i++) ids[at + 2 + i] = 11 + i;
        }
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

/* consecutive rows against the same rows token by token; logits may differ by summation order, decided picks may not */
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
    int bitdiff = 0, pickbad = 0, decided = 0;
    for (int r = 0; rc == NN_OK && r < k; r++) {
        const float *x = lb + (size_t)r * V, *y = la + (size_t)r * V;
        float best = -INFINITY, second = -INFINITY, maxdiff = 0;
        for (size_t i = 0; i < V; i++) {
            const float d = fabsf(x[i] - y[i]);
            if (d > maxdiff) maxdiff = d;
            if (x[i] > best) {
                second = best;
                best = x[i];
            } else if (x[i] > second) {
                second = x[i];
            }
        }
        bitdiff += memcmp(y, x, V * sizeof *x) != 0;
        if (best - second > 2.0f * maxdiff) {
            decided++;
            pickbad += pick[r] != nn_argmax(lb + (size_t)r * V, (int64_t)V);
        }
    }
    snprintf(name, sizeof name, "multi-row picks p=%lld k=%d", (long long)p, k);
    printf("%-52s info  %d of %d rows differ in logits bits, %d decided, %d pick mismatches\n", name, bitdiff, k,
           decided, pickbad);
    expect(name, rc == NN_OK && (!require_picks || (decided > 0 && !pickbad)), "rc %d, %d decided, %d mismatches%s%s",
           rc, decided, pickbad, rc == NN_OK ? "" : ": ", rc == NN_OK ? "" : err);
    free(lb);
    free(la);
    free(ids);
    nn_exec_ctx_free(b);
    nn_exec_ctx_free(a);
    nn_exec_ctx_free(base);
}

static uint64_t cache_floor_bytes(const char *ckpt) {
    char err[512];
    nn_weights_t *w = NULL;
    uint64_t bytes = 0;
    if (nn_weights_open(&w, ckpt, 1, 0, NN_PRECISION_OFFICIAL, err, sizeof err) == NN_OK) bytes = nn_xcache_floor_bytes(w);
    nn_weights_free(w, NULL);
    /* 1 byte fails the cached open instead of silently opening Full */
    return bytes ? bytes : 1;
}

/* one speculative verify shape in cache mode: a multi-row capture followed by a partial rollback */
static void cache_verify_case(const char *ckpt) {
    char err[512], xe[512];
    nn_exec_model_t *fm = NULL, *xm = NULL;
    nn_exec_ctx_t *fc = NULL, *xc = NULL;
    const uint64_t pool = cache_floor_bytes(ckpt);
    int rc = nn_exec_model_open(&fm, ckpt, CTX, 0, 0, NN_PRECISION_OFFICIAL, err, sizeof err);
    int xr = nn_exec_model_open(&xm, ckpt, CTX, 0, pool, NN_PRECISION_OFFICIAL, xe, sizeof xe);
    if (rc == NN_OK) rc = nn_exec_ctx_new(&fc, fm, err, sizeof err);
    if (xr == NN_OK) xr = nn_exec_ctx_new(&xc, xm, xe, sizeof xe);
    int32_t ids[24];
    for (int i = 0; i < 24; i++) ids[i] = tok_at(i, 3);
    if (rc == NN_OK) rc = nn_exec_prefill(fc, ids, 20, 256, NULL, err, sizeof err);
    if (xr == NN_OK) xr = nn_exec_prefill(xc, ids, 20, 256, NULL, xe, sizeof xe);
    const int64_t p0 = fc && xc ? nn_exec_ctx_pos(fc) : 0;
    const size_t V = fm ? (size_t)nn_exec_model_info(fm)->vocab : 0;
    float *lf = malloc(4 * V * 4), *lx = malloc(4 * V * 4);
    int32_t pf[4] = {0}, px[4] = {0};
    nn_exec_row_t rf[4], rx[4];
    for (int i = 0; i < 4; i++) {
        rf[i] = (nn_exec_row_t){fc, ids[20 + i]};
        rx[i] = (nn_exec_row_t){xc, ids[20 + i]};
    }
    if (rc == NN_OK) rc = nn_exec_step_rows_capture(fm, rf, 4, lf, pf, err, sizeof err);
    if (xr == NN_OK) xr = nn_exec_step_rows_capture(xm, rx, 4, lx, px, xe, sizeof xe);
    int same = rc == NN_OK && xr == NN_OK && !memcmp(lf, lx, 4 * V * 4) && !memcmp(pf, px, sizeof pf);
    if (rc == NN_OK) rc = nn_exec_ctx_rollback(fc, p0 + 2, err, sizeof err);
    if (xr == NN_OK) xr = nn_exec_ctx_rollback(xc, p0 + 2, xe, sizeof xe);
    same &= rc == NN_OK && xr == NN_OK && nn_exec_ctx_pos(fc) == nn_exec_ctx_pos(xc) &&
            !memcmp(nn_exec_logits(fc), nn_exec_logits(xc), V * 4);
    expect("cache: speculative verify capture and rollback are bit-identical", same, "rc %d/%d", rc, xr);
    free(lf);
    free(lx);
    nn_exec_ctx_free(xc);
    nn_exec_ctx_free(fc);
    nn_exec_model_close(xm);
    nn_exec_model_close(fm);
}

/* A local window wider than the fused attention's keys refuses multi-row steps, so nn_generate falls
 * back to its pipelined greedy loop: it must equal the token-by-token reference, and a callback stop
 * must undo the step queued behind the last token. */
static void pipelined_case(nn_model_t *m, nn_ctx_t *plain, nn_ctx_t *pipe, const int32_t *prompt, int n) {
    nn_spec_t *sp = (nn_spec_t *)1;
    const int src = nn_spec_new(&sp, m, prompt, (size_t)n);
    expect("pipelined: the model refuses multi-row steps, so the spec is NULL", src == NN_OK && !sp, "rc %d", src);
    if (sp) nn_spec_free(sp);

    const int max = 12, stop_after = max - 2;
    delta_t d;
    compare_gen(plain, pipe, prompt, n, max, 0, "pipelined: greedy equals the decode reference", &d);
    expect("pipelined: no verify step, every plain step counted", d.steps == 0 && d.plain == max - 1,
           "verify %lld plain %lld gen %lld", (long long)d.steps, (long long)d.plain, (long long)d.gen);

    rec_t a, b;
    delta_t da, db;
    const int ra = one_gen(plain, prompt, n, max, stop_after, &a, &da);
    const int rb = one_gen(pipe, prompt, n, max, stop_after, &b, &db);
    expect("pipelined: a callback stop cancels the queued step",
           ra == NN_OK && rb == NN_OK && same_rec(&a, &b) && a.n == stop_after &&
               nn_ctx_pos(pipe) == nn_ctx_pos(plain) && nn_ctx_pos(pipe) == n + stop_after - 1,
           "%d/%d tokens, pos %lld/%lld", a.n, b.n, (long long)nn_ctx_pos(plain), (long long)nn_ctx_pos(pipe));

    const nn_gen_params_t gp = {.max_tokens = 4, .ignore_eos = 1};
    rec_t ca, cb;
    memset(&ca, 0, sizeof ca);
    memset(&cb, 0, sizeof cb);
    const int rca = generate_plain_test(m, plain, NULL, 0, &gp, record, &ca);
    const int rcb = nn_generate(pipe, NULL, 0, &gp, record, &cb);
    expect("pipelined: generation continues after the cancelled step",
           rca == NN_OK && rcb == NN_OK && same_rec(&ca, &cb), "rc %d/%d tokens %d/%d", rca, rcb, ca.n, cb.n);
}

int main(int argc, char **argv) {
    (void)argc;
    if (access(PY, X_OK) != 0 || access("tools/ref/make_tiny.py", R_OK) != 0) {
        printf("t_spec: no Python reference (%s, tools/ref); skipped\n", PY);
        return 77;
    }
    char build[1024], random_ckpt[1200], zero_ckpt[1200], wide_ckpt[1200];
    snprintf(build, sizeof build, "%s", argv[0]);
    for (int up = 0; up < 2; up++) {
        char *sl = strrchr(build, '/');
        if (sl) *sl = 0;
        else snprintf(build, sizeof build, ".");
    }
    if (prepare(build, "random", 1024, random_ckpt, sizeof random_ckpt) != 0 ||
        prepare(build, "zero", 1024, zero_ckpt, sizeof zero_ckpt) != 0 ||
        prepare(build, "random", 2048, wide_ckpt, sizeof wide_ckpt) != 0)
        return 1;

    nn_model_t *rp = open_model(random_ckpt), *rs = open_model(random_ckpt);
    nn_model_t *r2 = open_model(random_ckpt), *r3 = open_model(random_ckpt);
    nn_model_t *r4 = open_model(random_ckpt), *r8 = open_model(random_ckpt);
    nn_model_t *zp = open_model(zero_ckpt), *zs = open_model(zero_ckpt);
    nn_model_t *zm = open_model(zero_ckpt), *zw = open_model(zero_ckpt);
    nn_model_t *zwide = open_model(zero_ckpt);
    nn_model_t *wp = open_model(wide_ckpt);
    nn_ctx_t *rc0 = rp ? nn_ctx_new(rp) : NULL, *rc1 = rs ? nn_ctx_new(rs) : NULL;
    nn_ctx_t *rw2 = r2 ? nn_ctx_new(r2) : NULL, *rw3 = r3 ? nn_ctx_new(r3) : NULL;
    nn_ctx_t *rw4 = r4 ? nn_ctx_new(r4) : NULL, *rw8 = r8 ? nn_ctx_new(r8) : NULL;
    nn_ctx_t *zc0 = zp ? nn_ctx_new(zp) : NULL, *zc1 = zs ? nn_ctx_new(zs) : NULL;
    nn_ctx_t *zc2 = zm ? nn_ctx_new(zm) : NULL, *zc3 = zw ? nn_ctx_new(zw) : NULL;
    nn_ctx_t *wc0 = wp ? nn_ctx_new(wp) : NULL, *wc1 = wp ? nn_ctx_new(wp) : NULL;
    if (!rc0 || !rc1 || !rw2 || !rw3 || !rw4 || !rw8 || !zc0 || !zc1 || !zc2 || !zc3 || !zwide || !wc0 || !wc1) {
        expect("spec: open models and contexts", 0, "%s", nn_last_error());
        return 1;
    }
    gen_cfg(rc0, rp, 0, 0.0f);
    gen_cfg(rc1, rs, NN_SPEC_WIDTH, NN_SPEC_MIN_ACCEPTED);
    gen_cfg(rw2, r2, 2, 0.0f);
    gen_cfg(rw3, r3, 3, 0.0f);
    gen_cfg(rw4, r4, 4, 0.0f);
    gen_cfg(rw8, r8, 8, 0.0f);
    gen_cfg(zc0, zp, 0, 0.0f);
    gen_cfg(zc1, zs, 4, NN_SPEC_MIN_ACCEPTED);
    gen_cfg(zc2, zm, NN_SPEC_WIDTH, 16.0f);
    gen_cfg(zc3, zw, 3, NN_SPEC_MIN_ACCEPTED);
    gen_cfg(wc0, wp, 0, 0.0f);

    int32_t *prompt = malloc(1030 * sizeof *prompt);
    delta_t d;

    fill_pattern(prompt, 64, 4, 1);
    compare_gen(rc0, rc1, prompt, 64, 96, 0, "random: repetitive generation is token-identical", &d);

    const int dn = drafting_prompt(rc0, prompt);
    const nn_gen_params_t rgp = {.temp = 0.9f, .seed = 11, .max_tokens = 128, .ignore_eos = 1};
    rec_t rr;
    delta_t rd;
    const int rrc = dn > 0 ? one_gen_params(rc1, prompt, dn, &rgp, 0, &rr, &rd) : NN_E_UNSUPPORTED;
    int valid = rr.n > 0;
    for (int i = 0; i < rr.n; i++) valid &= rr.ids[i] >= 0 && rr.ids[i] < nn_model_vocab(rs);
    expect("random: sampled speculative generation runs", rrc == NN_OK && valid && rd.steps > 0,
           "rc %d tokens %d verify %lld", rrc, rr.n, (long long)rd.steps);

    expect("random: a prompt can seed the first draft", dn > 0, "n %d", dn);
    if (dn > 0) {
        compare_gen(rc0, rw2, prompt, dn, 64, 0, "random: width-2 output is token-identical", &d);
        expect("random: width-2 runs a verify step", d.steps > 0, "verify %lld", (long long)d.steps);
        batch_case(r2, rc0, rw2, prompt, dn, 48, 2, 0.0f, 3, "random: three batched speculative streams are exact");
        compare_gen(rc0, rw3, prompt, dn, 64, 0, "random: width-3 output is token-identical", &d);
        expect("random: width-3 runs a verify step", d.steps > 0, "verify %lld", (long long)d.steps);
        compare_gen(rc0, rw4, prompt, dn, 64, 0, "random: width-4 output is token-identical", &d);
        expect("random: width-4 runs a verify step", d.steps > 0, "verify %lld", (long long)d.steps);
        delta_t d8;
        const cmp_t wide = measure_gen(rc0, rw8, prompt, dn, 64, 0, "random: width-8 numerics probe", &d8);
        printf("%-52s info  output %s, verify %lld drafted %lld accepted %lld\n", "random: width-8 divergence report",
               wide.same ? "identical" : "DIVERGED", (long long)d8.steps, (long long)d8.drafted,
               (long long)d8.accepted);
        expect("random: width-8 probe completes", wide.ra == NN_OK && wide.rb == NN_OK, "rc %d/%d", wide.ra, wide.rb);
        expect("random: width-8 runs a verify step", d8.steps > 0, "verify %lld", (long long)d8.steps);
    }

    const int cn = continuation_prompt(rc0, rw4, prompt, &d);
    expect("random: repeated continuation accepts drafts", cn > 0, "prompt %d", cn);
    if (cn > 0) {
        compare_gen(rc0, rw2, prompt, cn, 64, 0, "random: accepted continuation is exact at width 2", &d);
        expect("random: width-2 accepts a continuation draft", d.accepted > 0, "accepted %lld", (long long)d.accepted);
        compare_gen(rc0, rw3, prompt, cn, 64, 0, "random: accepted continuation is exact at width 3", &d);
        expect("random: width-3 accepts a continuation draft", d.accepted > 0, "accepted %lld", (long long)d.accepted);
        compare_gen(rc0, rw4, prompt, cn, 64, 0, "random: accepted continuation is exact at width 4", &d);
        expect("random: generation continues after accepted drafts", d.accepted > 0 && d.gen > d.accepted,
               "accepted %lld gen %lld", (long long)d.accepted, (long long)d.gen);
    }

    const int ln = drafting_prompt_long(rc0, prompt, 1030);
    expect("random: a ring-wrap prompt can seed the first draft", ln == 1030, "n %d", ln);
    if (ln == 1030) {
        compare_gen(rc0, rc1, prompt, ln, 80, 0, "random: exact across the local-ring wrap", &d);
        expect("random: a rejected first draft runs in a verify step", d.steps > 0 && d.drafted > 0 && d.accepted == 0,
               "verify %lld drafted %lld accepted %lld", (long long)d.steps, (long long)d.drafted,
               (long long)d.accepted);
    }

    fill_pattern(prompt, 32, 4, 0);
    /* every draft of the all-zero prompt is token 0; with zero logits the candidate sets below keep it likely */
    compare_sampled_zero(zc0, zc1, prompt, 32, (nn_gen_params_t){.temp = 1.0f, .top_k = 2},
                         "zero: sampled temp 1.0 is token-identical");
    compare_sampled_zero(zc0, zc1, prompt, 32,
                         (nn_gen_params_t){.temp = 0.7f, .top_k = 3, .top_p = 0.9f, .min_p = 0.05f},
                         "zero: sampled top-k top-p min-p is token-identical");
    /* negative frequency and presence penalties raise each token by its count in the window, so whether
     * the next draft is accepted depends on the window holding exactly the drafts accepted before it */
    compare_sampled_zero(zc0, zc1, prompt, 32,
                         (nn_gen_params_t){.temp = 0.8f,
                                           .top_k = 4,
                                           .rep_penalty = 1.3f,
                                           .freq_penalty = -0.05f,
                                           .presence_penalty = -0.2f,
                                           .penalty_last_n = 64},
                         "zero: sampled penalties are token-identical");
    mixed_batch_case(zs, zc0, prompt, 32, 48, 4, NN_SPEC_MIN_ACCEPTED, "zero: mixed greedy and sampled batch is exact");
    compare_gen(zc0, zc1, prompt, 32, 32, 0, "zero: full acceptance is token-identical", &d);
    expect("zero: drafts are fully accepted", d.drafted > 0 && d.accepted == d.drafted, "drafted %lld accepted %lld",
           (long long)d.drafted, (long long)d.accepted);
    batch_case(zs, zc0, zc1, prompt, 32, 32, 4, NN_SPEC_MIN_ACCEPTED, 4,
               "zero: four batched speculative streams are exact");
    batch_case(zwide, zc0, zc1, prompt, 32, 32, 16, 0.0f, 4, "zero: width-16 batched streams are exact");
    batch_limits_case(zs, zc0, prompt, 32, 4, NN_SPEC_MIN_ACCEPTED,
                      "zero: max_tokens frees one batched stream mid-run");
    row_cap_case(zwide, 16, 0.0f, "zero: width-16 batched streams share the row cap");

    fill_pattern(prompt, 32, 2, 1);
    compare_gen(zc0, zc1, prompt, 32, 16, 0, "zero: an unmatched prompt suffix is token-identical", &d);

    const int32_t partial[] = {5, 0, 0, 0, 7, 8, 5, 0};
    compare_gen(zc0, zc1, partial, 8, 3, 0, "zero: partial acceptance is token-identical", &d);
    expect("zero: at the 0.5 prior the gate verifies one of three drafts",
           d.steps == 1 && d.drafted == 1 && d.accepted == 1, "verify %lld drafted %lld accepted %lld",
           (long long)d.steps, (long long)d.drafted, (long long)d.accepted);
    {
        rec_t r;
        memset(&r, 0, sizeof r);
        const nn_gen_params_t gp = {.max_tokens = 3, .ignore_eos = 1};
        nn_ctx_reset(zc1);
        const nn_stats_t before = *nn_stats(zc1);
        int rc = nn_prefill(zc1, partial, 8, 0);
        if (rc == NN_OK) rc = nn_generate_spec_cfg(zc1, NULL, 0, &gp, record, &r, 4, NN_SPEC_MIN_ACCEPTED);
        const nn_stats_t after = *nn_stats(zc1);
        expect("zero: a continuation without a prompt drafts from the tokens the context holds",
               rc == NN_OK && r.n == 3 && after.spec_steps - before.spec_steps == 1 &&
                   after.spec_drafted - before.spec_drafted == 1,
               "rc %d tokens %d verify %lld drafted %lld", rc, r.n, (long long)(after.spec_steps - before.spec_steps),
               (long long)(after.spec_drafted - before.spec_drafted));
    }
    compare_gen(zc0, zc1, partial, 8, 2, 0, "zero: max_tokens stops inside partial acceptance", &d);
    expect("zero: the stopped step still verifies its draft", d.steps == 1 && d.drafted == 1 && d.accepted == 1,
           "verify %lld drafted %lld accepted %lld", (long long)d.steps, (long long)d.drafted, (long long)d.accepted);
    compare_gen(zc0, zc2, partial, 8, 3, 0, "zero: a high acceptance floor can suppress every draft", &d);
    expect("zero: a high acceptance floor suppresses drafting", d.steps == 0 && d.drafted == 0,
           "verify %lld drafted %lld", (long long)d.steps, (long long)d.drafted);

    const int32_t full3[] = {5, 0, 0, 0, 0, 7, 8, 5, 0};
    compare_gen(zc0, zc3, full3, 9, 4, 0, "zero: width caps a fully accepted run", &d);
    expect("zero: width-3 verifies at most two drafts a step", d.steps > 0 && d.drafted <= 2 * d.steps,
           "verify %lld drafted %lld accepted %lld", (long long)d.steps, (long long)d.drafted, (long long)d.accepted);

    fill_pattern(prompt, 32, 4, 0);
    compare_gen(zc0, zc1, prompt, 32, 4, 0, "zero: max_tokens lands inside a verify run", &d);
    compare_gen(zc0, zc1, prompt, 32, 16, 4, "zero: callback stops inside a verify run", &d);
    pipelined_case(wp, wc0, wc1, prompt, 32);
    free(prompt);

    char err[512];
    nn_exec_model_t *xm = NULL;
    if (nn_exec_model_open(&xm, random_ckpt, CTX, 0, 0, NN_PRECISION_OFFICIAL, err, sizeof err) == NN_OK) {
        numerics(xm, 24, 4, 1);
        numerics(xm, 1020, 4, 1);
        numerics(xm, 1020, 8, 0);
        nn_exec_model_close(xm);
        cache_verify_case(random_ckpt);
    } else {
        expect("multi-row numerics model", 0, "%s", err);
    }

    nn_ctx_free(wc1);
    nn_ctx_free(wc0);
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
    nn_model_close(zw);
    nn_model_close(zwide);
    nn_model_close(wp);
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
