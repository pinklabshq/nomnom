/* t_exec_tiny - the executor end to end against tools/ref on the tiny random checkpoint.
 *
 * Builds (and caches under build/fixtures/exec_tiny/<hash of the reference scripts>) the tiny
 * checkpoint, reference fixtures for T seeded token ids, a noise-floor run of the same reference and
 * four mutant runs (tests/ref/gen_exec_noise.py), opens the checkpoint directory through the public API and
 * compares, per position: the experts each of the 48 visits selects, the hidden state after each visit and the logits.
 * Batched prefill in chunks of 512 and 7 tokens is held to the same bounds, as the whole prompt and as half the prompt
 * continued by decode steps; chunk 1 is the token-by-token path, which must reproduce the decode steps bit for bit.
 * Cache mode prefills in longer chunks: a 640-token chunk must be bit-identical to Full mode's 512 + 128.
 * Multi-row steps are held to the bounds against the decode steps' logits: independent contexts at mixed positions,
 * consecutive tokens of one context, and runs of several contexts in one step. Streams generating greedily
 * through nn_step_batch, admitted and retired at different steps, must follow what each generates alone.
 * --bench also times prefill and decode steps. Exits 77 when the Python reference is unavailable.
 *
 * Tolerances. The engine keeps every bf16 rounding point of the reference (docs/inkling2.md §6)
 * and, as the fixtures are made with --exact-dequant, its dequantization, so whole visits come out
 * bit-identical.
 * What remains is f32 accumulation order and Metal-vs-libm transcendentals: an occasional bf16
 * rounding lands one step the other way. The 48-visit stack amplifies such a flip: AttnRes mixes it
 * into every element of the next layers, the KV and conv states carry it to later positions and
 * near-tied routers then pick other experts. On the tiny model one flip grows to several bf16 steps
 * of the logits, so a fixed bound in steps would only measure that chaos. The bounds are relative
 * instead. The noise run is the same reference with every projection's f32 reduction split into
 * four interleaved slices summed separately, as a GPU kernel splits it, and identical rounding
 * points; it also multiplies each NVFP4 expert factor into the finished dot product, as the
 * engine's kernels do (§5.2). Its distance from the fixture is how far a correct implementation
 * lands, and the engine must stay within NOISE_X times it (mean and worst over positions, for h,
 * logits and routing), and agree on the top-1 token wherever the fixture's lead over the runner-up
 * exceeds NOISE_X times the largest logit change the noise run shows.
 *
 * Before any chaos, the error is small: where the engine first departs from the fixture at a visit
 * of position t, and no earlier position departed at that visit or before it, everything feeding
 * the visit is bit-identical, so its h may differ by at most FIRST_STEPS bf16 steps.
 *
 * The mutants are the noise run with one deliberate bug each (gen_exec_noise.py lists them). Each
 * must fail at least one of the checks the engine passes, which shows the checks can see that
 * class of bug on this checkpoint. */
#import <Metal/Metal.h>

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "format/hf.h"
#include "gpu/gpu_test.h"
#include "api/test_hooks.h"
#include "model/exec.h"
#include "model/weights.h"
#include "model/xcache.h"
#include "nomnom/nomnom.h"
#include "ref/ref_quant.h"

#define PY ".venv/bin/python"
#define T_TOKENS 32
#define SEED 0
#define NOISE_X 2.0
#define FIRST_STEPS 2.0
#define MAX_T 256
#define N_MUTANTS 4
/* a selection whose k-th and (k+1)-th biased scores lie this close counts as a tie */
#define TIE_EPS 1e-6

static const char *const mutant_names[N_MUTANTS] = {"alpha0", "msg_p1p2", "window_plus1", "query_offset0"};

static int fails;

static void expect(const char *name, int ok, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void expect(const char *name, int ok, const char *fmt, ...) {
    printf("%-44s %s  ", name, ok ? "ok  " : "FAIL");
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

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static double bf16_step(double v) { return v == 0 ? ldexp(1.0, -133) : ldexp(1.0, ilogb(v) - 7); }

static int64_t argmax(const float *x, int64_t n) {
    int64_t b = 0;
    for (int64_t i = 1; i < n; i++)
        if (x[i] > x[b]) b = i;
    return b;
}

/* one run's record: router ids [T][48][k], logits [T][Vu], h after each visit [T][48][D] */
typedef struct {
    int32_t *router;
    float *logits, *h;
} trace_t;

typedef struct {
    int T, D, Vu, k;
    int32_t *ids;
    trace_t ref, noise, mut[N_MUTANTS];
} fixture_t;

/* the tiny checkpoint for the current reference scripts under build/fixtures/exec_tiny, made when
 * missing; base gets that directory */
static int prepare_ckpt(char *base, size_t n, char *ckpt, size_t cn) {
    char hash[128], cmd[4096];
    if (sh_out("cat tools/ref/*.py tests/ref/gen_exec_noise.py | shasum -a 256", hash, sizeof hash) != 0 ||
        strlen(hash) < 16)
        return -1;
    hash[16] = 0;
    snprintf(base, n, "build/fixtures/exec_tiny/%s", hash);
    snprintf(ckpt, cn, "%s/ckpt", base);
    char cfg[1100];
    snprintf(cfg, sizeof cfg, "%s/model.safetensors", ckpt);
    if (access(cfg, R_OK) == 0) return 0;
    printf("generating the tiny checkpoint in %s\n", ckpt);
    snprintf(cmd, sizeof cmd,
             "rm -rf '%s' && mkdir -p '%s' && " PY " tools/ref/make_tiny.py --out '%s' --no-check >/dev/null", ckpt,
             ckpt, ckpt);
    return sh(cmd);
}

/* fixtures, the noise run and the mutants over the checkpoint directory src in fxdir, made when missing */
static int prepare_fixture(const char *src, const char *fxdir) {
    char meta[1100], cmd[8192];
    snprintf(meta, sizeof meta, "%s/meta.txt", fxdir);
    if (access(meta, R_OK) == 0) return 0;
    printf("generating fixtures in %s\n", fxdir);
    snprintf(cmd, sizeof cmd,
             "rm -rf '%s.tmp' && " PY
             " tools/ref/dump_fixtures.py '%s' '%s.tmp' --tokens %d --seed %d --exact-dequant >/dev/null && " PY
             " tests/ref/gen_exec_noise.py '%s' '%s.tmp' '%s.tmp/noise' --exact-dequant --factor-after-sum --mutants "
             "'%s.tmp/mutants' && "
             "rm -rf '%s' && mv '%s.tmp' '%s'",
             fxdir, src, fxdir, T_TOKENS, SEED, src, fxdir, fxdir, fxdir, fxdir, fxdir, fxdir);
    return sh(cmd);
}

static int load_trace(trace_t *r, const char *dir, size_t R, size_t L, size_t H) {
    r->router = gt_slurp(dir, "router.i32", R * 4);
    r->logits = gt_slurp(dir, "logits.f32", L);
    r->h = gt_slurp(dir, "visit_h.f32", H);
    return r->router && r->logits && r->h ? 0 : -1;
}

static void free_trace(trace_t *r) {
    free(r->router);
    free(r->logits);
    free(r->h);
}

static int load_fixture(fixture_t *fx, const char *dir) {
    char path[1024], key[64];
    snprintf(path, sizeof path, "%s/meta.txt", dir);
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    long v;
    int nv = 0;
    while (fscanf(f, "%63s %ld", key, &v) == 2) {
        if (!strcmp(key, "T")) fx->T = (int)v;
        else if (!strcmp(key, "D")) fx->D = (int)v;
        else if (!strcmp(key, "Vu")) fx->Vu = (int)v;
        else if (!strcmp(key, "k")) fx->k = (int)v;
        else if (!strcmp(key, "n_visits")) nv = (int)v;
        else {
            int c;
            while ((c = fgetc(f)) != '\n' && c != EOF) {}
        }
    }
    fclose(f);
    if (nv != 48 || fx->T < 1 || fx->T > MAX_T) return -1;
    const size_t T = (size_t)fx->T, R = T * 48 * (size_t)fx->k;
    const size_t L = T * (size_t)fx->Vu * 4, H = T * 48 * (size_t)fx->D * 4;
    char sub[1100];
    fx->ids = gt_slurp(dir, "ids.i32", T * 4);
    int rc = fx->ids && load_trace(&fx->ref, dir, R, L, H) == 0 ? 0 : -1;
    snprintf(sub, sizeof sub, "%s/noise", dir);
    if (load_trace(&fx->noise, sub, R, L, H) != 0) rc = -1;
    for (int i = 0; i < N_MUTANTS; i++) {
        snprintf(sub, sizeof sub, "%s/mutants/%s", dir, mutant_names[i]);
        if (load_trace(&fx->mut[i], sub, R, L, H) != 0) rc = -1;
    }
    return rc;
}

/* distance of one position's results from the fixture */
typedef struct {
    double h_steps, l_steps; /* worst over visits / logits, in bf16 steps of the fixture's max |.| */
    double l_abs, margin;    /* worst |dlogit|; the fixture's top-1 minus top-2 logit */
    int routes, exact, top1; /* visits with other experts, visits with h bit-identical, top-1 agrees */
    int first;               /* first visit whose h differs, 48 when none */
    double first_steps;      /* that visit's h error in bf16 steps */
} dist_t;

/* h of visit v at h + v * h_stride, its expert ids at ids + v * ids_stride */
static dist_t distance(const fixture_t *fx,
                       int t,
                       const float *h,
                       size_t h_stride,
                       const int32_t *ids,
                       size_t ids_stride,
                       const float *logits) {
    const size_t D = (size_t)fx->D, k = (size_t)fx->k, Vu = (size_t)fx->Vu;
    dist_t d = {.first = 48};
    for (int v = 0; v < 48; v++) {
        const int32_t *want = fx->ref.router + ((size_t)t * 48 + (size_t)v) * k;
        d.routes += memcmp(ids + (size_t)v * ids_stride, want, k * 4) != 0;
        const float *gh = h + (size_t)v * h_stride, *wh = fx->ref.h + ((size_t)t * 48 + (size_t)v) * D;
        double mx = 0, dm = 0;
        for (size_t i = 0; i < D; i++) {
            mx = fmax(mx, fabs((double)wh[i]));
            dm = fmax(dm, fabs((double)gh[i] - (double)wh[i]));
        }
        const double steps = dm / bf16_step(mx);
        d.exact += dm == 0;
        d.h_steps = fmax(d.h_steps, steps);
        if (dm != 0 && d.first == 48) {
            d.first = v;
            d.first_steps = steps;
        }
    }
    const float *wl = fx->ref.logits + (size_t)t * Vu;
    double mx = 0, dm = 0;
    for (size_t i = 0; i < Vu; i++) {
        mx = fmax(mx, fabs((double)wl[i]));
        dm = fmax(dm, fabs((double)logits[i] - (double)wl[i]));
    }
    d.l_steps = dm / bf16_step(mx);
    d.l_abs = dm;
    const int64_t top = argmax(wl, (int64_t)Vu);
    double second = -INFINITY;
    for (size_t i = 0; i < Vu; i++)
        if ((int64_t)i != top) second = fmax(second, (double)wl[i]);
    d.margin = (double)wl[top] - second;
    d.top1 = argmax(logits, (int64_t)Vu) == top;
    return d;
}

static dist_t trace_distance(const fixture_t *fx, const trace_t *r, int t) {
    const size_t o = (size_t)t * 48;
    return distance(fx, t, r->h + o * (size_t)fx->D, (size_t)fx->D, r->router + o * (size_t)fx->k, (size_t)fx->k,
                    r->logits + (size_t)t * (size_t)fx->Vu);
}

typedef struct {
    double h_sum, h_max, l_sum, l_max, l_abs;
    int routes, exact, top1_bad;
    dist_t at[MAX_T];
} total_t;

static void add(total_t *s, int t, dist_t d) {
    s->h_sum += d.h_steps;
    s->h_max = fmax(s->h_max, d.h_steps);
    s->l_sum += d.l_steps;
    s->l_max = fmax(s->l_max, d.l_steps);
    s->l_abs = fmax(s->l_abs, d.l_abs);
    s->routes += d.routes;
    s->exact += d.exact;
    s->top1_bad += !d.top1;
    s->at[t] = d;
}

typedef struct {
    char name[64], detail[200];
    int ok;
} check_t;

#define N_CHECKS 8

static void ratio_check(check_t *c, const char *name, double run, double noise) {
    snprintf(c->name, sizeof c->name, "%s <= %.0fx noise", name, NOISE_X);
    c->ok = run <= NOISE_X * noise;
    snprintf(c->detail, sizeof c->detail, "%.2f, noise %.2f", run, noise);
}

/* the parity checks of run e against the noise run n */
static void judge(const total_t *e, const total_t *n, int T, check_t c[N_CHECKS]) {
    snprintf(c[0].name, sizeof c[0].name, "position 0: routing identical");
    c[0].ok = e->at[0].routes == 0;
    snprintf(c[0].detail, sizeof c[0].detail, "%d visits differ, %d of 48 h bit-identical", e->at[0].routes,
             e->at[0].exact);
    ratio_check(&c[1], "mean h steps", e->h_sum / T, n->h_sum / T);
    ratio_check(&c[2], "worst h steps", e->h_max, n->h_max);
    ratio_check(&c[3], "mean logit steps", e->l_sum / T, n->l_sum / T);
    ratio_check(&c[4], "worst logit steps", e->l_max, n->l_max);
    snprintf(c[5].name, sizeof c[5].name, "routing mismatches <= %.0fx noise + 4", NOISE_X);
    c[5].ok = e->routes <= NOISE_X * n->routes + 4;
    snprintf(c[5].detail, sizeof c[5].detail, "%d of %d visits, noise %d", e->routes, 48 * T, n->routes);

    /* top-1 must agree wherever the fixture's lead exceeds what the noise can move a logit */
    const double need = NOISE_X * n->l_abs;
    int decided = 0, missed = 0;
    for (int t = 0; t < T; t++)
        if (e->at[t].margin > need) decided++, missed += !e->at[t].top1;
    snprintf(c[6].name, sizeof c[6].name, "top-1 agreement where decided");
    c[6].ok = missed == 0;
    snprintf(c[6].detail, sizeof c[6].detail,
             "%d of %d positions lead by > %.3f (%.0fx the noise's worst |dlogit|), %d missed; all positions: "
             "%d misses, noise %d",
             decided, T, need, NOISE_X, missed, e->top1_bad, n->top1_bad);

    /* a first departure at (t, v) with every earlier position intact through visit v */
    int bound = 48, checked = 0, bad = 0, wt = -1, wv = -1;
    double worst = 0;
    for (int t = 0; t < T; t++) {
        const dist_t *d = &e->at[t];
        if (d->first < bound) {
            checked++;
            bad += d->first_steps > FIRST_STEPS;
            if (wt < 0 || d->first_steps > worst) worst = d->first_steps, wt = t, wv = d->first;
        }
        if (d->first < bound) bound = d->first;
    }
    snprintf(c[7].name, sizeof c[7].name, "clean first divergence <= %.0f steps", FIRST_STEPS);
    c[7].ok = bad == 0;
    if (checked)
        snprintf(c[7].detail, sizeof c[7].detail, "%d (position, visit) pairs checked, %d over; worst %.2f at (%d, %d)",
                 checked, bad, worst, wt, wv);
    else snprintf(c[7].detail, sizeof c[7].detail, "no visit departs from the fixture");
}

/* each mutant must fail a check the engine has to pass */
static void run_mutants(const fixture_t *fx, const total_t *nz) {
    static total_t mt;
    for (int i = 0; i < N_MUTANTS; i++) {
        memset(&mt, 0, sizeof mt);
        for (int t = 0; t < fx->T; t++) add(&mt, t, trace_distance(fx, &fx->mut[i], t));
        check_t c[N_CHECKS];
        judge(&mt, nz, fx->T, c);
        int failed = 0;
        for (int j = 0; j < N_CHECKS; j++) failed += !c[j].ok;
        char name[64];
        snprintf(name, sizeof name, "mutant %s detected", mutant_names[i]);
        expect(name, failed > 0, "fails %d of %d checks", failed, N_CHECKS);
        for (int j = 0; j < N_CHECKS; j++)
            if (!c[j].ok) printf("    %-40s %s\n", c[j].name, c[j].detail);
    }
}

/* teacher-forced decode over the fixture ids; every visit and position against the fixture and
 * against the noise run's distance from it. Returns the visits routed unlike the fixture. */
static int run_parity(nn_model_t *m, const fixture_t *fx, const hf_model_t *hf, float *got_logits) {
    nn_ctx_t *c = nn_ctx_new(m);
    if (!c) {
        expect("nn_ctx_new", 0, "%s", nn_last_error());
        return 0;
    }
    nn_exec_ctx_t *x = nn_ctx_exec(c);
    expect("trace on", nn_exec_ctx_trace(x, 1) == NN_OK, " ");
    const int T = fx->T, k = fx->k, Vu = fx->Vu, E = (int)hf->cfg.n_routed_experts;
    static total_t eng, nz;
    memset(&eng, 0, sizeof eng);
    memset(&nz, 0, sizeof nz);
    int ties = 0, ran = 1;
    double gap_min = INFINITY;
    printf(
        "  pos | engine: h steps  logit steps  route  exact  top1 | noise: h steps  logit steps  route  exact  top1\n");
    for (int t = 0; t < T; t++) {
        if (nn_decode_step(c, fx->ids[t]) != NN_OK) {
            expect("nn_decode_step", 0, "pos %d: %s", t, nn_last_error());
            ran = 0;
            break;
        }
        const nn_route *tr = nn_exec_trace_route(x);
        int32_t ids[48 * NN_MOE_MAX_K];
        for (int v = 0; v < 48; v++) {
            memcpy(ids + v * k, tr[v].ids, (size_t)k * 4);
            if (!memcmp(tr[v].ids, fx->ref.router + ((size_t)t * 48 + (size_t)v) * (size_t)k, (size_t)k * 4)) continue;
            char name[64];
            snprintf(name, sizeof name, "model.llm.layers.%d.mlp.gate.bias", nn_visit_layer(v));
            const hf_tensor_t *bias = hf_find(hf, name);
            if (!bias) {
                expect("router bias tensor", 0, "%s is missing", name);
                continue;
            }
            /* the gap between the k-th and (k+1)-th biased scores the engine saw at this visit */
            const double gap = nn_ref_route_gap(tr[v].z, (const float *)bias->data, E, k);
            ties += gap < TIE_EPS;
            gap_min = fmin(gap_min, gap);
        }
        memcpy(got_logits + (size_t)t * (size_t)Vu, nn_logits(c), (size_t)Vu * 4);
        const dist_t de = distance(fx, t, nn_exec_trace_h(x), (size_t)fx->D, ids, (size_t)k, nn_logits(c));
        const dist_t dn = trace_distance(fx, &fx->noise, t);
        add(&eng, t, de);
        add(&nz, t, dn);
        printf("  %3d |  %14.2f  %11.2f  %5d  %5d  %4s |  %13.2f  %11.2f  %5d  %5d  %4s\n", t, de.h_steps, de.l_steps,
               de.routes, de.exact, de.top1 ? "same" : "DIFF", dn.h_steps, dn.l_steps, dn.routes, dn.exact,
               dn.top1 ? "same" : "DIFF");
    }
    nn_ctx_free(c);
    if (!ran) return 0;
    printf("engine routing mismatches: %d visits of %d, %d within %.0e of a tie (closest gap %.3g)\n", eng.routes,
           48 * T, ties, TIE_EPS, gap_min);
    printf("bit-identical visit outputs: engine %d, noise %d of %d\n", eng.exact, nz.exact, 48 * T);
    check_t ck[N_CHECKS];
    judge(&eng, &nz, T, ck);
    for (int j = 0; j < N_CHECKS; j++) expect(ck[j].name, ck[j].ok, "engine %s", ck[j].detail);
    run_mutants(fx, &nz);
    return eng.routes;
}

/* worst |a - b| in bf16 steps of the fixture row's largest |logit| */
static double logit_steps(const float *a, const float *b, const float *fixture, int Vu) {
    double mx = 0, dm = 0;
    for (int i = 0; i < Vu; i++) {
        mx = fmax(mx, fabs((double)fixture[i]));
        dm = fmax(dm, fabs((double)a[i] - (double)b[i]));
    }
    return dm / bf16_step(mx);
}

/* position t of a batched prefill, from its by-position trace */
static dist_t prefill_distance(const fixture_t *fx, nn_exec_ctx_t *x, int t, const float *logits) {
    const size_t cap = (size_t)nn_exec_ctx_capacity(x), D = (size_t)fx->D, k = (size_t)fx->k;
    return distance(fx, t, nn_exec_trace_ph(x) + (size_t)t * D, cap * D, nn_exec_trace_pr(x) + (size_t)t * k, cap * k,
                    logits);
}

static void report(int chunk, const char *what, const total_t *e, const total_t *nz, int T) {
    check_t ck[N_CHECKS];
    judge(e, nz, T, ck);
    for (int j = 0; j < N_CHECKS; j++) {
        char name[160];
        snprintf(name, sizeof name, "chunk %d %s: %s", chunk, what, ck[j].name);
        expect(name, ck[j].ok, "%s", ck[j].detail);
    }
}

/* Batched prefill (m opened with this chunk) under the bounds of the decode parity run: the whole
 * fixture as one prompt, then its first half as a prompt and the rest as teacher-forced decode
 * steps, whose logits must also stay within the noise of the token-by-token run's (ref). Batched
 * prefill sums in yet another order, and a routing flip compounds through the later positions, so
 * its routing mismatches are held to the decode run's count (dec_routes) where that exceeds the
 * noise run's: both are distances of a correct implementation. */
static void run_prefill(nn_model_t *m, int chunk, const fixture_t *fx, const float *ref, int dec_routes) {
    const int T = fx->T, P = T / 2, Vu = fx->Vu, k = fx->k;
    nn_ctx_t *c = nn_ctx_new(m);
    if (!c) {
        expect("nn_ctx_new", 0, "%s", nn_last_error());
        return;
    }
    nn_exec_ctx_t *x = nn_ctx_exec(c);
    static total_t eng, nz;
    memset(&nz, 0, sizeof nz);
    for (int t = 0; t < T; t++) add(&nz, t, trace_distance(fx, &fx->noise, t));
    if (dec_routes > nz.routes) {
        printf("chunk %d: routing mismatches judged against the decode run's %d (noise run %d)\n", chunk, dec_routes,
               nz.routes);
        nz.routes = dec_routes;
    }

    memset(&eng, 0, sizeof eng);
    int rc = nn_exec_ctx_trace(x, 1);
    if (rc == NN_OK) rc = nn_prefill(c, fx->ids, (size_t)T, 1);
    for (int t = 0; rc == NN_OK && t < T; t++) add(&eng, t, prefill_distance(fx, x, t, nn_logits_row(c, (size_t)t)));
    if (rc == NN_OK) report(chunk, "prefill", &eng, &nz, T);
    else expect("batched prefill", 0, "chunk %d: %s", chunk, nn_last_error());

    nn_ctx_reset(c);
    memset(&eng, 0, sizeof eng);
    double serial = 0;
    rc = nn_prefill(c, fx->ids, (size_t)P, 1);
    for (int t = 0; rc == NN_OK && t < P; t++) add(&eng, t, prefill_distance(fx, x, t, nn_logits_row(c, (size_t)t)));
    for (int t = P; rc == NN_OK && t < T; t++) {
        if ((rc = nn_decode_step(c, fx->ids[t])) != NN_OK) break;
        const nn_route *tr = nn_exec_trace_route(x);
        int32_t ids[48 * NN_MOE_MAX_K];
        for (int v = 0; v < 48; v++) memcpy(ids + v * k, tr[v].ids, (size_t)k * 4);
        add(&eng, t, distance(fx, t, nn_exec_trace_h(x), (size_t)fx->D, ids, (size_t)k, nn_logits(c)));
        const size_t o = (size_t)t * (size_t)Vu;
        serial = fmax(serial, logit_steps(nn_logits(c), ref + o, fx->ref.logits + o, Vu));
    }
    if (rc != NN_OK) {
        expect("batched prefill + decode", 0, "chunk %d: %s", chunk, nn_last_error());
    } else {
        char what[64], name[160];
        snprintf(what, sizeof what, "prefill %d + decode %d", P, T - P);
        report(chunk, what, &eng, &nz, T);
        snprintf(name, sizeof name, "chunk %d decode after batched vs token-by-token prefill", chunk);
        expect(name, serial <= NOISE_X * nz.l_max, "worst %.2f logit steps, %.0fx noise %.2f", serial, NOISE_X,
               NOISE_X * nz.l_max);
    }
    expect("batched: pos after prefill + decode", nn_ctx_pos(c) == T, "%lld", (long long)nn_ctx_pos(c));
    int32_t *many = calloc(64, 4);
    many[40] = (int32_t)nn_model_vocab(m) + 100000;
    nn_ctx_reset(c);
    rc = nn_prefill(c, many, 64, 0);
    expect("batched: out-of-range id rejected", rc == NN_E_ARG && nn_ctx_pos(c) == 0, "%s", nn_last_error());
    rc = nn_prefill(c, many, 65, 0);
    expect("batched: context overflow rejected", rc == NN_E_CTX && nn_ctx_pos(c) == 0, "%s", nn_last_error());
    free(many);
    nn_ctx_free(c);
}

/* prefill paths and context bookkeeping must reproduce the decode loop bit for bit (token by token) */
/* nn_generate's callback: the ids it generates */
typedef struct {
    int32_t ids[64];
    int n;
} gen_ids_t;

static int collect(void *user, int32_t id, const char *text, size_t len) {
    (void)text, (void)len;
    gen_ids_t *g = user;
    if (id >= 0 && g->n < 64) g->ids[g->n++] = id;
    return 0;
}

static void run_api(nn_model_t *m, const fixture_t *fx, const float *ref) {
    const int T = fx->T, Vu = fx->Vu;
    const size_t row = (size_t)Vu * 4;
    nn_ctx_t *c = nn_ctx_new(m);
    if (!c) {
        expect("nn_ctx_new", 0, "%s", nn_last_error());
        return;
    }
    nn_ctx_t *c2 = nn_ctx_new(m);
    expect("a second live context", c2 != NULL, "%s", nn_last_error());
    expect("logits before any token are NULL", nn_logits(c) == NULL, " ");

    int rc = nn_prefill(c, fx->ids, (size_t)T, 1);
    int same = rc == NN_OK;
    for (int t = 0; same && t < T; t++)
        same = nn_logits_row(c, (size_t)t) && !memcmp(nn_logits_row(c, (size_t)t), ref + (size_t)t * (size_t)Vu, row);
    expect("prefill(all_rows) rows == decode-step logits", same, "rc %d", rc);
    expect("pos after prefill", nn_ctx_pos(c) == T, "%lld", (long long)nn_ctx_pos(c));
    rc = nn_prefill(c, fx->ids, 1, 2);
    expect("all_rows other than 0 or 1 rejected", rc == NN_E_ARG && nn_ctx_pos(c) == T, "%s", nn_last_error());

    nn_ctx_reset(c);
    rc = nn_prefill(c, fx->ids, (size_t)T - 1, 0);
    same = rc == NN_OK && !memcmp(nn_logits(c), ref + (size_t)(T - 2) * (size_t)Vu, row);
    expect("reset + prefill(0) last row", same, "rc %d", rc);
    expect("logits_row of a dropped row is NULL", nn_logits_row(c, 0) == NULL, " ");
    rc = nn_decode_step(c, fx->ids[T - 1]);
    same = rc == NN_OK && !memcmp(nn_logits(c), ref + (size_t)(T - 1) * (size_t)Vu, row);
    expect("decode after prefill", same, "rc %d", rc);

    const nn_stats_t *st = nn_stats(c);
    const nn_stats_t s = st ? *st : (nn_stats_t){0};
    expect("stats",
           st && s.prompt_tokens == 2 * T - 1 && s.gen_tokens == 1 && s.pos == T && s.weights_bytes > 0 &&
               s.kv_reserved_bytes > 0,
           "prompt %lld gen %lld pos %lld kv %lld", (long long)s.prompt_tokens, (long long)s.gen_tokens,
           (long long)s.pos, (long long)s.kv_reserved_bytes);

    int32_t bad = (int32_t)nn_model_vocab(m) + 100000;
    expect("out-of-range id rejected", nn_decode_step(c, bad) == NN_E_ARG, "%s", nn_last_error());
    int32_t *many = calloc(4096, 4);
    expect("context overflow rejected", nn_prefill(c, many, 4096, 0) == NN_E_CTX, "%s", nn_last_error());
    expect("rejected calls leave pos", nn_ctx_pos(c) == T, "%lld", (long long)nn_ctx_pos(c));
    free(many);

    /* one-context batches take the decode graph */
    nn_ctx_reset(c);
    rc = nn_prefill(c, fx->ids, (size_t)T - 1, 0);
    if (rc == NN_OK && c2) rc = nn_prefill(c2, fx->ids, (size_t)T - 1, 0);
    nn_ctx_t *both[2] = {c, c2};
    const int32_t last[2] = {fx->ids[T - 1], fx->ids[T - 1]};
    int32_t next[2] = {-1, -1};
    if (rc == NN_OK && c2) {
        rc = nn_step_batch(m, both, last, 1, next);
        same = rc == NN_OK && !memcmp(nn_logits(c), ref + (size_t)(T - 1) * (size_t)Vu, row) &&
               next[0] == nn_argmax(nn_logits(c), Vu);
        expect("batch: one context == decode step, next == argmax", same, "rc %d next %d", rc, next[0]);
        expect("batch: stats count the step", nn_stats(c)->gen_tokens == 2, "%lld", (long long)nn_stats(c)->gen_tokens);
        rc = nn_step_batch(m, both + 1, last, 1, NULL);
        same = rc == NN_OK && !memcmp(nn_logits(c2), ref + (size_t)(T - 1) * (size_t)Vu, row);
        expect("batch: without next", same, "rc %d", rc);
    }

    /* a reset after a command buffer failed mid-kernel: the router's and argmax's handoff counters must
     * start from zero again, or their last threadgroup is never found */
    nn_exec_ctx_fault(nn_ctx_exec(c));
    expect("a faulted context refuses steps", nn_decode_step(c, fx->ids[0]) == NN_E_GPU, "%s", nn_last_error());
    nn_ctx_reset(c);
    rc = nn_prefill(c, fx->ids, (size_t)T - 1, 0);
    if (rc == NN_OK) rc = nn_decode_step(c, fx->ids[T - 1]);
    same = rc == NN_OK && !memcmp(nn_logits(c), ref + (size_t)(T - 1) * (size_t)Vu, row);
    expect("reset after a mid-kernel failure: decode == fixture", same, "rc %d", rc);
    if (c2) {
        const nn_gen_params_t gp = {.max_tokens = 12, .ignore_eos = 1};
        gen_ids_t ga = {0}, gb = {0};
        nn_exec_ctx_fault(nn_ctx_exec(c));
        nn_ctx_reset(c);
        nn_ctx_reset(c2);
        rc = nn_generate(c, fx->ids, (size_t)T / 2, &gp, collect, &ga);
        if (rc == NN_OK) rc = nn_generate(c2, fx->ids, (size_t)T / 2, &gp, collect, &gb);
        expect("reset after a mid-kernel failure: GPU greedy picks == a clean context's",
               rc == NN_OK && ga.n == 12 && gb.n == 12 && !memcmp(ga.ids, gb.ids, sizeof ga.ids[0] * 12), "rc %d", rc);
    }
    nn_ctx_free(c2);
    nn_ctx_free(c);
}

/* one weight buffer per file region must give identical results */
static void run_chunked(const char *ckpt, const fixture_t *fx, const float *ref) {
    char err[512];
    nn_exec_model_t *m;
    nn_exec_ctx_t *c;
    int rc = nn_exec_model_open(&m, ckpt, 64, 1, 0, NN_PRECISION_OFFICIAL, err, sizeof err);
    if (rc != NN_OK) {
        expect("chunked open", 0, "%s", err);
        return;
    }
    rc = nn_exec_ctx_new(&c, m, err, sizeof err);
    const int n = 6;
    float *rows = malloc((size_t)n * (size_t)fx->Vu * 4);
    if (rc == NN_OK) rc = nn_exec_run(c, fx->ids, (size_t)n, rows, err, sizeof err);
    const int same = rc == NN_OK && !memcmp(rows, ref, (size_t)n * (size_t)fx->Vu * 4);
    expect("one buffer per region: same logits", same, "rc %d", rc);
    free(rows);
    nn_exec_ctx_free(c);
    nn_exec_model_close(m);
}

/* rows of the first n fixture ids prefilled in a context of ctx positions; 0 on success */
static int prefill_rows(const char *ckpt, int64_t ctx, int chunk, const fixture_t *fx, int n, float *out) {
    nn_open_opts_t o = {.ctx = ctx, .chunk = chunk};
    nn_model_t *m = NULL;
    if (nn_model_open(ckpt, &o, &m) != NN_OK) return -1;
    nn_ctx_t *c = nn_ctx_new(m);
    int rc = c ? nn_prefill(c, fx->ids, (size_t)n, 1) : NN_E_GPU;
    for (int t = 0; rc == NN_OK && t < n; t++)
        memcpy(out + (size_t)t * (size_t)fx->Vu, nn_logits_row(c, (size_t)t), (size_t)fx->Vu * 4);
    nn_ctx_free(c);
    nn_model_close(m);
    return rc;
}

/* a context shorter than the local window: local visits keep rings of ctx rows. Token by token it
 * gives the decode logits; in chunks of 3 (the second chunk reads the first from the short rings)
 * those of a 64-position context in chunks of 3. */
static void run_short_ctx(const char *ckpt, const fixture_t *fx, const float *ref) {
    const int n = 4;
    const size_t bytes = (size_t)n * (size_t)fx->Vu * 4;
    float *a = malloc(bytes), *b = malloc(bytes);
    int rc = prefill_rows(ckpt, n, 1, fx, n, a);
    expect("4-position context: same logits", rc == NN_OK && !memcmp(a, ref, bytes), "rc %d %s", rc,
           rc == NN_OK ? "" : nn_last_error());
    rc = prefill_rows(ckpt, n, 3, fx, n, a);
    if (rc == NN_OK) rc = prefill_rows(ckpt, 64, 3, fx, n, b);
    expect("4-position context, chunk 3: same logits as 64 positions", rc == NN_OK && !memcmp(a, b, bytes), "rc %d %s",
           rc, rc == NN_OK ? "" : nn_last_error());
    free(a);
    free(b);
}

static void run_timing(nn_model_t *m, const fixture_t *fx) {
    nn_ctx_t *c = nn_ctx_new(m);
    if (!c) {
        expect("timing: nn_ctx_new", 0, "%s", nn_last_error());
        return;
    }
    int rc = nn_prefill(c, fx->ids, 4, 0); /* warm up pipelines and residency */
    nn_ctx_reset(c);
    double t0 = now_us();
    if (rc == NN_OK) rc = nn_prefill(c, fx->ids, (size_t)fx->T, 0);
    const double pre = (now_us() - t0) / fx->T;
    nn_ctx_reset(c);
    t0 = now_us();
    for (int t = 0; rc == NN_OK && t < fx->T; t++) rc = nn_decode_step(c, fx->ids[t]);
    const double dec = (now_us() - t0) / fx->T;
    if (rc != NN_OK) expect("timing runs", 0, "rc %d: %s", rc, nn_last_error());
    else printf("timing (tiny): prefill %.1f us/token, decode step %.1f us/token\n", pre, dec);
    nn_ctx_free(c);
}

/* worst logit steps and decided-top-1 misses of multi-row steps against the decode steps' logits */
typedef struct {
    double worst, bound, need;
    int rows, exact, decided, missed;
} rows_score_t;

static void rows_score(rows_score_t *s, const fixture_t *fx, const float *ref, const float *got, int t) {
    const size_t Vu = (size_t)fx->Vu, o = (size_t)t * Vu;
    s->worst = fmax(s->worst, logit_steps(got, ref + o, fx->ref.logits + o, fx->Vu));
    s->rows++;
    s->exact += !memcmp(got, ref + o, Vu * 4);
    const float *want = fx->ref.logits + o;
    const int64_t top = argmax(want, (int64_t)Vu);
    double second = -INFINITY;
    for (size_t i = 0; i < Vu; i++)
        if ((int64_t)i != top) second = fmax(second, (double)want[i]);
    if ((double)want[top] - second > s->need) s->decided++, s->missed += argmax(got, (int64_t)Vu) != top;
}

static void rows_report(const char *what, const rows_score_t *s) {
    char name[96];
    snprintf(name, sizeof name, "rows: %s within the noise", what);
    expect(name, s->worst <= s->bound && s->missed == 0,
           "%d rows, %d bit-identical to decode; worst %.2f logit steps (bound %.2f); top-1 decided at %d, %d missed",
           s->rows, s->exact, s->worst, s->bound, s->decided, s->missed);
}

/* Multi-row steps (nn_exec_step_rows) against the token-by-token decode logits ref: R
 * independent contexts at mixed positions for three steps, R consecutive tokens of one context and
 * then a decode step from the state they leave, and contexts with runs of different lengths. Rows
 * sum in another order than decode, so they are held to the noise run's distance (NOISE_X times its
 * worst logit steps) and to the fixture's top-1 where it leads by more than NOISE_X times the noise's
 * worst |dlogit|, as batched prefill is. */
/* empty scores with the noise run's bounds */
static rows_score_t rows_bounds(const fixture_t *fx) {
    static total_t nz;
    memset(&nz, 0, sizeof nz);
    for (int t = 0; t < fx->T; t++) add(&nz, t, trace_distance(fx, &fx->noise, t));
    return (rows_score_t){.bound = NOISE_X * nz.l_max, .need = NOISE_X * nz.l_abs};
}

static void run_rows(const char *ckpt, const fixture_t *fx, const float *ref) {
    char err[512];
    const int T = fx->T, Vu = fx->Vu;
    nn_exec_model_t *m = NULL;
    nn_exec_ctx_t *c[NN_ROWS_MAX] = {0};
    int rc = nn_exec_model_open(&m, ckpt, 64, 0, 0, NN_PRECISION_OFFICIAL, err, sizeof err);
    for (int i = 0; rc == NN_OK && i < NN_ROWS_MAX; i++) rc = nn_exec_ctx_new(&c[i], m, err, sizeof err);
    if (rc != NN_OK) {
        expect("rows: open", 0, "%s", err);
        for (int i = 0; i < NN_ROWS_MAX; i++) nn_exec_ctx_free(c[i]);
        nn_exec_model_close(m);
        return;
    }
    const rows_score_t zero = rows_bounds(fx);
    float *got = malloc((size_t)NN_ROWS_MAX * (size_t)Vu * 4);
    nn_exec_row_t rows[NN_ROWS_MAX];

    static const int ind[] = {2, 3, 5, 8, 12, 16};
    rows_score_t s = zero;
    for (size_t k = 0; rc == NN_OK && k < sizeof ind / sizeof ind[0]; k++) {
        const int R = ind[k];
        int p[NN_ROWS_MAX];
        for (int i = 0; rc == NN_OK && i < R; i++) {
            p[i] = (5 * i + R) % (T - 3);
            nn_exec_ctx_reset(c[i]);
            if (p[i]) rc = nn_exec_run(c[i], fx->ids, (size_t)p[i], NULL, err, sizeof err);
        }
        for (int step = 0; rc == NN_OK && step < 3; step++) {
            for (int i = 0; i < R; i++) rows[i] = (nn_exec_row_t){c[i], fx->ids[p[i] + step]};
            rc = nn_exec_step_rows(m, rows, R, got, NULL, err, sizeof err);
            for (int i = 0; rc == NN_OK && i < R; i++)
                rows_score(&s, fx, ref, got + (size_t)i * (size_t)Vu, p[i] + step);
        }
    }
    if (rc == NN_OK) rows_report("independent contexts, R = 2..16, three steps", &s);

    static const int con[] = {2, 4, 7, 16};
    s = zero;
    rows_score_t next = zero;
    for (size_t k = 0; rc == NN_OK && k < sizeof con / sizeof con[0]; k++) {
        const int R = con[k], p = 3 + R < T - R - 1 ? 3 + R : T - R - 1;
        nn_exec_ctx_reset(c[0]);
        rc = nn_exec_run(c[0], fx->ids, (size_t)p, NULL, err, sizeof err);
        for (int i = 0; i < R; i++) rows[i] = (nn_exec_row_t){c[0], fx->ids[p + i]};
        if (rc == NN_OK) rc = nn_exec_step_rows(m, rows, R, got, NULL, err, sizeof err);
        for (int i = 0; rc == NN_OK && i < R; i++) rows_score(&s, fx, ref, got + (size_t)i * (size_t)Vu, p + i);
        if (rc == NN_OK) rc = nn_exec_run(c[0], fx->ids + p + R, 1, got, err, sizeof err);
        if (rc == NN_OK) rows_score(&next, fx, ref, got, p + R);
    }
    if (rc == NN_OK) {
        rows_report("consecutive tokens of one context, R = 2, 4, 7, 16", &s);
        rows_report("decode step after the consecutive rows", &next);
    }

    static const int run_len[3] = {1, 5, 3}, run_pos[3] = {7, 2, 20};
    s = zero;
    int n = 0;
    for (int i = 0; rc == NN_OK && i < 3; i++) {
        nn_exec_ctx_reset(c[i]);
        rc = nn_exec_run(c[i], fx->ids, (size_t)run_pos[i], NULL, err, sizeof err);
        for (int j = 0; j < run_len[i]; j++) rows[n++] = (nn_exec_row_t){c[i], fx->ids[run_pos[i] + j]};
    }
    if (rc == NN_OK) rc = nn_exec_step_rows(m, rows, n, got, NULL, err, sizeof err);
    for (int i = 0, r = 0; rc == NN_OK && i < 3; i++)
        for (int j = 0; j < run_len[i]; j++, r++) rows_score(&s, fx, ref, got + (size_t)r * (size_t)Vu, run_pos[i] + j);
    if (rc == NN_OK) rows_report("runs of 1, 5 and 3 rows", &s);
    if (rc != NN_OK) expect("rows: steps run", 0, "%s", err);

    nn_exec_ctx_reset(c[0]);
    nn_exec_ctx_reset(c[1]);
    rows[0] = (nn_exec_row_t){c[0], 1};
    rows[1] = (nn_exec_row_t){c[1], 2};
    rows[2] = (nn_exec_row_t){c[0], 3};
    rc = nn_exec_step_rows(m, rows, 3, NULL, NULL, err, sizeof err);
    expect("rows: a context's rows apart rejected", rc == NN_E_ARG && nn_exec_ctx_pos(c[0]) == 0, "%s", err);
    int32_t *zeros = calloc(62, 4);
    rc = nn_exec_run(c[1], zeros, 62, NULL, err, sizeof err);
    free(zeros);
    for (int i = 0; i < 3; i++) rows[i] = (nn_exec_row_t){c[1], fx->ids[i]};
    if (rc == NN_OK) rc = nn_exec_step_rows(m, rows, 3, NULL, NULL, err, sizeof err);
    expect("rows: context overflow rejected", rc == NN_E_CTX && nn_exec_ctx_pos(c[1]) == 62, "%s", err);
    rows[0] = (nn_exec_row_t){c[0], (int32_t)nn_exec_model_info(m)->n_embed};
    rows[1] = (nn_exec_row_t){c[2], 1};
    rc = nn_exec_step_rows(m, rows, 2, NULL, NULL, err, sizeof err);
    expect("rows: out-of-range id rejected", rc == NN_E_ARG, "%s", err);
    free(got);
    for (int i = 0; i < NN_ROWS_MAX; i++) nn_exec_ctx_free(c[i]);
    nn_exec_model_close(m);
}

#define BATCH_STREAMS 24
#define BATCH_GEN 16

/* Streams generating greedily through nn_step_batch against each generating alone. Stream s
 * prefills fixture ids [s % 8, s % 8 + plen) with plen 1..12, becomes ready at step s / 3, waits for
 * one of NN_BATCH_MAX contexts (reset and reused after a retirement) and retires after 4..16 tokens,
 * so steps run 1 to 16 contexts at mixed positions. Alone, a stream runs nn_prefill and nn_decode_step
 * with the argmax, which must give nn_generate's greedy tokens. Batched, the first token comes from
 * the same prefill (bit-identical logits); each step's logits must stay within the noise bounds of
 * the multi-row steps, the GPU picks must equal the argmax of the logits, and the tokens the alone
 * run's top-1 decides must be the same. Every fourth step passes next NULL and picks on the CPU. */
static void run_batch(const char *ckpt, const fixture_t *fx) {
    const int Vu = fx->Vu;
    const size_t row = (size_t)Vu * 4;
    nn_open_opts_t o = {.ctx = 64};
    nn_model_t *m = NULL, *other = NULL;
    nn_ctx_t *pool[NN_BATCH_MAX] = {0}, *alone = NULL;
    int rc = nn_model_open(ckpt, &o, &m) == NN_OK && nn_model_open(ckpt, &o, &other) == NN_OK ? NN_OK : NN_E_GPU;
    for (int i = 0; rc == NN_OK && i < NN_BATCH_MAX; i++)
        if (!(pool[i] = nn_ctx_new(m))) rc = NN_E_GPU;
    if (rc == NN_OK && !(alone = nn_ctx_new(m))) rc = NN_E_GPU;
    float *want = malloc((size_t)BATCH_STREAMS * BATCH_GEN * row);
    int32_t tok[BATCH_STREAMS][BATCH_GEN];
    int plen[BATCH_STREAMS], gen[BATCH_STREAMS], same_gen = 1;
    for (int s = 0; rc == NN_OK && s < BATCH_STREAMS; s++) {
        plen[s] = 1 + (7 * s) % 12;
        gen[s] = 4 + (5 * s) % 13;
        const int32_t *prompt = fx->ids + s % 8;
        nn_ctx_reset(alone);
        rc = nn_prefill(alone, prompt, (size_t)plen[s], 0);
        for (int g = 0; rc == NN_OK && g < gen[s]; g++) {
            memcpy(want + ((size_t)s * BATCH_GEN + (size_t)g) * (size_t)Vu, nn_logits(alone), row);
            tok[s][g] = nn_argmax(nn_logits(alone), Vu);
            if (g + 1 < gen[s]) rc = nn_decode_step(alone, tok[s][g]);
        }
        gen_ids_t got = {0};
        const nn_gen_params_t gp = {.max_tokens = gen[s], .ignore_eos = 1};
        nn_ctx_reset(alone);
        if (rc == NN_OK) rc = nn_generate(alone, prompt, (size_t)plen[s], &gp, collect, &got);
        same_gen &= rc == NN_OK && got.n == gen[s] && !memcmp(got.ids, tok[s], (size_t)gen[s] * 4);
    }
    if (rc != NN_OK) {
        expect("batch: open and alone runs", 0, "%s", nn_last_error());
    } else {
        expect("batch: alone, decode steps with the argmax == greedy nn_generate", same_gen, " ");
    }

    rows_score_t sc = rows_bounds(fx);
    int slot[BATCH_STREAMS], done[BATCH_STREAMS] = {0}, diverged[BATCH_STREAMS] = {0}, owner[NN_BATCH_MAX];
    int32_t last[BATCH_STREAMS];
    int finished = 0, steps = 0, first_same = 1, picks_bad = 0, followed = 0, compared = 0, max_n = 0;
    for (int s = 0; s < BATCH_STREAMS; s++) slot[s] = -1;
    for (int i = 0; i < NN_BATCH_MAX; i++) owner[i] = -1;
    while (rc == NN_OK && finished < BATCH_STREAMS) {
        for (int s = 0; rc == NN_OK && s < BATCH_STREAMS; s++) {
            if (slot[s] >= 0 || done[s] || s / 3 > steps) continue;
            int i = 0;
            while (i < NN_BATCH_MAX && owner[i] >= 0) i++;
            if (i == NN_BATCH_MAX) break;
            nn_ctx_reset(pool[i]);
            rc = nn_prefill(pool[i], fx->ids + s % 8, (size_t)plen[s], 0);
            if (rc != NN_OK) break;
            first_same &= !memcmp(nn_logits(pool[i]), want + (size_t)s * BATCH_GEN * (size_t)Vu, row);
            last[s] = nn_argmax(nn_logits(pool[i]), Vu);
            diverged[s] = last[s] != tok[s][0];
            slot[s] = i;
            owner[i] = s;
            done[s] = 1;
        }
        nn_ctx_t *ctxs[NN_BATCH_MAX];
        int32_t ids[NN_BATCH_MAX], next[NN_BATCH_MAX], who[NN_BATCH_MAX];
        int n = 0;
        for (int i = 0; i < NN_BATCH_MAX; i++) {
            const int s = owner[i];
            if (s < 0) continue;
            if (done[s] == gen[s]) {
                owner[i] = slot[s] = -1;
                finished++;
                continue;
            }
            ctxs[n] = pool[i];
            ids[n] = last[s];
            who[n++] = s;
        }
        if (!n) {
            steps++;
            continue;
        }
        max_n = n > max_n ? n : max_n;
        const int use_next = steps % 4 != 3;
        rc = nn_step_batch(m, ctxs, ids, n, use_next ? next : NULL);
        for (int r = 0; rc == NN_OK && r < n; r++) {
            const int s = who[r], g = done[s];
            const float *lg = nn_logits(ctxs[r]);
            const int32_t cpu = nn_argmax(lg, Vu);
            picks_bad += use_next && next[r] != cpu;
            last[s] = use_next ? next[r] : cpu;
            done[s]++;
            if (diverged[s]) continue;
            const float *w = want + ((size_t)s * BATCH_GEN + (size_t)g) * (size_t)Vu;
            sc.worst = fmax(sc.worst, logit_steps(lg, w, w, Vu));
            sc.rows++;
            sc.exact += !memcmp(lg, w, row);
            compared++;
            double second = -INFINITY;
            for (int i = 0; i < Vu; i++)
                if (i != tok[s][g]) second = fmax(second, (double)w[i]);
            if ((double)w[tok[s][g]] - second > sc.need) sc.decided++, sc.missed += last[s] != tok[s][g];
            followed += last[s] == tok[s][g];
            diverged[s] = last[s] != tok[s][g];
        }
        steps++;
    }
    if (rc != NN_OK) {
        expect("batch: streams run", 0, "%s", nn_last_error());
    } else {
        expect("batch: first tokens from the same prefill logits", first_same, " ");
        expect("batch: GPU picks == argmax of the logits", picks_bad == 0, "%d differ", picks_bad);
        expect("batch: steps reach NN_BATCH_MAX contexts", max_n == NN_BATCH_MAX, "%d", max_n);
        rows_report("batched streams against each alone", &sc);
        printf("batch: %d streams in %d steps; %d of %d batched tokens follow the alone run\n", BATCH_STREAMS, steps,
               followed, compared);
    }

    /* rejected calls run nothing */
    if (rc == NN_OK) {
        nn_ctx_t *two[2] = {pool[0], pool[1]};
        nn_ctx_t *dup[2] = {pool[0], pool[0]};
        nn_ctx_t *mixed[2] = {pool[0], NULL};
        const int32_t ok_ids[2] = {1, 2}, bad_ids[2] = {1, (int32_t)nn_model_vocab(m) + 100000};
        int32_t next[NN_BATCH_MAX + 1];
        nn_ctx_t *many[NN_BATCH_MAX + 1];
        int32_t many_ids[NN_BATCH_MAX + 1] = {0};
        for (int i = 0; i <= NN_BATCH_MAX; i++) many[i] = pool[i % NN_BATCH_MAX];
        nn_ctx_reset(pool[0]);
        nn_ctx_reset(pool[1]);
        expect("batch: n = 0 rejected", nn_step_batch(m, two, ok_ids, 0, next) == NN_E_ARG, "%s", nn_last_error());
        expect("batch: n over NN_BATCH_MAX rejected",
               nn_step_batch(m, many, many_ids, NN_BATCH_MAX + 1, next) == NN_E_ARG, "%s", nn_last_error());
        expect("batch: NULL contexts rejected", nn_step_batch(m, NULL, ok_ids, 1, next) == NN_E_ARG, "%s",
               nn_last_error());
        expect("batch: NULL context rejected", nn_step_batch(m, mixed, ok_ids, 2, next) == NN_E_ARG, "%s",
               nn_last_error());
        expect("batch: a context twice rejected", nn_step_batch(m, dup, ok_ids, 2, next) == NN_E_ARG, "%s",
               nn_last_error());
        expect("batch: another model's context rejected", nn_step_batch(other, two, ok_ids, 2, next) == NN_E_ARG, "%s",
               nn_last_error());
        expect("batch: out-of-range id rejected", nn_step_batch(m, two, bad_ids, 2, next) == NN_E_ARG, "%s",
               nn_last_error());
        int32_t *fill = calloc(64, 4);
        rc = nn_prefill(pool[1], fill, 64, 0);
        free(fill);
        expect("batch: full context rejected", rc == NN_OK && nn_step_batch(m, two, ok_ids, 2, next) == NN_E_CTX, "%s",
               nn_last_error());
        expect("batch: rejected calls leave pos", nn_ctx_pos(pool[0]) == 0 && nn_ctx_pos(pool[1]) == 64, "%lld %lld",
               (long long)nn_ctx_pos(pool[0]), (long long)nn_ctx_pos(pool[1]));
    }
    free(want);
    nn_ctx_free(alone);
    for (int i = 0; i < NN_BATCH_MAX; i++) nn_ctx_free(pool[i]);
    nn_model_close(other);
    nn_model_close(m);
}

/* the smallest cache-mode expert memory for this checkpoint: exactly E slots of every expert format */
static uint64_t cache_floor_bytes(const char *ckpt, int precision) {
    char err[512];
    nn_weights_t *w = NULL;
    uint64_t bytes = 0;
    if (nn_weights_open(&w, ckpt, 1, 0, precision, err, sizeof err) == NN_OK) bytes = nn_xcache_floor_bytes(w);
    nn_weights_free(w, NULL);
    /* 1 byte fails the cached open instead of silently opening Full */
    return bytes ? bytes : 1;
}

static int cache_pair_open(
    const char *ckpt, uint64_t bytes, nn_exec_model_t **full, nn_exec_model_t **cached, char *err, size_t errlen) {
    int rc = nn_exec_model_open(full, ckpt, 64, 0, 0, NN_PRECISION_OFFICIAL, err, errlen);
    if (rc == NN_OK) rc = nn_exec_model_open(cached, ckpt, 64, 0, bytes, NN_PRECISION_OFFICIAL, err, errlen);
    return rc;
}

static int same_exec_logits(nn_exec_ctx_t *a, nn_exec_ctx_t *b, const fixture_t *fx) {
    return !memcmp(nn_exec_logits(a), nn_exec_logits(b), (size_t)fx->Vu * 4);
}

/* Cache mode against Full on the same operations. Every comparison is bitwise: the pool only changes
 * where the expert bytes live, never a kernel or a summation order. */
enum { CACHE_STREAMED, CACHE_MIXED, CACHE_ALL };

static void run_cache_one(const char *ckpt, const fixture_t *fx, uint64_t bytes, int split, int failure_test) {
    char err[512], xerr[512];
    nn_exec_model_t *fm = NULL, *xm = NULL;
    nn_exec_ctx_t *fc = NULL, *xc = NULL;
    int rc = cache_pair_open(ckpt, bytes, &fm, &xm, err, sizeof err);
    expect("cache: full and cache models open", rc == NN_OK, "%s", rc == NN_OK ? " " : err);
    if (rc != NN_OK) goto done_models;
    const nn_exec_info_t *finfo = nn_exec_model_info(fm), *xinfo = nn_exec_model_info(xm);
    const int64_t embed_bytes = finfo->n_embed * finfo->hidden * 2;
    /* expert removal and page-rounded no-copy gaps make a byte subtraction ambiguous; the exact
     * embedding check is that cache mode binds no resident buffer for it */
    const nn_xcache_t *xpool = (const nn_xcache_t *)nn_exec_model_xcache(xm);
    const nn_weights_t *xw = xpool ? xpool->w : NULL;
    uint64_t embed_covered = UINT64_MAX;
    if (xw) {
        const uint64_t page = (uint64_t)getpagesize();
        const uint64_t lo = xw->embed_src.off, hi = lo + xw->embed_bytes;
        embed_covered = 0;
        for (int i = 0; i < xw->n_chunks; i++) {
            if (xw->cshard[i] != xw->embed_src.shard) continue;
            const uint64_t ce = (xw->cend[i] + page - 1) / page * page;
            if (xw->cstart[i] < hi && lo < ce)
                embed_covered += (ce < hi ? ce : hi) - (xw->cstart[i] > lo ? xw->cstart[i] : lo);
        }
    }
    expect("cache: no resident buffer covers the input embedding",
           xw && !xw->embed.buf && xw->embed_bytes == (uint64_t)embed_bytes &&
               embed_covered <= 2 * (uint64_t)getpagesize(),
           "full resident %lld, cache resident %lld, embedding %lld, covered %lld", (long long)finfo->weights_bytes,
           (long long)xinfo->weights_bytes, (long long)embed_bytes, (long long)embed_covered);
    if (split == CACHE_MIXED)
        expect("cache: mixed split has resident and streamed layers",
               xw && xw->xsplit.nresident > 0 && xw->xsplit.nresident < NN_LAYERS, "%d layers resident",
               xw ? xw->xsplit.nresident : -1);
    if (split == CACHE_ALL) {
        nn_xcache_stats_t st = {0};
        if (xpool) nn_xcache_stats((nn_xcache_t *)xpool, &st);
        expect("cache: every expert layer resident with an empty pool",
               xw && xw->xsplit.nresident == NN_LAYERS && st.pool_bytes == 0, "%d layers resident, pool %llu",
               xw ? xw->xsplit.nresident : -1, (unsigned long long)st.pool_bytes);
    }
    rc = nn_exec_ctx_new(&fc, fm, err, sizeof err);
    if (rc == NN_OK) rc = nn_exec_ctx_new(&xc, xm, err, sizeof err);
    expect("cache: contexts open", rc == NN_OK, "%s", rc == NN_OK ? " " : err);
    if (rc != NN_OK) goto done_models;

    int same = 1;
    for (int t = 0; rc == NN_OK && t < 6; t++) {
        rc = nn_exec_run(fc, fx->ids + t, 1, NULL, err, sizeof err);
        int xr = nn_exec_run(xc, fx->ids + t, 1, NULL, xerr, sizeof xerr);
        same &= rc == NN_OK && xr == NN_OK && same_exec_logits(fc, xc, fx);
        if (xr != NN_OK) rc = xr;
    }
    expect("cache: single decode steps bit-identical", same, " ");

    nn_exec_ctx_reset(fc);
    nn_exec_ctx_reset(xc);
    int32_t fpick[2] = {-1, -1}, xpick[2] = {-1, -1};
    rc = nn_exec_greedy_submit(fc, fx->ids[0], err, sizeof err);
    int xr = nn_exec_greedy_submit(xc, fx->ids[0], xerr, sizeof xerr);
    if (rc == NN_OK) rc = nn_exec_greedy_submit(fc, -1, err, sizeof err);
    if (xr == NN_OK) xr = nn_exec_greedy_submit(xc, -1, xerr, sizeof xerr);
    if (rc == NN_OK) rc = nn_exec_greedy_wait(fc, &fpick[0], err, sizeof err);
    if (xr == NN_OK) xr = nn_exec_greedy_wait(xc, &xpick[0], xerr, sizeof xerr);
    const int first_same = fpick[0] == xpick[0] && same_exec_logits(fc, xc, fx);
    if (rc == NN_OK) rc = nn_exec_greedy_wait(fc, &fpick[1], err, sizeof err);
    if (xr == NN_OK) xr = nn_exec_greedy_wait(xc, &xpick[1], xerr, sizeof xerr);
    expect("cache: two pipelined greedy steps bit-identical",
           rc == NN_OK && xr == NN_OK && first_same && fpick[1] == xpick[1] && same_exec_logits(fc, xc, fx),
           "rc %d/%d picks %d/%d %d/%d", rc, xr, fpick[0], xpick[0], fpick[1], xpick[1]);

    nn_exec_ctx_reset(fc);
    nn_exec_ctx_reset(xc);
    nn_exec_row_t one[4];
    for (int i = 0; i < 4; i++) one[i] = (nn_exec_row_t){fc, fx->ids[i]};
    const size_t rowbytes = 4 * (size_t)fx->Vu * 4;
    float *fl = malloc(rowbytes), *xl = malloc(rowbytes);
    rc = fl && xl ? nn_exec_step_rows_capture(fm, one, 4, fl, NULL, err, sizeof err) : NN_E_IO;
    for (int i = 0; i < 4; i++) one[i].c = xc;
    xr = fl && xl ? nn_exec_step_rows_capture(xm, one, 4, xl, NULL, xerr, sizeof xerr) : NN_E_IO;
    int rb_same = rc == NN_OK && xr == NN_OK && !memcmp(fl, xl, rowbytes);
    if (rc == NN_OK) rc = nn_exec_ctx_rollback(fc, 2, err, sizeof err);
    if (xr == NN_OK) xr = nn_exec_ctx_rollback(xc, 2, xerr, sizeof xerr);
    rb_same &= rc == NN_OK && xr == NN_OK && nn_exec_ctx_pos(fc) == nn_exec_ctx_pos(xc) && same_exec_logits(fc, xc, fx);
    expect("cache: captured rows and rollback bit-identical", rb_same, "rc %d/%d", rc, xr);

    nn_exec_ctx_reset(fc);
    nn_exec_ctx_reset(xc);
    const int npf = 21; /* three chunks of 7: the third reuses the first one's staging slot */
    float *fr = malloc((size_t)npf * (size_t)fx->Vu * 4), *xrbuf = malloc((size_t)npf * (size_t)fx->Vu * 4);
    rc = fr && xrbuf ? nn_exec_prefill(fc, fx->ids, npf, 7, fr, err, sizeof err) : NN_E_IO;
    xr = fr && xrbuf ? nn_exec_prefill(xc, fx->ids, npf, 7, xrbuf, xerr, sizeof xerr) : NN_E_IO;
    expect("cache: batched prefill chunk 7 rows bit-identical",
           rc == NN_OK && xr == NN_OK && !memcmp(fr, xrbuf, (size_t)npf * (size_t)fx->Vu * 4) &&
               same_exec_logits(fc, xc, fx),
           "rc %d/%d", rc, xr);
    nn_exec_ctx_reset(fc);
    nn_exec_ctx_reset(xc);
    rc = fr && xrbuf ? nn_exec_prefill(fc, fx->ids, npf, 1, fr, err, sizeof err) : NN_E_IO;
    xr = fr && xrbuf ? nn_exec_prefill(xc, fx->ids, npf, 1, xrbuf, xerr, sizeof xerr) : NN_E_IO;
    expect("cache: token-by-token prefill rows bit-identical",
           rc == NN_OK && xr == NN_OK && !memcmp(fr, xrbuf, (size_t)npf * (size_t)fx->Vu * 4) &&
               same_exec_logits(fc, xc, fx),
           "rc %d/%d", rc, xr);
    free(fr);
    free(xrbuf);

    nn_exec_ctx_t *fc4[4] = {NULL}, *xc4[4] = {NULL};
    int ok4 = 1;
    for (int i = 0; i < 4; i++) {
        if (nn_exec_ctx_new(&fc4[i], fm, err, sizeof err) != NN_OK ||
            nn_exec_ctx_new(&xc4[i], xm, xerr, sizeof xerr) != NN_OK)
            ok4 = 0;
    }

    /* four contexts at the same positions collide in every fixed decode-staging slot unless their
     * embedding-row copies are ordered */
    int pipe4 = ok4;
    for (int i = 0; pipe4 && i < 4; i++) {
        pipe4 &= nn_exec_greedy_submit(fc4[i], fx->ids[0], err, sizeof err) == NN_OK;
        pipe4 &= nn_exec_greedy_submit(xc4[i], fx->ids[0], xerr, sizeof xerr) == NN_OK;
    }
    for (int i = 0; pipe4 && i < 4; i++) {
        pipe4 &= nn_exec_greedy_submit(fc4[i], -1, err, sizeof err) == NN_OK;
        pipe4 &= nn_exec_greedy_submit(xc4[i], -1, xerr, sizeof xerr) == NN_OK;
    }
    for (int step = 0; pipe4 && step < 2; step++)
        for (int i = 0; pipe4 && i < 4; i++) {
            int32_t fp = -1, xp = -2;
            pipe4 &= nn_exec_greedy_wait(fc4[i], &fp, err, sizeof err) == NN_OK;
            pipe4 &= nn_exec_greedy_wait(xc4[i], &xp, xerr, sizeof xerr) == NN_OK;
            pipe4 &= fp == xp && same_exec_logits(fc4[i], xc4[i], fx);
        }
    expect("cache: interleaved greedy contexts bit-identical", pipe4, " ");

    for (int i = 0; i < 4; i++) {
        if (fc4[i]) nn_exec_ctx_reset(fc4[i]);
        if (xc4[i]) nn_exec_ctx_reset(xc4[i]);
        for (int t = 0; ok4 && t < i; t++) {
            ok4 &= nn_exec_run(fc4[i], fx->ids + t, 1, NULL, err, sizeof err) == NN_OK;
            ok4 &= nn_exec_run(xc4[i], fx->ids + t, 1, NULL, xerr, sizeof xerr) == NN_OK;
        }
    }
    nn_exec_row_t rf[4], rx[4];
    for (int i = 0; i < 4; i++) {
        rf[i] = (nn_exec_row_t){fc4[i], fx->ids[i + 4]};
        rx[i] = (nn_exec_row_t){xc4[i], fx->ids[i + 4]};
    }
    float *lf = malloc(rowbytes), *lx = malloc(rowbytes);
    int32_t pf[4] = {0}, px[4] = {0};
    rc = lf && lx ? nn_exec_step_rows(fm, rf, 4, lf, pf, err, sizeof err) : NN_E_IO;
    xr = lf && lx ? nn_exec_step_rows(xm, rx, 4, lx, px, xerr, sizeof xerr) : NN_E_IO;
    expect("cache: four-context multi-row step bit-identical",
           ok4 && rc == NN_OK && xr == NN_OK && !memcmp(lf, lx, rowbytes) && !memcmp(pf, px, sizeof pf), "rc %d/%d", rc,
           xr);
    free(lf);
    free(lx);
    for (int i = 0; i < 4; i++) {
        nn_exec_ctx_free(fc4[i]);
        nn_exec_ctx_free(xc4[i]);
    }

    nn_exec_ctx_t *fdst = NULL, *xdst = NULL;
    rc = nn_exec_ctx_new(&fdst, fm, err, sizeof err);
    xr = nn_exec_ctx_new(&xdst, xm, xerr, sizeof xerr);
    if (rc == NN_OK) rc = nn_exec_ctx_copy(fdst, fc, err, sizeof err);
    if (xr == NN_OK) xr = nn_exec_ctx_copy(xdst, xc, xerr, sizeof xerr);
    expect("cache: context copy bit-identical",
           rc == NN_OK && xr == NN_OK && nn_exec_ctx_pos(fdst) == nn_exec_ctx_pos(xdst) &&
               same_exec_logits(fdst, xdst, fx),
           "rc %d/%d", rc, xr);
    nn_exec_ctx_free(fdst);
    nn_exec_ctx_free(xdst);
    free(fl);
    free(xl);

done_models:
    nn_exec_ctx_free(xc);
    nn_exec_ctx_free(fc);
    nn_exec_model_close(xm);
    nn_exec_model_close(fm);

    if (failure_test) {
        /* a shard read failure must reach the owning step as NN_E_IO and poison later steps, not hang */
        nn_exec_model_t *bm = NULL;
        nn_exec_ctx_t *bc = NULL;
        const uint64_t floor = cache_floor_bytes(ckpt, NN_PRECISION_OFFICIAL);
        rc = nn_exec_model_open(&bm, ckpt, 64, 0, floor, NN_PRECISION_OFFICIAL, err, sizeof err);
        if (rc == NN_OK) rc = nn_exec_ctx_new(&bc, bm, err, sizeof err);
        if (rc == NN_OK) {
            nn_xcache_t *pool = (nn_xcache_t *)nn_exec_model_xcache(bm);
            if (pool && pool->fd[0] >= 0) {
                close(pool->fd[0]);
                pool->fd[0] = -1;
            }
            rc = nn_exec_run(bc, fx->ids, 1, NULL, err, sizeof err);
            const int again = nn_exec_run(bc, fx->ids + 1, 1, NULL, xerr, sizeof xerr);
            expect("cache: grant failure is NN_E_IO and later steps fail", rc == NN_E_IO && again == NN_E_IO,
                   "rc %d/%d: %s", rc, again, err);
        } else {
            expect("cache: failure-test model opens", 0, "%s", err);
        }
        nn_exec_ctx_free(bc);
        nn_exec_model_close(bm);
    }
}

/* the smallest budget that makes some but not every expert layer resident, or with all set, the
 * budget that makes them all resident; 0 when there is none */
static uint64_t cache_split_bytes(const char *ckpt, int all) {
    char err[512];
    nn_weights_t *w = NULL;
    uint64_t bytes = 0;
    if (nn_weights_open(&w, ckpt, 1, 0, NN_PRECISION_OFFICIAL, err, sizeof err) == NN_OK) {
        nn_budget_layer_t x[NN_LAYERS];
        nn_weights_budget_layers(w, x);
        uint64_t total = 0;
        for (int l = 0; l < NN_LAYERS; l++) total += x[l].bytes;
        if (all) {
            nn_weights_free(w, NULL);
            return total;
        }
        uint64_t lo = 0, hi = total + nn_xcache_floor_bytes(w);
        while (lo < hi) {
            const uint64_t mid = lo + (hi - lo) / 2;
            uint8_t resident[NN_LAYERS];
            nn_budget_split_t sp;
            nn_budget_resident_layers(x, NN_LAYERS, NN_LOOP_START, NN_LOOP_END, (uint64_t)w->dm.E, mid, resident, &sp);
            if (sp.nresident) hi = mid;
            else lo = mid + 1;
        }
        uint8_t resident[NN_LAYERS];
        nn_budget_split_t sp;
        nn_budget_resident_layers(x, NN_LAYERS, NN_LOOP_START, NN_LOOP_END, (uint64_t)w->dm.E, lo, resident, &sp);
        if (sp.nresident > 0 && sp.nresident < NN_LAYERS) bytes = lo;
    }
    nn_weights_free(w, NULL);
    return bytes;
}

static void run_cache(const char *ckpt, const fixture_t *fx) {
    run_cache_one(ckpt, fx, cache_floor_bytes(ckpt, NN_PRECISION_OFFICIAL), CACHE_STREAMED, 1);
    const uint64_t mixed = cache_split_bytes(ckpt, 0);
    expect("cache: a mixed resident/streamed budget exists", mixed != 0, " ");
    if (mixed) run_cache_one(ckpt, fx, mixed, CACHE_MIXED, 0);
    run_cache_one(ckpt, fx, cache_split_bytes(ckpt, 1), CACHE_ALL, 0);
}

/* precision's cache mode takes a 640-token chunk where Full takes 512 + 128, with the same logits */
static void run_cache_chunk(const char *ckpt, const fixture_t *fx, int precision) {
    enum { CTX = 768, N = 640 };
    char err[512], xerr[512];
    nn_exec_model_t *fm = NULL, *xm = NULL;
    nn_exec_ctx_t *fc = NULL, *xc = NULL;
    int rc = nn_exec_model_open(&fm, ckpt, CTX, 0, 0, precision, err, sizeof err);
    if (rc == NN_OK)
        rc = nn_exec_model_open(&xm, ckpt, CTX, 0, cache_floor_bytes(ckpt, precision), precision, err, sizeof err);
    expect("cache chunk: Full and cache models open at ctx 768", rc == NN_OK, "%s", rc == NN_OK ? " " : err);
    if (rc != NN_OK) goto done_models;
    expect("cache chunk: Full takes 512-token chunks, cache mode 2048",
           nn_exec_model_chunk_max(fm) == NN_CHUNK_MAX && nn_exec_model_chunk_max(xm) == NN_CHUNK_MAX_CACHED, "%d/%d",
           nn_exec_model_chunk_max(fm), nn_exec_model_chunk_max(xm));
    rc = nn_exec_ctx_new(&fc, fm, err, sizeof err);
    if (rc == NN_OK) rc = nn_exec_ctx_new(&xc, xm, xerr, sizeof xerr);
    expect("cache chunk: contexts open", rc == NN_OK, "%s", rc == NN_OK ? " " : err);
    if (rc != NN_OK) goto done_ctx;
    expect("cache chunk: Full rejects a 513-token chunk",
           nn_exec_prefill(fc, fx->ids, 1, NN_CHUNK_MAX + 1, NULL, err, sizeof err) == NN_E_ARG, "%s", err);
    {
        int32_t *ids = malloc((size_t)N * sizeof *ids);
        float *fr = malloc((size_t)N * (size_t)fx->Vu * 4), *xr = malloc((size_t)N * (size_t)fx->Vu * 4);
        for (int i = 0; i < N; i++) ids[i] = fx->ids[i % fx->T];
        rc = ids && fr && xr ? nn_exec_prefill(fc, ids, N, NN_CHUNK_MAX, fr, err, sizeof err) : NN_E_IO;
        const int xrc = ids && fr && xr ? nn_exec_prefill(xc, ids, N, N, xr, xerr, sizeof xerr) : NN_E_IO;
        expect("cache chunk: 640 tokens in one chunk bit-identical to Full's 512 + 128",
               rc == NN_OK && xrc == NN_OK && !memcmp(fr, xr, (size_t)N * (size_t)fx->Vu * 4), "rc %d/%d %s", rc, xrc,
               xrc == NN_OK ? "" : xerr);
        free(ids);
        free(fr);
        free(xr);
    }
done_ctx:
    nn_exec_ctx_free(fc);
    nn_exec_ctx_free(xc);
done_models:
    nn_exec_model_close(fm);
    nn_exec_model_close(xm);
}

/* Compact precision opens the same checkpoint quantized: cache mode must reproduce Full bit for bit,
 * and the quantization must change the logits against official precision. */
static void run_compact(const char *ckpt, const fixture_t *fx) {
    char err[512], xerr[512];
    nn_exec_model_t *fm = NULL, *om = NULL, *xm = NULL;
    nn_exec_ctx_t *fc = NULL, *oc = NULL, *xc = NULL;
    int rc = nn_exec_model_open(&fm, ckpt, 64, 0, 0, NN_PRECISION_COMPACT, err, sizeof err);
    int orc = rc == NN_OK ? nn_exec_model_open(&om, ckpt, 64, 0, 0, NN_PRECISION_OFFICIAL, xerr, sizeof xerr) : rc;
    expect("compact: Full opens beside official", rc == NN_OK && orc == NN_OK, "%s",
           rc == NN_OK && orc == NN_OK ? "" : err);
    if (rc != NN_OK || orc != NN_OK) goto done;
    {
        const nn_exec_info_t *fi = nn_exec_model_info(fm), *oi = nn_exec_model_info(om);
        expect("compact: info names the precision and the quantization time",
               fi->precision == NN_PRECISION_COMPACT && fi->quant_s > 0 && oi->precision == NN_PRECISION_OFFICIAL &&
                   oi->quant_s == 0,
               "quantized in %.3f s", fi->quant_s);
        rc = nn_exec_ctx_new(&fc, fm, err, sizeof err);
        if (rc == NN_OK) rc = nn_exec_ctx_new(&oc, om, xerr, sizeof xerr);
        const int n = 6;
        for (int t = 0; rc == NN_OK && t < n; t++) {
            rc = nn_exec_run(fc, fx->ids + t, 1, NULL, err, sizeof err);
            if (rc == NN_OK) rc = nn_exec_run(oc, fx->ids + t, 1, NULL, xerr, sizeof xerr);
        }
        const int differ = rc == NN_OK && memcmp(nn_exec_logits(fc), nn_exec_logits(oc), (size_t)fx->Vu * 4) != 0;
        expect("compact: decode logits differ from official", differ, "rc %d", rc);
        if (rc != NN_OK) goto done;
    }

    /* the smallest compact cache: every streamed expert slot of the NVFP4 layers, the four quantized
     * MXFP8 layers resident outside it */
    uint64_t floor = 1;
    nn_weights_t *w = NULL;
    if (nn_weights_open(&w, ckpt, 1, 0, NN_PRECISION_COMPACT, xerr, sizeof xerr) == NN_OK)
        floor = nn_xcache_floor_bytes(w);
    nn_weights_free(w, NULL);
    if (!floor) floor = 1; /* 1 byte fails the cached open instead of silently opening Full */
    int xr = nn_exec_model_open(&xm, ckpt, 64, 0, floor, NN_PRECISION_COMPACT, xerr, sizeof xerr);
    expect("compact: cache mode opens at the floor", xr == NN_OK, "%s", xr == NN_OK ? " " : xerr);
    if (xr != NN_OK) goto done;
    {
        const nn_xcache_t *pool = (const nn_xcache_t *)nn_exec_model_xcache(xm);
        const nn_weights_t *xw = pool ? pool->w : NULL;
        int fixed = xw != NULL;
        for (int l = 20; fixed && l < NN_LAYERS; l++) fixed = xw->layer[l].xresident && xw->layer[l].xowned;
        expect("compact: layers 20-23 are resident owned NVFP4", fixed, "pool %p", (const void *)pool);
        if (!fixed) goto done;
        expect("compact: cache mode still streams expert layers", xw->xsplit.nresident < NN_LAYERS, "%d resident",
               xw->xsplit.nresident);
    }
    xr = nn_exec_ctx_new(&xc, xm, xerr, sizeof xerr);
    expect("compact: cache-mode context opens", xr == NN_OK, "%s", xr == NN_OK ? " " : xerr);
    if (xr != NN_OK) goto done;
    nn_exec_ctx_reset(fc);
    {
        const int n = 6;
        float *fl = malloc((size_t)n * (size_t)fx->Vu * 4), *xl = malloc((size_t)n * (size_t)fx->Vu * 4);
        rc = fl && xl ? nn_exec_prefill(fc, fx->ids, (size_t)n, 1, fl, err, sizeof err) : NN_E_IO;
        xr = fl && xl ? nn_exec_prefill(xc, fx->ids, (size_t)n, 1, xl, xerr, sizeof xerr) : NN_E_IO;
        expect("compact: cache-mode logits are bit-identical to Full",
               rc == NN_OK && xr == NN_OK && !memcmp(fl, xl, (size_t)n * (size_t)fx->Vu * 4), "rc %d/%d", rc, xr);
        free(fl);
        free(xl);
    }

done:
    nn_exec_ctx_free(xc);
    nn_exec_ctx_free(oc);
    nn_exec_ctx_free(fc);
    nn_exec_model_close(xm);
    nn_exec_model_close(om);
    nn_exec_model_close(fm);
}

static void free_fixture(fixture_t *fx) {
    free(fx->ids);
    free_trace(&fx->ref);
    free_trace(&fx->noise);
    for (int i = 0; i < N_MUTANTS; i++) free_trace(&fx->mut[i]);
}

/* parity of the checkpoint directory against its fixtures: decode steps, multi-row steps, batching,
 * then batched prefill in chunks of 512 and 7 (chunk 1, token by token, is the decode path) */
static void run_file(const char *ckpt, const char *fxdir, int bench) {
    printf("== %s against %s\n", ckpt, fxdir);
    fixture_t fx = {0};
    hf_model_t *hf = NULL;
    nn_model_t *m = NULL;
    char err[512];
    nn_open_opts_t o = {.ctx = 64, .chunk = 1};
    if (load_fixture(&fx, fxdir) != 0) {
        expect("fixtures", 0, "cannot read %s", fxdir);
    } else if (hf_open(&hf, ckpt, err, sizeof err) != NN_OK) {
        expect("hf_open", 0, "%s", err);
    } else if (nn_model_open(ckpt, &o, &m) != NN_OK) {
        expect("nn_model_open", 0, "%s", nn_last_error());
    } else {
        expect("family", !strcmp(nn_model_family(m), "inkling-2-mini"), "%s", nn_model_family(m));
        expect("vocab", nn_model_vocab(m) == fx.Vu, "%lld", (long long)nn_model_vocab(m));
        expect("eos", nn_model_eos(m, 200006) && !nn_model_eos(m, 0), " ");
        float *logits = calloc((size_t)fx.T * (size_t)fx.Vu, 4);
        const int dec_routes = run_parity(m, &fx, hf, logits);
        run_rows(ckpt, &fx, logits);
        run_batch(ckpt, &fx);
        run_api(m, &fx, logits);
        run_chunked(ckpt, &fx, logits);
        run_cache(ckpt, &fx);
        run_cache_chunk(ckpt, &fx, NN_PRECISION_OFFICIAL);
        run_cache_chunk(ckpt, &fx, NN_PRECISION_COMPACT);
        run_compact(ckpt, &fx);
        run_short_ctx(ckpt, &fx, logits);
        static const int chunks[2] = {512, 7};
        for (int i = 0; i < 2; i++) {
            nn_open_opts_t ob = {.ctx = 64, .chunk = chunks[i]};
            nn_model_t *mb = NULL;
            if (nn_model_open(ckpt, &ob, &mb) != NN_OK) {
                expect("nn_model_open", 0, "chunk %d: %s", chunks[i], nn_last_error());
                continue;
            }
            run_prefill(mb, chunks[i], &fx, logits, dec_routes);
            if (i == 0 && bench) run_timing(mb, &fx);
            nn_model_close(mb);
        }
        free(logits);
    }
    nn_model_close(m);
    hf_close(hf);
    free_fixture(&fx);
}

/* NVFP4 scales are e4m3fn; 0x7F and 0xFF are NaN codes that the scale decoders no longer test for,
 * so the loader must refuse a checkpoint that has one. */
static void run_nan_scale_reject(const char *ckpt, uint8_t code) {
    static const char *const tname = "model.llm.layers.0.mlp.experts.w13_weight_scale";
    char err[512], patched[1200], shard[1300], cmd[2600], nm[160];
    hf_model_t *hf = NULL;
    if (hf_open(&hf, ckpt, err, sizeof err) != NN_OK) {
        expect("NaN-scale checkpoint: hf_open", 0, "%s", err);
        return;
    }
    const hf_tensor_t *t = hf_find(hf, tname);
    const long off = t && t->dtype == ST_F8_E4M3 && hf->n_shards == 1 ? (long)t->offset : -1;
    hf_close(hf);
    snprintf(patched, sizeof patched, "%s.nan-scale", ckpt);
    snprintf(shard, sizeof shard, "%s/model.safetensors", patched);
    snprintf(cmd, sizeof cmd, "rm -rf '%s' && cp -R '%s' '%s'", patched, ckpt, patched);
    FILE *fp = off < 0 || sh(cmd) ? NULL : fopen(shard, "r+b");
    const int wrote = fp && fseek(fp, off, SEEK_SET) == 0 && fputc(code, fp) != EOF;
    if (fp) fclose(fp);
    if (!wrote) {
        expect("NaN-scale checkpoint: patch a scale byte", 0, "no single-shard NVFP4 scales or write failed");
    } else {
        nn_model_t *m = NULL;
        const int rc = nn_model_open(patched, NULL, &m);
        snprintf(nm, sizeof nm, "nn_model_open refuses a 0x%02x expert scale", code);
        expect(nm, rc == NN_E_FORMAT && !m && strstr(nn_last_error(), "NaN code") && strstr(nn_last_error(), tname),
               "rc %d: %s", rc, nn_last_error());
        nn_model_close(m);
    }
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", patched);
    sh(cmd);
}

int main(int argc, char **argv) {
    const int bench = argc > 1 && !strcmp(argv[1], "--bench");
    if (access(PY, X_OK) != 0 || access("tools/ref/inkling_ref.py", R_OK) != 0) {
        printf("t_exec_tiny: no Python reference (%s, tools/ref); skipped\n", PY);
        return 77;
    }
    char build[1024], base[512], ckpt[600], fxdir[1200];
    snprintf(build, sizeof build, "%s", argv[0]);
    for (int up = 0; up < 2; up++) {
        char *sl = strrchr(build, '/');
        if (sl) *sl = 0;
        else snprintf(build, sizeof build, ".");
    }
    if (prepare_ckpt(base, sizeof base, ckpt, sizeof ckpt) != 0) return 1;
    snprintf(fxdir, sizeof fxdir, "%s/checkpoint-fas-t%d-s%d-exact", base, T_TOKENS, SEED);
    if (prepare_fixture(ckpt, fxdir) != 0) return 1;
    run_file(ckpt, fxdir, bench);
    run_nan_scale_reject(ckpt, 0x7f);
    run_nan_scale_reject(ckpt, 0xff);
    printf("t_exec_tiny: %s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
