/* t_sample - the CPU sampler must reproduce tests/ref/ref_sample.py id-for-id.
 *
 * Fixtures (logits sets, parameter sets, 1000 consecutive expected ids per case)
 * are generated on first run with fixed seeds. Checks: greedy == nn_ref_argmax
 * (ties → smallest index), determinism, the fast path vs the Python fixtures and
 * vs the scalar C reference on the same RNG stream, penalties, edge cases.
 * `--bench` prints the medians of 1000 draws and fails when over budget.
 */
#include "ref/ref_kernels.h"
#include "ref/ref_sample.h"
#include "sample/sampler.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

static int g_fail = 0;
#define CHECK(cond, ...)                                                                                               \
    do {                                                                                                               \
        if (cond) {                                                                                                    \
            printf("ok   - ");                                                                                         \
            printf(__VA_ARGS__);                                                                                       \
            printf("\n");                                                                                              \
        } else {                                                                                                       \
            printf("FAIL - ");                                                                                         \
            printf(__VA_ARGS__);                                                                                       \
            printf("\n");                                                                                              \
            g_fail++;                                                                                                  \
        }                                                                                                              \
    } while (0)

#define FIXDIR "build/fixtures/sample"
#define VOCAB_BIG 151936

typedef struct {
    char name[64], logits[64];
    long vocab;
    unsigned long long seed;
    nn_sampler_params_t p;
    int n_recent, n_draws;
} fixture_t;

static void *slurp(const char *path, size_t *len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    *len = (size_t)ftell(fp);
    fseek(fp, 0, SEEK_SET);
    void *p = malloc(*len ? *len : 1);
    if (fread(p, 1, *len, fp) != *len) {
        fclose(fp);
        free(p);
        return NULL;
    }
    fclose(fp);
    return p;
}

static float *load_logits(const char *name, long vocab) {
    char path[256];
    size_t len;
    snprintf(path, sizeof path, FIXDIR "/%s.f32", name);
    float *l = slurp(path, &len);
    if (!l || len != (size_t)vocab * 4) {
        free(l);
        return NULL;
    }
    return l;
}

static int ensure_fixtures(void) {
    struct stat st;
    if (stat(FIXDIR "/index.txt", &st) == 0) return 0;
    printf("generating sampler fixtures (fixed seeds)...\n");
    return system("python3 tests/ref/ref_sample.py gen " FIXDIR) != 0;
}

static int read_index(fixture_t **out) {
    FILE *idx = fopen(FIXDIR "/index.txt", "r");
    if (!idx) return -1;
    int n = 0, cap = 64;
    fixture_t *f = calloc((size_t)cap, sizeof *f);
    for (;;) {
        fixture_t *x = &f[n];
        int r = fscanf(idx, "%63s %63s %ld %llu %f %d %f %f %f %f %f %d %d %d", x->name, x->logits, &x->vocab, &x->seed,
                       &x->p.temp, &x->p.top_k, &x->p.top_p, &x->p.min_p, &x->p.rep_penalty, &x->p.freq_penalty,
                       &x->p.presence_penalty, &x->p.penalty_last_n, &x->n_recent, &x->n_draws);
        if (r != 14) break;
        x->p.seed = x->seed;
        if (++n == cap) {
            cap *= 2;
            f = realloc(f, (size_t)cap * sizeof *f);
            memset(f + n, 0, (size_t)(cap - n) * sizeof *f);
        }
    }
    fclose(idx);
    *out = f;
    return n;
}

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return (double)t.tv_sec * 1e6 + (double)t.tv_nsec / 1e3;
}

static uint64_t lcg_state = 0x9e3779b97f4a7c15ull;
static float lcg_float(void) {
    lcg_state = lcg_state * 6364136223846793005ull + 1442695040888963407ull;
    return (float)(lcg_state >> 40) / 16777216.0f * 20.0f - 10.0f;
}

/* ---- 1. greedy ---- */
static void test_greedy(void) {
    float *x = malloc(VOCAB_BIG * sizeof *x), *y = malloc(VOCAB_BIG * sizeof *y);
    nn_sampler_params_t p = {0};
    nn_sampler_t *s = nn_sampler_new(&p, VOCAB_BIG);
    int bad = 0;
    for (int t = 0; t < 100; t++) {
        for (int64_t i = 0; i < VOCAB_BIG; i++) x[i] = lcg_float();
        if (t % 3 == 0) x[t * 977 % VOCAB_BIG] = x[(t * 977 + 50000) % VOCAB_BIG];
        memcpy(y, x, VOCAB_BIG * sizeof *x);
        int32_t a = nn_sample(s, y, VOCAB_BIG, NULL, 0), b = nn_argmax(x, VOCAB_BIG);
        int64_t r = nn_ref_argmax(x, VOCAB_BIG);
        if (a != r || b != r) bad++;
    }
    CHECK(bad == 0, "greedy: nn_sample(temp 0) and nn_argmax equal nn_ref_argmax on 100 random vectors (%d bad)", bad);

    for (int64_t i = 0; i < VOCAB_BIG; i++) x[i] = lcg_float();
    x[17] = 100.0f;
    x[151000] = 100.0f;
    memcpy(y, x, VOCAB_BIG * sizeof *x);
    int32_t a = nn_sample(s, y, VOCAB_BIG, NULL, 0);
    CHECK(a == 17 && nn_argmax(x, VOCAB_BIG) == 17 && nn_ref_argmax(x, VOCAB_BIG) == 17,
          "greedy: exact tie at 17 and 151000 returns 17 (got %d)", a);

    for (int64_t n = 1; n < 40; n++) {
        for (int64_t i = 0; i < n; i++) x[i] = (float)(i % 7);
        if (nn_argmax(x, n) != nn_ref_argmax(x, n)) bad++;
    }
    CHECK(bad == 0, "greedy: small vocab sizes 1..39 with ties match the reference");
    nn_sampler_free(s);
    free(x);
    free(y);
}

/* ---- 3. fixtures: fast path vs Python, fast(libm expf) vs nn_ref_sample ---- */
static int run_fixture(
    const fixture_t *f, const float *l, const int32_t *expect, int32_t *recent0, int *py_match, int *ref_match) {
    long vocab = f->vocab;
    float *buf = malloc((size_t)vocab * sizeof *buf);
    size_t rcap = (size_t)f->n_recent + (size_t)f->n_draws;
    int32_t *rec_a = malloc(rcap * sizeof *rec_a), *rec_b = malloc(rcap * sizeof *rec_b);
    memcpy(rec_a, recent0, (size_t)f->n_recent * sizeof *rec_a);
    memcpy(rec_b, recent0, (size_t)f->n_recent * sizeof *rec_b);
    size_t na = (size_t)f->n_recent, nb = na;

    nn_sampler_t *fast = nn_sampler_new(&f->p, vocab);
    nn_sampler_params_t pe = f->p;
    pe.exact_exp = 1;
    nn_sampler_t *exact = nn_sampler_new(&pe, vocab);
    uint64_t ref_rng[4];
    nn_rng_seed(ref_rng, f->p.seed);

    int pm = 0, rm = 0, first_py = -1, first_ref = -1;
    for (int d = 0; d < f->n_draws; d++) {
        memcpy(buf, l, (size_t)vocab * sizeof *buf);
        int32_t a = nn_sample(fast, buf, vocab, rec_a, na);
        if (a == expect[d]) pm++;
        else if (first_py < 0) first_py = d;
        if (f->p.penalty_last_n > 0) rec_a[na++] = a;

        memcpy(buf, l, (size_t)vocab * sizeof *buf);
        int32_t b = nn_sample(exact, buf, vocab, rec_b, nb);
        int32_t r = nn_ref_sample(l, vocab, &pe, ref_rng, rec_b, nb);
        if (b == r) rm++;
        else if (first_ref < 0) first_ref = d;
        if (f->p.penalty_last_n > 0) rec_b[nb++] = b;
    }
    *py_match = pm;
    *ref_match = rm;
    nn_sampler_free(fast);
    nn_sampler_free(exact);
    free(buf);
    free(rec_a);
    free(rec_b);
    return first_py >= 0 ? first_py : first_ref;
}

static void test_fixtures(const fixture_t *fx, int nfx, const float **logits, int32_t *spec_first) {
    for (int i = 0; i < nfx; i++) {
        const fixture_t *f = &fx[i];
        char path[256];
        size_t len;
        snprintf(path, sizeof path, FIXDIR "/%s.ids.i32", f->name);
        int32_t *expect = slurp(path, &len);
        if (!expect || len != (size_t)f->n_draws * 4) {
            CHECK(0, "%s: expected ids missing", f->name);
            free(expect);
            continue;
        }
        int32_t *recent0 = NULL;
        if (f->n_recent > 0) {
            snprintf(path, sizeof path, FIXDIR "/%s.recent.i32", f->name);
            recent0 = slurp(path, &len);
            if (!recent0 || len != (size_t)f->n_recent * 4) {
                CHECK(0, "%s: recent window missing", f->name);
                free(expect);
                free(recent0);
                continue;
            }
        }
        if (strcmp(f->name, "real_spec") == 0) *spec_first = expect[0];
        int pm, rm;
        double t0 = now_us();
        int first_bad = run_fixture(f, logits[i], expect, recent0, &pm, &rm);
        double dt = (now_us() - t0) / 1e6;
        char note[64] = "";
        if (first_bad >= 0) snprintf(note, sizeof note, ", first mismatch at draw %d", first_bad);
        CHECK(pm == f->n_draws && rm == f->n_draws,
              "%-12s vocab %6ld: fast vs python %d/%d, fast(libm) vs ref %d/%d%s  (%.1fs)", f->name, f->vocab, pm,
              f->n_draws, rm, f->n_draws, note, dt);
        free(expect);
        free(recent0);
    }
}

/* ---- 2. determinism ---- */
static void test_determinism(const float *real, int32_t spec_first) {
    nn_sampler_params_t p = {.temp = 0.8f, .top_k = 40, .top_p = 0.95f, .seed = 42};
    float *buf = malloc(VOCAB_BIG * sizeof *buf);
    nn_sampler_t *a = nn_sampler_new(&p, VOCAB_BIG), *b = nn_sampler_new(&p, VOCAB_BIG);
    memcpy(buf, real, VOCAB_BIG * sizeof *buf);
    int32_t ia = nn_sample(a, buf, VOCAB_BIG, NULL, 0);
    memcpy(buf, real, VOCAB_BIG * sizeof *buf);
    int32_t ib = nn_sample(b, buf, VOCAB_BIG, NULL, 0);
    CHECK(ia == ib, "determinism: seed 42 / temp 0.8 / top_k 40 / top_p 0.95 twice → %d, %d", ia, ib);
    CHECK(ia == spec_first, "determinism: equals the Python fixture id %d", spec_first);
    nn_sampler_reset(a, 42);
    memcpy(buf, real, VOCAB_BIG * sizeof *buf);
    int32_t ic = nn_sample(a, buf, VOCAB_BIG, NULL, 0);
    CHECK(ic == ia, "determinism: nn_sampler_reset replays the stream");
    nn_sampler_free(a);
    nn_sampler_free(b);
    free(buf);
}

/* ---- 4. penalties ---- */
static int32_t greedy_pen(
    const float *l, int64_t n, float rep, float freq, float pres, const int32_t *recent, size_t nr, int32_t *ref_out) {
    nn_sampler_params_t p = {.rep_penalty = rep, .freq_penalty = freq, .presence_penalty = pres, .penalty_last_n = 64};
    nn_sampler_t *s = nn_sampler_new(&p, n);
    float *buf = malloc((size_t)n * sizeof *buf);
    memcpy(buf, l, (size_t)n * sizeof *buf);
    int32_t id = nn_sample(s, buf, n, recent, nr);
    uint64_t st[4] = {0};
    *ref_out = nn_ref_sample(l, n, &p, st, recent, nr);
    nn_sampler_free(s);
    free(buf);
    return id;
}

static void test_penalties(void) {
    float l[8] = {5.0f, 4.9f, 1.0f, 0.5f, -1.0f, -1.2f, -3.0f, -4.0f};
    int32_t r;
    int32_t rec3[3] = {0, 0, 0}, rec1[1] = {0}, rec4[1] = {4};
    CHECK(greedy_pen(l, 8, 1.0f, 0.0f, 0.0f, rec3, 3, &r) == 0 && r == 0, "penalties: all off keeps argmax 0");
    CHECK(greedy_pen(l, 8, 1.5f, 0.0f, 0.0f, rec1, 1, &r) == 1 && r == 1,
          "penalties: repetition 1.5 on id 0 (5/1.5 < 4.9) → 1");
    CHECK(greedy_pen(l, 8, 1.0f, 0.1f, 0.0f, rec3, 3, &r) == 1 && r == 1,
          "penalties: frequency 0.1 x 3 (5 - 0.3 < 4.9) → 1");
    CHECK(greedy_pen(l, 8, 1.0f, 0.0f, 0.2f, rec3, 3, &r) == 1 && r == 1,
          "penalties: presence 0.2 (5 - 0.2 < 4.9) → 1");
    CHECK(greedy_pen(l, 8, 1.0f, 0.02f, 0.0f, rec3, 3, &r) == 0 && r == 0,
          "penalties: frequency 0.02 x 3 (5 - 0.06 > 4.9) keeps 0");
    float neg[3] = {-1.0f, -1.2f, -5.0f};
    CHECK(greedy_pen(neg, 3, 1.5f, 0.0f, 0.0f, rec1, 1, &r) == 1 && r == 1,
          "penalties: negative logit multiplied (-1 x 1.5 < -1.2) → 1");
    int32_t far[70];
    for (int i = 0; i < 70; i++) far[i] = 0;
    far[0] = 1;
    far[1] = 1;
    far[2] = 1;
    far[3] = 1;
    far[4] = 1;
    far[5] = 1;
    CHECK(greedy_pen(l, 8, 1.0f, 0.0f, 10.0f, far, 70, &r) == 1 && r == 1,
          "penalties: ids outside the last-64 window are not penalized");
    CHECK(greedy_pen(l, 8, 1.0f, 0.0f, 10.0f, rec4, 1, &r) == 0 && r == 0,
          "penalties: id 4 penalized, argmax unaffected");
}

/* ---- 5. edge cases ---- */
static void test_edges(void) {
    const int64_t n = 1000;
    float *l = malloc((size_t)n * sizeof *l), *buf = malloc((size_t)n * sizeof *buf);
    for (int64_t i = 0; i < n; i++) l[i] = lcg_float() * 0.3f;
    l[123] = 9.0f;

    nn_sampler_params_t p = {.temp = 1.0f, .top_k = 5000, .top_p = 1.0f, .seed = 77};
    nn_sampler_t *s = nn_sampler_new(&p, n);
    uint64_t st[4];
    nn_rng_seed(st, 77);
    int bad = 0;
    for (int d = 0; d < 300; d++) {
        memcpy(buf, l, (size_t)n * sizeof *buf);
        int32_t a = nn_sample(s, buf, n, NULL, 0), r = nn_ref_sample(l, n, &p, st, NULL, 0);
        if (a != r || a < 0 || a >= n) bad++;
    }
    CHECK(bad == 0, "edge: top_k > vocab with top_p 1 (both off) matches the reference over 300 draws (%d bad)", bad);
    nn_sampler_free(s);

    p.top_k = 0;
    p.top_p = 1.0f;
    p.min_p = 0.99f;
    s = nn_sampler_new(&p, n);
    bad = 0;
    for (int d = 0; d < 300; d++) {
        memcpy(buf, l, (size_t)n * sizeof *buf);
        if (nn_sample(s, buf, n, NULL, 0) != 123) bad++;
    }
    CHECK(bad == 0, "edge: min_p 0.99 leaves only the max (%d draws off 123)", bad);
    nn_sampler_free(s);

    p.min_p = 0.0f;
    p.top_p = 0.0f;
    s = nn_sampler_new(&p, n);
    memcpy(buf, l, (size_t)n * sizeof *buf);
    CHECK(nn_sample(s, buf, n, NULL, 0) == 123, "edge: top_p 0 keeps only the max");
    nn_sampler_free(s);

    const int64_t m = 100;
    for (int64_t i = 0; i < m; i++) l[i] = 1.5f;
    nn_sampler_params_t q = {.temp = 1.0f, .top_p = 1.0f, .seed = 5};
    s = nn_sampler_new(&q, m);
    int freq[100] = {0}, oob = 0;
    for (int d = 0; d < 10000; d++) {
        memcpy(buf, l, (size_t)m * sizeof *buf);
        int32_t a = nn_sample(s, buf, m, NULL, 0);
        if (a < 0 || a >= m) oob++;
        else freq[a]++;
    }
    int fmin = 1 << 30, fmax = 0;
    for (int i = 0; i < m; i++) {
        if (freq[i] < fmin) fmin = freq[i];
        if (freq[i] > fmax) fmax = freq[i];
    }
    CHECK(oob == 0 && fmin > 0 && fmax <= 3 * fmin,
          "edge: all-equal logits draw roughly uniformly (min %d, max %d of 10000 over 100 ids)", fmin, fmax);
    nn_sampler_free(s);

    q.top_k = 3;
    q.top_p = 0.99f;
    s = nn_sampler_new(&q, m);
    bad = 0;
    for (int d = 0; d < 300; d++) {
        memcpy(buf, l, (size_t)m * sizeof *buf);
        int32_t a = nn_sample(s, buf, m, NULL, 0);
        if (a < 0 || a > 2) bad++;
    }
    CHECK(bad == 0, "edge: all-equal logits with top_k 3 keep ids 0..2 (%d bad)", bad);
    nn_sampler_free(s);

    nn_sampler_params_t g = {.temp = 0.7f, .top_k = 40, .top_p = 0.9f, .seed = 1};
    s = nn_sampler_new(&g, 10);
    for (int i = 0; i < 10; i++) buf[i] = (float)i;
    CHECK(nn_sample(s, buf, 20, NULL, 0) == -1, "edge: vocab beyond capacity is refused");
    CHECK(nn_sample(s, buf, 1, NULL, 0) == 0, "edge: vocab 1 returns 0");
    nn_sampler_free(s);
    free(l);
    free(buf);
}

/* ---- 6. bench ---- */
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static int bench_one(const char *label, const nn_sampler_params_t *p, const float *real, double budget) {
    const int n = 1000;
    float *buf = malloc(VOCAB_BIG * sizeof *buf);
    double *t = malloc((size_t)n * sizeof *t);
    nn_sampler_t *s = nn_sampler_new(p, VOCAB_BIG);
    int32_t last = -1;
    for (int d = -50; d < n; d++) {
        memcpy(buf, real, VOCAB_BIG * sizeof *buf);
        double t0 = now_us();
        last = nn_sample(s, buf, VOCAB_BIG, NULL, 0);
        double dt = now_us() - t0;
        if (d >= 0) t[d] = dt;
    }
    qsort(t, (size_t)n, sizeof *t, cmp_double);
    double med = t[n / 2];
    int ok = med <= budget;
    printf("%s - bench %-38s median %7.1f us  p90 %7.1f us  budget %5.0f us  (last id %d)\n", ok ? "ok  " : "FAIL",
           label, med, t[n * 9 / 10], budget, last);
    nn_sampler_free(s);
    free(buf);
    free(t);
    return ok ? 0 : 1;
}

static int bench(const float *real) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    int fail = 0;
    nn_sampler_params_t g = {.temp = 0.0f, .top_p = 1.0f, .seed = 42};
    fail += bench_one("greedy", &g, real, 30.0);
    nn_sampler_params_t k = {.temp = 0.8f, .top_k = 40, .top_p = 0.95f, .seed = 42};
    fail += bench_one("temp 0.8, top_k 40, top_p 0.95", &k, real, 150.0);
    nn_sampler_params_t nk = {.temp = 0.8f, .top_k = 0, .top_p = 0.95f, .seed = 42};
    fail += bench_one("temp 0.8, top_k 0, top_p 0.95", &nk, real, 250.0);
    return fail;
}

int main(int argc, char **argv) {
    if (ensure_fixtures() != 0) {
        printf("FAIL - could not generate sampler fixtures\n");
        return 1;
    }
    fixture_t *fx;
    int nfx = read_index(&fx);
    if (nfx <= 0) {
        printf("FAIL - no fixture index\n");
        return 1;
    }
    const float **logits = calloc((size_t)nfx, sizeof *logits);
    const float *real = NULL;
    for (int i = 0; i < nfx; i++) {
        for (int j = 0; j < i; j++)
            if (strcmp(fx[j].logits, fx[i].logits) == 0) {
                logits[i] = logits[j];
                break;
            }
        if (!logits[i]) logits[i] = load_logits(fx[i].logits, fx[i].vocab);
        if (!logits[i]) {
            printf("FAIL - logits %s\n", fx[i].logits);
            return 1;
        }
        if (strcmp(fx[i].logits, "real") == 0) real = logits[i];
    }
    if (!real) {
        printf("FAIL - no 'real' logits set\n");
        return 1;
    }

    if (argc > 1 && strcmp(argv[1], "--bench") == 0) return bench(real);

    test_greedy();
    int32_t spec_first = -1;
    test_fixtures(fx, nfx, logits, &spec_first);
    test_determinism(real, spec_first);
    test_penalties();
    test_edges();

    printf(g_fail ? "FAILED %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
