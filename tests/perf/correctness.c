/* tests/perf/correctness.c - THE perf correctness gate (Phase 0).
 *
 * Pins the engine's OUTPUTS before any optimization: a reference run is
 * captured once (mode "capture"), and every later change must reproduce it
 * (mode "check"):
 *   1. greedy decode token IDs must match EXACTLY (argmax has no tolerance);
 *   2. full logits at probe steps must stay within numeric thresholds:
 *      max |dlogit| <= NN_GATE_MAXABS (default 5e-2) and
 *      KL(ref || cur) <= NN_GATE_KL (default 1e-4), computed in double.
 * Thresholds are justified in tests/perf/correctness.md (measured drift
 * between the engine's own legitimate backends is the yardstick).
 *
 * Case kinds:
 *   decode  - P prompt tokens stepwise, N greedy steps (single stream).
 *             Covers short and long-context (P=1800) decode.
 *   prefill - one GEMM-batched prefill of T tokens (the batch>1 axis of
 *             this engine today); pins probe ROWS of logits_batch plus an
 *             FNV over all per-row argmaxes.
 * Prompts are fixed deterministic ids (LCG seed 0xC0FFEE mod vocab):
 * correctness pinning needs fixed inputs, not realistic text; ids exercise
 * the same kernels as any text. Greedy decode has no sampling seed.
 *
 * Path selection (NN_TILED / NN_Q8 / threads / resident vs streamed) is the
 * RUNNER's job (correctness.sh): one reference directory per named case.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <errno.h>
#include "model.h"

static double env_thresh(const char *name, double dflt) {
    const char *s = getenv(name);
    return s ? atof(s) : dflt;
}

static uint32_t lcg(uint32_t *s) { *s = *s * 1664525u + 1013904223u; return *s; }

static int write_file(const char *path, const void *buf, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "gate: cannot write %s\n", path); return -1; }
    if (n && fwrite(buf, 1, n, f) != n) { fclose(f); return -1; }
    fclose(f);
    return 0;
}

static void *read_file(const char *path, size_t *n_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0) { fclose(f); return NULL; }
    void *buf = malloc(n ? (size_t)n : 1);
    if (!buf) { fclose(f); return NULL; }
    if (n && fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *n_out = (size_t)n;
    return buf;
}

/* max |a-b| and KL(softmax(a) || softmax(b)) over a full logits row,
 * both in double (KL is the distribution-shift metric; max-abs the raw
 * numeric one). */
static void logit_metrics(const float *ref, const float *cur, int n,
                          double *maxabs, double *kl) {
    double ma = 0.0;
    double mra = -1e300, mrb = -1e300;
    for (int i = 0; i < n; i++) {
        const double d = fabs((double)ref[i] - (double)cur[i]);
        if (d > ma) ma = d;
        if ((double)ref[i] > mra) mra = (double)ref[i];
        if ((double)cur[i] > mrb) mrb = (double)cur[i];
    }
    double za = 0.0, zb = 0.0;
    for (int i = 0; i < n; i++) {
        za += exp((double)ref[i] - mra);
        zb += exp((double)cur[i] - mrb);
    }
    const double lza = log(za) + mra, lzb = log(zb) + mrb;
    double k = 0.0;
    for (int i = 0; i < n; i++) {
        const double pa = exp((double)ref[i] - lza);
        /* KL = sum pa * (log pa - log pb); log pb = cur[i] - lzb */
        k += pa * (((double)ref[i] - lza) - ((double)cur[i] - lzb));
    }
    *maxabs = ma;
    *kl = k < 0 ? 0.0 : k;   /* clamp -0.0-class rounding */
}

typedef struct {
    int n_probes;
    int probes[16];
} probe_list_t;

static int parse_probes(const char *s, probe_list_t *pl) {
    pl->n_probes = 0;
    char tmp[256];
    snprintf(tmp, sizeof tmp, "%s", s);
    char *tok = strtok(tmp, ",");
    while (tok && pl->n_probes < 16) {
        pl->probes[pl->n_probes++] = atoi(tok);
        tok = strtok(NULL, ",");
    }
    return pl->n_probes > 0 ? 0 : -1;
}

static int probe_index(const probe_list_t *pl, int step) {
    for (int i = 0; i < pl->n_probes; i++)
        if (pl->probes[i] == step) return i;
    return -1;
}

/* one PASS/FAIL record; returns 0 pass, 1 fail */
static int check_logits(const char *refdir, const char *tag, int step,
                        const float *cur, int vocab,
                        double th_maxabs, double th_kl, int *any_metric) {
    char path[4096];
    snprintf(path, sizeof path, "%s/logits_%s_%d.bin", refdir, tag, step);
    size_t n = 0;
    float *ref = read_file(path, &n);
    if (!ref || n != (size_t)vocab * sizeof(float)) {
        fprintf(stderr, "FAIL  probe %s@%d: reference missing/short (%s)\n",
                tag, step, path);
        free(ref);
        return 1;
    }
    double ma, kl;
    logit_metrics(ref, cur, vocab, &ma, &kl);
    const int ok = ma <= th_maxabs && kl <= th_kl;
    printf("  probe %s@%-4d max_abs=%.3e KL=%.3e  %s\n",
           tag, step, ma, kl, ok ? "ok" : "OVER THRESHOLD");
    free(ref);
    *any_metric = 1;
    return ok ? 0 : 1;
}

static int save_logits(const char *refdir, const char *tag, int step,
                       const float *cur, int vocab) {
    char path[4096];
    snprintf(path, sizeof path, "%s/logits_%s_%d.bin", refdir, tag, step);
    return write_file(path, cur, (size_t)vocab * sizeof(float));
}

int main(int argc, char **argv) {
    if (argc < 6 ||
        (strcmp(argv[4], "decode") == 0 && argc < 8) ||
        (strcmp(argv[4], "prefill") == 0 && argc < 7)) {
        fprintf(stderr,
            "usage: %s <capture|check> <model_dir> <ref_dir> decode  <P> <N> <probes> [stream]\n"
            "       %s <capture|check> <model_dir> <ref_dir> prefill <T> <rows>\n"
            "       %s <capture|check> <model_dir> <ref_dir> xprefill <P>\n",
            argv[0], argv[0], argv[0]);
        return 2;
    }
    const char *mode = argv[1], *mdir = argv[2], *refdir = argv[3];
    const char *kind = argv[4];
    const int capture = strcmp(mode, "capture") == 0;
    const int streamed = argc > 8 && strcmp(argv[8], "stream") == 0;
    const double th_maxabs = env_thresh("NN_GATE_MAXABS", 5e-2);
    const double th_kl = env_thresh("NN_GATE_KL", 1e-4);

    char spath[4096], cpath[4096];
    snprintf(spath, sizeof spath, "%s/oracle.safetensors", mdir);
    snprintf(cpath, sizeof cpath, "%s/oracle_cfg.json", mdir);
    if (capture) {
        /* create parents too (mkdir is not recursive) */
        char tmp[4096];
        snprintf(tmp, sizeof tmp, "%s", refdir);
        for (char *p = tmp + 1; *p; p++)
            if (*p == '/') { *p = 0; mkdir(tmp, 0755); *p = '/'; }
        mkdir(tmp, 0755);   /* EEXIST fine */
    }

    char err[512]; err[0] = 0;
    oracle_t m;
    int fails = 0, any_metric = 0;

    /* C0 KL-trail hook: NN_GATE_PROMPT_IDS=<file> replaces the LCG prompt
     * with whitespace-separated ids (natural-prompt trails for kl_trail.py;
     * llama-tokenize --ids writes exactly this format). Default and pinned
     * cases never set it - their prompts are byte-identical to before. */
    int32_t *prompt_override = NULL;
    int n_prompt_override = 0;
    {
        const char *pf = getenv("NN_GATE_PROMPT_IDS");
        if (pf && pf[0]) {
            FILE *f = fopen(pf, "r");
            if (!f) { fprintf(stderr, "gate: cannot open NN_GATE_PROMPT_IDS file '%s'\n", pf); return 2; }
            const int cap = 4096;
            prompt_override = malloc((size_t)cap * sizeof(int32_t));
            if (!prompt_override) return 2;
            /* accept both whitespace-separated ids and the JSON-array
             * form llama-tokenize --ids writes: strtol skips every
             * non-numeric separator ([ ] , whitespace) */
            fseek(f, 0, SEEK_END);
            const long fsz = ftell(f);
            fseek(f, 0, SEEK_SET);
            char *buf = malloc((size_t)fsz + 1);
            if (!buf) return 2;
            const size_t rd = fread(buf, 1, (size_t)fsz, f);
            buf[rd] = 0;
            fclose(f);
            const char *p2 = buf;
            char *end;
            while (n_prompt_override < cap) {
                while (*p2 && (*p2 < '0' || *p2 > '9') && *p2 != '-') p2++;
                if (!*p2) break;
                const long v = strtol(p2, &end, 10);
                if (end == p2) break;
                prompt_override[n_prompt_override++] = (int32_t)v;
                p2 = end;
            }
            free(buf);
            if (n_prompt_override == 0) {
                fprintf(stderr, "gate: NN_GATE_PROMPT_IDS file '%s' has no ids\n", pf);
                return 2;
            }
        }
    }

    if (strcmp(kind, "decode") == 0) {
        const int P = atoi(argv[5]), N = atoi(argv[6]);
        probe_list_t pl;
        if (parse_probes(argv[7], &pl) != 0 || P < 1 || N < 1) return 2;
        int mctx = P + N + 8;
        if (mctx < 256) mctx = 256;
        if (mctx > 2048) mctx = 2048;
        const int rc = streamed
            ? oracle_load_streamed(&m, spath, cpath, mctx, err, sizeof err)
            : oracle_load(&m, spath, cpath, mctx, err, sizeof err);
        if (rc != 0) { fprintf(stderr, "gate: load failed: %s\n", err); return 2; }
        if (prompt_override && n_prompt_override != P) {
            fprintf(stderr, "gate: NN_GATE_PROMPT_IDS has %d ids, case expects P=%d\n",
                    n_prompt_override, P);
            return 2;
        }

        int32_t *ids = malloc((size_t)(P + N) * sizeof(int32_t));
        if (!ids) return 2;
        if (prompt_override) {
            memcpy(ids, prompt_override, (size_t)P * sizeof(int32_t));
        } else {
            uint32_t seed = 0xC0FFEEu;
            for (int i = 0; i < P; i++)
                ids[i] = (int32_t)((lcg(&seed) >> 8) % (uint32_t)m.vocab);
        }

        int pos = 0;
        for (int i = 0; i < P; i++) oracle_step(&m, ids[i], pos++);

        /* greedy decode N steps; probe logits BEFORE consuming argmax */
        int32_t *gen = malloc((size_t)N * sizeof(int32_t));
        for (int gi = 0; gi < N; gi++) {
            if (probe_index(&pl, gi) >= 0) {
                if (capture) {
                    if (save_logits(refdir, "s", gi, m.logits, m.vocab) != 0)
                        return 2;
                } else {
                    fails += check_logits(refdir, "s", gi, m.logits, m.vocab,
                                          th_maxabs, th_kl, &any_metric);
                }
            }
            const int32_t nxt = nn_argmax(m.logits, m.vocab);
            gen[gi] = nxt;
            oracle_step(&m, nxt, pos++);
        }

        char tpath[4096];
        snprintf(tpath, sizeof tpath, "%s/tokens.txt", refdir);
        if (capture) {
            FILE *f = fopen(tpath, "w");
            if (!f) return 2;
            for (int i = 0; i < N; i++) fprintf(f, "%d\n", gen[i]);
            fclose(f);
            printf("captured %d tokens + %d probes -> %s\n",
                   N, pl.n_probes, refdir);
        } else {
            FILE *f = fopen(tpath, "r");
            if (!f) { fprintf(stderr, "FAIL  tokens ref missing %s\n", tpath); return 1; }
            int mismatch = -1, i = 0, want;
            while (i < N && fscanf(f, "%d", &want) == 1) {
                if (gen[i] != want && mismatch < 0) mismatch = i;
                i++;
            }
            fclose(f);
            if (i != N) { printf("  tokens: ref has %d, ran %d -> FAIL\n", i, N); fails++; }
            else if (mismatch >= 0) {
                printf("  tokens: FIRST MISMATCH at step %d -> FAIL (exact match required)\n", mismatch);
                fails++;
            } else {
                printf("  tokens: %d/%d exact\n", N, N);
            }
        }
        free(ids); free(gen);
        oracle_free(&m);
    } else if (strcmp(kind, "prefill") == 0) {
        const int T = atoi(argv[5]);
        probe_list_t pl;
        if (parse_probes(argv[6], &pl) != 0 || T < 1 || T > 512) return 2;
        if (oracle_load(&m, spath, cpath, 512, err, sizeof err) != 0) {
            fprintf(stderr, "gate: load failed: %s\n", err);
            return 2;
        }
        int32_t *ids = malloc((size_t)T * sizeof(int32_t));
        if (prompt_override) {
            if (n_prompt_override != T) {
                fprintf(stderr, "gate: NN_GATE_PROMPT_IDS has %d ids, case expects T=%d\n",
                        n_prompt_override, T);
                return 2;
            }
            memcpy(ids, prompt_override, (size_t)T * sizeof(int32_t));
        } else {
            uint32_t seed = 0xC0FFEEu;
            for (int i = 0; i < T; i++)
                ids[i] = (int32_t)((lcg(&seed) >> 8) % (uint32_t)m.vocab);
        }
        oracle_prefill_dense(&m, ids, (size_t)T, 0);
        if (!m.logits_batch) { fprintf(stderr, "gate: no batch path\n"); return 2; }

        /* fnv over all T per-row argmaxes (cheap, tight) + probe rows */
        unsigned long long fnv = 1469598103934665603ull;
        for (int t = 0; t < T; t++) {
            const float *row = m.logits_batch + (size_t)t * m.vocab;
            fnv = (fnv ^ (unsigned long long)(uint32_t)nn_argmax(row, m.vocab))
                  * 1099511628211ull;
        }
        char fpath[4096];
        snprintf(fpath, sizeof fpath, "%s/prefill_fnv.txt", refdir);
        if (capture) {
            FILE *f = fopen(fpath, "w");
            if (!f) return 2;
            fprintf(f, "%llx\n", fnv);
            fclose(f);
            for (int i = 0; i < pl.n_probes; i++)
                if (save_logits(refdir, "r", pl.probes[i],
                                m.logits_batch + (size_t)pl.probes[i] * m.vocab,
                                m.vocab) != 0) return 2;
            printf("captured prefill T=%d fnv=%llx + %d row probes -> %s\n",
                   T, fnv, pl.n_probes, refdir);
        } else {
            FILE *f = fopen(fpath, "r");
            unsigned long long want = 0;
            if (!f || fscanf(f, "%llx", &want) != 1) {
                fprintf(stderr, "FAIL  prefill fnv ref missing\n");
                return 1;
            }
            fclose(f);
            if (want != fnv) {
                printf("  prefill argmax fnv: %llx != ref %llx -> FAIL\n", fnv, want);
                fails++;
            } else {
                printf("  prefill argmax fnv: %llx exact (%d rows)\n", fnv, T);
            }
            for (int i = 0; i < pl.n_probes; i++)
                fails += check_logits(refdir, "r", pl.probes[i],
                                      m.logits_batch + (size_t)pl.probes[i] * m.vocab,
                                      m.vocab, th_maxabs, th_kl, &any_metric);
        }
        free(ids);
        oracle_free(&m);
    } else if (strcmp(kind, "xprefill") == 0) {
        /* CROSS-PATH INVARIANT (added after defect D3): the GEMM batch
         * prefill must produce the same last-position logits as stepwise
         * decode of the same ids, within GEMM-vs-gemv accumulation
         * tolerance. This is a self-check (no pinned reference): D3 (GQA
         * prefill read K at the q-head offset) survived per-path pinning
         * because BOTH paths were self-consistent - only their mutual
         * agreement exposes it. */
        const int P = atoi(argv[5]);
        const double th_x = env_thresh("NN_GATE_XABS", 2e-2);
        if (P < 2 || P > 512) return 2;
        if (oracle_load(&m, spath, cpath, 512, err, sizeof err) != 0) {
            fprintf(stderr, "gate: load failed: %s\n", err);
            return 2;
        }
        int32_t *ids = malloc((size_t)P * sizeof(int32_t));
        uint32_t seed = 0xC0FFEEu;
        for (int i = 0; i < P; i++)
            ids[i] = (int32_t)((lcg(&seed) >> 8) % (uint32_t)m.vocab);
        for (int i = 0; i < P; i++) oracle_step(&m, ids[i], i);
        float *stepw = malloc((size_t)m.vocab * sizeof(float));
        memcpy(stepw, m.logits, (size_t)m.vocab * sizeof(float));
        oracle_reset(&m);
        oracle_prefill_dense(&m, ids, (size_t)P, 0);
        if (!m.logits_batch) { fprintf(stderr, "gate: no batch path\n"); return 2; }
        double ma, kl;
        logit_metrics(stepw, m.logits_batch + (size_t)(P - 1) * m.vocab,
                      m.vocab, &ma, &kl);
        const int ok = ma <= th_x;
        printf("  xprefill P=%d: |batch - stepwise| max_abs=%.3e KL=%.3e  %s\n",
               P, ma, kl, ok ? "ok" : "OVER THRESHOLD");
        if (!ok) fails++;
        /* iteration 48a: CHUNKED prefill (two chunks, the second at
         * start_pos = P/2) must agree with stepwise too - this is the path
         * every prompt longer than one chunk takes, and the one the flash /
         * pooled attention now serve for start_pos > 0. */
        {
            const int P1 = P / 2, P2 = P - P1;
            oracle_reset(&m);
            oracle_prefill_dense(&m, ids, (size_t)P1, 0);
            oracle_prefill_dense(&m, ids + P1, (size_t)P2, P1);
            double ma2, kl2;
            logit_metrics(stepw, m.logits_batch + (size_t)(P2 - 1) * m.vocab,
                          m.vocab, &ma2, &kl2);
            const int ok2 = ma2 <= th_x;
            printf("  xprefill P=%d chunked %d+%d: |chunked - stepwise| max_abs=%.3e KL=%.3e  %s\n",
                   P, P1, P2, ma2, kl2, ok2 ? "ok" : "OVER THRESHOLD");
            if (!ok2) fails++;
        }
        free(ids); free(stepw);
        oracle_free(&m);
        if (capture) { printf("(xprefill is a self-check; nothing captured)\n"); }
    } else {
        fprintf(stderr, "gate: unknown kind '%s'\n", kind);
        return 2;
    }

    if (!capture) {
        printf("%s\n", fails ? "GATE FAIL" : "GATE PASS");
        return fails ? 1 : 0;
    }
    return 0;
}
