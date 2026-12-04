#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include "cli.h"
#include "evict.h"
#include "model/budget.h"

#define MAX_REPS 50
#define MAX_LIST 8
#define MAX_TEXTS 8
#define MAX_MEM 8
#define MEM_LEN 32

/* observed expert reads above this rate were served from memory, not the SSD */
#define SSD_TOO_FAST 6000.0

static double median(double *v, int n) {
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && v[j - 1] > v[j]; j--) {
            const double t = v[j];
            v[j] = v[j - 1];
            v[j - 1] = t;
        }
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* deterministic built-in prose + C code fixture so default bench exercises realistic MoE routing */
static const char BUILTIN_BENCH_TEXT[] =
    "When on board H.M.S. Beagle, as naturalist, I was much struck with certain facts in the distribution "
    "of the inhabitants of South America, and in the geological relations of the present to the past "
    "inhabitants of that continent. These facts seemed to me to throw some light on the origin of species, "
    "that mystery of mysteries, as it has been called by one of our greatest philosophers. On my return home, "
    "it occurred to me, in 1837, that something might perhaps be made out on this question by patiently "
    "accumulating and reflecting on all sorts of facts which could possibly have any bearing on it.\n\n"
    "static int binary_search(const int *a, int n, int target) {\n"
    "    int lo = 0, hi = n;\n"
    "    while (lo < hi) {\n"
    "        int mid = lo + (hi - lo) / 2;\n"
    "        if (a[mid] < target) lo = mid + 1;\n"
    "        else hi = mid;\n"
    "    }\n"
    "    return lo < n && a[lo] == target ? lo : -1;\n"
    "}\n\n"
    "A mixture-of-experts transformer replaces each dense feed-forward block with a learned router and a set "
    "of parallel expert networks. For every token, the router scores all experts and selects only the top few "
    "to execute, multiplying total parameter capacity without scaling per-token floating-point work. On "
    "unified-memory Apple Silicon, decode throughput is bounded by the weight bytes read per token rather "
    "than compute, while multi-token prefill chunks amortize each weight read across the full batch.\n";

/* deterministic ids from the ordinary-text range of the vocabulary; seed picks the sequence */
static void synth_ids(int32_t *ids, int n, int64_t vocab, uint64_t seed) {
    uint64_t x = 0x243F6A8885A308D3ull + seed * 0x9E3779B97F4A7C15ull;
    const uint64_t span = (uint64_t)(vocab > 60000 ? 50000 : vocab / 2);
    for (int i = 0; i < n; i++) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        ids[i] = (int32_t)((uint64_t)(vocab > 60000 ? 1000 : 0) + (x >> 33) % span);
    }
}

static void sysctl_str(const char *name, char *out, size_t n) {
    size_t len = n;
    if (sysctlbyname(name, out, &len, NULL, 0) != 0) snprintf(out, n, "unknown");
}

/* "AC Power" or "Battery Power" from pmset's first line */
static void power_source(char *out, size_t n) {
    snprintf(out, n, "unknown");
    FILE *p = popen("pmset -g batt 2>/dev/null", "r");
    if (!p) return;
    char line[256];
    if (fgets(line, sizeof line, p)) {
        char *a = strchr(line, '\''), *b = a ? strchr(a + 1, '\'') : NULL;
        if (b) snprintf(out, n, "%.*s", (int)(b - a - 1), a + 1);
    }
    pclose(p);
}

static void usage(void) {
    fprintf(stderr,
            "usage: nomnom bench (--model <model> | <checkpoint-dir>) [--prompt-tokens N (512)] [--decode N (128)]\n"
            "                    [--reps R (3, at most %d)] [--memory SETTING[,SETTING...] (full)]\n"
            "                    [--precision official|compact] [--synthetic] [--json]\n"
            "                    [--streams N,N,...] [--text FILE]...\n"
            "model: inkling-2-mini, an org/repo id, or a checkpoint directory.\n"
            "--memory measures once per setting in order: auto, full, balanced, lite, or an expert-cache GB. It "
            "opens\nthe model, measures it and closes it per setting; before every setting but full the "
            "checkpoint's pages\nare dropped from the page cache, so a cache-mode row's expert reads are SSD "
            "reads.\n"
            "Prefill and TTFT run an N-token prompt in an empty context; decode generates from a one-token "
            "prompt. One warm-up rep, then the median of R reps; prompts use a built-in prose/code fixture "
            "(or --text FILE, or --synthetic for uniform random ids).\n"
            "--streams runs each N (1..%d) concurrent greedy streams instead: N prompts of --prompt-tokens "
            "(32 by default here) prefilled one after another, then --decode batched steps (nn_step_batch) of "
            "all N. Prompts come from --text files (stream i reads file i mod count), the built-in fixture, "
            "or --synthetic.\n",
            MAX_REPS, NN_BATCH_MAX);
}

/* "1,2,4" into v, each in [1, NN_BATCH_MAX]; 0, or -1 after printing why not */
static int parse_list(const char *opt, const char *s, int *v, int *n) {
    *n = 0;
    for (const char *p = s; *p;) {
        char *end;
        const long x = strtol(p, &end, 10);
        if (end == p || x < 1 || x > NN_BATCH_MAX || *n == MAX_LIST || (*end && *end != ',')) {
            fprintf(stderr, "%s expects up to %d comma-separated counts in [1, %d], got '%s'\n", opt, MAX_LIST,
                    NN_BATCH_MAX, s);
            return -1;
        }
        v[(*n)++] = (int)x;
        p = *end ? end + 1 : end;
    }
    return *n ? 0 : -1;
}

/* "full,8,lite" into v, each a setting nn_model_open accepts; 0, or -1 after printing why not */
static int parse_mem(const char *s, char v[MAX_MEM][MEM_LEN], int *n) {
    *n = 0;
    for (const char *p = s;;) {
        const char *comma = strchr(p, ',');
        const size_t len = comma ? (size_t)(comma - p) : strlen(p);
        nn_budget_req_t req;
        if (!len || len >= MEM_LEN || *n == MAX_MEM) {
            fprintf(stderr,
                    "--memory expects up to %d comma-separated settings (auto, full, balanced, lite, or an "
                    "expert-cache GB), got '%s'\n",
                    MAX_MEM, s);
            return -1;
        }
        memcpy(v[*n], p, len);
        v[*n][len] = 0;
        if (nn_budget_parse(v[*n], &req) != 0) {
            fprintf(stderr, "--memory: '%s' is not auto, full, balanced, lite, or a positive number of GB\n", v[*n]);
            return -1;
        }
        (*n)++;
        if (!comma) break;
        p = comma + 1;
    }
    return 0;
}

/* one measured setting: the plan it opened with and its decode-run cache traffic */
typedef struct {
    const char *setting;
    char tier[16];
    char precision[16];
    double pool_gb, resident; /* resident is -1 when the setting was not evicted */
    double pp, tg, ttft, load_ms;
    double miss_per_token, ssd_mbps; /* -1 when the plan keeps every expert resident */
    int cache_reads;
} row_t;

typedef struct {
    double agg, stream, ttft_mean, ttft_max, step_ms;
    int64_t misses, gen_tokens, read_bytes;
    double read_ms;
} streams_rep_t;

typedef struct {
    streams_rep_t rep[MAX_LIST];
} streams_res_t;

/* N streams of pp prompt tokens each: prefilled in turn, then tg batched greedy steps of all of them */
static int streams_rep(nn_model_t *m, nn_ctx_t **c, int32_t *const *prompts, int N, int pp, int tg, streams_rep_t *r) {
    int32_t tok[NN_BATCH_MAX], next[NN_BATCH_MAX];
    double ttft_sum = 0, ttft_max = 0;
    for (int i = 0; i < N; i++) nn_ctx_reset(c[i]);
    const double t0 = now_s();
    for (int i = 0; i < N; i++) {
        if (nn_prefill(c[i], prompts[i], (size_t)pp, 0) != NN_OK) return -1;
        tok[i] = nn_argmax(nn_logits(c[i]), nn_model_vocab(m));
        const double t = now_s() - t0;
        ttft_sum += t;
        ttft_max = t > ttft_max ? t : ttft_max;
    }
    const nn_stats_t *s0 = nn_stats(c[0]);
    const int64_t miss0 = s0->xcache_misses, bytes0 = s0->xcache_read_bytes;
    const double ms0 = s0->xcache_read_ms;
    const double t1 = now_s();
    for (int s = 0; s < tg; s++) {
        if (nn_step_batch(m, c, tok, N, next) != NN_OK) return -1;
        memcpy(tok, next, (size_t)N * sizeof *tok);
    }
    const double dt = now_s() - t1;
    const nn_stats_t *s1 = nn_stats(c[0]);
    *r = (streams_rep_t){N * tg / dt,
                         tg / dt,
                         ttft_sum / N * 1e3,
                         ttft_max * 1e3,
                         dt / tg * 1e3,
                         s1->xcache_misses - miss0,
                         (int64_t)N * tg,
                         s1->xcache_read_bytes - bytes0,
                         s1->xcache_read_ms - ms0};
    return 0;
}

/* stream i's prompt: a window of text i mod nt, spread over the text, built-in fixture, or synthetic ids */
static int
stream_prompts(nn_model_t *m, const char *const *texts, int nt, int synthetic, int n, int pp, int32_t **out) {
    int32_t *tok[MAX_TEXTS] = {0};
    size_t ntok[MAX_TEXTS] = {0};
    int32_t *builtin = NULL;
    size_t n_builtin = 0;
    int rc = 0;
    for (int f = 0; f < nt && !rc; f++) {
        size_t len = 0;
        char *buf = cli_read_file(texts[f], &len);
        if (!buf) fprintf(stderr, "bench: cannot read %s\n", texts[f]);
        else if (nn_tokenize(m, buf, len, &tok[f], &ntok[f]) != NN_OK) fprintf(stderr, "bench: %s\n", nn_last_error());
        else if (ntok[f] <= (size_t)pp) fprintf(stderr, "bench: %s has only %zu tokens\n", texts[f], ntok[f]);
        rc = !buf || !tok[f] || ntok[f] <= (size_t)pp;
        free(buf);
    }
    if (!rc && !nt && !synthetic) {
        const int trc = nn_tokenize(m, BUILTIN_BENCH_TEXT, strlen(BUILTIN_BENCH_TEXT), &builtin, &n_builtin);
        if (trc != NN_OK && trc != NN_E_UNSUPPORTED) {
            fprintf(stderr, "bench: %s\n", nn_last_error());
            rc = 1;
        } else if (trc == NN_E_UNSUPPORTED || !n_builtin) {
            free(builtin);
            builtin = NULL;
            synthetic = 1;
        }
    }
    for (int i = 0; i < n && !rc; i++) {
        if (!(out[i] = malloc((size_t)pp * sizeof *out[i]))) {
            rc = 1;
        } else if (synthetic) {
            synth_ids(out[i], pp, nn_model_vocab(m), (uint64_t)i);
        } else if (!nt) {
            const size_t off = (size_t)i * 37 % n_builtin;
            for (int k = 0; k < pp; k++) out[i][k] = builtin[(off + (size_t)k) % n_builtin];
        } else {
            const int f = i % nt, k = i / nt, per = (n + nt - 1) / nt;
            memcpy(out[i], tok[f] + (ntok[f] - (size_t)pp) * (size_t)k / (size_t)per, (size_t)pp * sizeof *out[i]);
        }
    }
    free(builtin);
    for (int f = 0; f < nt; f++) free(tok[f]);
    return rc;
}

/* the plan a measured model ran with, and the cache traffic of its measured decode reps */
static void row_plan(row_t *r, const nn_stats_t *st) {
    snprintf(r->tier, sizeof r->tier, "%s", st->xcache_tier ? st->xcache_tier : "unknown");
    snprintf(r->precision, sizeof r->precision, "%s", st->precision ? st->precision : "official");
    r->pool_gb = (double)st->xcache_bytes / 1e9;
    r->load_ms = st->load_ms;
}

static void row_rates(row_t *r, int cache, int64_t misses, int64_t tokens, int64_t bytes, double read_ms) {
    r->miss_per_token = r->ssd_mbps = -1;
    if (!cache) return;
    r->miss_per_token = tokens ? (double)misses / (double)tokens : 0.0;
    r->ssd_mbps = read_ms > 0 ? (double)bytes / (read_ms * 1e3) : 0.0;
    r->cache_reads = r->ssd_mbps > SSD_TOO_FAST;
}

/* the sweep fields of one setting, as a JSON fragment */
static void json_memory(char *out, size_t n, const row_t *r) {
    char miss[32] = "null", ssd[32] = "null", res[32] = "null";
    if (r->miss_per_token >= 0) snprintf(miss, sizeof miss, "%.3f", r->miss_per_token);
    if (r->ssd_mbps >= 0) snprintf(ssd, sizeof ssd, "%.1f", r->ssd_mbps);
    if (r->resident >= 0) snprintf(res, sizeof res, "%.3f", r->resident);
    snprintf(out, n,
             "\"memory\":\"%s\",\"tier\":\"%s\",\"precision\":\"%s\",\"pool_gb\":%.2f,\"miss_per_token\":%s,"
             "\"ssd_mbps\":%s,\"cache_reads\":%s,\"resident_frac\":%s",
             r->setting, r->tier, r->precision, r->pool_gb, miss, ssd, r->cache_reads ? "true" : "false", res);
}

static const char *dash(double v, char *buf, size_t n, const char *fmt) {
    if (v < 0) return "-";
    snprintf(buf, n, fmt, v);
    return buf;
}

static void print_plain_table(const row_t *rows, int n) {
    printf("memory summary:\n");
    printf("%-9s | %-8s | %-8s | %7s | %9s | %9s | %8s | %8s | %8s | %6s | %8s\n", "memory", "tier", "precision",
           "pool GB", "pp tok/s", "tg tok/s", "ttft ms", "miss/tok", "SSD MB/s", "cache?", "resident");
    for (int i = 0; i < n; i++) {
        const row_t *r = &rows[i];
        if (!r->tier[0]) continue;
        char a[24], b[24], c[24];
        printf("%-9s | %-8s | %-8s | %7.2f | %9.1f | %9.2f | %8.1f | %8s | %8s | %6s | %8s\n", r->setting, r->tier,
               r->precision, r->pool_gb, r->pp, r->tg, r->ttft, dash(r->miss_per_token, a, sizeof a, "%.2f"),
               dash(r->ssd_mbps, b, sizeof b, "%.0f"), r->cache_reads ? "yes" : "-",
               dash(r->resident, c, sizeof c, "%.3f"));
    }
}

static void print_streams_table(const row_t *rows, int n, const streams_res_t *res, const int *ns, int nn, int reps) {
    printf("median of %d:\n", reps);
    printf("%-9s | %-8s | %-8s | %7s | %7s | %15s | %16s | %8s | %15s | %14s | %8s | %8s | %6s | %8s\n", "memory",
           "tier", "precision", "pool GB", "streams", "aggregate tok/s", "per-stream tok/s", "step ms", "TTFT mean ms",
           "TTFT max ms", "miss/tok", "SSD MB/s", "cache?", "resident");
    for (int i = 0; i < n; i++) {
        const row_t *r = &rows[i];
        if (!r->tier[0]) continue;
        char a[24], b[24], c[24];
        const char *miss = dash(r->miss_per_token, a, sizeof a, "%.2f");
        const char *ssd = dash(r->ssd_mbps, b, sizeof b, "%.0f");
        const char *resident = dash(r->resident, c, sizeof c, "%.3f");
        for (int k = 0; k < nn; k++)
            printf("%-9s | %-8s | %-8s | %7.2f | %7d | %15.1f | %16.2f | %8.1f | %15.0f | %14.0f | %8s | %8s | "
                   "%6s | %8s\n",
                   r->setting, r->tier, r->precision, r->pool_gb, ns[k], res[i].rep[k].agg, res[i].rep[k].stream,
                   res[i].rep[k].step_ms, res[i].rep[k].ttft_mean, res[i].rep[k].ttft_max, miss, ssd,
                   r->cache_reads ? "yes" : "-", resident);
    }
}

/* the pp/tg/TTFT measurement on an open model; prints its reps and row, fills r */
static int bench_plain(nn_model_t *m,
                       const char *const *texts,
                       int nt,
                       int synthetic,
                       int pp,
                       int tg,
                       int reps,
                       int json,
                       const char *head,
                       const char *tag,
                       row_t *r) {
    nn_ctx_t *c = nn_ctx_new(m);
    int32_t *ids = malloc((size_t)pp * sizeof *ids);
    if (!c || !ids) {
        fprintf(stderr, "bench: context: %s\n", c ? "out of memory" : nn_last_error());
        free(ids);
        nn_ctx_free(c);
        return 1;
    }
    if (nt > 0) {
        size_t len = 0;
        char *buf = cli_read_file(texts[0], &len);
        int32_t *tok = NULL;
        size_t ntok = 0;
        if (!buf) fprintf(stderr, "bench: cannot read %s\n", texts[0]);
        else if (nn_tokenize(m, buf, len, &tok, &ntok) != NN_OK) fprintf(stderr, "bench: %s\n", nn_last_error());
        else if (!ntok) fprintf(stderr, "bench: %s produced no tokens\n", texts[0]);
        free(buf);
        if (!tok || !ntok) {
            free(tok);
            free(ids);
            nn_ctx_free(c);
            return 1;
        }
        for (int i = 0; i < pp; i++) ids[i] = tok[(size_t)i % ntok];
        free(tok);
    } else if (!synthetic) {
        int32_t *tok = NULL;
        size_t ntok = 0;
        const int trc = nn_tokenize(m, BUILTIN_BENCH_TEXT, strlen(BUILTIN_BENCH_TEXT), &tok, &ntok);
        if (trc == NN_OK && ntok > 0) {
            for (int i = 0; i < pp; i++) ids[i] = tok[(size_t)i % ntok];
            free(tok);
        } else {
            free(tok);
            if (trc != NN_E_UNSUPPORTED) {
                fprintf(stderr, "bench: %s\n", nn_last_error());
                free(ids);
                nn_ctx_free(c);
                return 1;
            }
            synth_ids(ids, pp, nn_model_vocab(m), 0);
        }
    } else {
        synth_ids(ids, pp, nn_model_vocab(m), 0);
    }
    double pf[MAX_REPS + 1], de[MAX_REPS + 1], ttft[MAX_REPS + 1];
    int64_t spec_steps[MAX_REPS + 1] = {0}, spec_drafted[MAX_REPS + 1] = {0};
    int64_t spec_accepted[MAX_REPS + 1] = {0}, spec_plain[MAX_REPS + 1] = {0};
    int64_t misses = 0, gen = 0, bytes = 0;
    double read_ms = 0;
    nn_gen_params_t gp = {.ignore_eos = 1};
    int ret = 0;
    for (int rep = 0; rep <= reps && !ret; rep++) {
        nn_ctx_reset(c);
        nn_stats_t b = *nn_stats(c);
        gp.max_tokens = 1;
        if (nn_generate(c, ids, (size_t)pp, &gp, NULL, NULL) != NN_OK) ret = 1;
        const nn_stats_t *st = nn_stats(c);
        pf[rep] = pp / ((st->prefill_ms - b.prefill_ms) / 1e3);
        ttft[rep] = st->ttft_ms;

        /* the one-token prompt runs first so the cache counters cover decode steps only */
        nn_ctx_reset(c);
        if (!ret && nn_prefill(c, ids, 1, 0) != NN_OK) ret = 1;
        b = *nn_stats(c);
        gp.max_tokens = tg + 1;
        if (!ret && nn_generate(c, NULL, 0, &gp, NULL, NULL) != NN_OK) ret = 1;
        st = nn_stats(c);
        de[rep] = (double)(st->gen_tokens - b.gen_tokens) / ((st->decode_ms - b.decode_ms) / 1e3);
        spec_steps[rep] = st->spec_steps - b.spec_steps;
        spec_drafted[rep] = st->spec_drafted - b.spec_drafted;
        spec_accepted[rep] = st->spec_accepted - b.spec_accepted;
        spec_plain[rep] = st->spec_plain - b.spec_plain;
        if (rep && !ret) {
            misses += st->xcache_misses - b.xcache_misses;
            gen += st->gen_tokens - b.gen_tokens;
            bytes += st->xcache_read_bytes - b.xcache_read_bytes;
            read_ms += st->xcache_read_ms - b.xcache_read_ms;
        }
        if (!ret && !json)
            printf("%srep %d%s: pp%d %.1f tok/s | tg%d %.2f tok/s | ttft %.1f ms\n", tag, rep, rep ? "" : " (warm-up)",
                   pp, pf[rep], tg, de[rep], ttft[rep]);
    }
    if (ret) fprintf(stderr, "bench: %s\n", nn_last_error());
    if (!ret) {
        const nn_stats_t *st = nn_stats(c);
        row_plan(r, st);
        r->pp = median(pf + 1, reps);
        r->tg = median(de + 1, reps);
        r->ttft = median(ttft + 1, reps);
        row_rates(r, st->xcache_bytes > 0 || st->xcache_resident_layers > 0, misses, gen, bytes, read_ms);
        if (json) {
            char memfrag[512];
            json_memory(memfrag, sizeof memfrag, r);
            printf("{%s,%s,\"prompt_tokens\":%d,\"decode_tokens\":%d,\"reps\":%d,\"prefill_tps\":%.2f,"
                   "\"decode_tps\":%.2f,\"ttft_ms\":%.2f,\"load_ms\":%.1f",
                   head, memfrag, pp, tg, reps, r->pp, r->tg, r->ttft, r->load_ms);
            const int64_t *v[4] = {spec_steps, spec_drafted, spec_accepted, spec_plain};
            const char *key[4] = {"spec_steps", "spec_drafted", "spec_accepted", "spec_plain_steps"};
            for (int k = 0; k < 4; k++) {
                printf(",\"%s\":[", key[k]);
                for (int rep = 1; rep <= reps; rep++) printf("%s%lld", rep == 1 ? "" : ",", (long long)v[k][rep]);
                printf("]");
            }
            printf("}\n");
        } else {
            printf("%smedian of %d: pp%d %.1f tok/s | tg%d %.2f tok/s | ttft %.1f ms | load %.1f s\n", tag, reps, pp,
                   r->pp, tg, r->tg, r->ttft, r->load_ms / 1e3);
        }
    }
    free(ids);
    nn_ctx_free(c);
    return ret;
}

/* the --streams measurement on an open model; prints its reps (and JSON), fills res and r */
static int run_streams(nn_model_t *m,
                       const int *ns,
                       int nn,
                       const char *const *texts,
                       int nt,
                       int synthetic,
                       int pp,
                       int tg,
                       int reps,
                       int json,
                       const char *head,
                       const char *tag,
                       row_t *r,
                       streams_res_t *res) {
    int nmax = 0;
    for (int k = 0; k < nn; k++) nmax = ns[k] > nmax ? ns[k] : nmax;
    nn_ctx_t *c[NN_BATCH_MAX] = {0};
    int32_t *prompts[NN_BATCH_MAX] = {0};
    int have = 0, ret = 0;
    while (have < nmax && (c[have] = nn_ctx_new(m))) have++;
    if (have < nmax) {
        fprintf(stderr, "bench: %d of %d contexts: %s\n", have, nmax, nn_last_error());
        ret = 1;
    } else if (stream_prompts(m, texts, nt, synthetic, nmax, pp, prompts) != 0) {
        ret = 1;
    }
    if (!ret && !json)
        printf(
            "%sstreams: prompts of %d tokens (%s), %d batched greedy steps; contexts of %lld positions, %.3f GB each\n",
            tag, pp,
            nt          ? "text"
            : synthetic ? "synthetic"
                        : "fixture",
            tg, (long long)(pp + tg + 16), nn_stats(c[0])->kv_reserved_bytes / 1e9);
    int64_t misses = 0, gen = 0, bytes = 0;
    double read_ms = 0;
    for (int k = 0; k < nn && !ret; k++) {
        double v[5][MAX_REPS];
        for (int rep = 0; rep <= reps && !ret; rep++) {
            streams_rep_t x;
            if (streams_rep(m, c, prompts, ns[k], pp, tg, &x) != 0) {
                fprintf(stderr, "bench: %s\n", nn_last_error());
                ret = 1;
                break;
            }
            if (!json)
                printf("%sN=%d rep %d%s: %.1f tok/s aggregate | %.2f tok/s per stream | step %.1f ms | ttft mean %.0f "
                       "ms, max %.0f ms\n",
                       tag, ns[k], rep, rep ? "" : " (warm-up)", x.agg, x.stream, x.step_ms, x.ttft_mean, x.ttft_max);
            if (!rep) continue;
            v[0][rep - 1] = x.agg, v[1][rep - 1] = x.stream, v[2][rep - 1] = x.ttft_mean, v[3][rep - 1] = x.ttft_max;
            v[4][rep - 1] = x.step_ms;
            misses += x.misses, gen += x.gen_tokens, bytes += x.read_bytes, read_ms += x.read_ms;
        }
        if (!ret)
            res->rep[k] = (streams_rep_t){median(v[0], reps),
                                          median(v[1], reps),
                                          median(v[2], reps),
                                          median(v[3], reps),
                                          median(v[4], reps),
                                          0,
                                          0,
                                          0,
                                          0};
    }
    if (!ret) {
        const nn_stats_t *st = nn_stats(c[0]);
        row_plan(r, st);
        row_rates(r, st->xcache_bytes > 0 || st->xcache_resident_layers > 0, misses, gen, bytes, read_ms);
        if (json) {
            char memfrag[512];
            json_memory(memfrag, sizeof memfrag, r);
            printf("{%s,%s,\"prompt_tokens\":%d,\"decode_tokens\":%d,\"reps\":%d,\"streams\":[", head, memfrag, pp, tg,
                   reps);
            for (int k = 0; k < nn; k++)
                printf("%s{\"n\":%d,\"aggregate_tps\":%.2f,\"stream_tps\":%.2f,\"step_ms\":%.2f,\"ttft_mean_ms\":%.1f,"
                       "\"ttft_max_ms\":%.1f}",
                       k ? "," : "", ns[k], res->rep[k].agg, res->rep[k].stream, res->rep[k].step_ms,
                       res->rep[k].ttft_mean, res->rep[k].ttft_max);
            printf("]}\n");
        }
    }
    for (int i = 0; i < nmax; i++) {
        free(prompts[i]);
        nn_ctx_free(c[i]);
    }
    return ret;
}

int cmd_bench(int argc, char **argv) {
    const char *path = NULL, *model = NULL, *texts[MAX_TEXTS];
    char mem[MAX_MEM][MEM_LEN];
    int pp = 0, tg = 128, reps = 3, json = 0, synthetic = 0, ns[MAX_LIST], nn = 0, nt = 0, nmem = 0;
    int precision = NN_PRECISION_OFFICIAL, bad = 0;
    for (int i = 0; i < argc && !bad; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--prompt-tokens") && v) bad = cli_i32(a, argv[++i], 1, INT32_MAX - 16, &pp);
        else if (!strcmp(a, "--decode") && v) bad = cli_i32(a, argv[++i], 1, INT32_MAX - 16, &tg);
        else if (!strcmp(a, "--reps") && v) bad = cli_i32(a, argv[++i], 1, MAX_REPS, &reps);
        else if (!strcmp(a, "--json")) json = 1;
        else if (!strcmp(a, "--synthetic")) synthetic = 1;
        else if (!strcmp(a, "--memory") && v) bad = parse_mem(argv[++i], mem, &nmem);
        else if (!strcmp(a, "--precision") && v) bad = cli_precision(argv[++i], &precision);
        else if (!strcmp(a, "--streams") && v) bad = parse_list(a, argv[++i], ns, &nn);
        else if (!strcmp(a, "--text") && v && nt < MAX_TEXTS) texts[nt++] = argv[++i];
        else if (!strcmp(a, "--model") && v) model = argv[++i];
        else if (a[0] != '-' && !path) path = a;
        else {
            cli_bad_arg(a);
            bad = 1;
        }
    }
    if (model && path) {
        fprintf(stderr, "give the model once (--model or a positional path)\n");
        bad = 1;
    }
    if (!path) path = model;
    if (!bad && !path) fprintf(stderr, "missing model\n");
    if (!bad && nt && synthetic) fprintf(stderr, "--synthetic cannot be combined with --text\n");
    if (!bad && nt > 1 && !nn) fprintf(stderr, "multiple --text files need --streams\n");
    if (bad || !path || (nt && synthetic) || (nt > 1 && !nn)) {
        usage();
        return 2;
    }
    if (!nmem) {
        snprintf(mem[0], MEM_LEN, "full");
        nmem = 1;
    }
    char model_path[NN_MODEL_PATH_MAX];
    if (cli_resolve_model(path, model_path, sizeof model_path) != 0) return 1;
    path = model_path;
    if (!pp) pp = nn ? 32 : 512;
    char chip[128], os[64], power[64];
    uint64_t mem_bytes = 0;
    size_t mem_len = sizeof mem_bytes;
    sysctl_str("machdep.cpu.brand_string", chip, sizeof chip);
    sysctl_str("kern.osproductversion", os, sizeof os);
    if (sysctlbyname("hw.memsize", &mem_bytes, &mem_len, NULL, 0) != 0) mem_bytes = 0;
    power_source(power, sizeof power);

    char head[512] = "";
    if (!json) printf("%s | %s | %.0f GB | macOS %s | %s\n", path, chip, mem_bytes / 1073741824.0, os, power);

    row_t rows[MAX_MEM];
    streams_res_t sres[MAX_MEM];
    memset(rows, 0, sizeof rows);
    memset(sres, 0, sizeof sres);
    int rc = 0;
    for (int k = 0; k < nmem; k++) {
        row_t *r = &rows[k];
        char tag[64] = "";
        r->setting = mem[k];
        r->resident = -1;
        r->miss_per_token = r->ssd_mbps = -1;
        if (nmem > 1) snprintf(tag, sizeof tag, "memory %s ", mem[k]);
        nn_budget_req_t req;
        if (nn_budget_parse(mem[k], &req) == 0 && req.tier != NN_BUDGET_FULL) {
            cli_evict_t ev;
            char err[512];
            if (cli_evict_checkpoint(path, &ev, err, sizeof err) != 0) {
                fprintf(stderr, "bench: memory %s: eviction: %s\n", mem[k], err);
            } else if (ev.pages) {
                r->resident = (double)ev.resident / (double)ev.pages;
                if (!json) printf("%seviction: %.3f of %zu pages still resident\n", tag, r->resident, ev.pages);
            }
        }
        const nn_open_opts_t oo = {
            .ctx = nn ? pp + tg + 16 : (pp > tg ? pp : tg) + 16, .memory = mem[k], .precision = precision};
        nn_model_t *m = NULL;
        if (nn_model_open(path, &oo, &m) != NN_OK) {
            fprintf(stderr, "bench: memory %s: %s\n", mem[k], nn_last_error());
            rc = 1;
            continue;
        }
        if (!head[0])
            snprintf(head, sizeof head,
                     "\"model\":\"%s\",\"chip\":\"%s\",\"mem_gb\":%.0f,\"macos\":\"%s\",\"power\":\"%s\"",
                     nn_model_family(m), chip, mem_bytes / 1073741824.0, os, power);
        if (nn) rc |= run_streams(m, ns, nn, texts, nt, synthetic, pp, tg, reps, json, head, tag, r, &sres[k]);
        else rc |= bench_plain(m, texts, nt, synthetic, pp, tg, reps, json, head, tag, r);
        nn_model_close(m);
    }
    if (!json) {
        if (nn) print_streams_table(rows, nmem, sres, ns, nn, reps);
        else print_plain_table(rows, nmem);
    }
    return rc;
}
