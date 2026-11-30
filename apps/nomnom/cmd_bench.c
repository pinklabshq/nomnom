#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include "cli.h"

#define MAX_REPS 50
#define MAX_LIST 8
#define MAX_TEXTS 8

static double median(double *v, int n) {
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && v[j - 1] > v[j]; j--) {
            const double t = v[j];
            v[j] = v[j - 1];
            v[j - 1] = t;
        }
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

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
            "                    [--reps R (3, at most %d)] [--json]\n"
            "                    [--streams N,N,... [--text FILE]...]\n"
            "model: inkling-2-mini, an org/repo id, or a checkpoint directory.\n"
            "Prefill and TTFT run an N-token prompt in an empty context; decode generates from a one-token "
            "prompt. One warm-up rep, then the median of R reps; token ids are synthetic.\n"
            "--streams runs each N (1..%d) concurrent greedy streams instead: N prompts of --prompt-tokens "
            "(32 by default here) prefilled one after another, then --decode batched steps (nn_step_batch) of "
            "all N. Prompts are windows of the --text files (stream i reads file i mod count), or synthetic.\n",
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

typedef struct {
    double agg, stream, ttft_mean, ttft_max, step_ms;
} streams_rep_t;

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
    const double t1 = now_s();
    for (int s = 0; s < tg; s++) {
        if (nn_step_batch(m, c, tok, N, next) != NN_OK) return -1;
        memcpy(tok, next, (size_t)N * sizeof *tok);
    }
    const double dt = now_s() - t1;
    *r = (streams_rep_t){N * tg / dt, tg / dt, ttft_sum / N * 1e3, ttft_max * 1e3, dt / tg * 1e3};
    return 0;
}

/* stream i's prompt: a window of text i mod nt, spread over the text, or synthetic ids */
static int stream_prompts(nn_model_t *m, const char *const *texts, int nt, int n, int pp, int32_t **out) {
    int32_t *tok[MAX_TEXTS] = {0};
    size_t ntok[MAX_TEXTS] = {0};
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
    for (int i = 0; i < n && !rc; i++) {
        if (!(out[i] = malloc((size_t)pp * sizeof *out[i]))) {
            rc = 1;
        } else if (!nt) {
            synth_ids(out[i], pp, nn_model_vocab(m), (uint64_t)i);
        } else {
            const int f = i % nt, k = i / nt, per = (n + nt - 1) / nt;
            memcpy(out[i], tok[f] + (ntok[f] - (size_t)pp) * (size_t)k / (size_t)per, (size_t)pp * sizeof *out[i]);
        }
    }
    for (int f = 0; f < nt; f++) free(tok[f]);
    return rc;
}

static int run_streams(nn_model_t *m,
                       const int *ns,
                       int nn,
                       const char *const *texts,
                       int nt,
                       int pp,
                       int tg,
                       int reps,
                       int json,
                       const char *head) {
    int nmax = 0;
    for (int k = 0; k < nn; k++) nmax = ns[k] > nmax ? ns[k] : nmax;
    nn_ctx_t *c[NN_BATCH_MAX] = {0};
    int32_t *prompts[NN_BATCH_MAX] = {0};
    int have = 0, ret = 0;
    while (have < nmax && (c[have] = nn_ctx_new(m))) have++;
    if (have < nmax) {
        fprintf(stderr, "bench: %d of %d contexts: %s\n", have, nmax, nn_last_error());
        ret = 1;
    } else if (stream_prompts(m, texts, nt, nmax, pp, prompts) != 0) {
        ret = 1;
    }
    if (!ret && !json) {
        printf("%s\n", head);
        printf(
            "streams: prompts of %d tokens (%s), %d batched greedy steps; contexts of %lld positions, %.3f GB each\n",
            pp, nt ? "text" : "synthetic", tg, (long long)(pp + tg + 16), nn_stats(c[0])->kv_reserved_bytes / 1e9);
    }
    streams_rep_t res[MAX_LIST];
    for (int k = 0; k < nn && !ret; k++) {
        double v[5][MAX_REPS];
        for (int r = 0; r <= reps && !ret; r++) {
            streams_rep_t x;
            if (streams_rep(m, c, prompts, ns[k], pp, tg, &x) != 0) {
                fprintf(stderr, "bench: %s\n", nn_last_error());
                ret = 1;
                break;
            }
            if (!json)
                printf("N=%d rep %d%s: %.1f tok/s aggregate | %.2f tok/s per stream | step %.1f ms | ttft mean %.0f "
                       "ms, max %.0f ms\n",
                       ns[k], r, r ? "" : " (warm-up)", x.agg, x.stream, x.step_ms, x.ttft_mean, x.ttft_max);
            if (!r) continue;
            v[0][r - 1] = x.agg, v[1][r - 1] = x.stream, v[2][r - 1] = x.ttft_mean, v[3][r - 1] = x.ttft_max;
            v[4][r - 1] = x.step_ms;
        }
        if (!ret)
            res[k] = (streams_rep_t){median(v[0], reps), median(v[1], reps), median(v[2], reps), median(v[3], reps),
                                     median(v[4], reps)};
    }
    if (!ret && json) {
        printf("{%s,\"prompt_tokens\":%d,\"decode_tokens\":%d,\"reps\":%d,\"streams\":[", head, pp, tg, reps);
        for (int k = 0; k < nn; k++)
            printf("%s{\"n\":%d,\"aggregate_tps\":%.2f,\"stream_tps\":%.2f,\"step_ms\":%.2f,\"ttft_mean_ms\":%.1f,"
                   "\"ttft_max_ms\":%.1f}",
                   k ? "," : "", ns[k], res[k].agg, res[k].stream, res[k].step_ms, res[k].ttft_mean, res[k].ttft_max);
        printf("]}\n");
    } else if (!ret) {
        printf("median of %d:\n%9s | %15s | %16s | %8s | %15s | %14s\n", reps, "streams", "aggregate tok/s",
               "per-stream tok/s", "step ms", "TTFT mean ms", "TTFT max ms");
        for (int k = 0; k < nn; k++)
            printf("%9d | %15.1f | %16.2f | %8.1f | %15.0f | %14.0f\n", ns[k], res[k].agg, res[k].stream,
                   res[k].step_ms, res[k].ttft_mean, res[k].ttft_max);
    }
    for (int i = 0; i < nmax; i++) {
        free(prompts[i]);
        nn_ctx_free(c[i]);
    }
    return ret;
}

int cmd_bench(int argc, char **argv) {
    const char *path = NULL, *model = NULL, *texts[MAX_TEXTS];
    int pp = 0, tg = 128, reps = 3, json = 0, ns[MAX_LIST], nn = 0, nt = 0;
    int bad = 0;
    for (int i = 0; i < argc && !bad; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--prompt-tokens") && v) bad = cli_i32(a, argv[++i], 1, INT32_MAX - 16, &pp);
        else if (!strcmp(a, "--decode") && v) bad = cli_i32(a, argv[++i], 1, INT32_MAX - 16, &tg);
        else if (!strcmp(a, "--reps") && v) bad = cli_i32(a, argv[++i], 1, MAX_REPS, &reps);
        else if (!strcmp(a, "--json")) json = 1;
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
    if (!bad && nt && !nn) fprintf(stderr, "--text needs --streams\n");
    if (bad || !path || (nt && !nn)) {
        usage();
        return 2;
    }
    char model_path[NN_MODEL_PATH_MAX];
    if (cli_resolve_model(path, model_path, sizeof model_path) != 0) return 1;
    path = model_path;
    if (!pp) pp = nn ? 32 : 512;
    char chip[128], os[64], power[64];
    uint64_t mem = 0;
    size_t mem_len = sizeof mem;
    sysctl_str("machdep.cpu.brand_string", chip, sizeof chip);
    sysctl_str("kern.osproductversion", os, sizeof os);
    if (sysctlbyname("hw.memsize", &mem, &mem_len, NULL, 0) != 0) mem = 0;
    power_source(power, sizeof power);

    const nn_open_opts_t oo = {.ctx = nn ? pp + tg + 16 : (pp > tg ? pp : tg) + 16};
    nn_model_t *m = NULL;
    if (nn_model_open(path, &oo, &m) != NN_OK) {
        fprintf(stderr, "model load failed: %s\n", nn_last_error());
        return 1;
    }
    cli_print_knobs(m);
    if (nn) {
        char head[512];
        if (json)
            snprintf(head, sizeof head,
                     "\"model\":\"%s\",\"knobs\":\"%s\",\"chip\":\"%s\",\"mem_gb\":%.0f,\"macos\":\"%s\","
                     "\"power\":\"%s\"",
                     nn_model_family(m), nn_model_knobs(m), chip, mem / 1073741824.0, os, power);
        else
            snprintf(head, sizeof head, "%s | %s | %.0f GB | macOS %s | %s", path, chip, mem / 1073741824.0, os, power);
        const int ret = run_streams(m, ns, nn, texts, nt, pp, tg, reps, json, head);
        nn_model_close(m);
        return ret;
    }
    nn_ctx_t *c = nn_ctx_new(m);
    int32_t *ids = malloc((size_t)pp * sizeof *ids);
    if (!c || !ids) {
        fprintf(stderr, "context: %s\n", c ? "out of memory" : nn_last_error());
        free(ids);
        nn_ctx_free(c);
        nn_model_close(m);
        return 1;
    }
    synth_ids(ids, pp, nn_model_vocab(m), 0);
    if (!json) printf("%s | %s | %.0f GB | macOS %s | %s\n", path, chip, mem / 1073741824.0, os, power);

    double pf[MAX_REPS + 1], de[MAX_REPS + 1], ttft[MAX_REPS + 1];
    int64_t spec_steps[MAX_REPS + 1] = {0}, spec_drafted[MAX_REPS + 1] = {0};
    int64_t spec_accepted[MAX_REPS + 1] = {0}, spec_plain[MAX_REPS + 1] = {0};
    nn_gen_params_t gp = {.ignore_eos = 1};
    int ret = 0;
    for (int r = 0; r <= reps && !ret; r++) {
        nn_ctx_reset(c);
        nn_stats_t b = *nn_stats(c);
        gp.max_tokens = 1;
        if (nn_generate(c, ids, (size_t)pp, &gp, NULL, NULL) != NN_OK) ret = 1;
        const nn_stats_t *st = nn_stats(c);
        pf[r] = pp / ((st->prefill_ms - b.prefill_ms) / 1e3);
        ttft[r] = st->ttft_ms;

        nn_ctx_reset(c);
        b = *nn_stats(c);
        gp.max_tokens = tg + 1;
        if (!ret && nn_generate(c, ids, 1, &gp, NULL, NULL) != NN_OK) ret = 1;
        st = nn_stats(c);
        de[r] = (double)(st->gen_tokens - b.gen_tokens) / ((st->decode_ms - b.decode_ms) / 1e3);
        spec_steps[r] = st->spec_steps - b.spec_steps;
        spec_drafted[r] = st->spec_drafted - b.spec_drafted;
        spec_accepted[r] = st->spec_accepted - b.spec_accepted;
        spec_plain[r] = st->spec_plain - b.spec_plain;
        if (!ret && !json)
            printf("rep %d%s: pp%d %.1f tok/s | tg%d %.2f tok/s | ttft %.1f ms\n", r, r ? "" : " (warm-up)", pp, pf[r],
                   tg, de[r], ttft[r]);
    }
    if (ret) {
        fprintf(stderr, "bench: %s\n", nn_last_error());
    } else {
        const nn_stats_t *st = nn_stats(c);
        const double load_ms = st->load_ms;
        const double mpf = median(pf + 1, reps), mde = median(de + 1, reps), mtt = median(ttft + 1, reps);
        if (json) {
            printf("{\"model\":\"%s\",\"knobs\":\"%s\",\"chip\":\"%s\",\"mem_gb\":%.0f,\"macos\":\"%s\","
                   "\"power\":\"%s\",\"prompt_tokens\":%d,\"decode_tokens\":%d,\"reps\":%d,\"prefill_tps\":%.2f,"
                   "\"decode_tps\":%.2f,\"ttft_ms\":%.2f,\"load_ms\":%.1f",
                   nn_model_family(m), nn_model_knobs(m), chip, mem / 1073741824.0, os, power, pp, tg, reps, mpf, mde,
                   mtt, load_ms);
            const int64_t *v[4] = {spec_steps, spec_drafted, spec_accepted, spec_plain};
            const char *key[4] = {"spec_steps", "spec_drafted", "spec_accepted", "spec_plain_steps"};
            for (int k = 0; k < 4; k++) {
                printf(",\"%s\":[", key[k]);
                for (int r = 1; r <= reps; r++) printf("%s%lld", r == 1 ? "" : ",", (long long)v[k][r]);
                printf("]");
            }
            printf("}\n");
        } else
            printf("median of %d: pp%d %.1f tok/s | tg%d %.2f tok/s | ttft %.1f ms | load %.1f s\n", reps, pp, mpf, tg,
                   mde, mtt, load_ms / 1e3);
    }
    free(ids);
    nn_ctx_free(c);
    nn_model_close(m);
    return ret;
}
