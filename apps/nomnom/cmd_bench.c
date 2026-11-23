#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include "cli.h"

#define MAX_REPS 50

static double median(double *v, int n) {
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && v[j - 1] > v[j]; j--) {
            const double t = v[j];
            v[j] = v[j - 1];
            v[j - 1] = t;
        }
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* deterministic ids from the ordinary-text range of the vocabulary */
static void synth_ids(int32_t *ids, int n, int64_t vocab) {
    uint64_t x = 0x243F6A8885A308D3ull;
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
            "usage: nomnom bench <model.nnq> [--prompt-tokens N (512)] [--decode N (128)]\n"
            "                    [--reps R (3, at most %d)] [--json]\n"
            "Prefill and TTFT run an N-token prompt in an empty context; decode generates from a one-token "
            "prompt. One warm-up rep, then the median of R reps; token ids are synthetic.\n",
            MAX_REPS);
}

int cmd_bench(int argc, char **argv) {
    const char *path = NULL;
    int pp = 512, tg = 128, reps = 3, json = 0;
    int bad = 0;
    for (int i = 0; i < argc && !bad; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--prompt-tokens") && v) bad = cli_i32(a, argv[++i], 1, INT32_MAX - 16, &pp);
        else if (!strcmp(a, "--decode") && v) bad = cli_i32(a, argv[++i], 1, INT32_MAX - 16, &tg);
        else if (!strcmp(a, "--reps") && v) bad = cli_i32(a, argv[++i], 1, MAX_REPS, &reps);
        else if (!strcmp(a, "--json")) json = 1;
        else if (a[0] != '-' && !path) path = a;
        else {
            cli_bad_arg(a);
            bad = 1;
        }
    }
    if (!bad && !path) fprintf(stderr, "missing <model.nnq>\n");
    if (bad || !path) {
        usage();
        return 2;
    }
    char chip[128], os[64], power[64];
    uint64_t mem = 0;
    size_t mem_len = sizeof mem;
    sysctl_str("machdep.cpu.brand_string", chip, sizeof chip);
    sysctl_str("kern.osproductversion", os, sizeof os);
    if (sysctlbyname("hw.memsize", &mem, &mem_len, NULL, 0) != 0) mem = 0;
    power_source(power, sizeof power);

    const nn_open_opts_t oo = {.ctx = (pp > tg ? pp : tg) + 16};
    nn_model_t *m = NULL;
    if (nn_model_open(path, &oo, &m) != NN_OK) {
        fprintf(stderr, "model load failed: %s\n", nn_last_error());
        return 1;
    }
    nn_ctx_t *c = nn_ctx_new(m, 0);
    int32_t *ids = malloc((size_t)pp * sizeof *ids);
    if (!c || !ids) {
        fprintf(stderr, "context: %s\n", c ? "out of memory" : nn_last_error());
        free(ids);
        nn_ctx_free(c);
        nn_model_close(m);
        return 1;
    }
    synth_ids(ids, pp, nn_model_vocab(m));
    if (!json) printf("%s | %s | %.0f GB | macOS %s | %s\n", path, chip, mem / 1073741824.0, os, power);

    double pf[MAX_REPS + 1], de[MAX_REPS + 1], ttft[MAX_REPS + 1];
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
        if (!ret && !json)
            printf("rep %d%s: pp%d %.1f tok/s | tg%d %.2f tok/s | ttft %.1f ms\n", r, r ? "" : " (warm-up)", pp, pf[r],
                   tg, de[r], ttft[r]);
    }
    if (ret) {
        fprintf(stderr, "bench: %s\n", nn_last_error());
    } else {
        const double load_ms = nn_stats(c)->load_ms;
        const double mpf = median(pf + 1, reps), mde = median(de + 1, reps), mtt = median(ttft + 1, reps);
        if (json)
            printf("{\"model\":\"%s\",\"chip\":\"%s\",\"mem_gb\":%.0f,\"macos\":\"%s\",\"power\":\"%s\","
                   "\"prompt_tokens\":%d,\"decode_tokens\":%d,\"reps\":%d,\"prefill_tps\":%.2f,\"decode_tps\":%.2f,"
                   "\"ttft_ms\":%.2f,\"load_ms\":%.1f}\n",
                   nn_model_family(m), chip, mem / 1073741824.0, os, power, pp, tg, reps, mpf, mde, mtt, load_ms);
        else
            printf("median of %d: pp%d %.1f tok/s | tg%d %.2f tok/s | ttft %.1f ms | load %.1f s\n", reps, pp, mpf, tg,
                   mde, mtt, load_ms / 1e3);
    }
    free(ids);
    nn_ctx_free(c);
    nn_model_close(m);
    return ret;
}
