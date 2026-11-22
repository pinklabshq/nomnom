#include <mach/mach.h>
#include <mach/task_info.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "cli.h"

static double footprint_mb(void) {
#ifdef __APPLE__
    task_vm_info_data_t vm;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &count) == KERN_SUCCESS)
        return (double)vm.phys_footprint / 1e6;
#endif
    return rss_mb();
}

static double median(double *v, int n) {
    for (int i = 1; i < n; i++) for (int j = i; j > 0 && v[j - 1] > v[j]; j--) { double t = v[j]; v[j] = v[j - 1]; v[j - 1] = t; }
    return n ? (n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2])) : 0;
}

static void synth_ids(int32_t *ids, int n, int64_t vocab) {
    uint64_t x = 0x243F6A8885A308D3ull;
    for (int i = 0; i < n; i++) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        ids[i] = (int32_t)(1000 + (x >> 33) % (uint64_t)(vocab > 60000 ? 50000 : vocab - 1000));
    }
}

static int bench_quiet(void *user, int32_t id, const char *text, size_t len) {
    (void)user; (void)id; (void)text; (void)len;
    return 0;
}

int cmd_bench(int argc, char **argv) {
    cli_t o;
    int n_dec = 128, n_pf = 512, depth = 1800, reps = 3;
    int argc2 = 0; char *argv2[64];
    for (int i = 0; i < argc && argc2 < 64; i++) {
        if (strcmp(argv[i], "--decode") == 0 && i + 1 < argc) n_dec = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prefill") == 0 && i + 1 < argc) n_pf = atoi(argv[++i]);
        else if (strcmp(argv[i], "--depth") == 0 && i + 1 < argc) depth = atoi(argv[++i]);
        else if (strcmp(argv[i], "--reps") == 0 && i + 1 < argc) reps = atoi(argv[++i]);
        else argv2[argc2++] = argv[i];
    }
    if (parse_common(&o, argc2, argv2) != 0) {
        fprintf(stderr, "usage: nomnom bench <file.nnq> [--decode 128] [--prefill 512] [--depth 1800] [--reps 3] [--json] [--temp T]\n");
        return 2;
    }
    if (o.open.ctx <= 0) o.open.ctx = depth + 256 > 4096 ? depth + 256 : 4096;
    const double t_open0 = now_s();
    struct stat fst;
    stat(o.artifact, &fst);
    const double weights_gb = (double)fst.st_size / 1e9;
    nn_model_t *m = NULL;
    if (nn_model_open(o.artifact, &o.open, &m) != NN_OK) { fprintf(stderr, "model load failed: %s\n", nn_last_error()); return 1; }
    nn_ctx_t *c = nn_ctx_new(m, 0);
    if (!c) { fprintf(stderr, "context: %s\n", nn_last_error()); return 1; }
    const double load_ms = (now_s() - t_open0) * 1e3;
    const int64_t V = nn_model_vocab(m);
    int32_t *ids = malloc((size_t)(depth + n_pf + 8) * sizeof *ids);
    synth_ids(ids, depth + n_pf + 8, V);
    nn_gen_params_t gp = o.gen;
    gp.ignore_eos = 1;

    double dec[16], dd[16], pf[16], pf1800[16], ttft[16];
    for (int r = 0; r <= reps && r < 16; r++) {
        nn_ctx_reset(c);
        nn_stats_t before = *nn_stats(c);
        gp.max_tokens = n_dec;
        if (nn_generate(c, ids, 4, &gp, bench_quiet, NULL) != NN_OK) { fprintf(stderr, "decode bench: %s\n", nn_last_error()); return 1; }
        const nn_stats_t *st = nn_stats(c);
        double toks = (double)(st->gen_tokens - before.gen_tokens) - 1;
        dec[r] = toks / ((st->decode_ms - before.decode_ms) / 1e3);

        nn_ctx_reset(c);
        before = *nn_stats(c);
        if (nn_prefill(c, ids, (size_t)n_pf, 0) != NN_OK) { fprintf(stderr, "prefill bench: %s\n", nn_last_error()); return 1; }
        st = nn_stats(c);
        pf[r] = n_pf / ((st->prefill_ms - before.prefill_ms) / 1e3);
        gp.max_tokens = 1;
        const double t_ttft0 = now_s();
        nn_ctx_reset(c);
        if (nn_generate(c, ids, (size_t)n_pf, &gp, bench_quiet, NULL) != NN_OK) { fprintf(stderr, "ttft bench: %s\n", nn_last_error()); return 1; }
        ttft[r] = (now_s() - t_ttft0) * 1e3;

        nn_ctx_reset(c);
        before = *nn_stats(c);
        if (nn_prefill(c, ids, (size_t)depth, 0) != NN_OK) { fprintf(stderr, "depth prefill: %s\n", nn_last_error()); return 1; }
        st = nn_stats(c);
        pf1800[r] = depth / ((st->prefill_ms - before.prefill_ms) / 1e3);
        before = *st;
        gp.max_tokens = 32;
        if (nn_generate(c, NULL, 0, &gp, bench_quiet, NULL) != NN_OK) { fprintf(stderr, "depth decode: %s\n", nn_last_error()); return 1; }
        st = nn_stats(c);
        toks = (double)(st->gen_tokens - before.gen_tokens) - 1;
        dd[r] = toks / ((st->decode_ms - before.decode_ms) / 1e3);
        if (!o.json) fprintf(stderr, "rep %d%s: decode %.1f tok/s | d%d %.1f | prefill %.1f | prefill%d %.1f | ttft %.1f ms\n",
                             r, r == 0 ? " (warm-up)" : "", dec[r], depth, dd[r], pf[r], depth, pf1800[r], ttft[r]);
    }
    const int n = reps < 16 ? reps : 15;
    double *d = dec + 1, *e = dd + 1, *p = pf + 1, *q = pf1800 + 1, *t = ttft + 1;
    printf("{\"decode_tps\":%.2f,\"decode_depth_tps\":%.2f,\"depth\":%d,\"prefill_tps\":%.2f,\"prefill_depth_tps\":%.2f,\"ttft_ms\":%.2f,"
           "\"rss_gb\":%.3f,\"footprint_gb\":%.3f,\"weights_gb\":%.3f,\"load_ms\":%.1f,\"reps\":%d,"
           "\"decode_samples\":[",
           median(d, n), median(e, n), depth, median(p, n), median(q, n), median(t, n), rss_mb() / 1e3, footprint_mb() / 1e3, weights_gb, load_ms, n);
    for (int r = 1; r <= n; r++) printf("%s%.2f", r > 1 ? "," : "", dec[r]);
    printf("],\"prefill_samples\":[");
    for (int r = 1; r <= n; r++) printf("%s%.2f", r > 1 ? "," : "", pf[r]);
    printf("]}\n");
    free(ids);
    nn_ctx_free(c);
    nn_model_close(m);
    return 0;
}
