/* mtp_dump - a greedy trajectory of the real model with the MTP drafter's target features
 * (docs/inkling2-mtp.md §4.1, §9), for tools/ref/mtp_drafter.py. Every token, prompt included, runs
 * through the decode graph with the per-visit trace on. Per position it records h after visits 4, 22
 * and 40 (the inputs of visits 5, 23 and 41) and the final normed state y, plus each visit's expert
 * ids. Built by `make mtp-dump`; not part of the library or the CLI.
 *
 * Writes <out>_feats.npy f16 [N][4][D], <out>_rids.npy int32 [N][48][k] and <out>_meta.json
 * {"prompt_len", "seq"}: the N tokens run, the prompt and then the greedy continuation. */
#import <Foundation/Foundation.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "api/test_hooks.h"
#include "gpu/abi.h"
#include "model/exec.h"
#include "model/weights.h"
#include "nomnom/nomnom.h"

static const int taps[3] = {4, 22, 40};

static int usage(void) {
    fprintf(stderr, "usage: mtp_dump <checkpoint-dir> <out_prefix> (--chat TEXT | --ids A,B,...) [--gen N (256)] "
                    "[--effort LEVEL] [--ctx N (1024)]\n");
    return 2;
}

static int write_npy(const char *path, const char *descr, const size_t *shape, int nd, const void *data, size_t bytes) {
    char dims[128] = "";
    size_t o = 0;
    for (int i = 0; i < nd; i++) o += (size_t)snprintf(dims + o, sizeof dims - o, "%zu,", shape[i]);
    if (nd > 1) dims[o - 1] = 0;
    char hdr[256];
    int n = snprintf(hdr, sizeof hdr, "{'descr': '%s', 'fortran_order': False, 'shape': (%s), }", descr, dims);
    while ((10 + n + 1) % 64) hdr[n++] = ' ';
    hdr[n++] = '\n';
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    const unsigned char magic[10] = {
        0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, (unsigned char)(n & 0xff), (unsigned char)(n >> 8)};
    const int ok = fwrite(magic, 1, 10, f) == 10 && fwrite(hdr, 1, (size_t)n, f) == (size_t)n &&
                   fwrite(data, 1, bytes, f) == bytes;
    return fclose(f) == 0 && ok ? 0 : -1;
}

static int parse_ids(const char *s, int32_t **ids, size_t *n) {
    size_t cap = 1;
    for (const char *p = s; *p; p++) cap += *p == ',';
    *ids = malloc(cap * sizeof **ids);
    *n = 0;
    for (const char *p = s; *p;) {
        char *end;
        const long v = strtol(p, &end, 10);
        if (end == p || v < 0 || v > INT32_MAX) return -1;
        (*ids)[(*n)++] = (int32_t)v;
        p = *end == ',' ? end + 1 : end;
        if (*end && *end != ',') return -1;
    }
    return *n ? 0 : -1;
}

int main(int argc, char **argv) {
    if (argc < 5) return usage();
    const char *model = argv[1], *out = argv[2], *chat = NULL, *ids_arg = NULL, *effort = NULL;
    long gen = 256, ctx = 1024;
    for (int i = 3; i < argc; i++) {
        if (i + 1 >= argc) return usage();
        if (!strcmp(argv[i], "--chat")) chat = argv[++i];
        else if (!strcmp(argv[i], "--ids")) ids_arg = argv[++i];
        else if (!strcmp(argv[i], "--gen")) gen = strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--effort")) effort = argv[++i];
        else if (!strcmp(argv[i], "--ctx")) ctx = strtol(argv[++i], NULL, 10);
        else return usage();
    }
    if (!chat == !ids_arg || gen < 0 || ctx < 1) return usage();

    nn_model_t *m = NULL;
    const nn_open_opts_t oo = {.ctx = ctx, .chunk = 1};
    if (nn_model_open(model, &oo, &m) != NN_OK) {
        fprintf(stderr, "mtp_dump: %s\n", nn_last_error());
        return 1;
    }
    int32_t *prompt = NULL;
    size_t P = 0;
    if (chat) {
        const nn_chat_msg_t msg = {"user", chat};
        char *text = nn_chat_render(m, &msg, 1, effort);
        if (!text || nn_tokenize(m, text, strlen(text), &prompt, &P) != NN_OK) {
            fprintf(stderr, "mtp_dump: %s\n", nn_last_error());
            return 1;
        }
        free(text);
    } else if (parse_ids(ids_arg, &prompt, &P) != 0) {
        fprintf(stderr, "mtp_dump: bad --ids\n");
        return 1;
    }
    const size_t cap = P + (size_t)gen;
    if (cap > (size_t)ctx) {
        fprintf(stderr, "mtp_dump: %zu prompt + %ld generated tokens exceed --ctx %ld\n", P, gen, ctx);
        return 1;
    }

    nn_ctx_t *c = nn_ctx_new(m);
    nn_exec_ctx_t *x = c ? nn_ctx_exec(c) : NULL;
    if (!x || nn_exec_ctx_trace(x, 1) != NN_OK) {
        fprintf(stderr, "mtp_dump: context: %s\n", nn_last_error());
        return 1;
    }
    const size_t D = (size_t)nn_exec_model_info(nn_model_exec(m))->hidden, V = NN_VISITS, K = NN_MOE_MAX_K;
    const int64_t vocab = nn_model_vocab(m);
    int32_t *seq = malloc(cap * sizeof *seq);
    _Float16 *feats = malloc(cap * 4 * D * sizeof *feats);
    int32_t *rids = malloc(cap * V * K * sizeof *rids);
    memcpy(seq, prompt, P * sizeof *seq);
    size_t n = P, i = 0;
    char err[256];
    const double t0 = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    for (; i < n; i++) {
        if (nn_exec_run(x, &seq[i], 1, NULL, err, sizeof err) != NN_OK) {
            fprintf(stderr, "mtp_dump: position %zu: %s\n", i, err);
            return 1;
        }
        const float *h = nn_exec_trace_h(x), *y = nn_exec_trace_y(x);
        const nn_route *r = nn_exec_trace_route(x);
        for (size_t j = 0; j < D; j++) {
            for (int t = 0; t < 3; t++) feats[(i * 4 + (size_t)t) * D + j] = (_Float16)h[(size_t)taps[t] * D + j];
            feats[(i * 4 + 3) * D + j] = (_Float16)y[j];
        }
        for (size_t v = 0; v < V; v++) memcpy(rids + (i * V + v) * K, r[v].ids, K * sizeof *rids);
        if (i + 1 == n && n < cap && !(n > P && nn_model_eos(m, seq[n - 1])))
            seq[n++] = nn_argmax(nn_exec_logits(x), vocab);
    }
    const double ms = ((double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) * 1e-6;

    char path[4096];
    const size_t fs[3] = {n, 4, D}, rs[3] = {n, V, K};
    snprintf(path, sizeof path, "%s_feats.npy", out);
    int rc = write_npy(path, "<f2", fs, 3, feats, n * 4 * D * sizeof *feats);
    snprintf(path, sizeof path, "%s_rids.npy", out);
    rc |= write_npy(path, "<i4", rs, 3, rids, n * V * K * sizeof *rids);
    snprintf(path, sizeof path, "%s_meta.json", out);
    FILE *f = fopen(path, "w");
    if (f) {
        fprintf(f, "{\"prompt_len\": %zu, \"seq\": [", P);
        for (size_t k = 0; k < n; k++) fprintf(f, "%s%d", k ? ", " : "", seq[k]);
        fprintf(f, "]}\n");
        rc |= fclose(f);
    }
    if (!f || rc) {
        fprintf(stderr, "mtp_dump: writing %s_* failed\n", out);
        return 1;
    }
    char *text = NULL;
    size_t len = 0;
    if (n > P && nn_detokenize(m, seq + P, n - P, &text, &len) == NN_OK) {
        fwrite(text, 1, len, stdout);
        fputc('\n', stdout);
        free(text);
    }
    fprintf(stderr, "mtp_dump: %zu prompt + %zu generated tokens, %.1f ms/token\n", P, n - P, ms / (double)n);
    free(seq);
    free(feats);
    free(rids);
    free(prompt);
    nn_ctx_free(c);
    nn_model_close(m);
    return 0;
}
