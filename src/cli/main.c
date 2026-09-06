/* nomnom CLI: pack, verify, run, chat, serve, bench. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "nnq/nnq.h"
#include "nnq/pack.h"
#include "gpu/exec.h"
#include "sample/sampler.h"


static int cmd_pack(int argc, char **argv) {
    const char *dir = NULL, *out = NULL;
    int bits = 4, embed_bits = 0;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--bits") == 0 && i + 1 < argc) bits = atoi(argv[++i]);
        else if (strcmp(argv[i], "--embed-bits") == 0 && i + 1 < argc) embed_bits = atoi(argv[++i]);
        else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) out = argv[++i];
        else if (!dir) dir = argv[i];
    }
    if (!dir || !out) {
        fprintf(stderr, "usage: nomnom pack <ckpt_dir> [--bits {4,8}] [--embed-bits {4,8,16}] -o out.nnq\n");
        return 2;
    }
    char err[4096] = {0};
    nn_pack_stats_t stats;
    if (nn_pack_hf(dir, bits, embed_bits, out, err, sizeof err, &stats) != 0) {
        fprintf(stderr, "pack failed: %s\n", err);
        return 1;
    }
    printf("packed %s: %u tensors, %.1f MB\n", out, stats.n_tensors, stats.total_bytes / 1e6);
    return 0;
}

static int cmd_verify(int argc, char **argv) {
    if (argc < 1) { fprintf(stderr, "usage: nomnom verify <file.nnq>\n"); return 2; }
    char err[4096] = {0};
    if (nn_pack_verify(argv[0], err, sizeof err) != 0) { fprintf(stderr, "verify FAILED: %s\n", err); return 1; }
    return 0;
}

static int cmd_run(int argc, char **argv) {
    const char *artifact = NULL, *prompt = NULL, *prompt_file = NULL;
    int n_gen = 16, show_ids = 0; float temp = 0; uint64_t seed = 0;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) prompt_file = argv[++i];
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint64_t)atoll(argv[++i]);
        else if (strcmp(argv[i], "--show-ids") == 0) show_ids = 1;
        else if (!artifact) artifact = argv[i];
    }
    if (!artifact) { fprintf(stderr, "usage: nomnom run <file.nnq> --prompt ... -n ...\n"); return 2; }

    char pbuf[8192];
    if (prompt_file) {
        FILE *fp = fopen(prompt_file, "rb");
        if (!fp) { fprintf(stderr, "cannot read %s\n", prompt_file); return 1; }
        size_t n = fread(pbuf, 1, sizeof pbuf - 1, fp);
        pbuf[n] = 0; fclose(fp);
        prompt = pbuf;
    }
    if (!prompt) prompt = "The capital of France is";

    char err[4096] = {0};
    nn_exec_t *e = NULL;
    if (nn_exec_open(&e, artifact, 4096, err, sizeof err) != 0) {
        fprintf(stderr, "model load failed: %s\n", err);
        return 1;
    }
    const nn_tok_t *tok = nn_exec_tok(e);

    int32_t *ids = NULL; size_t n_ids = 0;
    if (nn_tok_encode(tok, prompt, strlen(prompt), &ids, &n_ids, err, sizeof err) != 0) {
        fprintf(stderr, "encode failed: %s\n", err);
        return 1;
    }

    nn_sampler_t *smp = nn_sampler_new(temp, 40, 0.95f, 0, 1, 64, seed);

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    int32_t next = nn_exec_prefill(e, ids, n_ids, err, sizeof err);
    if (next < 0) {
        fprintf(stderr, "prefill failed: %s\n", err);
        return 1;
    }
    int32_t gen[512];
    int n_gen_ids = 0;
    gen[n_gen_ids++] = next;

    const char *piece = NULL;
    nn_detok_t *dtok = nn_detok_new(tok);
    if ((piece = nn_detok_push(dtok, next, NULL))) fputs(piece, stdout);
    for (int i = 1; i < n_gen; i++) {
        int32_t id = nn_exec_decode_step(e);
        if (id < 0) break;
        gen[n_gen_ids++] = id;
        piece = nn_detok_push(dtok, id, NULL);
        if (piece) fputs(piece, stdout);
        if (nn_tok_is_eos(tok, id)) break;
    }
    if ((piece = nn_detok_flush(dtok, NULL))) fputs(piece, stdout);
    fflush(stdout);
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double dt = (double)(ts1.tv_sec - ts0.tv_sec) + (double)(ts1.tv_nsec - ts0.tv_nsec) / 1e9;
    fprintf(stderr, "\n[%.1f tok/s decode, %d tokens, %.0f ms prefill]\n",
            n_gen_ids > 1 ? (double)(n_gen_ids - 1) / dt : 0.0, n_gen_ids,
            dt * 1000.0);
    if (show_ids) {
        fprintf(stderr, "[ids:");
        for (int i = 0; i < n_gen_ids; i++) fprintf(stderr, " %d", gen[i]);
        fprintf(stderr, "]\n");
    }
    nn_detok_free(dtok);
    nn_sampler_free(smp);
    free(ids);
    nn_exec_close(e);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "nomnom - usage: nomnom <pack|verify|run|chat|bench> ...\n");
        return 2;
    }
    const char *cmd = argv[1];
    if (strcmp(cmd, "pack") == 0) return cmd_pack(argc - 2, argv + 2);
    if (strcmp(cmd, "verify") == 0) return cmd_verify(argc - 2, argv + 2);
    if (strcmp(cmd, "run") == 0) return cmd_run(argc - 2, argv + 2);
    fprintf(stderr, "nomnom: '%s' not implemented yet\n", cmd);
    return 2;
}
