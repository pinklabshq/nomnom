/* nomnom CLI: pack, verify, run, chat, serve, bench.
 * run/chat/serve/bench land with their milestones. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nnq/pack.h"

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
    /* MLX-quantized checkpoints carry a quantization{} block in config.json;
     * nn_pack_hf detects and re-layouts them, so one entry point serves both. */
    if (nn_pack_hf(dir, bits, embed_bits, out, err, sizeof err, &stats) != 0) {
        fprintf(stderr, "pack failed: %s\n", err);
        return 1;
    }
    printf("packed %s: %u tensors, %.1f MB\n", out, stats.n_tensors, stats.total_bytes / 1e6);
    return 0;
}

static int cmd_verify(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "usage: nomnom verify <file.nnq>\n");
        return 2;
    }
    char err[4096] = {0};
    if (nn_pack_verify(argv[0], err, sizeof err) != 0) {
        fprintf(stderr, "verify FAILED: %s\n", err);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "nomnom - usage: nomnom <pack|verify|run|chat|serve|bench> ...\n");
        return 2;
    }
    const char *cmd = argv[1];
    if (strcmp(cmd, "pack") == 0) return cmd_pack(argc - 2, argv + 2);
    if (strcmp(cmd, "verify") == 0) return cmd_verify(argc - 2, argv + 2);
    fprintf(stderr, "nomnom: '%s' not implemented yet\n", cmd);
    return 2;
}
