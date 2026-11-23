#include <stdio.h>
#include <string.h>

#include "cli.h"

static void usage(FILE *f) {
    fprintf(f,
            "nomnom %s: Inkling-2-Mini inference on Apple Silicon\n"
            "\n"
            "usage: nomnom <command> [options]\n"
            "\n"
            "commands:\n"
            "  convert   convert a Hugging Face checkpoint to a .nnq file\n"
            "  verify    check a .nnq file's structure and SHA-256 hashes\n"
            "  run       generate text for one prompt\n"
            "  chat      chat interactively, one user turn per input line\n"
            "  bench     measure prefill, time to first token and decode throughput\n"
            "  ppl       measure perplexity over a text file, or logit agreement with reference fixtures\n"
            "  serve     serve an OpenAI-compatible HTTP API\n"
            "\n"
            "Run a command without arguments to see its options. nomnom --version prints the version.\n",
            NOMNOM_VERSION);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        usage(stderr);
        return 2;
    }
    const char *cmd = argv[1];
    if (!strcmp(cmd, "--help") || !strcmp(cmd, "-h") || !strcmp(cmd, "help")) {
        usage(stdout);
        return 0;
    }
    if (!strcmp(cmd, "--version")) {
        printf("nomnom %s\n", NOMNOM_VERSION);
        return 0;
    }
    if (strcmp(cmd, "convert") == 0) return cmd_convert(argc - 2, argv + 2);
    if (strcmp(cmd, "verify") == 0) return cmd_verify(argc - 2, argv + 2);
    if (strcmp(cmd, "run") == 0) return cmd_run(argc - 2, argv + 2);
    if (strcmp(cmd, "chat") == 0) return cmd_chat(argc - 2, argv + 2);
    if (strcmp(cmd, "bench") == 0) return cmd_bench(argc - 2, argv + 2);
    if (strcmp(cmd, "ppl") == 0) return cmd_ppl(argc - 2, argv + 2);
    if (strcmp(cmd, "serve") == 0) return cmd_serve(argc - 2, argv + 2);
    fprintf(stderr, "nomnom: unknown command '%s'\n", cmd);
    usage(stderr);
    return 2;
}
