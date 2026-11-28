#include <stdio.h>
#include <string.h>

#include "cli.h"
#include "model.h"

static void usage(FILE *f) {
    fprintf(f,
            "nomnom %s: Inkling-2-Mini inference on Apple Silicon\n"
            "\n"
            "usage: nomnom [--models-dir DIR] <command> [options]\n"
            "\n"
            "commands:\n"
            "  pull      download and convert a model, or print its cached path\n"
            "  list      list cached models\n"
            "  serve     serve an OpenAI-compatible HTTP API\n"
            "  run       generate text for one prompt\n"
            "  chat      chat interactively, one user turn per input line\n"
            "  bench     measure prefill, time to first token and decode throughput\n"
            "  ppl       measure perplexity over a text file, or logit agreement with reference fixtures\n"
            "  convert   convert a Hugging Face checkpoint to a .nnq file\n"
            "  verify    check a .nnq file's structure and SHA-256 hashes\n"
            "\n"
            "model:  inkling-2-mini, an org/repo id, or an existing .nnq path\n"
            "cache:  ~/.cache/nomnom/models (NOMNOM_HOME overrides; --models-dir before the command)\n"
            "Run a command without arguments to see its options. nomnom --version prints the version.\n",
            NOMNOM_VERSION);
}

int main(int argc, char **argv) {
    int i = 1;
    while (i < argc) {
        if (!strcmp(argv[i], "--models-dir")) {
            if (i + 1 >= argc) {
                fprintf(stderr, "--models-dir needs a directory\n");
                return 2;
            }
            nn_model_set_dir(argv[i + 1]);
            i += 2;
        } else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            usage(stdout);
            return 0;
        } else if (!strcmp(argv[i], "--version")) {
            printf("nomnom %s\n", NOMNOM_VERSION);
            return 0;
        } else {
            break;
        }
    }
    if (i >= argc) {
        usage(stderr);
        return 2;
    }
    const char *cmd = argv[i];
    const int n = argc - i - 1;
    char **rest = argv + i + 1;
    if (!strcmp(cmd, "help")) {
        usage(stdout);
        return 0;
    }
    if (!strcmp(cmd, "convert")) return cmd_convert(n, rest);
    if (!strcmp(cmd, "verify")) return cmd_verify(n, rest);
    if (!strcmp(cmd, "run")) return cmd_run(n, rest);
    if (!strcmp(cmd, "chat")) return cmd_chat(n, rest);
    if (!strcmp(cmd, "bench")) return cmd_bench(n, rest);
    if (!strcmp(cmd, "ppl")) return cmd_ppl(n, rest);
    if (!strcmp(cmd, "serve")) return cmd_serve(n, rest);
    if (!strcmp(cmd, "pull")) return cmd_pull(n, rest);
    if (!strcmp(cmd, "list")) return cmd_list(n, rest);
    fprintf(stderr, "nomnom: unknown command '%s'\n", cmd);
    usage(stderr);
    return 2;
}
