#include <stdio.h>
#include <string.h>

#include "cli.h"
#include "convert.h"

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "nomnom %s - usage: nomnom <convert|verify|run|chat|bench|serve> ...\n", NOMNOM_VERSION);
        return 2;
    }
    const char *cmd = argv[1];
    if (strcmp(cmd, "convert") == 0) return cmd_convert(argc - 2, argv + 2);
    if (strcmp(cmd, "verify") == 0) return cmd_verify(argc - 2, argv + 2);
    if (strcmp(cmd, "run") == 0) return cmd_run(argc - 2, argv + 2);
    if (strcmp(cmd, "chat") == 0) return cmd_chat(argc - 2, argv + 2);
    if (strcmp(cmd, "bench") == 0) return cmd_bench(argc - 2, argv + 2);
    if (strcmp(cmd, "serve") == 0) return cmd_serve(argc - 2, argv + 2);
    fprintf(stderr, "nomnom: unknown command '%s'\n", cmd);
    return 2;
}
