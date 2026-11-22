#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cli.h"
#include "http.h"

int cmd_serve(int argc, char **argv) {
    nn_serve_opts_t so = { 0 };
    so.artifact = NULL; so.host = "127.0.0.1"; so.port = 8080; so.ctx = 4096;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) so.port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) so.host = argv[++i];
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) so.ctx = atoll(argv[++i]);
        else if (!so.artifact) so.artifact = argv[i];
    }
    if (!so.artifact) { fprintf(stderr, "usage: nomnom serve <file.nnq> [--port 8080] [--host 127.0.0.1] [--ctx 4096]\n"); return 2; }
    char err[1024];
    if (nn_serve(&so, err, sizeof err) != 0) { fprintf(stderr, "serve: %s\n", err); return 1; }
    return 0;
}
