#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cli.h"
#include "http.h"

int cmd_serve(int argc, char **argv) {
    nn_serve_opts_t so = {.host = "127.0.0.1", .port = 8080, .ctx = 4096};
    int bad = 0;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--port") && v) so.port = atoi(argv[++i]);
        else if (!strcmp(a, "--host") && v) so.host = argv[++i];
        else if (!strcmp(a, "--ctx") && v) so.ctx = atoll(argv[++i]);
        else if (a[0] != '-' && !so.artifact) so.artifact = a;
        else bad = 1;
    }
    if (bad || !so.artifact || so.port < 1 || so.port > 65535 || so.ctx < 1) {
        fprintf(stderr, "usage: nomnom serve <model.nnq> [--host 127.0.0.1] [--port 8080] [--ctx 4096]\n");
        return 2;
    }
    char err[1024];
    if (nn_serve(&so, err, sizeof err) != 0) {
        fprintf(stderr, "serve: %s\n", err);
        return 1;
    }
    return 0;
}
