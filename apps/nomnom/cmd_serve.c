#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cli.h"
#include "http.h"

int cmd_serve(int argc, char **argv) {
    nn_serve_opts_t so = {
        .host = "127.0.0.1", .port = 8080, .ctx = 16384, .parallel = NN_BATCH_MAX, .prefix_cache_gb = 8};
    const char *model = NULL;
    int bad = 0;
    for (int i = 0; i < argc && !bad; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--port") && v) bad = cli_i32(a, argv[++i], 1, 65535, &so.port);
        else if (!strcmp(a, "--host") && v) so.host = argv[++i];
        else if (!strcmp(a, "--ctx") && v) bad = cli_i64(a, argv[++i], 1, INT64_MAX, &so.ctx);
        else if (!strcmp(a, "--parallel") && v) {
            bad = cli_i32(a, argv[++i], 1, NN_BATCH_MAX, &so.parallel);
            so.parallel_set = 1;
        } else if (!strcmp(a, "--memory") && v) so.memory = argv[++i];
        else if (!strcmp(a, "--precision") && v) bad = cli_precision(argv[++i], &so.precision);
        else if (!strcmp(a, "--ignore-tools")) so.ignore_tools = 1;
        else if (!strcmp(a, "--prefix-cache") && v) so.prefix_cache = argv[++i];
        else if (!strcmp(a, "--prefix-cache-gb") && v) bad = cli_i64(a, argv[++i], 1, 1024, &so.prefix_cache_gb);
        else if (!strcmp(a, "--api-key") && v) so.api_key = argv[++i];
        else if (!strcmp(a, "--cors")) so.cors = 1;
        else if (!strcmp(a, "--model") && v) {
            if (model) {
                fprintf(stderr, "--model given twice\n");
                bad = 1;
            } else {
                model = argv[++i];
            }
        } else if (a[0] != '-' && !model) model = a;
        else {
            cli_bad_arg(a);
            bad = 1;
        }
    }
    if (!bad && !model) fprintf(stderr, "missing model\n");
    if (bad || !model) {
        fprintf(
            stderr,
            "usage: nomnom serve (--model <model> | <checkpoint-dir>) [--host 127.0.0.1] [--port 8080] [--ctx 16384] "
            "[--parallel %d] [--memory M] [--precision P] [--ignore-tools] [--prefix-cache DIR] [--prefix-cache-gb 8] "
            "[--api-key KEY] [--cors]\n"
            "model: inkling-2-mini, an org/repo id, or a checkpoint directory.\n"
            "memory: auto (default), full, balanced, lite, or cache GB.\n"
            "precision: official (default) or compact (NVFP4 at load).\n"
            "--parallel: contexts of --ctx positions, fewer when they do not fit in the GPU's working set; "
            "one per request decoded at once, the others cache recent prompts\n"
            "--ignore-tools: answer requests that define tools as plain chat, without calling them\n"
            "--prefix-cache: cache 512-token prompt prefixes in DIR across server processes, evicting LRU\n"
            "snapshots over --prefix-cache-gb GiB\n"
            "--api-key: require Authorization: Bearer KEY (defaults to NOMNOM_API_KEY if set)\n"
            "--cors: send Access-Control-Allow-* headers and answer OPTIONS preflight requests\n",
            NN_BATCH_MAX);
        return 2;
    }
    char model_path[NN_MODEL_PATH_MAX];
    if (cli_resolve_model(model, model_path, sizeof model_path) != 0) return 1;
    so.artifact = model_path;
    char err[1024];
    if (nn_serve(&so, err, sizeof err) != 0) {
        fprintf(stderr, "serve: %s\n", err);
        return 1;
    }
    return 0;
}
