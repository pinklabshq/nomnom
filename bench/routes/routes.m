/* routes_dump - the router's choices of the real model on a text, for tools/eval/routes.py. The text's
 * tokens run one by one through the decode graph with the per-visit trace on, in windows that each
 * start from an empty context. Per token and visit it records the k selected expert ids, their
 * routing weights and all E router logits. Built by `make routes-dump`; not part of the library or
 * the CLI.
 *
 * Writes <out>_ids.npy int32 [N][48][k], <out>_w.npy f32 [N][48][k], <out>_z.npy f32 [N][48][E] and
 * <out>_meta.json {"text", "tokens", "window", "visit_layer"}; with --y also <out>_y.npy f32 [N][D], the
 * final normed state each token's logits come from, and <out>_ids_tok.npy int32 [N], the tokens. */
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

static int usage(void) {
    fprintf(stderr,
            "usage: routes_dump <checkpoint-dir> <out_prefix> --text FILE [--tokens N (3000)] [--window N (2048)] [--y]\n");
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

static char *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = n >= 0 ? malloc((size_t)n + 1) : NULL;
    if (b && fread(b, 1, (size_t)n, f) != (size_t)n) {
        free(b);
        b = NULL;
    }
    fclose(f);
    if (b) b[n] = 0, *len = (size_t)n;
    return b;
}

int main(int argc, char **argv) {
    if (argc < 5) return usage();
    const char *model = argv[1], *out = argv[2], *text_path = NULL;
    long ntok = 3000, window = 2048;
    int want_y = 0;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--y")) {
            want_y = 1;
            continue;
        }
        if (i + 1 >= argc) return usage();
        if (!strcmp(argv[i], "--text")) text_path = argv[++i];
        else if (!strcmp(argv[i], "--tokens")) ntok = strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--window")) window = strtol(argv[++i], NULL, 10);
        else return usage();
    }
    if (!text_path || ntok < 1 || window < 1) return usage();

    nn_model_t *m = NULL;
    const nn_open_opts_t oo = {.ctx = window, .chunk = 1};
    if (nn_model_open(model, &oo, &m) != NN_OK) {
        fprintf(stderr, "routes_dump: %s\n", nn_last_error());
        return 1;
    }
    size_t tlen = 0, n = 0;
    char *text = read_file(text_path, &tlen);
    int32_t *ids = NULL;
    if (!text || nn_tokenize(m, text, tlen, &ids, &n) != NN_OK) {
        fprintf(stderr, "routes_dump: %s: %s\n", text_path, text ? nn_last_error() : "cannot read");
        return 1;
    }
    free(text);
    if (n > (size_t)ntok) n = (size_t)ntok;

    nn_ctx_t *c = nn_ctx_new(m);
    nn_exec_ctx_t *x = c ? nn_ctx_exec(c) : NULL;
    if (!x || nn_exec_ctx_trace(x, 1) != NN_OK) {
        fprintf(stderr, "routes_dump: context: %s\n", nn_last_error());
        return 1;
    }
    const size_t V = NN_VISITS, K = NN_MOE_MAX_K, E = NN_ROUTER_MAX_E;
    int32_t *rids = malloc(n * V * K * sizeof *rids);
    const size_t D = (size_t)nn_exec_model_info(nn_model_exec(m))->hidden;
    float *rw = malloc(n * V * K * sizeof *rw), *rz = malloc(n * V * E * sizeof *rz);
    float *ry = want_y ? malloc(n * D * sizeof *ry) : NULL;
    if (!rids || !rw || !rz || (want_y && !ry)) {
        fprintf(stderr, "routes_dump: out of memory\n");
        return 1;
    }
    char err[256];
    const double t0 = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    for (size_t i = 0; i < n; i++) {
        if (i % (size_t)window == 0) nn_exec_ctx_reset(x);
        if (nn_exec_run(x, &ids[i], 1, NULL, err, sizeof err) != NN_OK) {
            fprintf(stderr, "routes_dump: token %zu: %s\n", i, err);
            return 1;
        }
        const nn_route *r = nn_exec_trace_route(x);
        if (ry) memcpy(ry + i * D, nn_exec_trace_y(x), D * sizeof *ry);
        for (size_t v = 0; v < V; v++) {
            memcpy(rids + (i * V + v) * K, r[v].ids, K * sizeof *rids);
            memcpy(rw + (i * V + v) * K, r[v].w, K * sizeof *rw);
            memcpy(rz + (i * V + v) * E, r[v].z, E * sizeof *rz);
        }
    }
    const double ms = ((double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) * 1e-6;

    char path[4096];
    const size_t ks[3] = {n, V, K}, es[3] = {n, V, E};
    snprintf(path, sizeof path, "%s_ids.npy", out);
    int rc = write_npy(path, "<i4", ks, 3, rids, n * V * K * sizeof *rids);
    snprintf(path, sizeof path, "%s_w.npy", out);
    rc |= write_npy(path, "<f4", ks, 3, rw, n * V * K * sizeof *rw);
    snprintf(path, sizeof path, "%s_z.npy", out);
    rc |= write_npy(path, "<f4", es, 3, rz, n * V * E * sizeof *rz);
    if (ry) {
        const size_t ys[2] = {n, D}, ts[1] = {n};
        snprintf(path, sizeof path, "%s_y.npy", out);
        rc |= write_npy(path, "<f4", ys, 2, ry, n * D * sizeof *ry);
        snprintf(path, sizeof path, "%s_ids_tok.npy", out);
        rc |= write_npy(path, "<i4", ts, 1, ids, n * sizeof *ids);
    }
    snprintf(path, sizeof path, "%s_meta.json", out);
    FILE *f = fopen(path, "w");
    if (f) {
        fprintf(f, "{\"text\": \"%s\", \"tokens\": %zu, \"window\": %ld, \"visit_layer\": [", text_path, n, window);
        for (size_t v = 0; v < V; v++) fprintf(f, "%s%d", v ? ", " : "", nn_visit_layer((int)v));
        fprintf(f, "]}\n");
        rc |= fclose(f);
    }
    if (!f || rc) {
        fprintf(stderr, "routes_dump: writing %s_* failed\n", out);
        return 1;
    }
    fprintf(stderr, "routes_dump: %zu tokens, %.1f ms/token\n", n, ms / (double)n);
    free(ids);
    free(rids);
    free(rw);
    free(rz);
    free(ry);
    nn_ctx_free(c);
    nn_model_close(m);
    return 0;
}
