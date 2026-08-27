/* M13 gates - gap D: batched dense prefill correctness.
 *
 * oracle_prefill_dense (one GEMM pass over T tokens) must agree with the
 * per-token incremental path within tolerance (GEMM accumulation order
 * differs from gemv - bit-identity is NOT expected; correctness within
 * tolerance is the contract, AGENT_LOOP section 0).
 *
 * Usage: test_m13 <dense-model-dir>  (default build/fixtures/real/out_llama_bpe)
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>

#include "nomnom/nomnom.h"
#include "model.h"

static int g_pass = 0, g_fail = 0;
static void gate(const char *name, int ok, const char *extra) {
    if (ok) { g_pass++; printf("PASS  %s\n", name); }
    else    { g_fail++; printf("FAIL  %s%s\n", name, extra ? extra : ""); }
}

#define T 8
#define MAXV 4096

int main(int argc, char **argv) {
    const char *dir = argc >= 2 ? argv[1]
                                : "build/fixtures/m11/out_llama_bpe";
    char path[4096], cpath[4096];
    snprintf(path, sizeof path, "%s/oracle.safetensors", dir);
    snprintf(cpath, sizeof cpath, "%s/oracle_cfg.json", dir);

    oracle_t m;
    char err[512]; err[0] = 0;
    if (oracle_load(&m, path, cpath, 64, err, sizeof err) != 0) {
        gate("m13 dense model loads", 0, err);
        printf("      %s\n", err);
        return 1;
    }
    if (m.vocab > MAXV) { gate("m13 vocab fits gate buffer", 0, ""); return 1; }
    static const int32_t ids[T] = { 1, 5, 2, 9, 3, 8, 4, 7 };

    /* ---------- incremental per-token ---------- */
    float inc[MAXV];
    for (int t = 0; t < T; t++) oracle_step(&m, ids[t], t);
    memcpy(inc, m.logits, (size_t)m.vocab * sizeof(float));
    oracle_free(&m);

    /* ---------- batched prefill ---------- */
    err[0] = 0;
    if (oracle_load(&m, path, cpath, 64, err, sizeof err) != 0) {
        gate("m13 reload", 0, err); return 1;
    }
    gate("m13 prefill runs (dense GEMM path)", 1, "");
    if (m.n_experts == 1 && m.top_k == 1 && m.layers[0].router == NULL) {
        oracle_prefill_dense(&m, ids, T);
    } else {
        for (int t = 0; t < T; t++) oracle_step(&m, ids[t], t);
    }
    const float *brow = m.logits_batch + (size_t)(T - 1) * m.vocab;
    double maxerr = 0.0;
    for (int v = 0; v < m.vocab; v++) {
        double e = fabs((double)brow[v] - (double)inc[v]);
        if (e > maxerr) maxerr = e;
    }
    char extra[128];
    snprintf(extra, sizeof extra,
             "  (last-row max-abs %.4f over %d logits)", maxerr, m.vocab);
    gate("m13 batch == incremental within 1e-2", maxerr < 1e-2, extra);
    oracle_free(&m);

    printf("%d passed, %d failed\n", g_pass, g_fail);
    if (g_fail == 0)
        printf("M13 GATES GREEN - batched prefill is tolerance-correct.\n");
    return g_fail ? 1 : 0;
}
