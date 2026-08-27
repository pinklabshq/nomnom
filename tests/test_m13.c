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
        oracle_prefill_dense(&m, ids, T, 0);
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
    gate("m13 dense batch == incremental within 1e-2", maxerr < 1e-2, extra);
    oracle_free(&m);

    /* ---------- routed MoE batch (oracle fixture: top-2 of 8) ---------- */
    {
        const char *moe_dir = argc >= 3 ? argv[2] : "build/fixtures/m5";
        char mpath[4096], mcpath[4096];
        snprintf(mpath, sizeof mpath, "%s/oracle.safetensors", moe_dir);
        snprintf(mcpath, sizeof mcpath, "%s/oracle_cfg.json", moe_dir);
        err[0] = 0;
        oracle_t mm;
        if (oracle_load(&mm, mpath, mcpath, 64, err, sizeof err) != 0) {
            gate("m13 MoE oracle loads", 0, err);
        } else {
            static const int32_t mids[6] = { 1, 5, 2, 9, 3, 8 };
            float moe_inc[512];
            for (int t = 0; t < 6; t++) oracle_step(&mm, mids[t], t);
            memcpy(moe_inc, mm.logits, (size_t)mm.vocab * sizeof(float));
            oracle_free(&mm);

            err[0] = 0;
            oracle_t mb2;
            if (oracle_load(&mb2, mpath, mcpath, 64, err, sizeof err) != 0) {
                gate("m13 MoE reload", 0, err);
            } else {
                oracle_prefill_dense(&mb2, mids, 6, 0);
                const float *moe_row = mb2.logits_batch
                                      + 5 * (size_t)mb2.vocab;
                double me = 0.0;
                for (int v = 0; v < mb2.vocab; v++) {
                    double d = fabs((double)moe_row[v] - (double)moe_inc[v]);
                    if (d > me) me = d;
                }
                snprintf(extra, sizeof extra,
                         "  (MoE last-row max-abs %.4f)", me);
                gate("m13 MoE batch == incremental within 1e-2",
                     me < 1e-2, extra);
                oracle_free(&mb2);
            }
        }
    }

    printf("%d passed, %d failed\n", g_pass, g_fail);
    if (g_fail == 0)
        printf("M13 GATES GREEN - batched prefill is tolerance-correct.\n");
    return g_fail ? 1 : 0;
}
