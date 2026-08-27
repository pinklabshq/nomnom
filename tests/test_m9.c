/* M9 gates - M2 real-model generalization (multi-head + RoPE + learned
 * norms + SWiGLU/activation) verified against an INDEPENDENT float64
 * python reference (tools/gen_m9_fixture.py -> logits_ref.bin).
 *
 * Fixture: 1 layer, hidden 8, heads 2, head_dim 4, kv 2, rope_theta 10000,
 * silu SWiGLU (ffn_matrices=3), learned input/post/final gammas, vocab 16.
 * The float32 C path must reproduce the float64 reference within a
 * tolerance printed honestly (bit-identity is NOT expected here - bf16
 * weights with different accumulation order; correctness-within-tolerance
 * is the contract per AGENT_LOOP section 0).
 *
 * Usage: test_m9 <m9-fixture-dir>   (default build/fixtures/m9)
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

static int run_seq(oracle_t *m, const int32_t *seq, size_t T, float *out) {
    /* out[T*vocab]: logits captured after every position (like teacher)
     * so the reference covers the whole sequence, not just the end */
    for (size_t t = 0; t < T; t++) {
        oracle_step(m, seq[t], (int)t);
        if (out)
            memcpy(out + t * (size_t)m->vocab, m->logits,
                   (size_t)m->vocab * sizeof(float));
    }
    return m->vocab;
}

int main(int argc, char **argv) {
    char err[512];
    const char *dir = argc >= 2 ? argv[1] : "build/fixtures/m9";
    char path[4096], cpath[4096], rpath[4096];
    snprintf(path, sizeof path, "%s/oracle.safetensors", dir);
    snprintf(cpath, sizeof cpath, "%s/oracle_cfg.json", dir);
    snprintf(rpath, sizeof rpath, "%s/logits_ref.bin", dir);

    static const int32_t SEQ[4] = { 1, 5, 2, 9 };
    const int T = 4;

    /* ---------- dims read from config (refuse-to-guess) ---------- */
    oracle_t m;
    err[0] = 0;
    if (oracle_load(&m, path, cpath, 64, err, sizeof err) != 0) {
        gate("m9 loads (multi-head + rope + swiglu)", 0, err);
        fprintf(stderr, "      %s\n", err);
        return 1;
    }
    gate("m9 dims read (heads2 hd4 ffn3 rope1 exp2 topk1)",
         m.n_heads == 2 && m.head_dim == 4 && m.ffn_matrices == 3 &&
         m.rope_on == 1 && m.n_experts == 2 && m.top_k == 1 &&
         m.activation == 1, "");

    /* ---------- logits vs independent float64 reference ---------- */
    float got[4 * 16];
    run_seq(&m, SEQ, T, got);
    FILE *rf = fopen(rpath, "rb");
    unsigned int nseq = 0;
    float ref[4 * 16];
    int ref_ok = rf && fread(&nseq, 4, 1, rf) == 1 && nseq == (unsigned)T &&
                 fread(ref, sizeof(float), (size_t)T * (size_t)m.vocab, rf)
                 == (size_t)T * (size_t)m.vocab;
    if (rf) fclose(rf);
    if (!ref_ok) {
        gate("m9 reference file present", 0, "");
        oracle_free(&m);
        return 1;
    }
    double maxerr = 0.0, sumerr = 0.0;
    size_t n = (size_t)T * (size_t)m.vocab;
    for (size_t i = 0; i < n; i++) {
        double e = fabs((double)got[i] - (double)ref[i]);
        if (e > maxerr) maxerr = e;
        sumerr += e;
    }
    char extra[160];
    snprintf(extra, sizeof extra,
             "  (max-abs err %.4f, mean %.4f over %zu logits)",
             maxerr, sumerr / (double)n, n);
    /* tolerance: bf16 weights + f32-vs-f64 accumulation on 8-dim vectors;
     * 5e-2 is deliberately loose vs the ~1e-3 drift expected, documented */
    gate("m9 logits match float64 reference within 5e-2", maxerr < 5e-2,
         extra);
    printf("      ref[last 4]=%.4f %.4f %.4f %.4f got=%.4f %.4f %.4f %.4f\n",
           ref[n - 4], ref[n - 3], ref[n - 2], ref[n - 1],
           got[n - 4], got[n - 3], got[n - 2], got[n - 1]);
    oracle_free(&m);

    /* ---------- streamed == resident bit-identical ---------- */
    {
        err[0] = 0;
        oracle_t ms;
        if (oracle_load_streamed(&ms, path, cpath, 64, err, sizeof err) != 0) {
            gate("m9 streamed load (SWiGLU experts through the ring)", 0, err);
        } else {
            float sgot[4 * 16];
            run_seq(&ms, SEQ, T, sgot);
            gate("m9 streamed == resident logits BIT-IDENTICAL",
                 memcmp(sgot, got, sizeof got) == 0, "");
            oracle_free(&ms);
        }
    }

    printf("%d passed, %d failed\n", g_pass, g_fail);
    if (g_fail == 0)
        printf("M9 GATES GREEN - real-model runtime verified vs reference.\n");
    return g_fail ? 1 : 0;
}
