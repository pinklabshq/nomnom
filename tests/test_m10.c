/* M10 gates - gap A M3: llama.cpp logit parity on a REAL-SHAPED Mixtral.
 *
 * nomnom's converted (bf16) runtime output for token ids [1,5,2,9] must
 * match llama.cpp's f32 output on the SAME synthetic Mixtral checkpoint
 * (deterministic, fan-in-scaled weights; recorded once via
 * tools/record_llama_logits.sh -> tests/fixtures/llama_src_mix_f32.bin).
 *
 * This validates end-to-end: config dims / tensor names / F32->BF16 /
 * multi-head attention / RoPE (theta 1e6) / learned norms / SWiGLU MoE
 * routing / lm_head - against an INDEPENDENT implementation.
 *
 * Usage: test_m10 <real-fixtures-dir> <llama-logits-fixture>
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

static const int32_t SEQ[4] = { 1, 5, 2, 9 };
#define T 4
#define MAXV 256

static double g_maxdiff = 0.0, g_meandiff = 0.0;
static int g_agree = 0;

static void run_and_compare(oracle_t *m, const float *ref, int vocab,
                            float *got) {
    for (int t = 0; t < T; t++) {
        oracle_step(m, SEQ[t], t);
        const float *lg = m->logits;
        if (got)
            memcpy(got + t * (size_t)vocab, lg, (size_t)vocab * sizeof(float));
        const float *rf = ref + t * (size_t)vocab;
        int am_ll = 0, am_nn = 0;
        for (int i = 1; i < vocab; i++) {
            if (rf[i] > rf[am_ll]) am_ll = i;
            if (lg[i] > lg[am_nn]) am_nn = i;
        }
        if (am_ll == am_nn) g_agree++;
        for (int i = 0; i < vocab; i++) {
            const double d = fabs((double)lg[i] - (double)rf[i]);
            if (d > g_maxdiff) g_maxdiff = d;
            g_meandiff += d;
        }
    }
    g_meandiff /= (double)(T * vocab);
}

int main(int argc, char **argv) {
    const char *dir = argc >= 2 ? argv[1] : "build/fixtures/real/out_mix_f32";
    const char *lfix = argc >= 3 ? argv[2]
                   : "tests/fixtures/llama_src_mix_f32.bin";
    char path[4096], cpath[4096];
    snprintf(path, sizeof path, "%s/oracle.safetensors", dir);
    snprintf(cpath, sizeof cpath, "%s/oracle_cfg.json", dir);

    /* ---- read committed llama.cpp reference ---- */
    FILE *lf = fopen(lfix, "rb");
    unsigned int lT = 0, lV = 0;
    static float ref[4 * MAXV];
    int ref_ok = lf && fread(&lT, 4, 1, lf) == 1 &&
                 fread(&lV, 4, 1, lf) == 1 && lT == T && lV <= MAXV &&
                 fread(ref, sizeof(float), (size_t)lT * lV, lf)
                 == (size_t)lT * lV;
    if (lf) fclose(lf);
    if (!ref_ok) {
        printf("FAIL  m10 llama.cpp reference fixture readable\n");
        return 1;
    }

    /* ---- dims read (refuse-to-guess) ---- */
    oracle_t m;
    char err[512]; err[0] = 0;
    if (oracle_load(&m, path, cpath, 64, err, sizeof err) != 0) {
        gate("m10 loads converted Mixtral", 0, err);
        printf("      %s\n", err);
        return 1;
    }
    gate("m10 dims (heads2 hd16 rope1e6 ffn3 exp8 topk2 silu)",
         m.n_heads == 2 && m.head_dim == 16 && m.rope_on == 1 &&
         m.rope_theta > 999000.0f && m.ffn_matrices == 3 &&
         m.n_experts == 8 && m.top_k == 2 && m.activation == 1, "");
    if (m.vocab != (int)lV) {
        gate("m10 vocab matches reference", 0, "");
        oracle_free(&m);
        return 1;
    }

    static float got[4 * MAXV];
    run_and_compare(&m, ref, m.vocab, got);
    char extra[128];
    snprintf(extra, sizeof extra,
             "  (argmax %d/%d, max-abs %.6f, mean %.6f)",
             g_agree, T, g_maxdiff, g_meandiff);
    /* measured ~3e-6 with fan-in-scaled weights; 1e-3 bound is defensive */
    gate("m10 logits match llama.cpp (argmax 4/4, diff < 1e-3)",
         g_agree == T && g_maxdiff < 1e-3, extra);
    oracle_free(&m);

    /* ---- streamed == resident on the SWiGLU MoE path ---- */
    {
        err[0] = 0;
        oracle_t ms;
        if (oracle_load_streamed(&ms, path, cpath, 64, err, sizeof err) != 0) {
            gate("m10 streamed load (8 experts x w3 ring)", 0, err);
        } else {
            static float sgot[4 * MAXV];
            run_and_compare(&ms, ref, ms.vocab, sgot);
            const size_t nb = (size_t)T * (size_t)ms.vocab * sizeof(float);
            gate("m10 streamed logits BIT-IDENTICAL to resident",
                 memcmp(sgot, got, nb) == 0, "");
            oracle_free(&ms);
        }
    }

    printf("%d passed, %d failed\n", g_pass, g_fail);
    if (g_fail == 0)
        printf("M10 GATES GREEN - nomnom matches llama.cpp on a real MoE.\n");
    return g_fail ? 1 : 0;
}
