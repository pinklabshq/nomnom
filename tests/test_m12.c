/* M12 gates - gap A M5: GQA (kv_heads < heads) validated against the
 * committed llama.cpp reference (tests/fixtures/llama_src_mix_gqa.bin).
 *
 * The GQA fixture is a synthetic Mixtral-shaped checkpoint with 2 heads
 * sharing ONE KV head (kv_rows < hidden). nomnom's group-shared KV path
 * must match llama.cpp within tolerance (measured ~3e-6).
 *
 * Usage: test_m12 <gqa-dir> <llama-gqa-fixture>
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

int main(int argc, char **argv) {
    const char *dir = argc >= 2 ? argv[1] : "build/fixtures/real/out_mix_gqa";
    const char *lfix = argc >= 3 ? argv[2]
                     : "tests/fixtures/llama_src_mix_gqa.bin";
    char path[4096], cpath[4096];
    snprintf(path, sizeof path, "%s/oracle.safetensors", dir);
    snprintf(cpath, sizeof cpath, "%s/oracle_cfg.json", dir);

    FILE *lf = fopen(lfix, "rb");
    unsigned int lT = 0, lV = 0;
    static float ref[4 * MAXV];
    int ref_ok = lf && fread(&lT, 4, 1, lf) == 1 &&
                 fread(&lV, 4, 1, lf) == 1 && lT == T && lV <= MAXV &&
                 fread(ref, sizeof(float), (size_t)lT * lV, lf)
                 == (size_t)lT * lV;
    if (lf) fclose(lf);
    if (!ref_ok) { printf("FAIL  m12 llama GQA reference readable\n"); return 1; }

    oracle_t m;
    char err[512]; err[0] = 0;
    if (oracle_load(&m, path, cpath, 64, err, sizeof err) != 0) {
        gate("m12 loads GQA checkpoint", 0, err);
        printf("      %s\n", err);
        return 1;
    }
    gate("m12 GQA dims (heads2 kv1 hd16)", m.n_heads == 2 &&
         m.kv_heads == 1 && m.head_dim == 16 && m.rope_on == 1, "");
    if (m.vocab != (int)lV) { gate("m12 vocab matches reference", 0, ""); return 1; }

    int agree = 0;
    double maxdiff = 0.0, meandiff = 0.0;
    for (int t = 0; t < T; t++) {
        oracle_step(&m, SEQ[t], t);
        const float *lg = m.logits, *rf = ref + t * (size_t)lV;
        int am_ll = 0, am_nn = 0;
        for (int i = 1; i < m.vocab; i++) {
            if (rf[i] > rf[am_ll]) am_ll = i;
            if (lg[i] > lg[am_nn]) am_nn = i;
        }
        if (am_ll == am_nn) agree++;
        for (int i = 0; i < m.vocab; i++) {
            const double d = fabs((double)lg[i] - (double)rf[i]);
            if (d > maxdiff) maxdiff = d;
            meandiff += d;
        }
    }
    meandiff /= (double)(T * m.vocab);
    char extra[128];
    snprintf(extra, sizeof extra,
             "  (argmax %d/%d, max-abs %.6f, mean %.6f)",
             agree, T, maxdiff, meandiff);
    gate("m12 GQA logits match llama.cpp (argmax 4/4, diff < 1e-3)",
         agree == T && maxdiff < 1e-3, extra);

    /* resident per-position logits for the streamed comparison */
    static float got[4 * MAXV];
    oracle_reset(&m);
    for (int i = 0; i < T; i++) {
        oracle_step(&m, SEQ[i], i);
        memcpy(got + i * (size_t)m.vocab, m.logits,
               (size_t)m.vocab * sizeof(float));
    }
    oracle_free(&m);

    /* streamed == resident on the GQA ring path */
    {
        err[0] = 0;
        oracle_t ms;
        if (oracle_load_streamed(&ms, path, cpath, 64, err, sizeof err) != 0) {
            gate("m12 streamed GQA load", 0, err);
        } else {
            float sgot[4 * MAXV];
            for (int i = 0; i < T; i++) {
                oracle_step(&ms, SEQ[i], i);
                memcpy(sgot + i * (size_t)ms.vocab, ms.logits,
                       (size_t)ms.vocab * sizeof(float));
            }
            const size_t nb = (size_t)T * (size_t)ms.vocab * sizeof(float);
            gate("m12 GQA streamed == resident logits BIT-IDENTICAL",
                 memcmp(sgot, got, nb) == 0, "");
            oracle_free(&ms);
        }
    }

    printf("%d passed, %d failed\n", g_pass, g_fail);
    if (g_fail == 0)
        printf("M12 GATES GREEN - GQA matches llama.cpp.\n");
    return g_fail ? 1 : 0;
}
