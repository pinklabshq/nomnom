/* M5 gates - end-to-end decode of the synthetic oracle.
 *
 * The trio (AGENTS.md M5): teacher-forcing == greedy-decode ==
 * incremental(KV+state), all EXACT - argmax has no tolerance concept.
 * Plus the budget ladder: resident experts vs ring-streamed experts MUST
 * produce byte-identical generations.
 *
 * Usage: test_m5 <m5-fixture-dir>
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

static void gate(const char *name, int ok) {
    if (ok) { g_pass++; printf("PASS  %s\n", name); }
    else    { g_fail++; printf("FAIL  %s\n", name); }
}

static const char *PROMPT = "nomnom: the quick brown fox ";
#define GEN 24
#define MAXT 128
#define MAXVOC 1024

static float inc_logits[MAXT * MAXVOC];   /* slot per fed position */

int main(int argc, char **argv) {
    char err[512];
    char path[4096], cpath[4096];
    if (argc < 2) { argv[1] = (char *)"build/fixtures/m5"; }

    const int plen = (int)strlen(PROMPT);
    const int T = plen + GEN;

    snprintf(path, sizeof path, "%s/oracle.safetensors", argv[1]);
    snprintf(cpath, sizeof cpath, "%s/oracle_cfg.json", argv[1]);

    /* ---------- resident instance: incremental greedy decode ---------- */
    err[0] = 0;
    oracle_t mr;
    if (oracle_load(&mr, path, cpath, MAXT, err, sizeof err) != 0) {
        fprintf(stderr, "resident load failed: %s\n", err); return 1;
    }
    int32_t gen_resident[GEN];
    int pos = 0;
    for (int i = 0; i < plen; i++) {
        const int32_t b = (int32_t)(unsigned char)PROMPT[i];
        oracle_step(&mr, b, pos);
        memcpy(inc_logits + (size_t)pos * mr.vocab, mr.logits,
               mr.vocab * sizeof(float));
        pos++;
    }
    for (int gi = 0; gi < GEN; gi++) {
        gen_resident[gi] = nn_argmax(mr.logits, mr.vocab);
        oracle_step(&mr, gen_resident[gi], pos);
        memcpy(inc_logits + (size_t)pos * mr.vocab, mr.logits,
               mr.vocab * sizeof(float));
        pos++;
    }
    printf("generated %d tokens (resident): %.*s\n", GEN, GEN,
           (const char *)gen_resident);
    /* ---------- teacher path: full recompute per position --------------- */
    {
        int32_t seq[MAXT];
        for (int i = 0; i < plen; i++)
            seq[i] = (int32_t)(unsigned char)PROMPT[i];
        for (int gi = 0; gi < GEN; gi++)
            seq[plen + gi] = gen_resident[gi];

        oracle_teacher_logits(&mr, seq, T);

        /* logits at position t predict token t+1: greedy consistency */
        int greedy_ok = 1;
        for (int t = plen - 1; t < T - 1 && greedy_ok; t++) {
            const int32_t want = seq[t + 1];
            if (nn_argmax(mr.teacher_out + (size_t)t * mr.vocab,
                          mr.vocab) != want)
                greedy_ok = 0;
        }
        gate("greedy decode == teacher-forcing argmax", greedy_ok);

        /* bit-exact logits vs the incremental path */
        const int cmp = memcmp(mr.teacher_out, inc_logits,
                               (size_t)T * mr.vocab * sizeof(float));
        gate("teacher-forcing logits BIT-IDENTICAL to incremental KV path",
             cmp == 0);
    }
    oracle_free(&mr);
    /* ---------- budget ladder: streamed experts vs resident ------------- */
    {
        err[0] = 0;
        oracle_t ms;
        if (oracle_load_streamed(&ms, path, cpath, MAXT, err, sizeof err) != 0) {
            gate("streamed instance loads", 0);
            printf("      %s\n", err);
        } else {
            int32_t gen_streamed[GEN];
            int pos2 = 0;
            for (int i = 0; i < plen; i++)
                oracle_step(&ms, (int32_t)(unsigned char)PROMPT[i], pos2++);
            for (int gi = 0; gi < GEN; gi++) {
                gen_streamed[gi] = nn_argmax(ms.logits, ms.vocab);
                oracle_step(&ms, gen_streamed[gi], pos2++);
            }
            gate("budget ladder: streamed == resident tokens byte-identical",
                 memcmp(gen_streamed, gen_resident, sizeof gen_resident) == 0);
            oracle_free(&ms);
        }
    }

    /* ---------- plain-text output through the byte vocabulary ----------- */
    {
        snprintf(path, sizeof path, "%s/../m5_gen.bin", argv[1]);
        FILE *f = fopen(path, "wb");
        fwrite(PROMPT, 1, plen, f);
        fwrite(gen_resident, 1, GEN, f);
        fclose(f);
        /* read back and compare - roundtrip property on generated text */
        FILE *f2 = fopen(path, "rb");
        char buf[MAXT];
        size_t rd = fread(buf, 1, T, f2);
        fclose(f2);
        gate("generated text roundtrips through files",
             rd == (size_t)T && memcmp(buf, PROMPT, plen) == 0 &&
             memcmp(buf + plen, gen_resident, GEN) == 0);
        printf("text: %.*s%.*s\n", plen, PROMPT, GEN,
               (const char *)gen_resident);
    }

    printf("%d passed, %d failed\n", g_pass, g_fail);
    if (g_fail == 0)
        printf("M5 GATES GREEN - decode is exact and budget-independent.\n");
    return g_fail ? 1 : 0;
}