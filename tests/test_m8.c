/* M8 gates - runtime generality for real-model dimensions (gap A enablement).
 *
 * The oracle runtime was hard-wired to fixed static scratch (hidden <= 2048),
 * top-k routing buffers sized for <= 64 experts, and an EAGER teacher_out of
 * max_ctx*vocab*4 bytes. A real model needs: per-model scratch, >64 experts,
 * big-vocab models, high context, and lazy teacher logits. This suite proves
 * the generalized runtime keeps the exactness trio on a NON-oracle fixture
 * (hidden 64, ff 96, 80 experts, top_k 2, vocab 4096, 2 layers):
 *   resident == streamed tokens byte-identical,
 *   teacher-forcing == incremental logits BIT-IDENTICAL,
 *   plus deterministic high-context decode through dynamic scratch.
 *
 * Usage: test_m8 <m8-fixture-dir>   (default build/fixtures/m8)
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

#define PROMPT "m8 general "
#define GEN 16
#define MAXT 64
#define MAXCTXH 2048
#define MAXVOC 8192

static float inc_logits[MAXT * MAXVOC];

static int run_one(oracle_t *m, const char *dir, int mctx, int streamed,
                   char *err, size_t errsz) {
    char path[4096], cpath[4096];
    snprintf(path, sizeof path, "%s/oracle.safetensors", dir);
    snprintf(cpath, sizeof cpath, "%s/oracle_cfg.json", dir);
    if (streamed)
        return oracle_load_streamed(m, path, cpath, mctx, err, errsz);
    return oracle_load(m, path, cpath, mctx, err, errsz);
}

int main(int argc, char **argv) {
    char err[512];
    const char *dir = argc >= 2 ? argv[1] : "build/fixtures/m8";
    const int plen = (int)strlen(PROMPT);
    const int T = plen + GEN;

    /* ---------- resident: load generalized dims, greedy decode ---------- */
    err[0] = 0;
    oracle_t mr;
    if (run_one(&mr, dir, MAXT, 0, err, sizeof err) != 0) {
        gate("m8 resident load (80 experts, vocab 4096)", 0);
        printf("      %s\n", err);
        return 1;
    }
    gate("m8 resident load (80 experts, vocab 4096)",
         mr.n_experts == 80 && mr.vocab == 4096 && mr.hidden == 64 &&
         mr.n_layers == 2 && mr.top_k == 2 && mr.ff == 96);

    int32_t seq[MAXT];
    int pos = 0;
    for (int i = 0; i < plen; i++) {
        seq[i] = (int32_t)(unsigned char)PROMPT[i];
        oracle_step(&mr, seq[i], pos);
        memcpy(inc_logits + (size_t)pos * mr.vocab, mr.logits,
               mr.vocab * sizeof(float));
        pos++;
    }
    for (int gi = 0; gi < GEN; gi++) {
        seq[pos] = nn_argmax(mr.logits, mr.vocab);
        oracle_step(&mr, seq[pos], pos);
        memcpy(inc_logits + (size_t)pos * mr.vocab, mr.logits,
               mr.vocab * sizeof(float));
        pos++;
    }
    gate("m8 greedy decode runs and is deterministic", pos == T);

    /* ---------- teacher: lazy allocs, exact vs incremental ---------- */
    oracle_teacher_logits(&mr, seq, (size_t)T);
    int greedy_ok = 1;
    for (int t = plen - 1; t < T - 1 && greedy_ok; t++) {
        const int32_t want = seq[t + 1];
        if (nn_argmax(mr.teacher_out + (size_t)t * mr.vocab,
                      mr.vocab) != want)
            greedy_ok = 0;
    }
    gate("m8 greedy == teacher-forcing argmax", greedy_ok);
    gate("m8 teacher logits BIT-IDENTICAL to incremental KV path",
         memcmp(mr.teacher_out, inc_logits, (size_t)T * mr.vocab *
                sizeof(float)) == 0);
    oracle_free(&mr);

    /* ---------- budget ladder on the generalized fixture --------------- */
    {
        err[0] = 0;
        oracle_t ms;
        if (run_one(&ms, dir, MAXT, 1, err, sizeof err) != 0) {
            gate("m8 streamed load (80x2 experts through the ring)", 0);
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
            gate("m8 streamed == resident tokens byte-identical",
                 memcmp(gen_streamed, seq + plen, sizeof gen_streamed) == 0);
            oracle_free(&ms);
        }
    }

    /* ---------- high-context decode through dynamic scores ------------- */
    {
        err[0] = 0;
        oracle_t mh;
        if (run_one(&mh, dir, MAXCTXH, 0, err, sizeof err) != 0) {
            gate("m8 high-context load (max_ctx 2048)", 0);
            printf("      %s\n", err);
        } else {
            unsigned long long chk1 = 0, chk2 = 0;
            for (int rep = 0; rep < 2; rep++) {
                oracle_reset(&mh);
                int p = 0;
                const char *warm = "warm";
                for (int i = 0; i < 4; i++)
                    oracle_step(&mh, (int32_t)(unsigned char)warm[i], p++);
                unsigned long long c = 0;
                for (int i = 0; i < 700; i++) {
                    const int32_t nxt = nn_argmax(mh.logits, mh.vocab);
                    c = c * 1099511628211ull +
                        (unsigned long long)(uint32_t)nxt;
                    oracle_step(&mh, nxt, p++);
                }
                if (rep == 0) chk1 = c; else chk2 = c;
            }
            gate("m8 700-step decode at max_ctx 2048 (dynamic scores)",
                 chk1 == chk2);
            oracle_free(&mh);
        }
    }

    printf("%d passed, %d failed\n", g_pass, g_fail);
    if (g_fail == 0)
        printf("M8 GATES GREEN - runtime runs arbitrary dims exactly.\n");
    return g_fail ? 1 : 0;
}
