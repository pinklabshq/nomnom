/* parity_probe - OLD vs NEW engine bit-parity on the same LCG prompt
 * (F2 acceptance): teacher-forced prefill + greedy decode; prints token
 * ids and a logits checksum for both engines. usage:
 *   parity_probe <oracle_dir> <nnq_file> <prompt_len> <n_gen>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nomnom/nomnom.h"
#include "model.h"
#include "engine.h"

static uint32_t lcg(uint32_t *s) { *s = *s * 1664525u + 1013904223u; return *s; }

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s <oracle_dir> <nnq> <P> <N>\n", argv[0]); return 2; }
    {   /* stage the config where both loaders agree: the oracle dir */
        char cmd[512]; snprintf(cmd, sizeof cmd, 
            "mkdir -p /tmp/nnq_parity_cfg && cp %s/oracle_cfg.json /tmp/nnq_parity_cfg/", argv[1]);
        if (system(cmd) != 0) return 2;
    }
    const int P = atoi(argv[3]), N = atoi(argv[4]);
    char err[512];
    char st_path[4096], cfg_path[4096];
    snprintf(st_path, sizeof st_path, "%s/oracle.safetensors", argv[1]);
    snprintf(cfg_path, sizeof cfg_path, "%s/oracle_cfg.json", argv[1]);

    /* ---- old engine ---- */
    oracle_t m;
    if (oracle_load(&m, st_path, "/tmp/nnq_parity_cfg/oracle_cfg.json", 2048, err, sizeof err) != 0) {
        fprintf(stderr, "old load failed: %s\n", err); return 1;
    }
    uint32_t seed = 0xC0FFEEu;
    int32_t *ids = malloc((size_t)(P + N) * sizeof(int32_t));
    for (int i = 0; i < P; i++) ids[i] = (int32_t)((lcg(&seed) >> 8) % (uint32_t)m.vocab);
    oracle_step(&m, ids[0], 0);
    printf("OLD l0..l4: %.6f %.6f %.6f %.6f %.6f\n", m.logits[0], m.logits[1], m.logits[2], m.logits[3], m.logits[4]);
    oracle_reset(&m);
    for (int i = 0; i < P; i++) oracle_step(&m, ids[i], i);
    unsigned long long chk_old = 1469598103934665603ull;
    double sum_old = 0;
    for (int i = 0; i < N; i++) {
        const int32_t nxt = nn_argmax(m.logits, m.vocab);
        chk_old = (chk_old ^ (unsigned long long)(uint32_t)nxt) * 1099511628211ull;
        printf("old tok[%d]=%d\n", i, nxt);
        if (i + 1 < N) oracle_step(&m, nxt, P + i);
    }
    for (int i = 0; i < m.vocab; i++) sum_old += m.logits[i];
    printf("old: fnv=%llx logits_sum=%.6f\n", chk_old, sum_old);
    oracle_free(&m);

    /* ---- new engine ---- */
    nn_engine_opts opts;
    memset(&opts, 0, sizeof opts);
    opts.path = argv[2];
    nn_engine_t *e = NULL;
    if (nn_engine_open(&e, &opts) != 0) {
        fprintf(stderr, "new open failed: %s\n", opts.err); return 1;
    }
    nn_engine_step(e, ids[0], 0);
    {
        const float *l0 = nn_engine_logits(e);
        printf("NEW l0..l4: %.6f %.6f %.6f %.6f %.6f\n", l0[0], l0[1], l0[2], l0[3], l0[4]);
    }
    for (int i = 0; i < P; i++)
        if (nn_engine_step(e, ids[i], i) != 0) return 1;
    unsigned long long chk_new = 1469598103934665603ull;
    double sum_new = 0;
    for (int i = 0; i < N; i++) {
        const int32_t nxt = nn_engine_argmax(e);
        chk_new = (chk_new ^ (unsigned long long)(uint32_t)nxt) * 1099511628211ull;
        printf("new tok[%d]=%d\n", i, nxt);
        if (i + 1 < N) nn_engine_step(e, nxt, P + i);
    }
    const float *lg = nn_engine_logits(e);
    const int vocab = nn_engine_vocab(e);
    for (int i = 0; i < vocab; i++) sum_new += lg[i];
    printf("new: fnv=%llx logits_sum=%.6f\n", chk_new, sum_new);
    printf("PARITY: %s\n", (chk_old == chk_new) ? "fnv EXACT" : "fnv DIFFERS");
    free(ids);
    nn_engine_close(e);
    return (chk_old == chk_new) ? 0 : 1;
}
