/* test_engine — Phase F0: the interface freeze compiles and refuses
 * loudly. Weightless (no checkpoints): CI-safe on Linux and macOS.
 *
 * What a plausible bug would survive if this test did not exist:
 *  - a class table with wrong tile bytes/geometry (packer + kernels
 *    would silently disagree about the artifact layout);
 *  - stubs that return 0/NULL silently (the A4 "stale write" failure
 *    mode: callers report success on unimplemented paths);
 *  - registry drift between register/get (kernel picked for the wrong
 *    class).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine.h"
#include "nnq.h"
#include "ops.h"
#include "kernels.h"
#include "arena.h"
#include "kv.h"
#include "exec_cpu.h"
#include "exec_gpu.h"

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (cond) printf("ok - %s\n", msg); \
    else { printf("FAIL - %s\n", msg); g_fail++; } \
} while (0)

int main(void)
{
    /* ---- class table geometry (the frozen .nnq v1 layout) ---- */
    CHECK(strcmp(nn_cls_table[NN_CLS_Q4A_G64_T4x64].name,
                 "Q4A_G64_T4x64") == 0, "q4 class named per plan 5.1");
    CHECK(nn_cls_table[NN_CLS_Q4A_G64_T4x64].tile_bytes == 144,
          "q4 tile = 144 B (128 nibble + 4x f16 scale+bias)");
    CHECK(nn_cls_table[NN_CLS_Q4A_G64_T4x64].in_mul == 64 &&
          nn_cls_table[NN_CLS_Q4A_G64_T4x64].out_mul == 4,
          "q4 requires in%64, out%4");
    CHECK(nn_cls_table[NN_CLS_I8_G32_T4x64].tile_bytes == 144,
          "int8 g32 tile = 144 B (128 int8 + 4x f32 scale)");
    CHECK(nn_cls_table[NN_CLS_I8_G32_T4x64].in_mul == 32,
          "int8 g32 requires in%32");
    CHECK(nn_cls_table[NN_CLS_BF16_T4x64].tile_bytes == 512,
          "bf16 4x64 tile = 512 B");

    /* bytes/weight cross-check against the roofline numbers in plan
     * 5.1: q15 1.544 G weights * 0.5625 = 0.868 GB/token class */
    {
        const double q4_bw = nn_cls_table[NN_CLS_Q4A_G64_T4x64].bytes_per_weight;
        CHECK(q4_bw == 0.5625, "q4 = 0.5625 B/weight (4.5 bits)");
        CHECK(nn_cls_table[NN_CLS_I8_G32_T4x64].bytes_per_weight == 1.125,
              "int8 g32 = 1.125 B/weight");
    }

    /* payload arithmetic: out=8960 in=1536 (q15 w1 shape) */
    {
        size_t i8 = nn_cls_payload_bytes(&nn_cls_table[NN_CLS_I8_G32_T4x64],
                                         8960, 1536);
        size_t q4 = nn_cls_payload_bytes(&nn_cls_table[NN_CLS_Q4A_G64_T4x64],
                                         8960, 1536);
        CHECK(i8 == 2240u * 48u * 144u, "int8 payload 2240x48 tiles");
        CHECK(q4 == 2240u * 24u * 144u, "q4 payload 2240x24 tiles");
        CHECK((double)q4 / (8960.0 * 1536.0) == 0.5625,
              "payload/elems == bytes_per_weight (no padding for %64/%4 dims)");
        /* non-divisible shapes still get a rounded pitch (the PACKER
         * refuses them; the arithmetic must not under-count) */
        size_t odd = nn_cls_payload_bytes(&nn_cls_table[NN_CLS_Q4A_G64_T4x64],
                                          8961, 1536);
        CHECK(odd > q4, "rounded pitch on out%%4!=0 shapes");
    }

    /* ---- kernel registry: register -> get, distinct slots ---- */
    {
        nn_kernels_t k;
        memset(&k, 0, sizeof k);
        k.gemv = (nn_gemv_fn)0x1;   /* marker; never called */
        CHECK(nn_kernels_register(NN_CLS_Q4A_G64_T4x64, NN_BE_CPU, &k) == 0,
              "register accepts a valid slot");
        const nn_kernels_t *g = nn_kernels_get(NN_CLS_Q4A_G64_T4x64,
                                               NN_BE_CPU);
        CHECK(g && g->gemv == (nn_gemv_fn)0x1, "get returns the slot");
        CHECK(nn_kernels_get(NN_CLS_I8_G32_T4x64, NN_BE_CPU) != g,
              "classes have distinct tables");
        CHECK(nn_kernels_get(NN_CLS_COUNT, NN_BE_CPU) == NULL &&
              nn_kernels_get(NN_CLS_BF16_RAW, NN_BE_COUNT) == NULL,
              "out-of-range lookups return NULL");
    }

    /* ---- stubs refuse loudly: -1, never silent success ---- */
    {
        nn_engine_opts opts;
        memset(&opts, 0, sizeof opts);
        opts.path = "nope.nnq";
        opts.err[0] = 0;
        nn_engine_t *e = NULL;
        int rc = nn_engine_open(&e, &opts);
        /* F0 contract: -1 AND a reason in opts.err (header promise:
         * "refusal reason, always set on -1") */
        CHECK(rc == -1, "open returns -1");
        CHECK(opts.err[0] != 0, "open sets err on refusal");
        CHECK(nn_engine_step(NULL, 0, 0) == -1, "step refuses");
        CHECK(nn_engine_prefill(NULL, NULL, 0, 0) == -1, "prefill refuses");
        CHECK(nn_engine_sync(NULL) == -1, "sync refuses");
        CHECK(nnq_open("nope.nnq", NULL) == -1, "nnq_open refuses");
        CHECK(nnq_verify(NULL) == -1, "nnq_verify refuses");
        CHECK(nn_oplist_build(NULL, NULL, NULL) == -1, "oplist refuses");
        CHECK(nn_arena_init(NULL, 0) == -1, "arena refuses");
        CHECK(nn_kv_init(NULL, 0, 0, 0, 1, 16384) == -1, "kv refuses");
        CHECK(nn_exec_cpu_create(NULL, NULL, NULL, NULL) == -1,
              "cpu executor refuses");
        CHECK(nn_exec_gpu_create(NULL, NULL, NULL, NULL) == -1,
              "gpu executor refuses");
    }

    /* ---- arena plan is a pure, sane function of the config ---- */
    {
        size_t small = nn_arena_plan(512, 2048, 151936, 1536, 8960, 1);
        size_t tiny  = nn_arena_plan(1, 64, 256, 64, 96, 1);
        CHECK(small > 0 && small > tiny,
              "arena plan scales with T/ctx/vocab");
        (void)small; (void)tiny;
    }

    if (g_fail) {
        printf("test_engine: %d FAILURES\n", g_fail);
        return 1;
    }
    printf("test_engine: all green\n");
    return 0;
}
