/* M6 gates - heterogeneous backends under the contract.
 *
 *  - the runtime probe must classify every available accelerator as EXACT
 *    or LOSSY (never silent)
 *  - EXACT backends must re-verify byte-equality on an INDEPENDENT dataset
 *  - the production dispatch (nn_matmul_bf16) stays on the CPU authority
 *    regardless of what accelerators exist
 *
 * Usage: test_m6
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "nomnom/nomnom.h"
#include "backend_het.h"

static int g_pass = 0, g_fail = 0;

static void gate(const char *name, int ok) {
    if (ok) { g_pass++; printf("PASS  %s\n", name); }
    else    { g_fail++; printf("FAIL  %s\n", name); }
}

int main(void) {
    const nn_accel_info_t info = nn_accel_try_enable();
    printf("accelerator: %s (%s)\n", info.name,
           info.status == NN_ACC_EXACT ? "EXACT" :
           info.status == NN_ACC_LOSSY ? "LOSSY" : "unavailable");

    if (!nn_accel_available()) {
        /* portable build with no accelerator: contract still satisfied */
        gate("no accelerator present -> nothing to substitute", 1);
    } else {
        gate("probe classifies accelerator (EXACT or LOSSY)",
             info.status == NN_ACC_EXACT || info.status == NN_ACC_LOSSY);
    }

    if (info.status != NN_ACC_NONE) {
        /* independent re-verification beyond the probe's inputs */
        enum { IN = 333, OUT = 17 };
        static float x[IN], yr[OUT], ya[OUT];
        static uint16_t W[IN * OUT];
        unsigned st = 20250824u;
        for (int i = 0; i < IN; i++)
            x[i] = ((int)((st = st * 1664525u + 1013904223u) >> 16) % 1999
                    - 999) / 991.0f;
        for (int i = 0; i < IN * OUT; i++) {
            uint16_t h = (uint16_t)(st >> 16);
            st = st * 1664525u + 1013904223u;
            if ((h & 0x7F80) == 0x7F80) h ^= 0x4000;
            W[i] = h;
        }
        nn_matmul_bf16_scalar(yr, x, W, IN, OUT);
        nn_matmul_bf16_accel(ya, x, W, IN, OUT);
        if (info.status == NN_ACC_EXACT) {
            gate("EXACT backend re-verifies byte-equality independently",
                 memcmp(yr, ya, sizeof yr) == 0);
        } else {
            /* LOSSY is allowed to diverge - but must be flagged as such,
             * which the probe already did. Nothing else to prove here. */
            gate("LOSSY backend flagged, divergence tolerated by contract",
                 memcmp(yr, ya, sizeof yr) != 0);
        }

        /* production dispatch stays CPU authority */
        static float yd[OUT];
        nn_matmul_bf16(yd, x, W, IN, OUT);
        gate("production dispatch still routes to CPU authority",
             memcmp(yd, yr, sizeof yr) == 0);
    }

    printf("%d passed, %d failed\n", g_pass, g_fail);
    if (g_fail == 0)
        printf("M6 GATES GREEN - acceleration never silently substitutes.\n");
    return g_fail ? 1 : 0;
}
