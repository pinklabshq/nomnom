/* tools/gemm_bench.c - GEMM engine rates on THIS machine (iteration 47;
 * B1 = iteration 49 added the scheduler variants).
 *
 * Times Y[T x out] = X[T x in] . W[out x in]^T on real model shapes, 5 modes
 * INTERLEAVED per shape so comparisons share thermal state:
 *   gpu-split   : default (split hi+lo activations, reference class, on the
 *                 single-buffer 16 KB scheduler that won the B1 A/B)
 *   gpu-bf16    : NN_METAL_GEMM=bf16 (single pass, tolerance class)
 *   gpu-dbsplit : NN_METAL_GEMM=dbsplit (double-buffered 32 KB retainer)
 *   gpu-dbbf16  : NN_METAL_GEMM=dbbf16
 *   gpu-cblas   : accelerate matmul_f32_T on the pre-widened f32 weights
 * Prints ms per GEMM (best of reps) and effective TFLOP/s. Weights live in a
 * page-aligned registered region (zero-copy), X/Y likewise - the same setup
 * the engine uses. Usage: gemm_bench [T] [reps]   (default T=512, reps=5)
 */
#include "backend.h"
#include "metal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static void *palloc(size_t bytes) { long ps = sysconf(_SC_PAGESIZE); void *p = NULL; size_t pb = (bytes + ps - 1) / ps * ps; if (posix_memalign(&p, (size_t)ps, pb)) return NULL; return p; }
static float frand(uint32_t *s) { *s = *s * 1664525u + 1013904223u; return ((float)((*s >> 8) & 0xFFFF) / 65535.0f) - 0.5f; }

typedef struct { const char *model; int in, out; } shape_t;

int main(int argc, char **argv) {
    const int T = argc > 1 ? atoi(argv[1]) : 512;
    const int reps = argc > 2 ? atoi(argv[2]) : 5;
    const shape_t shapes[] = {
        {"q15 w1/w3", 1536, 8960}, {"q15 w2", 8960, 1536}, {"q15 lm_head", 1536, 151936},
        {"smol w1/w3", 576, 1536}, {"smol w2", 1536, 576}, {"smol lm_head", 576, 49152},
    };
    const nn_backend_t *metal = nn_backend_get("metal");
    const nn_backend_t *accel = nn_backend_get("accelerate");
    const int have_gpu = metal && metal->available && metal->available() && metal->matmul_bf16_T;
    printf("gemm_bench: T=%d reps=%d  gpu=%s accelerate=%s\n", T, reps, have_gpu ? "yes" : "no", accel ? "yes" : "no");
    printf("%-14s %6s %7s | %-20s %-20s %-20s %-20s %-20s\n", "shape", "in", "out",
           "gpu-split ms (TF/s)", "gpu-bf16 ms (TF/s)", "gpu-sb-split ms (TF/s)",
           "gpu-sbbf16 ms (TF/s)", "gpu-cblas ms (TF/s)");
    uint32_t seed = 0xC0FFEEu;
    for (size_t si = 0; si < sizeof shapes / sizeof shapes[0]; si++) {
        const int in = shapes[si].in, out = shapes[si].out;
        const size_t wn = (size_t)in * out;
        uint16_t *Wb = palloc(wn * sizeof(uint16_t));
        float *Wf = palloc(wn * sizeof(float));
        float *X = palloc((size_t)T * in * sizeof(float));
        float *Y = palloc((size_t)T * out * sizeof(float));
        if (!Wb || !Wf || !X || !Y) { fprintf(stderr, "oom\n"); return 1; }
        for (size_t i = 0; i < wn; i++) { uint16_t h = (uint16_t)(0x3C00 | ((seed = seed * 1664525u + 1013904223u) >> 25)); if (seed & 0x100) h |= 0x8000; Wb[i] = h; union { uint32_t u; float f; } c; c.u = (uint32_t)h << 16; Wf[i] = c.f; }
        for (size_t i = 0; i < (size_t)T * in; i++) X[i] = frand(&seed);
        nn_metal_register_region(Wb, wn * sizeof(uint16_t));
        nn_metal_register_region(X, (size_t)T * in * sizeof(float));
        nn_metal_register_region(Y, (size_t)T * out * sizeof(float));
        const double flop = 2.0 * T * (double)in * out;
        /* 4 engine variants interleaved so they share thermal state:
           0 = split hi+lo double-buffered (reference class, default)
           1 = single-pass bf16 double-buffered (NN_METAL_GEMM=bf16)
           2 = split hi+lo single-buffer 16 KB (NN_METAL_GEMM=sbsplit)
           3 = single-pass single-buffer (NN_METAL_GEMM=sbbf16) */
        double best[5] = {1e30, 1e30, 1e30, 1e30, 1e30};
        const char *ge[4] = { NULL, "bf16", "dbsplit", "dbbf16" };
        for (int mode = 0; mode < 5; mode++) {
            for (int r = 0; r < reps + 1; r++) {   /* first = warm-up */
                int rc;
                double t0 = now();
                if (!have_gpu) break;
                if (mode == 4) {
                    if (!accel) break;
                    rc = accel->matmul_f32_T(Y, X, Wf, in, out, T);
                } else {
                    if (ge[mode]) setenv("NN_METAL_GEMM", ge[mode], 1); else unsetenv("NN_METAL_GEMM");
                    rc = metal->matmul_bf16_T(Y, X, Wb, in, out, T);
                    unsetenv("NN_METAL_GEMM");
                }
                double dt = now() - t0;
                if (rc != 0) { best[mode] = -1; break; }
                if (r > 0 && dt < best[mode]) best[mode] = dt;
            }
        }
        char cs[5][32];
        for (int mode = 0; mode < 5; mode++) {
            if (best[mode] < 0) snprintf(cs[mode], 32, "declined"); else if (best[mode] > 1e29) snprintf(cs[mode], 32, "n/a");
            else snprintf(cs[mode], 32, "%7.2f (%5.2f)", best[mode] * 1e3, flop / best[mode] * 1e-12);
        }
        printf("%-14s %6d %7d | %-20s %-20s %-20s %-20s %-20s\n", shapes[si].model, in, out,
               cs[0], cs[1], cs[2], cs[3], cs[4]);
        nn_metal_unregister_region(Wb); nn_metal_unregister_region(X); nn_metal_unregister_region(Y);
        free(Wb); free(Wf); free(X); free(Y);
    }
    return 0;
}
