/* tests/test_metal.c - PR41 Metal MPS backend correctness gates.
 *
 * Verifies the registered "metal" backend computes matmul_f32 / matmul_f32_T
 * against an independent double-accumulation reference and against the cpu
 * backend. Tolerance-class (GPU fp32 kernel); SKIPs cleanly on builds where
 * Metal is unavailable (portable C stub on Linux).
 *
 * Run: ./build/test_metal
 */
#include "nomnom/nomnom.h"
#include "backend.h"
#include "metal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>

static int fails = 0, checks = 0;

static void chk(const char *name, int ok)
{
    printf("  %-58s %s\n", name, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    checks++;
}

/* independent reference: double accumulation over exact f32 products */
static void ref_gemv(float *y, const float *x, const float *W, int in, int out)
{
    int o, i;
    for (o = 0; o < out; o++) {
        double s = 0.0;
        for (i = 0; i < in; i++)
            s += (double)W[(size_t)o * in + i] * (double)x[i];
        y[o] = (float)s;
    }
}

static void ref_gemm_T(float *Y, const float *X, const float *W,
                       int in, int out, int T)
{
    int t, o, i;
    for (t = 0; t < T; t++)
        for (o = 0; o < out; o++) {
            double s = 0.0;
            for (i = 0; i < in; i++)
                s += (double)W[(size_t)o * in + i] * (double)X[(size_t)t * in + i];
            Y[(size_t)t * out + o] = (float)s;
        }
}

static float frand(uint32_t *st)
{
    *st = *st * 1664525u + 1013904223u;
    return ((float)((*st >> 8) & 0xFFFF) / 65535.0f) - 0.5f;
}

static uint32_t fru32(uint32_t *st)   /* raw random bits (for bf16 weights) */
{
    *st = *st * 1664525u + 1013904223u;
    return *st;
}

static float maxerr(const float *a, const float *b, size_t n)
{
    float m = 0.0f;
    size_t i;
    for (i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

int main(void)
{
    const nn_backend_t *metal = nn_backend_get("metal");
    chk("metal backend registered", metal != NULL);
    if (!metal) return 1;
    if (!(metal->available && metal->available())) {
        /* CI runners are VMs without a Metal GPU device (and Linux builds
         * use the portable stub): absence is a clean SKIP, not a gate
         * failure. Real Metal machines still run the full suite below. */
        printf("  metal reports available on this machine   SKIP (no Metal device)\n");
        printf("SKIP test_metal: Metal unavailable (portable stub build)\n");
        printf("test_metal: %d checks, 0 FAILED (skipped)\n", checks);
        return 0;
    }
    chk("metal reports available on this machine",
        metal->available && metal->available());

    uint32_t seed = 0x1234ABCDu;

    /* --- matmul_f32: y[out] = Wf[out][in] x[in] --- */
    {
        static const struct { int in, out; } sizes[] = {
            {64, 128}, {128, 128}, {7, 3}, {1, 1}, {512, 256}
        };
        size_t si;
        for (si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++) {
            const int in = sizes[si].in, out = sizes[si].out;
            float *W = malloc((size_t)in * out * sizeof(float));
            float *x = malloc((size_t)in * sizeof(float));
            float *yr = malloc((size_t)out * sizeof(float));
            float *yc = malloc((size_t)out * sizeof(float));
            float *ym = malloc((size_t)out * sizeof(float));
            int i;
            for (i = 0; i < in * out; i++) W[i] = frand(&seed);
            for (i = 0; i < in; i++) x[i] = frand(&seed);
            ref_gemv(yr, x, W, in, out);

            nn_backend_select("cpu");
            int rc_c = nn_backend_matmul_f32(yc, x, W, in, out);
            nn_backend_select("metal");
            int rc_m = nn_backend_matmul_f32(ym, x, W, in, out);

            char name[128];
            snprintf(name, sizeof(name),
                     "matmul_f32 %dx%d: rc ok (cpu=%d metal=%d)", in, out, rc_c, rc_m);
            chk(name, rc_c == 0 && rc_m == 0);
            snprintf(name, sizeof(name),
                     "matmul_f32 %dx%d: metal vs cpu ref, maxerr=%.2e", in, out,
                     maxerr(ym, yr, (size_t)out));
            chk(name, maxerr(ym, yr, (size_t)out) < 5e-4f);
            {
                int nonzero = 0;
                for (int zi = 0; zi < out; zi++)
                    if (fabsf(ym[zi]) > 1e-6f) { nonzero = 1; break; }
                snprintf(name, sizeof(name),
                         "matmul_f32 %dx%d: output nonzero", in, out);
                chk(name, nonzero);
            }
            free(W); free(x); free(yr); free(yc); free(ym);
        }
    }

    /* --- matmul_f32_T: Y[T][out] = X[T][in] Wf^T --- */
    {
        static const struct { int in, out, T; } sizes[] = {
            {64, 128, 5}, {17, 25, 8}, {1, 1, 3}, {33, 9, 2}
        };
        size_t si;
        for (si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++) {
            const int in = sizes[si].in, out = sizes[si].out, T = sizes[si].T;
            float *W = malloc((size_t)in * out * sizeof(float));
            float *X = malloc((size_t)T * in * sizeof(float));
            float *Yr = malloc((size_t)T * out * sizeof(float));
            float *Ym = malloc((size_t)T * out * sizeof(float));
            int i;
            for (i = 0; i < in * out; i++) W[i] = frand(&seed);
            for (i = 0; i < T * in; i++) X[i] = frand(&seed);
            ref_gemm_T(Yr, X, W, in, out, T);

            nn_backend_select("metal");
            int rc_m = nn_backend_matmul_f32_T(Ym, X, W, in, out, T);

            char name[128];
            snprintf(name, sizeof(name),
                     "matmul_f32_T %dx%dx%d: rc=%d", in, out, T, rc_m);
            chk(name, rc_m == 0);
            snprintf(name, sizeof(name),
                     "matmul_f32_T %dx%dx%d: vs ref, maxerr=%.2e", in, out, T,
                     maxerr(Ym, Yr, (size_t)T * out));
            chk(name, maxerr(Ym, Yr, (size_t)T * out) < 5e-4f);
            free(W); free(X); free(Yr); free(Ym);
        }
    }

    /* --- Phase 2b: custom bf16-widening GEMV shader (-matmul_bf16) ---
     * bf16 -> f32 is an EXACT left shift; per-row f32 accumulation on GPU
     * is deterministic and tolerance-class vs the double reference. Covers
     * the fallback for tiny rows (metal returns -1 -> CPU path used). */
    {
        int shrdy = nn_metal_shader_ready();
        if (shrdy) {
            static const struct { int in, out; } sizes[] = {
                {64, 32}, {1536, 64}, {896, 128}, {512, 512}
            };
            size_t si;
            for (si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++) {
                const int in = sizes[si].in, out = sizes[si].out;
                uint16_t *Wb = malloc((size_t)in * out * sizeof(uint16_t));
                float *Wf = malloc((size_t)in * out * sizeof(float));
                float *x = malloc((size_t)in * sizeof(float));
                float *yr = malloc((size_t)out * sizeof(float));
                float *ym = malloc((size_t)out * sizeof(float));
                int i;
                for (i = 0; i < in * out; i++) {
                    /* realistic magnitudes: exponent ~2^-7, random mantissa +
                     * random sign; widening is exact so Wf == kernel value */
                    uint16_t h = (uint16_t)(0x3800 | (fru32(&seed) & 0x07FF));
                    if (fru32(&seed) & 1) h |= 0x8000;
                    Wb[i] = h;
                    union { uint32_t u; float f; } cv;
                    cv.u = (uint32_t)h << 16;
                    Wf[i] = cv.f;
                }
                for (i = 0; i < in; i++) x[i] = frand(&seed);
                ref_gemv(yr, x, Wf, in, out);

                nn_backend_select("metal");
                const nn_backend_t *meb = nn_backend_get("metal");
                int rc = meb->matmul_bf16(ym, x, Wb, in, out);   /* real GPU */
                char name[128];
                snprintf(name, sizeof name, "bf16 shader %dx%d: rc=%d", in, out, rc);
                chk(name, rc == 0);
                snprintf(name, sizeof name,
                         "bf16 shader %dx%d: vs ref, maxerr=%.2e", in, out,
                         maxerr(ym, yr, (size_t)out));
                chk(name, maxerr(ym, yr, (size_t)out) < 5e-4f);
                if (maxerr(ym, yr, (size_t)out) >= 5e-4f) {
                    for (i = 0; i < 4; i++)
                        fprintf(stderr, "B16 %dx%d got[%d]=%g ref[%d]=%g h=%04x x[%d]=%g\n",
                                in, out, i, ym[i], i, yr[i],
                                Wb[i], i, x[i]);
                }
                free(Wb); free(Wf); free(x); free(yr); free(ym);
            }
            /* tiny rows fall back through dispatch to the CPU backend */
            {
                const int in = 8, out = 4;
                float *Wf = malloc((size_t)in * out * sizeof(float));
                float *x = malloc((size_t)in * sizeof(float));
                float *yr = malloc((size_t)out * sizeof(float));
                float *ym = malloc((size_t)out * sizeof(float));
                uint16_t *Wb = malloc((size_t)in * out * sizeof(uint16_t));
                int i;
                for (i = 0; i < in * out; i++) {
                    uint16_t h = (uint16_t)(0x3800 | (fru32(&seed) & 0x07FF));
                    if (fru32(&seed) & 1) h |= 0x8000;
                    Wb[i] = h;
                    union { uint32_t u; float f; } cv;
                    cv.u = (uint32_t)h << 16;
                    Wf[i] = cv.f;
                }
                for (i = 0; i < in; i++) x[i] = frand(&seed);
                ref_gemv(yr, x, Wf, in, out);
                nn_backend_select("metal");
                const nn_backend_t *meb2 = nn_backend_get("metal");
                int rc = meb2->matmul_bf16(ym, x, Wb, in, out);
                chk("bf16 tiny rc==-1 (GPU skipped)", rc == -1);
                nn_backend_select("cpu");
                const nn_backend_t *cpb = nn_backend_get("cpu");
                (void)cpb->matmul_bf16(ym, x, Wb, in, out);
                chk("bf16 tiny CPU fallback correct",
                    maxerr(ym, yr, (size_t)out) < 5e-4f);
                free(Wf); free(x); free(yr); free(ym); free(Wb);
            }
        }
    }

    /* --- Phase 2: custom simdgroup_float8x8 shader path ---
     * matmul_f32_T on dims that are multiples of 8 routes through the
     * runtime-compiled shader (not MPS). Meta-gate: shader must be online
     * on an Apple device, and results must still match the reference. */
    {
        int shrdy = nn_metal_shader_ready();
        chk("custom shader online (Apple)", shrdy == 1);
        if (shrdy) {
            static const struct { int in, out, T; } sizes[] = {
                {64, 128, 16}, {896, 4864, 8}, {32, 32, 8}, {512, 256, 32}
            };
            size_t si;
            for (si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++) {
                const int in = sizes[si].in, out = sizes[si].out, T = sizes[si].T;
                float *W = malloc((size_t)in * out * sizeof(float));
                float *X = malloc((size_t)T * in * sizeof(float));
                float *Yr = malloc((size_t)T * out * sizeof(float));
                float *Ys = malloc((size_t)T * out * sizeof(float));
                int i;
                for (i = 0; i < in * out; i++) W[i] = frand(&seed);
                for (i = 0; i < T * in; i++) X[i] = frand(&seed);
                ref_gemm_T(Yr, X, W, in, out, T);
                nn_backend_select("metal");
                int rc = nn_backend_matmul_f32_T(Ys, X, W, in, out, T);
                char name[128];
                snprintf(name, sizeof name,
                         "shader f32_T %dx%dx%d: rc=%d", in, out, T, rc);
                chk(name, rc == 0);
                snprintf(name, sizeof name,
                         "shader f32_T %dx%dx%d: vs ref, maxerr=%.2e", in, out, T,
                         maxerr(Ys, Yr, (size_t)T * out));
                chk(name, maxerr(Ys, Yr, (size_t)T * out) < 5e-4f);
                free(W); free(X); free(Yr); free(Ys);
            }
        }
    }

    /* --- NN_METAL_MM=mps knob: on a tile-friendly shape the shader and the
     * MPS fallback must BOTH be reachable and both match the reference (the
     * knob is read per call, so it can be toggled inside one process). --- */
    {
        int shrdy = nn_metal_shader_ready();
        if (shrdy) {
            const int in = 128, out = 256, T = 16;
            float *W = malloc((size_t)in * out * sizeof(float));
            float *X = malloc((size_t)T * in * sizeof(float));
            float *Yr = malloc((size_t)T * out * sizeof(float));
            float *Ys = malloc((size_t)T * out * sizeof(float));
            float *Ym = malloc((size_t)T * out * sizeof(float));
            int i;
            for (i = 0; i < in * out; i++) W[i] = frand(&seed);
            for (i = 0; i < T * in; i++) X[i] = frand(&seed);
            ref_gemm_T(Yr, X, W, in, out, T);
            nn_backend_select("metal");
            unsetenv("NN_METAL_MM");
            int rc_s = nn_backend_matmul_f32_T(Ys, X, W, in, out, T);
            setenv("NN_METAL_MM", "mps", 1);
            int rc_m = nn_backend_matmul_f32_T(Ym, X, W, in, out, T);
            unsetenv("NN_METAL_MM");
            chk("NN_METAL_MM knob: shader rc==0 and mps rc==0", rc_s == 0 && rc_m == 0);
            chk("NN_METAL_MM knob: shader path vs ref < 5e-4",
                maxerr(Ys, Yr, (size_t)T * out) < 5e-4f);
            chk("NN_METAL_MM knob: mps path vs ref < 5e-4",
                maxerr(Ym, Yr, (size_t)T * out) < 5e-4f);
            /* the two GPU paths are different kernels: they must agree to
             * reorder-class tolerance but need not be bit-identical */
            chk("NN_METAL_MM knob: shader vs mps agree < 5e-4",
                maxerr(Ys, Ym, (size_t)T * out) < 5e-4f);
            free(W); free(X); free(Yr); free(Ys); free(Ym);
        }
    }

    /* --- zero-copy path: page-aligned Wf must give the same result --- */
    {
        const int in = 64, out = 32;
        long ps = sysconf(_SC_PAGESIZE);
        float *W = malloc((size_t)in * out * sizeof(float));
        float *x = malloc((size_t)in * sizeof(float));
        void *wal = NULL;
        float *yc = malloc((size_t)out * sizeof(float));
        float *ya = malloc((size_t)out * sizeof(float));
        int i;
        for (i = 0; i < in * out; i++) W[i] = frand(&seed);
        for (i = 0; i < in; i++) x[i] = frand(&seed);

        nn_backend_select("cpu");
        (void)nn_backend_matmul_f32(yc, x, W, in, out);

        if (posix_memalign(&wal, (size_t)ps, (size_t)in * out * sizeof(float)) == 0) {
            memcpy(wal, W, (size_t)in * out * sizeof(float));
            nn_backend_select("metal");
            int rc = nn_backend_matmul_f32(ya, x, (const float *)wal, in, out);
            chk("page-aligned zero-copy: rc ok", rc == 0);
            chk("page-aligned zero-copy: equals cpu result",
                maxerr(ya, yc, (size_t)out) < 5e-4f);
            free(wal);
        } else {
            chk("page-aligned zero-copy: skipped (posix_memalign)", 1);
        }
        free(W); free(x); free(yc); free(ya);
    }

    printf("test_metal: %d checks, %d FAILED\n", checks, fails);
    return fails ? 1 : 0;
}
