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
                setenv("NN_METAL_MM", "shader", 1);   /* opt into the GPU f32 shader */
                int rc = nn_backend_matmul_f32_T(Ys, X, W, in, out, T);
                unsetenv("NN_METAL_MM");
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

    /* --- NN_METAL_MM knob: under NN_BACKEND=metal the f32 GEMM runs
     * Accelerate by default; =shader and =mps re-route it to the GPU. On a
     * tile-friendly shape all three must be reachable and match the
     * reference (the knob is read per call, so it toggles in-process). --- */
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
            float *Ya = malloc((size_t)T * out * sizeof(float));
            unsetenv("NN_METAL_MM");
            int rc_a = nn_backend_matmul_f32_T(Ya, X, W, in, out, T);   /* Accelerate */
            setenv("NN_METAL_MM", "shader", 1);
            int rc_s = nn_backend_matmul_f32_T(Ys, X, W, in, out, T);
            setenv("NN_METAL_MM", "mps", 1);
            int rc_m = nn_backend_matmul_f32_T(Ym, X, W, in, out, T);
            unsetenv("NN_METAL_MM");
            chk("NN_METAL_MM knob: default(accelerate) rc==0 and vs ref < 5e-4",
                rc_a == 0 && maxerr(Ya, Yr, (size_t)T * out) < 5e-4f);
            free(Ya);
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

    /* --- Phase 3: tiled bf16-weight GEMM (matmul_bf16_T) ---
     * W in its natural [out][in] bf16 layout, X f32 staged to bf16 once per
     * GEMM, 64x128 output tiles on 256-thread threadgroups (B1).
     * Default (split hi+lo activations) must be REFERENCE-class: agree with
     * the double-accumulation reference to f32-reorder scale. NN_METAL_GEMM=bf16
     * (single-pass bf16 activations) is tolerance-class. Shapes cover full
     * tiles, partial T tiles, T=1, K%32, and the N%64 decline contract. */
    {
        const nn_backend_t *meb = nn_backend_get("metal");
        if (nn_metal_shader_ready() && meb && meb->matmul_bf16_T) {
            static const struct { int in, out, T; } sizes[] = {
                {64, 64, 64}, {128, 256, 16}, {896, 128, 100}, {32, 64, 8},
                {1536, 64, 1}, {64, 128, 65}
            };
            size_t si;
            for (si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++) {
                const int in = sizes[si].in, out = sizes[si].out, T = sizes[si].T;
                uint16_t *Wb = malloc((size_t)in * out * sizeof(uint16_t));
                float *Wf = malloc((size_t)in * out * sizeof(float));
                float *X = malloc((size_t)T * in * sizeof(float));
                float *Yr = malloc((size_t)T * out * sizeof(float));
                float *Ys = malloc((size_t)T * out * sizeof(float));
                float *Yf = malloc((size_t)T * out * sizeof(float));
                int i;
                for (i = 0; i < in * out; i++) {
                    /* magnitudes 0.5..1.0, 7-bit mantissa (bf16-exact), random sign */
                    uint16_t h = (uint16_t)(0x3F00 | (fru32(&seed) & 0x007F));
                    if (fru32(&seed) & 1) h |= 0x8000;
                    Wb[i] = h;
                    union { uint32_t u; float f; } cv;
                    cv.u = (uint32_t)h << 16;
                    Wf[i] = cv.f;
                }
                for (i = 0; i < T * in; i++) X[i] = frand(&seed);
                ref_gemm_T(Yr, X, Wf, in, out, T);
                float ymax = 0.0f;
                for (i = 0; i < T * out; i++)
                    if (fabsf(Yr[i]) > ymax) ymax = fabsf(Yr[i]);
                unsetenv("NN_METAL_GEMM");
                int rc_s = meb->matmul_bf16_T(Ys, X, Wb, in, out, T);
                setenv("NN_METAL_GEMM", "bf16", 1);
                int rc_f = meb->matmul_bf16_T(Yf, X, Wb, in, out, T);
                /* B1: the default scheduler is the single-buffer kernel; the
                 * double-buffered retainer runs the SAME math (same staged
                 * values, same sums) -> it must be BIT-IDENTICAL to it */
                setenv("NN_METAL_GEMM", "dbsplit", 1);
                float *Yss = malloc((size_t)T * out * sizeof(float));
                float *Ysb = malloc((size_t)T * out * sizeof(float));
                int rc_ss = meb->matmul_bf16_T(Yss, X, Wb, in, out, T);
                setenv("NN_METAL_GEMM", "dbbf16", 1);
                int rc_sb = meb->matmul_bf16_T(Ysb, X, Wb, in, out, T);
                unsetenv("NN_METAL_GEMM");
                char name[160];
                snprintf(name, sizeof name, "bf16 gemm %dx%dx%d: rc split=%d bf16=%d dbsplit=%d dbbf16=%d",
                         in, out, T, rc_s, rc_f, rc_ss, rc_sb);
                chk(name, rc_s == 0 && rc_f == 0 && rc_ss == 0 && rc_sb == 0);
                chk("bf16 gemm dbsplit: bit-identical to default (single-buffer) split",
                    rc_ss == 0 && maxerr(Yss, Ys, (size_t)T * out) == 0.0f);
                chk("bf16 gemm dbbf16: bit-identical to default (single-buffer) bf16",
                    rc_sb == 0 && maxerr(Ysb, Yf, (size_t)T * out) == 0.0f);
                free(Yss); free(Ysb);
                snprintf(name, sizeof name,
                         "bf16 gemm %dx%dx%d: split vs ref rel=%.2e (<2e-4)", in, out, T,
                         maxerr(Ys, Yr, (size_t)T * out) / ymax);
                chk(name, maxerr(Ys, Yr, (size_t)T * out) < 2e-4f * ymax);
                snprintf(name, sizeof name,
                         "bf16 gemm %dx%dx%d: bf16-act vs ref rel=%.2e (<1e-2)", in, out, T,
                         maxerr(Yf, Yr, (size_t)T * out) / ymax);
                chk(name, maxerr(Yf, Yr, (size_t)T * out) < 1e-2f * ymax);
                if (si == 1) {
                    /* zero-copy region path: same kernel, W inside a registered
                     * page-aligned region -> bit-identical to the copy path */
                    long ps = sysconf(_SC_PAGESIZE);
                    size_t wbytes = (size_t)in * out * sizeof(uint16_t);
                    size_t pbytes = ((wbytes + (size_t)ps - 1) / (size_t)ps) * (size_t)ps;
                    void *reg = NULL;
                    if (posix_memalign(&reg, (size_t)ps, pbytes) == 0) {
                        memcpy(reg, Wb, wbytes);
                        nn_metal_register_region(reg, wbytes);
                        int rc_z = meb->matmul_bf16_T(Yf, X, (const uint16_t *)reg, in, out, T);
                        nn_metal_unregister_region(reg);
                        chk("bf16 gemm region path: rc==0", rc_z == 0);
                        chk("bf16 gemm region path: bit-identical to copy path",
                            rc_z == 0 && maxerr(Yf, Ys, (size_t)T * out) == 0.0f);
                        free(reg);
                    } else {
                        chk("bf16 gemm region path: skipped (posix_memalign)", 1);
                    }
                }
                free(Wb); free(Wf); free(X); free(Yr); free(Ys); free(Yf);
            }
            {   /* contract: out%64 != 0 or in%32 != 0 must DECLINE, never compute garbage */
                uint16_t Wb[64 * 48]; float X[8 * 64], Y[8 * 64];
                memset(Wb, 0, sizeof Wb); memset(X, 0, sizeof X);
                chk("bf16 gemm declines out%64!=0 (rc==-1)",
                    meb->matmul_bf16_T(Y, X, Wb, 64, 48, 8) == -1);
                chk("bf16 gemm declines in%32!=0 (rc==-1)",
                    meb->matmul_bf16_T(Y, X, Wb, 40, 64, 8) == -1);
            }
        }
    }

    /* --- Phase 3 async strided begin/end: Y row stride ldy > out, Y in a
     * registered region (zero-copy), X plain malloc (copy path). Columns
     * [0,out) must match the reference; columns [out,ldy) untouched. --- */
    {
        const nn_backend_t *meb = nn_backend_get("metal");
        if (nn_metal_shader_ready() && meb && meb->gemm_bf16_T_begin) {
            const int in = 256, out = 128, T = 70, ldy = 192;
            long ps = sysconf(_SC_PAGESIZE);
            size_t ybytes = (size_t)T * ldy * sizeof(float);
            size_t pb = ((ybytes + (size_t)ps - 1) / (size_t)ps) * (size_t)ps;
            void *Yreg = NULL;
            uint16_t *Wb = malloc((size_t)in * out * sizeof(uint16_t));
            float *Wf = malloc((size_t)in * out * sizeof(float));
            float *X = malloc((size_t)T * in * sizeof(float));
            float *Yr = malloc((size_t)T * out * sizeof(float));
            int i, ok_cols = 1, ok_pad = 1;
            for (i = 0; i < in * out; i++) {
                uint16_t h = (uint16_t)(0x3F00 | (fru32(&seed) & 0x007F));
                if (fru32(&seed) & 1) h |= 0x8000;
                Wb[i] = h;
                union { uint32_t u; float f; } cv; cv.u = (uint32_t)h << 16; Wf[i] = cv.f;
            }
            for (i = 0; i < T * in; i++) X[i] = frand(&seed);
            ref_gemm_T(Yr, X, Wf, in, out, T);
            if (posix_memalign(&Yreg, (size_t)ps, pb) == 0) {
                float *Y = Yreg;
                for (i = 0; i < T * ldy; i++) Y[i] = -777.0f;
                nn_metal_register_region(Yreg, ybytes);
                unsigned char handle[NN_GEMM_HANDLE_BYTES];
                unsetenv("NN_METAL_GEMM");
                int rc_b = meb->gemm_bf16_T_begin(Y, ldy, X, Wb, in, out, T, handle);
                int rc_e = rc_b == 0 ? meb->gemm_bf16_T_end(handle) : -1;
                nn_metal_unregister_region(Yreg);
                chk("async gemm begin/end rc==0", rc_b == 0 && rc_e == 0);
                float ymax = 0.0f, err = 0.0f;
                for (i = 0; i < T * out; i++) if (fabsf(Yr[i]) > ymax) ymax = fabsf(Yr[i]);
                for (int t = 0; t < T; t++) {
                    for (int o = 0; o < out; o++) {
                        float d = fabsf(Y[(size_t)t * ldy + o] - Yr[(size_t)t * out + o]);
                        if (d > err) err = d;
                    }
                    for (int o = out; o < ldy; o++)
                        if (Y[(size_t)t * ldy + o] != -777.0f) ok_pad = 0;
                }
                ok_cols = err < 2e-4f * ymax;
                chk("async gemm strided: columns [0,out) match ref (reference-class)", ok_cols);
                chk("async gemm strided: columns [out,ldy) untouched", ok_pad);
                /* strided Y that is NOT registered and not dense must decline */
                float *Yplain = malloc((size_t)T * ldy * sizeof(float) + 64);
                float *Yun = (float *)((char *)Yplain + 4);   /* deliberately unaligned */
                chk("async gemm strided: unregistered non-dense Y declines (-1)",
                    meb->gemm_bf16_T_begin(Yun, ldy, X, Wb, in, out, T, handle) == -1);
                free(Yplain);
                free(Yreg);
            } else {
                chk("async gemm: skipped (posix_memalign)", 1);
            }
            free(Wb); free(Wf); free(X); free(Yr);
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
