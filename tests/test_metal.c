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

/* f32 -> IEEE f16, round-to-nearest-even (portable; mirrors model.c
 * f32_to_f16_rne) and f16 -> f32 (exact) - the B3 flash-attention fixture
 * packs real f16 KV like kv_store_row does. */
static uint16_t f2h_rne(float f) {
    uint32_t u; memcpy(&u, &f, sizeof u);
    const uint32_t sgn = (u >> 16) & 0x8000u;
    const int e32 = (int)((u >> 23) & 0xffu);
    const uint32_t man = u & 0x7fffffu;
    if (e32 == 0xFF)
        return (uint16_t)(sgn | (man ? 0x7e00u : 0x7c00u));
    {
        int e = e32 - 127 + 15;
        uint32_t m = man >> 13;
        const uint32_t r = man & 0x1FFFu;
        if (e >= 0x1F) return (uint16_t)(sgn | 0x7c00u);
        if (e <= 0) {
            uint32_t t = (man | 0x800000u) >> (13 - e + 1);
            const uint32_t rr = (man | 0x800000u) & ((1u << (13 - e + 1)) - 1u);
            const uint32_t hb = 1u << (13 - e);
            if (rr > hb || (rr == hb && (t & 1u))) t++;
            return (uint16_t)(sgn | (t > 0x3FFu ? 0u : t));
        }
        m += (r > 0x1000u || (r == 0x1000u && (m & 1u))) ? 1u : 0u;
        if (m > 0x3FFu) { m = 0; e++; }
        if (e >= 0x1F) return (uint16_t)(sgn | 0x7c00u);
        return (uint16_t)(sgn | ((uint32_t)e << 10) | m);
    }
}
static float h2f(uint16_t hb) {
    union { uint32_t u; float f; } cv;
    const uint32_t u = hb, sgn = (u & 0x8000u) << 16;
    const int ex = (u >> 10) & 0x1F, mn = (int)(u & 0x3FF);
    if (ex == 0) cv.u = mn ? ((mn | 0x400) << 13) | sgn : sgn;
    else if (ex == 31) cv.u = mn ? (sgn | 0x7FC00000u) : (sgn | 0x7F800000u);
    else cv.u = sgn | ((ex + 112) << 23) | ((uint32_t)mn << 13);
    return cv.f;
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

    /* --- B2 sequence: one command buffer per layer ---
     * Each op gets its own mini-sequence (mid-sequence states are not
     * observable: one commit at seq_end), then a combined sequence proving
     * every op + a GEMM encodes into ONE command buffer. rmsnorm/silu are
     * tolerance-class; rope/resid/seq-GEMM are bit-identical contracts.
     * rmsnorm grid = one 256-thread threadgroup PER ROW (workgroup reduce). */
    {
        const nn_backend_t *meb = nn_backend_get("metal");
        if (nn_metal_seq_available() && meb) {
            const int T = 7, H = 128, nhds = 4, hd = 64, half = 32;
            const int VD = nhds * hd;          /* rope rows: T x VD */
            const int inn = 128, outt = 256;
            long ps = sysconf(_SC_PAGESIZE);
            size_t xsz = (size_t)T * H * sizeof(float);
            size_t vdsz = (size_t)T * VD * sizeof(float);
            size_t csz = (size_t)T * 2 * half * sizeof(float);
            size_t wsz = (size_t)inn * outt * sizeof(uint16_t);
            size_t ysz = (size_t)T * outt * sizeof(float);
            size_t pb = ((xsz + vdsz + csz + wsz + ysz + 4 * (size_t)ps) / (size_t)ps + 1) * (size_t)ps;
            char *reg1 = NULL;
            if (posix_memalign((void **)&reg1, (size_t)ps, pb) != 0)
                chk("seq: skipped (posix_memalign)", 1);
            else {
                float *X = (float *)reg1;                 /* registered: in-place ops */
                float *YN = X + T * H;
                float *V = YN + T * H;                   /* rope area T x VD */
                float *CS = V + T * VD;
                uint16_t *Wb = (uint16_t *)(CS + T * 2 * half);
                float *Yg = (float *)(Wb + inn * outt);
                uint32_t sd = 0xBEEF0013u;
                nn_metal_register_region(reg1, pb);
                for (int i = 0; i < T * H; i++) X[i] = frand(&sd);
                for (int i = 0; i < T * VD; i++) V[i] = frand(&sd);
                for (int i = 0; i < T * 2 * half; i++) CS[i] = frand(&sd);
                for (int i = 0; i < inn * outt; i++) {
                    uint16_t hsh = (uint16_t)(0x3F00 | (fru32(&sd) & 0x007F));
                    if (fru32(&sd) & 1) hsh |= 0x8000;
                    Wb[i] = hsh;
                }
                uint16_t *gam = malloc((size_t)H * sizeof(uint16_t));
                for (int i = 0; i < H; i++) gam[i] = (uint16_t)(0x3F80 | (i & 0x3F));
                float *ref = malloc(vdsz > xsz ? vdsz : xsz);
                /* 1) rmsnorm: tolerance vs the two-step CPU contract */
                {
                    for (int t = 0; t < T; t++) {
                        nn_rmsnorm(ref + t * H, X + t * H, NULL, H, 0.00001f);
                        for (int i = 0; i < H; i++) {
                            union { uint32_t u; float f; } cv;
                            cv.u = (uint32_t)gam[i] << 16;
                            ref[t * H + i] = ref[t * H + i] * cv.f;
                        }
                    }
                    nn_metal_seq_t *s1 = NULL;
                    int rb = nn_metal_seq_begin(&s1);
                    int rr = rb == 0 ? nn_metal_seq_rmsnorm(s1, YN, X, gam, T, H, 0.00001f) : -1;
                    int re = nn_metal_seq_end(s1);
                    chk("seq rms: rc==0", rb == 0 && rr == 0 && re == 0);
                    chk("seq rms: within 5e-5 of the CPU two-step ref",
                        rr == 0 && maxerr(YN, ref, (size_t)T * H) < 5e-5f);
                }
                /* 2) rope: tolerance-class vs the CPU order (possible FMA fusion) */
                {
                    memcpy(ref, V, vdsz);
                    for (int t = 0; t < T; t++)
                        for (int hhh = 0; hhh < nhds; hhh++)
                            for (int i = 0; i < half; i++) {
                                const float c = CS[(t * 2 + 0) * half + i];
                                const float s = CS[(t * 2 + 1) * half + i];
                                float *xv = ref + t * nhds * hd + hhh * hd;
                                const float a = xv[i], b = xv[i + half];
                                xv[i] = a * c - b * s;
                                xv[i + half] = b * c + a * s;
                            }
                    nn_metal_seq_t *s2 = NULL;
                    nn_metal_seq_begin(&s2);
                    int rp = nn_metal_seq_rope(s2, V, CS, nhds, hd, half, T);
                    nn_metal_seq_end(s2);
                    chk("seq rope: within 1e-6 of the CPU expression order",
                        rp == 0 && maxerr(V, ref, (size_t)T * VD) < 1e-6f);
                }
                /* 3) silu: tolerance-class (Metal exp vs libm expf) */
                {
                    for (int i = 0; i < T * H; i++) YN[i] = frand(&sd) * 4.0f;
                    memcpy(ref, YN, xsz);
                    for (int i = 0; i < T * H; i++)
                        ref[i] = ref[i] / (1.0f + expf(-ref[i]));
                    nn_metal_seq_t *s3 = NULL;
                    nn_metal_seq_begin(&s3);
                    int rq = nn_metal_seq_act(s3, YN, NULL, T, H, 1, 0);
                    nn_metal_seq_end(s3);
                    chk("seq silu: within 1e-5 of the libm expf form",
                        rq == 0 && maxerr(YN, ref, (size_t)T * H) < 1e-5f);
                }
                /* 4) resid: bit-identical add */
                {
                    for (int i = 0; i < T * H; i++) YN[i] = frand(&sd);
                    memcpy(ref, YN, xsz);
                    for (int i = 0; i < T * H; i++) ref[i] = ref[i] + X[i];
                    nn_metal_seq_t *s4 = NULL;
                    nn_metal_seq_begin(&s4);
                    int rz = nn_metal_seq_resid(s4, YN, X, T, H);
                    nn_metal_seq_end(s4);
                    chk("seq resid: bit-identical add", rz == 0 && memcmp(YN, ref, xsz) == 0);
                }
                /* 5) stage+GEMM inside a sequence: bit-identical to the B1
                 * begin/end path on the same inputs */
                {
                    float *Yb2 = malloc(ysz);
                    unsetenv("NN_METAL_GEMM");
                    int rc_e2 = meb->matmul_bf16_T(Yb2, X, Wb, inn, outt, T);
                    nn_metal_seq_t *s5 = NULL;
                    nn_metal_seq_begin(&s5);
                    int rg = nn_metal_seq_stage_gemm(s5, Yg, outt, X, Wb, inn, outt, T);
                    nn_metal_seq_end(s5);
                    chk("seq gemm: rc==0 and bit-identical to begin/end path",
                        rg == 0 && rc_e2 == 0 && memcmp(Yg, Yb2, ysz) == 0);
                    free(Yb2);
                }
                /* 6) the whole layer in ONE command buffer: every op encodes,
                 * one commit, rc==0 - the B2 shape claim */
                {
                    nn_metal_seq_t *s6 = NULL;
                    int rb = nn_metal_seq_begin(&s6);
                    int r1 = nn_metal_seq_rmsnorm(s6, YN, X, gam, T, H, 0.00001f);
                    int r2 = nn_metal_seq_rope(s6, V, CS, nhds, hd, half, T);
                    int r3 = nn_metal_seq_act(s6, YN, NULL, T, H, 1, 0);
                    int r4 = nn_metal_seq_resid(s6, YN, X, T, H);
                    int r5 = nn_metal_seq_stage_gemm(s6, Yg, outt, X, Wb, inn, outt, T);
                    int re = nn_metal_seq_end(s6);
                    chk("seq whole-layer: all ops + gemm in one CB, rc==0",
                        rb == 0 && r1 == 0 && r2 == 0 && r3 == 0 && r4 == 0 && r5 == 0 && re == 0);
                }
                /* 7) addbias: BIT-IDENTICAL to the CPU per-row bias add for
                 * every element. Regression for the double-shifted quad index
                 * ((e4 % (n>>2)) << 2): e4 is already an element offset, so
                 * that reads bias[16*quad] instead of bias[4*quad], corrupting
                 * columns >= n/4 and OOB-reading past the bias vector - the
                 * qwen V-bias bug that failed the metal perfgate cases.
                 * n=128 (real KVROWS), T=9 > 1, distinct bias per column. */
                {
                    const int Bt = 9, Bn = 128;
                    const size_t bsz = (size_t)Bt * Bn * sizeof(float);
                    float *Bi = Yg;                                  /* inside region */
                    uint16_t *bias = (uint16_t *)(Yg + (size_t)Bt * Bn);
                    float *b2 = NULL;
                    if ((((uintptr_t)bias) & 7) ||
                        (((uintptr_t)Bi) & 15) ||
                        (uintptr_t)(bias + Bn) > (uintptr_t)reg1 + pb ||
                        (uintptr_t)(Bi + (size_t)Bt * Bn) > (uintptr_t)reg1 + pb) {
                        chk("seq bias: layout", 0);
                    } else {
                        b2 = malloc(bsz);
                        for (int i = 0; i < Bn; i++) {
                            uint16_t h = (uint16_t)(0x3F00 | ((i * 7) & 0x7F));
                            if (fru32(&sd) & 1) h |= 0x8000;
                            bias[i] = h;
                        }
                        for (int i = 0; i < Bt * Bn; i++) Bi[i] = frand(&sd);
                        memcpy(b2, Bi, bsz);
                        for (int t = 0; t < Bt; t++)
                            for (int i = 0; i < Bn; i++) {
                                union { uint32_t u; float f; } cv;
                                cv.u = (uint32_t)bias[i] << 16;
                                b2[(size_t)t * Bn + i] = b2[(size_t)t * Bn + i] + cv.f;
                            }
                        nn_metal_seq_t *s7 = NULL;
                        int rb = nn_metal_seq_begin(&s7);
                        int rq = rb == 0 ? nn_metal_seq_addbias(s7, Bi, bias, Bt, Bn) : -1;
                        int re = nn_metal_seq_end(s7);
                        chk("seq bias: rc==0 (T=9, n=128)",
                            rb == 0 && rq == 0 && re == 0);
                        chk("seq bias: bit-identical per-element",
                            rq == 0 && memcmp(Bi, b2, bsz) == 0);
                        free(b2);
                    }
                }
                free(ref); free(gam);
                nn_metal_unregister_region(reg1);
                free(reg1);
            }
        } else {
            chk("seq: skipped (pipeline not online)", 1);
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

    /* --- B3 flash attention: one threadgroup per (row, head) over the
     * shared KV cache; tolerance vs the exact serial causal reference.
     * Covers GQA group mapping, the causal bound, partial last tile,
     * chunked start>0, f32 AND f16 KV, and a non-zero layer offset. */
    if (nn_metal_seq_available()) {
        const int AT = 9, AH = 64, ANH = 4, AHD = 16, AKVH = 2;  /* GQA 4->2 */
        const int AKVD = AKVH * AHD;          /* 32 */
        const int AMC = 16, AL = 4;           /* positions/layer, layers */
        const int AST = 5;                    /* chunked start (keys 0..13) */
        const int AS = AT + AST;
        const float INV = 0.25f;
        long ps = sysconf(_SC_PAGESIZE);
        size_t qsz = (size_t)AT * AH * sizeof(float);
        size_t kvsz = (size_t)AL * AMC * AKVD * sizeof(float);
        char *regQ = NULL, *regK = NULL, *regV = NULL;
        char *regK16 = NULL, *regV16 = NULL;
        if (posix_memalign((void **)&regQ, (size_t)ps, qsz * 2 + 4 * (size_t)ps) != 0 ||
            posix_memalign((void **)&regK, (size_t)ps, kvsz + 4 * (size_t)ps) != 0 ||
            posix_memalign((void **)&regV, (size_t)ps, kvsz + 4 * (size_t)ps) != 0 ||
            posix_memalign((void **)&regK16, (size_t)ps, kvsz / 2 + 4 * (size_t)ps) != 0 ||
            posix_memalign((void **)&regV16, (size_t)ps, kvsz / 2 + 4 * (size_t)ps) != 0) {
            chk("flash attn: skipped (posix_memalign)", 1);
        } else {
            float *QF = (float *)regQ;
            float *YF = QF + (size_t)AT * AH;
            float *KF = (float *)regK;
            float *VF = (float *)regV;
            float *ref = malloc(qsz);
            float *gres = YF;             /* kernel writes the registered Y */
            float *snap = NULL;
            float *sc = malloc((size_t)AMC * sizeof(float));
            uint16_t *K16 = NULL, *V16 = NULL;   /* set to the f16 regions below */
            uint32_t sd = 0xF1A50001u;
            for (int i = 0; i < AT * AH; i++) QF[i] = frand(&sd);
            for (size_t z = 0; z < (size_t)AL * AMC * AKVD; z++) {
                const int l = (int)(z / (AMC * AKVD));
                KF[z] = frand(&sd) + (float)(l + 1) * 0.7f;  /* distinct layers */
                VF[z] = frand(&sd) + (float)(l + 1) * 0.4f;
            }
            nn_metal_register_region(regQ, qsz * 2 + 4 * (size_t)ps);
            nn_metal_register_region(regK, kvsz + 4 * (size_t)ps);
            nn_metal_register_region(regV, kvsz + 4 * (size_t)ps);
            nn_metal_register_region(regK16, kvsz / 2 + 4 * (size_t)ps);
            nn_metal_register_region(regV16, kvsz / 2 + 4 * (size_t)ps);
            for (size_t z = 0; z < kvsz / 2; z++) {
                ((uint16_t *)regK16)[z] = f2h_rne(KF[z]);
                ((uint16_t *)regV16)[z] = f2h_rne(VF[z]);
            }
            K16 = (uint16_t *)regK16;   /* the reference now reads the packed cache */
            V16 = (uint16_t *)regV16;

            /* C99: encode the three scenarios explicitly */
            int Lc, startc, Sc, k16c;
            float werr = 0.0f;
            for (int run = 0; run < 4; run++) {
                if (run == 0) { Lc = 1; startc = 0; Sc = AT; k16c = 0; }
                else if (run == 1) { Lc = 3; startc = AST; Sc = AS; k16c = 0; }
                else if (run == 2) { Lc = 2; startc = 0; Sc = AT; k16c = 1; }
                else { Lc = 1; startc = 100; Sc = 101; k16c = 0; }   /* B4 decode shape */
                /* wided arrays the reference reads (f16 widened exactly) */
                for (int i = 0; i < AT; i++)
                    for (int h = 0; h < ANH; h++) {
                        const int g = (h * AKVH) / ANH;
                        const int upto = startc + i;
                        for (int j = 0; j <= upto && j < AMC; j++) {
                            const float *krowf = KF + ((size_t)Lc * AMC + j) * AKVD + g * AHD;
                            float dot = 0.0f;
                            if (k16c) {
                                for (int d = 0; d < AHD; d++)
                                    dot += QF[(size_t)i * AH + h * AHD + d]
                                           * h2f(K16[((size_t)Lc * AMC + j) * AKVD + g * AHD + d]);

                            } else {
                                for (int d = 0; d < AHD; d++)
                                    dot += QF[(size_t)i * AH + h * AHD + d] * krowf[d];
                            }
                            sc[j] = dot * INV;
                        }
                        /* softmax (one pass) over upto+1 */
                        {
                            const int n = upto + 1;
                            float mx = sc[0];
                            for (int j = 1; j < n; j++) if (sc[j] > mx) mx = sc[j];
                            double sm = 0.0;
                            for (int j = 0; j < n; j++) { sc[j] = expf(sc[j] - mx); sm += sc[j]; }
                            const float is = (float)(1.0 / sm);
                            for (int j = 0; j < n; j++) sc[j] *= is;
                        }
                        for (int d = 0; d < AHD; d++) {
                            double a = 0.0;
                            for (int j = 0; j <= upto && j < AMC; j++) {
                                float v;
                                if (k16c) {
                                    v = h2f(V16[((size_t)Lc * AMC + j) * AKVD + g * AHD + d]);
                                } else {
                                    v = VF[((size_t)Lc * AMC + j) * AKVD + g * AHD + d];
                                }
                                a += (double)sc[j] * (double)v;
                            }
                            ref[(size_t)i * AH + h * AHD + d] = (float)a;
                        }
                    }
                /* GPU run */
                memset(gres, 0x7F, qsz);    /* poison: every slot must be written */
                nn_metal_seq_t *sa = NULL;
                int rb = nn_metal_seq_begin(&sa);
                int rf = rb == 0 ? nn_metal_seq_flash_attn(sa, YF, QF,
                                   k16c ? regK16 : regK, k16c ? regV16 : regV,
                                   Lc, run == 3 ? 1 : AT, Sc, startc,
                                   ANH, AHD, AKVH, AH, AKVD, AMC, k16c, INV) : -1;
                int re = nn_metal_seq_end(sa);
                char nm[96];
                snprintf(nm, sizeof nm, "flash attn: rc (L=%d start=%d S=%d %s)",
                         Lc, startc, Sc, k16c ? "kv16" : "f32");
                chk(nm, rb == 0 && rf == 0 && re == 0);
                {
                    float e = rb == 0 && rf == 0 && re == 0
                        ? maxerr(gres, ref, (size_t)AT * AH) : 1e30f;
                    if (run < 3) {
                        snprintf(nm, sizeof nm, "flash attn: L=%d start=%d S=%d %s vs serial ref (%.2e)",
                                 Lc, startc, Sc, k16c ? "kv16" : "f32", e);
                        chk(nm, e < 5e-5f);
                        if (e > werr) werr = e;
                    } else {
                        chk("flash attn: T=1 decode shape (S=101 start=100) no-crash",
                            rb == 0 && rf == 0 && re == 0);
                    }
                }
                if (run == 0) {
                    if (!snap) { snap = malloc(qsz); memcpy(snap, gres, qsz); }
                }
            }
            /* determinism: re-run the first configuration into the SAME
             * registered output (a malloc'd target would use the copy path,
             * which seq ops decline on write) and byte-compare */
            {
                memset(YF, 0, qsz);
                nn_metal_seq_t *sb = NULL;
                int rb = nn_metal_seq_begin(&sb);
                int rf = rb == 0 ? nn_metal_seq_flash_attn(sb, YF, QF, regK, regV,
                                   1, AT, AT, 0, ANH, AHD, AKVH, AH, AKVD, AMC, 0, INV) : -1;
                int re = nn_metal_seq_end(sb);
                chk("flash attn: determinism bit-equal", rb == 0 && rf == 0 && re == 0
                    && memcmp(YF, snap, qsz) == 0);
            }
            free(ref); free(sc); free(snap);
            nn_metal_unregister_region(regQ);
            nn_metal_unregister_region(regK);
            nn_metal_unregister_region(regV);
            nn_metal_unregister_region(regK16);
            nn_metal_unregister_region(regV16);
            free(regQ); free(regK); free(regV);
            free(regK16); free(regV16);
        }
    } else {
        chk("flash attn: skipped (pipeline not online)", 1);
    }

    /* --- B4 argmax: the GPU kernel must reproduce the CPU nn_argmax total
     * order (strict > per slice, exact ties -> smallest index) on identical
     * logits; deterministic. */
    if (nn_metal_seq_available()) {
        const int AN = 4096;
        long ps = sysconf(_SC_PAGESIZE);
        size_t lb = ((size_t)AN * sizeof(float) + (size_t)ps - 1) / (size_t)ps * (size_t)ps;
        char *regA = NULL;
        if (posix_memalign((void **)&regA, (size_t)ps, lb + 3 * (size_t)ps) != 0) {
            chk("argmax: skipped (posix_memalign)", 1);
        } else {
            float *Lg = (float *)regA;
            uint32_t *idx = (uint32_t *)(Lg + AN);
            /* poison idx so an unwritten slot fails loudly */
            idx[0] = 0xDEADBEEFu;
            nn_metal_register_region(regA, lb + 3 * (size_t)ps);
            uint32_t sd2 = 0xA15E5E30u;
            for (int i = 0; i < AN; i++) Lg[i] = frand(&sd2) * 8.0f;
            /* plant an exact tie above the current max: indices 7 and 2048 */
            Lg[7] = 42.0f; Lg[2048] = 42.0f;
            Lg[3] = 1.0f;
            int32_t cpu = 0;
            for (int i = 1; i < AN; i++) if (Lg[i] > Lg[cpu]) cpu = i;
            nn_metal_seq_t *sa = NULL;
            int rb = nn_metal_seq_begin(&sa);
            int ra = rb == 0 ? nn_metal_seq_argmax(sa, idx, Lg, AN) : -1;
            int re = nn_metal_seq_end(sa);
            chk("argmax: rc==0", rb == 0 && ra == 0 && re == 0);
            chk("argmax: equals CPU nn_argmax (tie -> smallest idx)",
                ra == 0 && idx[0] == (uint32_t)cpu && (int32_t)idx[0] == 7);
            /* determinism: rerun into the same slot */
            {
                idx[0] = 0xDEADBEEFu;
                nn_metal_seq_t *sb = NULL;
                int b1 = nn_metal_seq_begin(&sb);
                int b2 = b1 == 0 ? nn_metal_seq_argmax(sb, idx, Lg, AN) : -1;
                int b3 = nn_metal_seq_end(sb);
                chk("argmax: deterministic", b1 == 0 && b2 == 0 && b3 == 0 && idx[0] == (uint32_t)cpu);
            }
            /* tiny vector */
            {
                const int TN = 64;
                for (int i = 0; i < TN; i++) Lg[i] = frand(&sd2);
                Lg[63] = 3.0f; Lg[0] = 2.5f;
                int32_t tcpu = 0;
                for (int i = 1; i < TN; i++) if (Lg[i] > Lg[tcpu]) tcpu = i;
                nn_metal_seq_t *sc = NULL;
                int c1 = nn_metal_seq_begin(&sc);
                int c2 = c1 == 0 ? nn_metal_seq_argmax(sc, idx, Lg, TN) : -1;
                int c3 = nn_metal_seq_end(sc);
                chk("argmax: tiny N=64 equals CPU", c1 == 0 && c2 == 0 && c3 == 0
                    && idx[0] == (uint32_t)tcpu);
            }
            nn_metal_unregister_region(regA);
            free(regA);
        }
    } else {
        chk("argmax: skipped (pipeline not online)", 1);
    }

    printf("test_metal: %d checks, %d FAILED\n", checks, fails);
    return fails ? 1 : 0;
}
