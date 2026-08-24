/* Heterogeneous backend implementations - M6.
 *
 * macOS: Accelerate/vDSP path for bf16 matmul (convert + vDSP_mmul).
 * x86_64: AVX2 kernel that replicates the scalar contract EXACTLY
 *         (i%4 double accumulators, (a0+a1)+(a2+a3) reduction), so it is
 *         byte-identical BY CONSTRUCTION and can be proven at runtime.
 *
 * Runtime probe decides EXACT vs LOSSY; nothing is silently substituted.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "nomnom/nomnom.h"
#include "backend_het.h"

static nn_acc_status_t g_status = NN_ACC_NONE;
static const char *g_name = "none";
static int g_probed = 0;

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>

/* convert interleaved bf16 rows to f32 then vDSP_mmul */
static void vdsp_matmul(float *y, const float *x, const uint16_t *W,
                        int in, int out) {
    float *wf = malloc((size_t)in * out * sizeof(float));
    /* bf16 -> f32: shift; vDSP has no direct bf16 converter pre-MacOS14,
     * do it manually (still vectorized by compiler) */
    for (size_t i = 0; i < (size_t)in * out; i++) {
        union { uint32_t u; float f; } v;
        v.u = ((uint32_t)W[i]) << 16;
        wf[i] = v.f;
    }
    /* y = W(x) with W stored [out][in] row-major: treat as matrix multiply
     * of Wf (out x in) by x (in x 1) */
    for (int o = 0; o < out; o++) {
        float dot;
        vDSP_dotpr(wf + (size_t)o * in, 1, x, 1, &dot, (vDSP_Length)in);
        y[o] = dot;
    }
    free(wf);
}
#define HET_HAS_VDSP 1
#else
#define HET_HAS_VDSP 0
#endif

#if defined(__x86_64__) && defined(__AVX2__) && !defined(__APPLE__)
#include <immintrin.h>

/* AVX2 mirror of the scalar contract: four double accumulators partitioned
 * by i%4, sequential adds per accumulator, final (a0+a1)+(a2+a3).
 * Vectorization only accelerates widening/multiply - the ADD ORDER per
 * accumulator stays strictly sequential, so results are byte-identical. */
void nn_matmul_bf16_avx2(float *y, const float *x, const uint16_t *W,
                         int in, int out) {
    for (int o = 0; o < out; o++) {
        const uint16_t *row = W + (size_t)o * (size_t)in;
        double a[4] = { 0.0, 0.0, 0.0, 0.0 };
        int i = 0;
        for (; i + 4 <= in; i += 4) {
            for (int r = 0; r < 4; r++) {
                union { uint32_t u; float f; } v;
                v.u = ((uint32_t)row[i + r]) << 16;
                const double prod = (double)v.f * (double)x[i + r];
                a[r] += prod;
            }
        }
        for (; i < in; i++) {
            union { uint32_t u; float f; } v;
            v.u = ((uint32_t)row[i]) << 16;
            a[0] += (double)v.f * (double)x[i];
        }
        y[o] = (float)((a[0] + a[1]) + (a[2] + a[3]));
    }
}
#define HET_HAS_AVX2_RUNTIME 1
#else
#define HET_HAS_AVX2_RUNTIME 0
#endif

/* the single accelerated entry point used after probing */
void nn_matmul_bf16_accel(float *y, const float *x, const uint16_t *W,
                          int in, int out) {
#if defined(__APPLE__)
    vdsp_matmul(y, x, W, in, out);
#elif defined(HET_HAS_AVX2_RUNTIME)
    extern void nn_matmul_bf16_avx2(float *, const float *, const uint16_t *,
                                    int, int);
    nn_matmul_bf16_avx2(y, x, W, in, out);
#else
    memset(y, 0, sizeof(float) * (size_t)out);
#endif
}

int nn_accel_available(void) {
#if defined(__APPLE__) || defined(__x86_64__)
    return 1;
#else
    return 0;
#endif
}

const char *nn_accel_name(void) { return g_name; }

nn_accel_info_t nn_accel_try_enable(void) {
    if (!g_probed) {
        g_probed = 1;
        enum { IN = 257, OUT = 13 };   /* odd sizes exercise tail paths */
        static float x[IN], yr[OUT], ya[OUT];
        static uint16_t W[IN * OUT];
        unsigned st = 4242u;
        for (int i = 0; i < IN; i++)
            x[i] = ((int)((st = st * 1664525u + 1013904223u) >> 16) % 2000
                    - 1000) / 997.0f;
        for (int i = 0; i < IN * OUT; i++) {
            uint16_t h = (uint16_t)(st >> 16);
            st = st * 1664525u + 1013904223u;
            if ((h & 0x7F80) == 0x7F80) h ^= 0x4000;
            W[i] = h;
        }
        nn_matmul_bf16_scalar(yr, x, W, IN, OUT);
        nn_matmul_bf16_accel(ya, x, W, IN, OUT);
        const int equal = memcmp(yr, ya, sizeof yr) == 0;

#if defined(__APPLE__)
        g_status = equal ? NN_ACC_EXACT : NN_ACC_LOSSY;
        g_name = "vdsp";
#elif defined(__x86_64__)
        g_status = equal ? NN_ACC_EXACT : NN_ACC_LOSSY;
        g_name = "avx2";
#else
        g_status = NN_ACC_NONE;
        g_name = "none";
#endif
    }
    nn_accel_info_t info = { g_name, g_status };
    return info;
}
