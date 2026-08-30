/* tools/ubench.c - micro-costs for gap analysis (docs/perf/gaps.md).
 * Every number in gaps.md that is not a phase-profiler or bench output
 * comes from here: spin-pool barrier cost, activation-quant cost, per-call
 * gemv throughput at model dims.
 *
 *   ubench pw <workers> <reps>          barrier roundtrip (empty jobs)
 *   ubench xq8 <n> <reps>               f32->q8 block quant of n floats
 *   ubench gq8 <in> <out> <reps> [w]    tiled-q8 gemv at model dims
 *   ubench gbf <in> <out> <reps> [w]    tiled-bf16 gemv at model dims
 *   ubench cbl <in> <out> <reps>        cblas cached f32 gemv (qkv path)
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "mac_accel.h"
#include "pipeline.h"

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
static void job_nop(size_t p, void *arg) { (void)p; (void)arg; }

static uint16_t rnd_bf16(uint32_t *s) {
    *s = *s * 1664525u + 1013904223u;
    uint16_t h = (uint16_t)(*s >> 16);
    if ((h & 0x7F80u) == 0x7F80u) h ^= 0x4000u;   /* no NaN/Inf */
    return h;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "see header\n"); return 2; }
    const char *what = argv[1];
    if (strcmp(what, "pw") == 0) {
        const int W = atoi(argv[2]);
        const long R = atol(argv[3]);
        nn_pw_t *pw = NULL;
        if (nn_pw_init(&pw, W) != 0) return 1;
        /* warm */
        for (int i = 0; i < 1000; i++) { nn_pw_begin(pw, (size_t)W, job_nop, NULL); nn_pw_wait(pw); }
        const double t0 = now_s();
        for (long i = 0; i < R; i++) { nn_pw_begin(pw, (size_t)W, job_nop, NULL); nn_pw_wait(pw); }
        const double dt = now_s() - t0;
        printf("pw barrier: %d workers, %ld reps -> %.0f ns/roundtrip\n",
               W, R, dt / R * 1e9);
        nn_pw_free(pw);
        return 0;
    }
    if (strcmp(what, "xq8") == 0) {
        const int n = atoi(argv[2]);
        const long R = atol(argv[3]);
        float *x = malloc((size_t)n * sizeof(float));
        int8_t *x8 = malloc(16384);
        float *xs = malloc(512 * sizeof(float));
        for (int i = 0; i < n; i++) x[i] = (float)((i * 37 % 200) - 100) / 97.0f;
        /* same math as mac_accel.c f32_to_q8block (static there) */
        const int nb = n / 32;
        volatile float sink = 0;
        const double t0 = now_s();
        for (long r = 0; r < R; r++) {
            for (int kb = 0; kb < nb; kb++) {
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) { float f = fabsf(x[kb*32+i]); if (f > amax) amax = f; }
                float d = amax / 127.0f; if (d == 0) d = 1e-12f;
                xs[kb] = d;
                for (int i = 0; i < 32; i++) {
                    float v = x[kb*32+i] / d;
                    int q = (int)lrintf(v); if (q > 127) q = 127; if (q < -128) q = -128;
                    x8[kb*32+i] = (int8_t)q;
                }
            }
            sink += xs[0];
        }
        const double dt = now_s() - t0;
        printf("xq8: n=%d -> %.2f us/quant (sink %.1f)\n", n, dt / R * 1e6, sink);
        free(x); free(x8); free(xs);
        return 0;
    }
    /* gemv benches share setup. 6th arg "stream" rotates enough weight
     * copies to defeat the SLC: per-call numbers then reflect the real
     * decode condition (every matrix DRAM-streamed once per token). */
    const int in = atoi(argv[2]), out = atoi(argv[3]);
    const long R = atol(argv[4]);
    const int W = argc > 5 ? atoi(argv[5]) : 8;
    const int stream = argc > 6 && strcmp(argv[6], "stream") == 0;
    int ncopy = 1;
    if (stream) {
        const double bytes = (double)in * out * 2.0;
        ncopy = (int)(768.0 * 1024 * 1024 / bytes) + 1;
        if (ncopy < 2) ncopy = 2;
        if (ncopy > 64) ncopy = 64;
    }
    uint32_t seed = 42;
    uint16_t *Wb = malloc((size_t)in * out * sizeof(uint16_t));
    float *x = malloc((size_t)in * sizeof(float));
    float *y = malloc((size_t)out * sizeof(float));
    for (size_t i = 0; i < (size_t)in * out; i++) Wb[i] = rnd_bf16(&seed);
    for (int i = 0; i < in; i++) x[i] = (float)((i * 31 % 200) - 100) / 103.0f;
    nn_pw_t *pw = NULL;
    nn_pw_init(&pw, W);
    double gb = 0, dt = 0;
    if (strcmp(what, "gq8") == 0) {
        int8_t **tq = malloc((size_t)ncopy * sizeof(void *));
        float **qs = malloc((size_t)ncopy * sizeof(void *));
        for (int c = 0; c < ncopy; c++) {
            tq[c] = malloc((size_t)in * out);
            qs[c] = malloc((size_t)out * (in / 32) * sizeof(float));
            if (!tq[c] || !qs[c]) { fprintf(stderr, "oom\n"); return 1; }
            nn_repack_q8_tiles(Wb, tq[c], qs[c], in, out);
        }
        for (int i = 0; i < 20; i++) nn_gemv_q8t_spin(y, x, tq[i % ncopy], qs[i % ncopy], in, out, pw);
        const double t0 = now_s();
        for (long r = 0; r < R; r++) nn_gemv_q8t_spin(y, x, tq[r % ncopy], qs[r % ncopy], in, out, pw);
        dt = now_s() - t0;
        gb = ((double)in * out * (1.0 + 4.0 / 32.0)) * R / 1e9;
    } else if (strcmp(what, "gbf") == 0) {
        uint16_t **th = malloc((size_t)ncopy * sizeof(void *));
        for (int c = 0; c < ncopy; c++) {
            th[c] = malloc((size_t)in * out * sizeof(uint16_t));
            if (!th[c]) { fprintf(stderr, "oom\n"); return 1; }
            nn_repack_fp16_tiles(Wb, th[c], in, out);
        }
        for (int i = 0; i < 20; i++) nn_gemv_fp16_tiled_spin(y, x, th[i % ncopy], in, out, pw);
        const double t0 = now_s();
        for (long r = 0; r < R; r++) nn_gemv_fp16_tiled_spin(y, x, th[r % ncopy], in, out, pw);
        dt = now_s() - t0;
        gb = (double)in * out * 2.0 * R / 1e9;
    } else if (strcmp(what, "cbl") == 0) {
        float **Wf = malloc((size_t)ncopy * sizeof(void *));
        for (int c = 0; c < ncopy; c++) {
            Wf[c] = malloc((size_t)in * out * sizeof(float));
            if (!Wf[c]) { fprintf(stderr, "oom\n"); return 1; }
            for (size_t i = 0; i < (size_t)in * out; i++) {
                union { uint32_t u; float f; } v;
                v.u = (uint32_t)Wb[i] << 16;
                Wf[c][i] = v.f;
            }
        }
        for (int i = 0; i < 20; i++) nn_matmul_bf16_mac_cached(y, x, Wf[i % ncopy], in, out);
        const double t0 = now_s();
        for (long r = 0; r < R; r++) nn_matmul_bf16_mac_cached(y, x, Wf[r % ncopy], in, out);
        dt = now_s() - t0;
        gb = (double)in * out * 4.0 * R / 1e9;
    } else {
        fprintf(stderr, "unknown '%s'\n", what);
        return 2;
    }
    printf("%s %dx%d W=%d: %.1f us/call, %.1f GB/s weight stream (y0=%.3f)\n",
           what, in, out, W, dt / R * 1e6, gb / dt, y[0]);
    return 0;
}
