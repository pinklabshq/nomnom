/* tools/membw.c - measured DRAM read-bandwidth ceiling for the roofline.
 *
 * Decode gemv kernels are weight-STREAM readers: each worker walks a private
 * contiguous span once per token. This bench reproduces exactly that shape:
 * T threads, each summing a private 256 MiB float buffer with NEON loads
 * (4 accumulators, 64 B per iteration), several passes, aggregate GB/s.
 * Sweep thread counts; the max is the practical ceiling for any
 * weight-streaming decode on this machine (spec sheet numbers are not).
 * Window = first thread create .. last join; at ~1 s per point the create
 * overhead (~us) is noise. macOS has no pthread_barrier (POSIX optional).
 *
 * Usage: membw [threads_csv]   (default sweep 1,2,4,6,8,10,12,14)
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define BUF_BYTES (256u * 1024u * 1024u)
#define PASSES 6

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

typedef struct {
    float *buf;
    size_t n;            /* floats */
    double sink;
} warg_t;

static void *worker(void *p) {
    warg_t *a = p;
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0),
                s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
    for (int pass = 0; pass < PASSES; pass++) {
        const float *x = a->buf;
        for (size_t i = 0; i + 16 <= a->n; i += 16) {
            s0 = vaddq_f32(s0, vld1q_f32(x + i));
            s1 = vaddq_f32(s1, vld1q_f32(x + i + 4));
            s2 = vaddq_f32(s2, vld1q_f32(x + i + 8));
            s3 = vaddq_f32(s3, vld1q_f32(x + i + 12));
        }
    }
    a->sink = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#else
    double s = 0;
    for (int pass = 0; pass < PASSES; pass++)
        for (size_t i = 0; i < a->n; i++) s += a->buf[i];
    a->sink = s;
#endif
    return NULL;
}

static double run_one(int T) {
    pthread_t th[64];
    warg_t args[64];
    for (int i = 0; i < T; i++) {
        args[i].buf = malloc(BUF_BYTES);
        args[i].n = BUF_BYTES / sizeof(float);
        if (!args[i].buf) { fprintf(stderr, "oom\n"); exit(1); }
        memset(args[i].buf, 1, BUF_BYTES);   /* fault + non-zero */
    }
    const double t0 = now_s();
    for (int i = 0; i < T; i++) pthread_create(&th[i], NULL, worker, &args[i]);
    for (int i = 0; i < T; i++) pthread_join(th[i], NULL);
    const double t1 = now_s();
    for (int i = 0; i < T; i++) free(args[i].buf);
    const double gb = (double)T * PASSES * BUF_BYTES / 1e9;
    return gb / (t1 - t0);
}

int main(int argc, char **argv) {
    int sweep[16] = { 1, 2, 4, 6, 8, 10, 12, 14 };
    int ns = 8;
    if (argc > 1) {
        ns = 0;
        char *tok = strtok(argv[1], ",");
        while (tok && ns < 16) { sweep[ns++] = atoi(tok); tok = strtok(NULL, ","); }
    }
    printf("membw: %u MiB/thread x %d passes, NEON f32 stream-sum\n",
           BUF_BYTES >> 20, PASSES);
    double best = 0;
    int bestT = 0;
    for (int i = 0; i < ns; i++) {
        /* best of 3 per point (first touch after malloc is the cold run) */
        double b = 0;
        for (int r = 0; r < 3; r++) {
            const double g = run_one(sweep[i]);
            if (g > b) b = g;
        }
        printf("  threads=%-2d  %.1f GB/s\n", sweep[i], b);
        if (b > best) { best = b; bestT = sweep[i]; }
    }
    printf("ceiling: %.1f GB/s at %d threads (practical read BW for weight streaming)\n",
           best, bestT);
    return 0;
}
