/* membw - CPU memory read bandwidth, the ceiling for any weight-streaming loop.
 *
 * T threads each sum a private 256 MiB float buffer with NEON loads (4 accumulators,
 * 64 B per iteration) for several passes; the aggregate GB/s of the best of three
 * runs is reported per thread count. The timed window runs from the first thread
 * create to the last join, which adds microseconds to a run of about a second.
 *
 * Usage: membw [threads_csv]   (default sweep 1,2,4,6,8,10,12,14; 1..64 threads)
 */
#define _POSIX_C_SOURCE 200809L
#include <arm_neon.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define BUF_BYTES (256u * 1024u * 1024u)
#define PASSES 6
#define MAX_THREADS 64
#define MAX_POINTS 16

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

typedef struct {
    float *buf;
    size_t n; /* floats */
    double sink;
} warg_t;

static void *worker(void *p) {
    warg_t *a = p;
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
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
    return NULL;
}

static double run_one(int T) {
    pthread_t th[MAX_THREADS];
    warg_t args[MAX_THREADS];
    for (int i = 0; i < T; i++) {
        args[i].buf = malloc(BUF_BYTES);
        args[i].n = BUF_BYTES / sizeof(float);
        if (!args[i].buf) {
            fprintf(stderr, "membw: out of memory\n");
            exit(1);
        }
        memset(args[i].buf, 1, BUF_BYTES); /* fault the pages in, non-zero data */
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
    int sweep[MAX_POINTS] = {1, 2, 4, 6, 8, 10, 12, 14};
    int ns = 8;
    if (argc > 1) {
        ns = 0;
        for (char *tok = strtok(argv[1], ","); tok; tok = strtok(NULL, ",")) {
            char *end;
            errno = 0;
            const long t = strtol(tok, &end, 10);
            if (end == tok || *end || errno || t < 1 || t > MAX_THREADS || ns == MAX_POINTS) {
                fprintf(stderr, "usage: membw [threads_csv], at most %d counts, each in 1..%d\n", MAX_POINTS,
                        MAX_THREADS);
                return 2;
            }
            sweep[ns++] = (int)t;
        }
    }
    printf("membw: %u MiB/thread x %d passes, NEON f32 stream-sum\n", BUF_BYTES >> 20, PASSES);
    double best = 0;
    int bestT = 0;
    for (int i = 0; i < ns; i++) {
        double b = 0;
        for (int r = 0; r < 3; r++) {
            const double g = run_one(sweep[i]);
            if (g > b) b = g;
        }
        printf("  threads=%-2d  %.1f GB/s\n", sweep[i], b);
        if (b > best) {
            best = b;
            bestT = sweep[i];
        }
    }
    printf("ceiling: %.1f GB/s at %d threads (practical read BW for weight streaming)\n", best, bestT);
    return 0;
}
