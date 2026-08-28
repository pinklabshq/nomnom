/* nn_pw - spinning persistent worker pool (see pipeline.h). */
#include <stdlib.h>
#include <stdatomic.h>
#include <sched.h>
#include "pipeline.h"

struct nn_pw {
    _Atomic uint64_t epoch;
    _Atomic uint64_t *seen;
    _Atomic size_t   next_job;
    _Atomic uint32_t done;   /* completions - only workers touch it */
    void (*fn)(size_t p, void *arg);
    void *arg;
    size_t n_jobs;
    pthread_t *threads;
    int n_threads;
    _Atomic int stop;
};

typedef struct { nn_pw_t *pw; int id; } pw_arg_t;

static void pw_worker(nn_pw_t *w, int id) {
    _Atomic uint64_t *myseen = &w->seen[id];
    for (;;) {
        /* The epoch is re-loaded EVERY pass: a worker that would miss a
         * fast phase must not permanently skip it (that strands the
         * driver's wait in nn_pw_wait -> hang). */
        uint64_t e;
        do {
            if (atomic_load_explicit(&w->stop, memory_order_relaxed)) return;
            e = atomic_load_explicit(&w->epoch, memory_order_acquire);
            if (e != atomic_load_explicit(myseen, memory_order_relaxed)) break;
            for (int b = 0; b < 32; b++)
#if defined(__aarch64__)
                __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
                __asm__ __volatile__("pause" ::: "memory");
#endif
        } while (1);
        atomic_store_explicit(myseen, e, memory_order_relaxed);
        for (;;) {
            size_t j = atomic_fetch_add_explicit(&w->next_job, 1,
                                                 memory_order_relaxed);
            if (j >= w->n_jobs) break;
            w->fn(j, w->arg);
            atomic_fetch_add_explicit(&w->done, 1, memory_order_release);
        }
    }
}

static void *pw_main(void *p) {
    pw_arg_t *a = p;
    nn_pw_t *w = a->pw;
    int id = a->id;
    free(a);
    pw_worker(w, id);
    return NULL;
}

int nn_pw_init(nn_pw_t **out, int n_workers) {
    nn_pw_t *w;
    if (n_workers < 1) n_workers = 1;
    if (n_workers > 32) n_workers = 32;
    w = calloc(1, sizeof *w);
    if (!w) return -1;
    w->n_threads = n_workers;
    w->threads = calloc((size_t)n_workers, sizeof(pthread_t));
    w->seen = calloc((size_t)n_workers, sizeof(_Atomic uint64_t));
    if (!w->threads || !w->seen) { free(w->threads); free(w->seen); free(w); return -1; }
    for (int i = 0; i < n_workers; i++) {
        pw_arg_t *a = malloc(sizeof *a);
        a->pw = w;
        a->id = i;
        if (pthread_create(&w->threads[i], NULL, pw_main, a) != 0) {
            w->n_threads = i;
            break;
        }
    }
    *out = w;
    return 0;
}

void nn_pw_free(nn_pw_t *w) {
    if (!w) return;
    atomic_store_explicit(&w->stop, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&w->epoch, 1, memory_order_release);
    for (int i = 0; i < w->n_threads; i++)
        pthread_join(w->threads[i], NULL);
    free(w->threads);
    free(w->seen);
    free(w);
}

int nn_pw_threads(const nn_pw_t *w) { return w ? w->n_threads : 1; }

void nn_pw_begin(nn_pw_t *w, size_t n_jobs,
                 void (*fn)(size_t p, void *arg), void *arg) {
    if (!w || n_jobs < 2 || w->n_threads < 2) {
        for (size_t j = 0; j < n_jobs; j++) fn(j, arg);
        return;
    }
    w->fn = fn;   /* plain store; ordered by the release fetch_add below */
    w->arg = arg;
    w->n_jobs = n_jobs;
    /* Reset the claim/completion counters BEFORE publishing the epoch:
     * a worker can only increment them after observing the NEW epoch, so
     * a reset-after-bump could wipe a just-incremented counting store and
     * let nn_pw_wait return while a worker still runs fn on the caller's
     * now-popped stack frame (the intermittent tiled OOB). Progress is
     * counted by `done` (workers-only), which guarantees every job ran to
     * completion before the caller's frame is reused. */
    atomic_store_explicit(&w->next_job, 0, memory_order_relaxed);
    atomic_store_explicit(&w->done, 0, memory_order_relaxed);
    atomic_thread_fence(memory_order_seq_cst);
    atomic_fetch_add_explicit(&w->epoch, 1, memory_order_release);
}

void nn_pw_wait(nn_pw_t *w) {
    if (!w || w->n_threads < 2) return;
    for (;;) {
        /* every claim ran fn to completion before the caller's frame may
         * be reused (fn increments `done` after finishing) */
        if (atomic_load_explicit(&w->done, memory_order_acquire)
                >= w->n_jobs)
            return;
        for (int b = 0; b < 32; b++)
#if defined(__aarch64__)
            __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
            __asm__ __volatile__("pause" ::: "memory");
#endif
    }
}
