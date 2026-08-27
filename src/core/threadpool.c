/* nn_tp - tiny reusable thread pool (see threadpool.h). */
#include <stdlib.h>
#include <string.h>
#include "threadpool.h"

struct nn_tp {
    void (*fn)(size_t i, void *arg);
    void *arg;
    size_t n_jobs;
    size_t next_job;
    int active;
    int done;
    int stop;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_t *threads;
    int n_threads;
};

static void claim_loop(nn_tp_t *tp) {
    for (;;) {
        size_t job;
        pthread_mutex_lock(&tp->mu);
        for (;;) {
            if (tp->stop) { pthread_mutex_unlock(&tp->mu); return; }
            if (tp->done && tp->next_job >= tp->n_jobs) {
                /* a new run may arrive later; wait instead of spinning */
                pthread_cond_wait(&tp->cv, &tp->mu);
                continue;
            }
            if (tp->next_job < tp->n_jobs) break;
            pthread_cond_wait(&tp->cv, &tp->mu);
        }
        job = tp->next_job++;
        tp->active++;
        pthread_mutex_unlock(&tp->mu);

        if (job < tp->n_jobs) {
            void (*fn)(size_t, void *) = tp->fn;
            void *arg = tp->arg;
            fn(job, arg);
        }
        pthread_mutex_lock(&tp->mu);
        tp->active--;
        if (tp->active == 0 && tp->next_job >= tp->n_jobs) {
            tp->done = 1;
            pthread_cond_broadcast(&tp->cv);
        }
        pthread_mutex_unlock(&tp->mu);
    }
}

static void *worker_main(void *p) {
    claim_loop((nn_tp_t *)p);
    return NULL;
}

int nn_tp_init(nn_tp_t **out, int n_threads) {
    nn_tp_t *tp;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 64) n_threads = 64;
    tp = calloc(1, sizeof *tp);
    if (!tp) return -1;
    tp->n_threads = n_threads;
    pthread_mutex_init(&tp->mu, NULL);
    pthread_cond_init(&tp->cv, NULL);
    tp->threads = calloc((size_t)n_threads, sizeof(pthread_t));
    if (!tp->threads) { free(tp); return -1; }
    for (int i = 0; i < n_threads; i++) {
        if (pthread_create(&tp->threads[i], NULL, worker_main, tp) != 0) {
            tp->n_threads = i;   /* fewer workers: still correct */
            break;
        }
    }
    *out = tp;
    return 0;
}

void nn_tp_free(nn_tp_t *tp) {
    if (!tp) return;
    pthread_mutex_lock(&tp->mu);
    tp->stop = 1;
    pthread_cond_broadcast(&tp->cv);
    pthread_mutex_unlock(&tp->mu);
    int n = tp->n_threads;
    for (int i = 0; i < n; i++)
        pthread_join(tp->threads[i], NULL);
    free(tp->threads);
    pthread_mutex_destroy(&tp->mu);
    pthread_cond_destroy(&tp->cv);
    free(tp);
}

void nn_tp_run(nn_tp_t *tp, size_t n_jobs,
               void (*fn)(size_t i, void *arg), void *arg) {
    if (!tp || n_jobs < 2 || tp->n_threads < 2) {
        /* serialize the tiny case (also used as the fallback path) */
        for (size_t i = 0; i < n_jobs; i++) fn(i, arg);
        return;
    }
    pthread_mutex_lock(&tp->mu);
    tp->fn = fn;
    tp->arg = arg;
    tp->n_jobs = n_jobs;
    tp->next_job = 0;
    tp->active = 0;
    tp->done = 0;
    pthread_cond_broadcast(&tp->cv);
    while (!tp->done) pthread_cond_wait(&tp->cv, &tp->mu);
    pthread_mutex_unlock(&tp->mu);
}

int nn_tp_threads(const nn_tp_t *tp) {
    return tp ? tp->n_threads : 1;
}
