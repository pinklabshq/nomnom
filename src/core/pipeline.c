/* nn_pw - spinning persistent worker pool (see pipeline.h).
 *
 * D4 (docs/perf/log.md): phase state is DOUBLE-BUFFERED by epoch parity.
 * The original single next_job/fn/arg had a race: a worker still inside
 * the claim loop of phase N could fetch_add AFTER begin(N+1) reset the
 * shared counter, running the OLD fn on the NEW arg (torn phase -> the
 * intermittent SIGBUS once decode issued ~230 heterogeneous phases per
 * token). A begin()-side "wait until all workers parked" handshake fixed
 * it but tripled the barrier cost (645 -> ~1900 ns) and stalled DRAM at
 * phase entry. With per-parity slots a stale claimer either hits the OTHER
 * slot's exhausted counter (odd distance -> harmless break) or the SAME
 * slot already fully re-armed for epoch e+2 (it then executes e+2's own
 * fn/arg/job correctly and its done++ counts for e+2 - benign by
 * construction). The claim fetch_add is acq_rel and the counter re-arm is
 * a release store, so a claimer that observes the fresh counter also
 * observes the slot's fn/arg/n_jobs. */
#include <stdlib.h>
#include <stdatomic.h>
#include <sched.h>
#include "pipeline.h"

typedef struct {
    _Atomic size_t   next_job;
    _Atomic uint32_t done;   /* completions - only workers touch it */
    void (*fn)(size_t p, void *arg);
    void *arg;
    size_t n_jobs;
    char pad[128 - (sizeof(_Atomic size_t) + sizeof(_Atomic uint32_t) +
                    sizeof(void (*)(size_t, void *)) + sizeof(void *) +
                    sizeof(size_t)) % 128];
} pw_slot_t;

struct nn_pw {
    _Atomic uint64_t epoch;
    char pad0[120];          /* epoch on its own line: claim RMWs must not
                                bounce the line every parked spinner loads */
    _Atomic uint64_t *seen;
    char pad1[120];
    pw_slot_t slot[2];       /* phase state, parity = epoch & 1 */
    pthread_t *threads;
    int n_threads;
    _Atomic int stop;
    /* W6 (C6): condvar park - workers that exceed the bounded spin park on
     * this cond until the next nn_pw_begin broadcasts; ends the 8-worker
     * perpetual yield-spin between phases/tokens. */
    pthread_mutex_t park_mu;
    pthread_cond_t  park_cv;
    _Atomic int     park_waiters;
};

typedef struct { nn_pw_t *pw; int id; } pw_arg_t;

static void pw_worker(nn_pw_t *w, int id) {
    _Atomic uint64_t *myseen = &w->seen[id];
    for (;;) {
        /* The epoch is re-loaded EVERY pass: a worker that would miss a
         * fast phase must not permanently skip it (that strands the
         * driver's wait in nn_pw_wait -> hang). */
        uint64_t e;
        int idle_iters = 0;
        do {
            if (atomic_load_explicit(&w->stop, memory_order_relaxed)) return;
            e = atomic_load_explicit(&w->epoch, memory_order_acquire);
            if (e != atomic_load_explicit(myseen, memory_order_relaxed)) break;
            /* W6 tune: park only on LONG idle gaps (~1ms+ of spin), i.e.
             * between tokens - intra-token phase gaps are microsecond-scale
             * and must stay on the fast yield path (parking there costs
             * ~5-50us wake latency x hundreds of phases/token -> decode
             * collapse measured 29 vs 320 tok/s at threshold 128). */
            if (++idle_iters > 128 * 128) {
                /* park until the next begin() broadcast (epoch bump) */
                pthread_mutex_lock(&w->park_mu);
                atomic_fetch_add_explicit(&w->park_waiters, 1,
                                          memory_order_relaxed);
                if (atomic_load_explicit(&w->epoch, memory_order_acquire) == e)
                    pthread_cond_wait(&w->park_cv, &w->park_mu);
                atomic_fetch_sub_explicit(&w->park_waiters, 1,
                                          memory_order_relaxed);
                pthread_mutex_unlock(&w->park_mu);
            } else {
                for (int b = 0; b < 32; b++)
#if defined(__aarch64__)
                    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
                    __asm__ __volatile__("pause" ::: "memory");
#endif
            }
        } while (1);
        atomic_store_explicit(myseen, e, memory_order_relaxed);
        pw_slot_t *s = &w->slot[e & 1];
        for (;;) {
            /* no epoch re-check needed: the slots make stale claims either
             * harmless (other parity: counter exhausted) or CORRECT (same
             * parity re-armed for e+2: acq_rel claim orders the slot's
             * fn/arg/n_jobs reads after the observed release re-arm). */
            size_t j = atomic_fetch_add_explicit(&s->next_job, 1,
                                                 memory_order_acq_rel);
            if (j >= s->n_jobs) break;
            s->fn(j, s->arg);
            atomic_fetch_add_explicit(&s->done, 1, memory_order_release);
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
    pthread_mutex_init(&w->park_mu, NULL);
    pthread_cond_init(&w->park_cv, NULL);
    if (!w->threads || !w->seen) { free(w->threads); free(w->seen); free(w); return -1; }
    /* both slots start exhausted: any claim before the first begin breaks */
    for (int s2 = 0; s2 < 2; s2++) {
        atomic_store_explicit(&w->slot[s2].next_job, (size_t)1,
                              memory_order_relaxed);
        w->slot[s2].n_jobs = 0;
    }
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
    /* wake any PARKED workers before joining - they sleep in the condvar
     * and would never see the stop flag (observed hang at exit). */
    pthread_mutex_lock(&w->park_mu);
    pthread_cond_broadcast(&w->park_cv);
    pthread_mutex_unlock(&w->park_mu);
    for (int i = 0; i < w->n_threads; i++)
        pthread_join(w->threads[i], NULL);
    pthread_mutex_destroy(&w->park_mu);
    pthread_cond_destroy(&w->park_cv);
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
    const uint64_t e = atomic_load_explicit(&w->epoch, memory_order_relaxed);
    pw_slot_t *s = &w->slot[(e + 1) & 1];   /* the NEXT phase's slot */
    s->fn = fn;
    s->arg = arg;
    s->n_jobs = n_jobs;
    atomic_store_explicit(&s->done, 0, memory_order_relaxed);
    /* release: a claimer that sees the fresh counter sees fn/arg/n_jobs */
    atomic_store_explicit(&s->next_job, 0, memory_order_release);
    atomic_thread_fence(memory_order_seq_cst);
    atomic_fetch_add_explicit(&w->epoch, 1, memory_order_release);
    /* W6: always broadcast under the mutex (a no-op when nobody is parked,
     * but the "skip if waiters==0" fast path was a LOST-WAKEUP race: a
     * worker could sit between its park_waiters++ (outside any lock order)
     * and the cond wait while we read 0 and skipped the signal -> hang). */
    pthread_mutex_lock(&w->park_mu);
    pthread_cond_broadcast(&w->park_cv);
    pthread_mutex_unlock(&w->park_mu);
}

void nn_pw_wait(nn_pw_t *w) {
    if (!w || w->n_threads < 2) return;
    const uint64_t e = atomic_load_explicit(&w->epoch, memory_order_relaxed);
    pw_slot_t *s = &w->slot[e & 1];
    for (;;) {
        /* every claim ran fn to completion before the caller's frame may
         * be reused (fn increments done after finishing) */
        if (atomic_load_explicit(&s->done, memory_order_acquire)
                >= s->n_jobs)
            return;
        for (int b = 0; b < 32; b++)
#if defined(__aarch64__)
            __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
            __asm__ __volatile__("pause" ::: "memory");
#endif
    }
}
