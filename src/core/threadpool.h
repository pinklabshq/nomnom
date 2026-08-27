/* nn_tp - tiny reusable thread pool for the forward pass (gap B, Card C).
 *
 * One pool per model; jobs are parcel-claimed across workers with a
 * generation handshake. Deadlock-free by construction: workers only wait on
 * the condvar for a new run; the run barrier is a done/active-count pair.
 * No locks are taken while a job executes (fn runs lock-free).
 */
#ifndef NN_TP_H
#define NN_TP_H

#include <stddef.h>
#include <pthread.h>

typedef struct nn_tp nn_tp_t;

/* n_threads workers (>= 1); returns 0 ok. */
int nn_tp_init(nn_tp_t **out, int n_threads);
void nn_tp_free(nn_tp_t *tp);
/* run n_jobs jobs fn(i, arg) in parallel; returns after ALL complete. */
void nn_tp_run(nn_tp_t *tp, size_t n_jobs,
               void (*fn)(size_t i, void *arg), void *arg);
int  nn_tp_threads(const nn_tp_t *tp);

#endif /* NN_TP_H */
