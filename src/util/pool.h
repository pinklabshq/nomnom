/* nn_pw - spinning persistent worker pool (epoch pipeline).
 * Workers park on a generation counter with pause-backoff (NO condvar in
 * the hot path); a phase's jobs are claimed atomically. The driver pays one
 * publish + one settle per PHASE (not per gemv), removing the measured
 * ~60us condvar handshake for decode. */
#ifndef NN_PW_H
#define NN_PW_H

#include <stddef.h>
#include <stdint.h>
#include <pthread.h>

typedef struct nn_pw nn_pw_t;

int  nn_pw_init(nn_pw_t **out, int n_workers);
void nn_pw_free(nn_pw_t *pw);
int  nn_pw_threads(const nn_pw_t *pw);
/* publish a phase: workers run fn(0..n_jobs-1, arg) once. Driver then calls
 * nn_pw_wait(). Interleaved phases: begin -> wait -> begin ... */
void nn_pw_begin(nn_pw_t *pw, size_t n_jobs,
                 void (*fn)(size_t p, void *arg), void *arg);
void nn_pw_wait(nn_pw_t *pw);

#endif /* NN_PW_H */
