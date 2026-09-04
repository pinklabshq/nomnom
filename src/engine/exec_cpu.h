/* exec_cpu — pool v2 + chunk-claim executor over an op list (F0 freeze).
 *
 * ONE persistent pool (pipeline.c spin pool is the seed), N = P-core
 * count (NN_PW override honoured), work items = (op, chunk) behind one
 * atomic cursor; barriers ONLY where the oplist marks a dependency
 * (plan §3 F2; SYSTEM_DESIGN §7.4). Workers park after ~50 us idle
 * (os_sync_wait_on_address; condvar fallback). Target: barriers per
 * token 197 -> <= 60 at q15 (measured in F2, not assumed).
 */
#ifndef NN_ENGINE_EXEC_CPU_H
#define NN_ENGINE_EXEC_CPU_H

#include "ops.h"
#include "kernels.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nn_exec_cpu nn_exec_cpu_t;

typedef struct {
    int n_threads;       /* 0 = P-core default (hw.perflevel0)         */
    int park_us;         /* idle park threshold, 0 = default 50        */
} nn_exec_cpu_opts;

int  nn_exec_cpu_create(nn_exec_cpu_t **out, const nn_oplist_t *l,
                        nn_ctx_t *cx, const nn_exec_cpu_opts *opts);
/* Run ops [from, to) of the op list for the current token/chunk.
 * Returns 0, or -1 after printing the failing op (fail loudly). */
int  nn_exec_cpu_run(nn_exec_cpu_t *e, int from_op, int to_op);
/* Barriers executed by the last run (measured, printed with profile). */
int  nn_exec_cpu_barrier_count(nn_exec_cpu_t *e);
int nn_exec_cpu_threads(nn_exec_cpu_t *e);
void nn_exec_cpu_free(nn_exec_cpu_t *e);

#ifdef __cplusplus
}
#endif
#endif /* NN_ENGINE_EXEC_CPU_H */
