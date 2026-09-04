/* engine — the rebuilt top-level API (Phase F0 freeze).
 *
 * Strangler (plan §2): lives in src/engine/ next to src/core/model.c;
 * the old engine keeps running the pinned gate cases until the new one
 * reproduces them, then model.c's forward/load are deleted (F4).
 *
 * nn_engine_open: mmap the artifact, pick kernels per class once,
 * build the op list, size + print the memory plan and the ONE
 * effective-config banner, wire the executor. step()/prefill() never
 * read the environment (no getenv in the forward, ever).
 */
#ifndef NN_ENGINE_ENGINE_H
#define NN_ENGINE_ENGINE_H

#include "nnq.h"
#include "ops.h"
#include "kernels.h"
#include "arena.h"
#include "kv.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *path;        /* .nnq artifact                            */
    nn_be_t     executor;    /* NN_BE_CPU or NN_BE_METAL                 */
    int         max_ctx;     /* requested ctx; refused if out of range   */
    int         logits_rows; /* prefill: rows computed (0 = last only)   */
    int         n_threads;   /* 0 = P-core default                       */
    int         kv_f16;      /* default 1                                */
    int         residency;   /* wire artifact+KV+arena (MTLResidencySet) */
    char        err[256];    /* refusal reason, always set on -1         */
} nn_engine_opts;

typedef struct nn_engine nn_engine_t;

/* Open + validate + arm. Returns 0 / -1 with opts->err set (opts is
 * mutated for the refusal reason — pass a writable struct). */
int   nn_engine_open(nn_engine_t **out, nn_engine_opts *opts);

/* Decode one token at position pos. Returns 0 / -1. */
int   nn_engine_step(nn_engine_t *e, int32_t token, int pos);

/* Prefill ids[0..n) starting at start_pos; logits only for the
 * configured rows (logits_rows; the gate binary asks for all rows). */
int   nn_engine_prefill(nn_engine_t *e, const int32_t *ids, int n,
                        int start_pos);

const float *nn_engine_logits(const nn_engine_t *e);
/* Argmax with the CPU nn_argmax total order (strict >, ties smallest). */
int32_t nn_engine_argmax(const nn_engine_t *e);
int   nn_engine_vocab(const nn_engine_t *e);   /* lm_head rows */
/* Next token id for a pipelined GPU run (the only wait point). */
int   nn_engine_sync(nn_engine_t *e);

void  nn_engine_close(nn_engine_t *e);

#ifdef __cplusplus
}
#endif
#endif /* NN_ENGINE_ENGINE_H */
