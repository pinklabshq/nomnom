/* exec - model load + per-token GPU executor (tasks 1.8/1.10). */
#ifndef NN_EXEC_H
#define NN_EXEC_H

#include <stddef.h>
#include <stdint.h>
#include "nnq/nnq.h"
#include "tok/tokenizer.h"

typedef struct nn_exec nn_exec_t;

/* loads the artifact, wraps it as a Metal buffer, builds the qwen2 op list */
int  nn_exec_open(nn_exec_t **out, const char *artifact_path, int64_t ctx,
                  char *err, size_t errsz);
void nn_exec_close(nn_exec_t *e);

/* prefill: feed prompt ids[0..n-2]; returns the first generated id (argmax) */
int32_t nn_exec_prefill(nn_exec_t *e, const int32_t *ids, size_t n, char *err, size_t errsz);
/* decode one step from the ring: returns the next id */
int32_t nn_exec_decode_step(nn_exec_t *e);

/* logits readback (for the sampler / pinned-logits gate) */
const float *nn_exec_logits(nn_exec_t *e, int64_t *n);

/* KV reset for a fresh prompt */
void nn_exec_kv_reset(nn_exec_t *e);

/* tokenizer (owned) + specials */
const nn_tok_t *nn_exec_tok(const nn_exec_t *e);

#endif /* NN_EXEC_H */
