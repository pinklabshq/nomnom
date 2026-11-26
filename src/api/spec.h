/* spec - one greedy stream's prompt-lookup speculative decoding, shared by nn_generate and nomnom serve.
 * The caller pushes the first token (the one picked from the prompt's logits) with nn_spec_push, then
 * calls nn_spec_gen_step for each decode step. */
#ifndef NN_API_SPEC_H
#define NN_API_SPEC_H

#include <stddef.h>
#include <stdint.h>

#include "api/gen.h"
#include "nomnom/nomnom.h"
#include "sample/spec.h"

typedef struct nn_spec nn_spec_t;

typedef struct {
    nn_spec_plan_t plan;
    int64_t start; /* context position before the step */
    int multirow;  /* the step is a consecutive multi-row verify that finish rolls back */
} nn_spec_emit_t;

/* *out stays NULL when NOMNOM_EXP_SPEC is off or the model cannot run multi-row steps (KV_FP8, or the
 * file). The prompt is copied at creation; the lookup index is built from it and the emitted tokens at
 * the first speculative step. */
int nn_spec_new(nn_spec_t **out, nn_model_t *m, const int32_t *prompt, size_t n);
void nn_spec_free(nn_spec_t *sp);
void nn_spec_push(nn_spec_t *sp, int32_t id);

/* One decode step of a generation: verify, pass the emitted tokens through nn_gen_push and nn_spec_push
 * in order, roll the verify back, then return the last emitted token in *next and whether generation
 * ends at it in *done. */
int nn_spec_gen_step(nn_spec_t *sp, nn_ctx_t *c, nn_gen_t *g, int32_t last, int32_t *next, int *done);

/* One verify step for n independent greedy streams (1 <= n <= NN_ROWS_MAX): each stream's rows are its
 * last token followed by the drafts its own gate chooses, capped together at NN_ROWS_MAX. outs[i] is the
 * acceptance plan of stream i; streams without drafts emit only their row's greedy pick. The gate's row
 * cost is the stream's own row count, an approximation of the shared step's cost. */
int nn_spec_step_batch(nn_spec_t **sps, nn_ctx_t **cs, const int32_t *last, nn_spec_emit_t *outs, int n);
/* Rolls c's verify back after emitted of its plan's tokens have been taken, and counts them as generated. */
int nn_spec_finish(nn_ctx_t *c, const nn_spec_emit_t *out, int emitted);
/* nn_spec_step_batch plus nn_spec_gen_step's per-stream emission and finish. done[i], next[i] and rcs[i]
 * are stream i's end flag, last emitted token and emission/rollback status. The return is the group
 * step's status; when it fails every rcs[i] is that status. */
int nn_spec_gen_step_batch(
    nn_spec_t **sps, nn_ctx_t **cs, nn_gen_t **gs, const int32_t *last, int32_t *next, int *done, int *rcs, int n);

#endif /* NN_API_SPEC_H */
