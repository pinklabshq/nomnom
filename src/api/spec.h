/* spec - one greedy stream's prompt-lookup speculative decoding, shared by nn_generate and nomnom serve.
 * The caller pushes the first token (the one picked from the prompt's logits) with nn_spec_push, then
 * calls nn_spec_gen_step for each decode step. */
#ifndef NN_API_SPEC_H
#define NN_API_SPEC_H

#include <stddef.h>
#include <stdint.h>

#include "api/gen.h"
#include "nomnom/nomnom.h"

typedef struct nn_spec nn_spec_t;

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

#endif /* NN_API_SPEC_H */
