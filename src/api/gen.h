/* gen - the token side of one generation, shared by nn_generate and nomnom serve: picking each token
 * (argmax or the sampler), the penalty window, streaming detokenization, stop strings and the
 * callback, as include/nomnom/nomnom.h documents for nn_generate. The caller runs the model. */
#ifndef NN_GEN_H
#define NN_GEN_H

#include <stdint.h>

#include "nomnom/nomnom.h"

typedef struct nn_gen nn_gen_t;

/* Checks p (NULL for greedy defaults), which with its stop strings must outlive the generation, as
 * nn_generate does. NN_OK, NN_E_ARG, NN_E_UNSUPPORTED (stop strings without a tokenizer) or NN_E_IO. */
int nn_gen_new(nn_gen_t **out, nn_model_t *m, const nn_gen_params_t *p, nn_token_cb_t cb, void *user);
void nn_gen_free(nn_gen_t *g);
/* nonzero when tokens are drawn on the CPU (a temperature or a penalty), 0 when they are the argmax */
int nn_gen_sampled(const nn_gen_t *g);
/* the next token from a context's logits */
int32_t nn_gen_pick(nn_gen_t *g, const float *logits);
/* Takes id as the next generated token and passes the text that became final to the callback. *done
 * says generation ends at id (EOS, max_tokens, a stop string, the callback); id is then not run.
 * NN_OK or NN_E_IO. */
int nn_gen_push(nn_gen_t *g, int32_t id, int *done);
/* Ends a generation that stopped with rc: for NN_OK and NN_E_CTX, the last callback (id -1) gets the
 * withheld text. Returns rc, or NN_E_IO when out of memory. */
int nn_gen_end(nn_gen_t *g, int rc);

#endif /* NN_GEN_H */
