/* test_hooks - internals of src/api/nomnom.c that only the tests reach. */
#ifndef NN_TEST_HOOKS_H
#define NN_TEST_HOOKS_H

#include "api/spec.h"
#include "model/exec.h"
#include "nomnom/nomnom.h"

/* the executor model behind a public model */
nn_exec_model_t *nn_model_exec(nn_model_t *m);
/* the executor context behind a public context */
nn_exec_ctx_t *nn_ctx_exec(nn_ctx_t *c);

/* nn_spec_new with an explicit verify width and adaptive-gate minimum. */
int nn_spec_new_cfg(nn_spec_t **out, nn_model_t *m, const int32_t *prompt, size_t n, int width, float min_accepted);
/* nn_generate with those explicit values rather than the engine constants. */
int nn_generate_spec_cfg(nn_ctx_t *c,
                         const int32_t *prompt,
                         size_t n,
                         const nn_gen_params_t *p,
                         nn_token_cb_t cb,
                         void *user,
                         int width,
                         float min_accepted);

#endif /* NN_TEST_HOOKS_H */
