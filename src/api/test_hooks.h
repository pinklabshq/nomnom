/* test_hooks - internals of src/api/nomnom.c that only the tests reach. */
#ifndef NN_TEST_HOOKS_H
#define NN_TEST_HOOKS_H

#include "model/exec.h"
#include "nomnom/nomnom.h"

/* the executor context behind a public context */
nn_exec_ctx_t *nn_ctx_exec(nn_ctx_t *c);

#endif /* NN_TEST_HOOKS_H */
