/* Thin runner around the shared gate suite (implementation lives in
 * src/core/gates.c so the nomnom CLI can embed it too). */
#include <stdio.h>
#include "nomnom/nomnom.h"

int main(void) {
    nn_gates_t g;
    const int rc = nn_run_gates(&g);
    printf("%d passed, %d failed\n", g.passed, g.failed);
    if (rc == 0)
        printf("ALL WEIGHTLESS GATES PASSED - this proves the code sound.\n"
               "It says NOTHING about any real checkpoint.\n");
    return rc;
}
