/* spec - greedy speculative verify's token accounting, apart from the model step it comes from */
#ifndef NN_SPEC_H
#define NN_SPEC_H

#include <stdint.h>

#define NN_SPEC_MAX_ROWS 16

typedef struct {
    int32_t tok[NN_SPEC_MAX_ROWS]; /* accepted drafts, then the bonus token */
    int n;                         /* tokens to emit, at least 1 */
    int drafted;                   /* draft tokens the step verified */
    int accepted;                  /* leading drafts the target model picked */
} nn_spec_plan_t;

/* drafts[n] verified by pick[n + 1], each row's greedy target token. */
void nn_spec_plan_greedy(nn_spec_plan_t *out, const int32_t *drafts, int n, const int32_t *pick);

/* verify cost relative to one decode step. Measured at rows 2, 4 and 8, linearly interpolated between
 * those points and linearly extrapolated past 8. */
float nn_spec_step_cost(int rows);
/* nonzero when rate * drafted reaches min_accepted and 1 + rate * drafted expected emitted tokens
 * strictly exceeds the row cost. */
int nn_spec_verify_pays(int rows, int drafted, double rate, float min_accepted);

#endif /* NN_SPEC_H */
