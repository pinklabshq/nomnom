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
/* the number of the avail drafts to verify, 0 for none: with each draft accepted with chance p given the
 * ones before it, n drafts yield p (1 - p^n) / (1 - p) accepted; the pick maximises expected emitted
 * tokens per row cost among the n whose expected accepted drafts reach min_accepted, and is 0 unless
 * that ratio exceeds 1 (a plain step) */
int nn_spec_pick_drafts(int avail, double p, float min_accepted);
/* Caps one row per stream plus drafted[i] drafts at NN_SPEC_MAX_ROWS, dropping the weakest marginal
 * drafts; a stream left with a count its own rate does not pay for verifies none. */
void nn_spec_trim_drafts(int *drafted, const double *rate, int n, float min_accepted);

#endif /* NN_SPEC_H */
