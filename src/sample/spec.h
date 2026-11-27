/* spec - speculative verify token accounting and draft planning, apart from the model step it comes from */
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

/* picks row's sampled target token and pushes it through the generation state, setting done when
 * generation ends at it; tok must be set whenever a token was picked, even if the push then fails */
typedef int (*nn_spec_sampled_pick_t)(void *user, int row, int32_t *tok, int *done);

/* Sampled speculative verify: row 0 first, accepting draft i while row i picks drafts[i], and stopping
 * at done, the first mismatch, or the bonus token of row n. Every picked token joins out before a push
 * error is returned, so the caller can roll the step back after the tokens that were emitted. The
 * callback's nonzero return stops the plan and is returned. */
int nn_spec_plan_sampled(nn_spec_plan_t *out,
                         const int32_t *drafts,
                         int n,
                         nn_spec_sampled_pick_t pick,
                         void *user,
                         int *done);

/* verify cost relative to one decode step: measured at 2, 3, 4, 6, 8, 12 and 16 rows, linearly
 * interpolated between those points and extrapolated past 16 */
float nn_spec_step_cost(int rows);
/* the number of the avail drafts to verify, 0 for none: with each draft accepted with chance p given the
 * ones before it, n drafts yield p (1 - p^n) / (1 - p) accepted; the pick maximises expected emitted
 * tokens per row cost among the n whose expected accepted drafts reach min_accepted, and is 0 unless
 * that ratio exceeds 1 (a plain step) */
int nn_spec_pick_drafts(int avail, double p, float min_accepted);
/* The drafts each of n streams verifies in one shared step, at most avail[i] of stream i's and
 * NN_SPEC_MAX_ROWS rows in all (one per stream plus its drafts). With stream i's drafts each accepted with
 * chance p[i] given the ones before it, the pick maximises the step's expected emitted tokens per row
 * cost exactly, over every split whose streams each verify none or enough drafts to yield min_accepted
 * expected accepted ones; all zero unless that beats the plain step's n / cost(n). For one stream it
 * equals nn_spec_pick_drafts. */
void nn_spec_pick_batch(const int *avail, const double *p, int n, float min_accepted, int *drafted);

#endif /* NN_SPEC_H */
