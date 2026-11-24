/* kl - reference distributions for nomnom ppl: the log-sum-exp and top-k of a logit row, and the KL
 * divergence of a new row from a reference stored as its top-k. */
#ifndef NN_KL_H
#define NN_KL_H

#include <stdint.h>

/* log(sum_i exp(x[i])) over x[0..V), in double: the max plus the log of the sum of exp(x[i] - max) */
double kl_lse(const float *x, int64_t V);

/* The k largest values of x[0..V) (1 <= k <= V) in descending order, ties broken toward the lower
 * index, into ids[0..k) and vals[0..k). */
void kl_topk(const float *x, int64_t V, int k, int32_t *ids, float *vals);

/* KL(ref || new) with the reference stored as its top-k (ids, ref_vals, ref_lse) and the new row x
 * with its log-sum-exp new_lse. With p_i = exp(ref_vals[i] - ref_lse), q_i = exp(x[ids[i]] - new_lse),
 * p_tail = max(0, 1 - sum p_i) and q_tail = max(1e-12, 1 - sum q_i):
 *     sum_i p_i (log p_i - log q_i) + (p_tail > 0 ? p_tail log(p_tail / q_tail) : 0),
 * with log p_i = ref_vals[i] - ref_lse and log q_i = x[ids[i]] - new_lse taken directly, not through
 * exp and log. All in double. This is a lower bound on the full KL (log-sum inequality), exact when
 * the top-k holds all the mass. *p_tail receives p_tail. */
double kl_div(
    const int32_t *ids, const float *ref_vals, int k, double ref_lse, const float *x, double new_lse, double *p_tail);

/* The q-quantile (0 <= q <= 1) of v[0..n) (n >= 1), which it sorts ascending in place: the element at
 * index floor(q * (n - 1) + 0.5) after sorting. */
double kl_quantile(double *v, int64_t n, double q);

#endif /* NN_KL_H */
