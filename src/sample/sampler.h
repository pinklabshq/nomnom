/* sampler - greedy + temperature/top-k/top-p/min-p (task 1.11) */
#ifndef NN_SAMPLER_H
#define NN_SAMPLER_H

#include <stdint.h>
#include <stddef.h>

typedef struct nn_sampler nn_sampler_t;

nn_sampler_t *nn_sampler_new(float temp, int64_t top_k, float top_p, float min_p,
                             float rep_penalty, int64_t rep_last_n, uint64_t seed);
/* logits[vocab] -> id; the sampler owns no logits state */
int32_t nn_sampler_pick(nn_sampler_t *s, const float *logits, int64_t vocab,
                        const int32_t *recent, size_t n_recent);
void nn_sampler_free(nn_sampler_t *s);

#endif /* NN_SAMPLER_H */
