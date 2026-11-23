/* ref_sample - scalar reference for the CPU sampler (f64 sums, full sorts, libm expf) */
#ifndef NN_REF_SAMPLE_H
#define NN_REF_SAMPLE_H

#include "sample/sampler.h"

int32_t nn_ref_sample(const float *logits,
                      int64_t vocab,
                      const nn_sampler_params_t *p,
                      uint64_t rng_state[4],
                      const int32_t *recent,
                      size_t n_recent);

#endif /* NN_REF_SAMPLE_H */
