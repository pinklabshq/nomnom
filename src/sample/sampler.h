/* sampler - CPU sampling: penalties, temperature, top-k, top-p, min-p, categorical draw */
#ifndef NN_SAMPLER_H
#define NN_SAMPLER_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    float temp;             /* 0 → greedy */
    int32_t top_k;          /* 0 → off */
    float top_p;            /* 1.0 → off */
    float min_p;            /* 0 → off */
    float rep_penalty;      /* 1.0 → off; divide positive / multiply negative logits of recent ids */
    float freq_penalty;     /* logit -= freq_penalty * count(id in recent) */
    float presence_penalty; /* logit -= presence_penalty if id in recent */
    int32_t penalty_last_n; /* window over `recent` (0 → off) */
    uint64_t seed;
    int32_t exact_exp;      /* nonzero → libm expf instead of the NEON exp (reference comparisons) */
} nn_sampler_params_t;

typedef struct nn_sampler nn_sampler_t;

/* allocates all scratch for `vocab` once; nn_sample never allocates */
nn_sampler_t *nn_sampler_new(const nn_sampler_params_t *p, int64_t vocab);
void nn_sampler_reset(nn_sampler_t *s, uint64_t seed);
/* may modify logits in place; returns -1 when vocab exceeds the sampler's capacity */
int32_t nn_sample(nn_sampler_t *s, float *logits, int64_t vocab,
                  const int32_t *recent, size_t n_recent);
/* total order: strict >, ties → smallest index */
int32_t nn_argmax(const float *logits, int64_t vocab);
void nn_sampler_free(nn_sampler_t *s);

/* xoshiro256** seeded through splitmix64; u01 = (next() >> 11) * 2^-53 */
void nn_rng_seed(uint64_t st[4], uint64_t seed);
uint64_t nn_rng_next(uint64_t st[4]);
double nn_rng_u01(uint64_t st[4]);

#endif /* NN_SAMPLER_H */
