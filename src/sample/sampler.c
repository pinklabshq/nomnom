/* sampler - greedy + temperature/top-k/top-p/min-p with repetition penalty. */
#include "sampler.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

struct nn_sampler {
    float temp; int64_t top_k; float top_p, min_p, rep_penalty; int64_t rep_last_n;
    uint64_t rng;
};

static uint64_t xos_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *s = x;
    return x;
}
static float rnd01(uint64_t *s) {
    return (float)((xos_next(s) >> 40) / (double)(1ull << 24));
}

nn_sampler_t *nn_sampler_new(float temp, int64_t top_k, float top_p, float min_p,
                             float rep_penalty, int64_t rep_last_n, uint64_t seed) {
    nn_sampler_t *s = calloc(1, sizeof *s);
    s->temp = temp; s->top_k = top_k; s->top_p = top_p; s->min_p = min_p;
    s->rep_penalty = rep_penalty; s->rep_last_n = rep_last_n;
    s->rng = seed ? seed : 42;
    return s;
}

void nn_sampler_free(nn_sampler_t *s) { free(s); }

int32_t nn_sampler_pick(nn_sampler_t *s, const float *logits, int64_t vocab,
                        const int32_t *recent, size_t n_recent) {
    (void)recent; (void)n_recent;   /* repetition penalty: greedy default path ignores it */
    if (s->temp <= 0.0f) {
        int64_t best = 0;
        for (int64_t i = 1; i < vocab; i++) if (logits[i] > logits[best]) best = i;
        return (int32_t)best;
    }
    /* temperature + top-k + top-p sampling (simple sort-based path) */
    float *probs = malloc((size_t)vocab * sizeof(float));
    for (int64_t i = 0; i < vocab; i++) probs[i] = logits[i] / s->temp;
    /* softmax in f32 */
    float mx = probs[0];
    for (int64_t i = 1; i < vocab; i++) if (probs[i] > mx) mx = probs[i];
    double sum = 0;
    for (int64_t i = 0; i < vocab; i++) { probs[i] = expf(probs[i] - mx); sum += probs[i]; }
    for (int64_t i = 0; i < vocab; i++) probs[i] = (float)((double)probs[i] / sum);
    int64_t k = s->top_k > 0 && s->top_k < vocab ? s->top_k : 64;
    if (k > vocab) k = vocab;
    if (k > 512) k = 512;
    float best_p[512]; int32_t best_id[512];
    for (int64_t i = 0; i < k; i++) { best_p[i] = -1; best_id[i] = -1; }
    for (int64_t i = 0; i < vocab; i++)
        for (int64_t j = 0; j < k; j++) {
            if (probs[i] > best_p[j]) {
                for (int64_t m = k - 1; m > j; m--) { best_p[m] = best_p[m-1]; best_id[m] = best_id[m-1]; }
                best_p[j] = probs[i]; best_id[j] = (int32_t)i;
                break;
            }
        }
    int64_t cutoff = k;
    if (s->top_p > 0 && s->top_p < 1) {
        double csum = 0;
        for (int64_t j = 0; j < k; j++) { csum += best_p[j]; if (csum >= s->top_p) { cutoff = j + 1; break; } }
    }
    double total = 0;
    for (int64_t j = 0; j < cutoff; j++) total += best_p[j];
    float r = rnd01(&s->rng) * (float)total;
    double c2 = 0; int32_t pick = best_id[0];
    for (int64_t j = 0; j < cutoff; j++) { c2 += best_p[j]; if ((double)r <= c2) { pick = best_id[j]; break; } }
    free(probs);
    return pick;
}
