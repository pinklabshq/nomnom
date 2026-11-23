/* ref_sample - scalar reference for the CPU sampler.
 *
 * Same pipeline as src/sample/sampler.c and tests/ref/ref_sample.py: penalties →
 * temperature → sort (logit desc, index asc) → top-k → top-p → min-p →
 * softmax → categorical draw. f32 arithmetic per element, f64 running sums,
 * libm expf, no shortcuts.
 */
#include "ref/ref_sample.h"
#include "ref/ref_kernels.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

typedef struct {
    float s;
    int32_t id;
} ent_t;

static int cmp_desc(const void *a, const void *b) {
    const ent_t *x = a, *y = b;
    if (x->s > y->s) return -1;
    if (x->s < y->s) return 1;
    return (x->id > y->id) - (x->id < y->id);
}

static void penalties(float *l, int64_t vocab, const nn_sampler_params_t *p, const int32_t *recent, size_t n_recent) {
    if (p->penalty_last_n <= 0 || n_recent == 0) return;
    size_t win = (size_t)p->penalty_last_n;
    size_t start = n_recent > win ? n_recent - win : 0;
    int32_t *cnt = calloc((size_t)vocab, sizeof *cnt);
    for (size_t i = start; i < n_recent; i++)
        if (recent[i] >= 0 && recent[i] < vocab) cnt[recent[i]]++;
    for (int64_t id = 0; id < vocab; id++) {
        if (!cnt[id]) continue;
        float v = l[id];
        if (p->rep_penalty != 1.0f) v = v > 0.0f ? v / p->rep_penalty : v * p->rep_penalty;
        float f = p->freq_penalty * (float)cnt[id];
        v = v - f;
        v = v - p->presence_penalty;
        l[id] = v;
    }
    free(cnt);
}

int32_t nn_ref_sample(const float *logits,
                      int64_t vocab,
                      const nn_sampler_params_t *p,
                      uint64_t rng_state[4],
                      const int32_t *recent,
                      size_t n_recent) {
    float *l = malloc((size_t)vocab * sizeof *l);
    memcpy(l, logits, (size_t)vocab * sizeof *l);
    penalties(l, vocab, p, recent, n_recent);
    if (p->temp <= 0.0f) {
        int32_t r = (int32_t)nn_ref_argmax(l, vocab);
        free(l);
        return r;
    }

    ent_t *e = malloc((size_t)vocab * sizeof *e);
    for (int64_t i = 0; i < vocab; i++) {
        e[i].s = l[i] / p->temp;
        e[i].id = (int32_t)i;
    }
    qsort(e, (size_t)vocab, sizeof *e, cmp_desc);

    int64_t n = vocab;
    if (p->top_k > 0 && p->top_k < vocab) n = p->top_k;
    float smax = e[0].s;
    float *pr = malloc((size_t)n * sizeof *pr);
    for (int64_t j = 0; j < n; j++) {
        float d = e[j].s - smax;
        pr[j] = expf(d);
    }

    if (p->top_p < 1.0f) {
        double z = 0;
        for (int64_t j = 0; j < n; j++) z += pr[j];
        double t = (double)p->top_p * z, cum = 0;
        for (int64_t j = 0; j < n; j++) {
            cum += pr[j];
            if (cum >= t) {
                n = j + 1;
                break;
            }
        }
    }
    if (p->min_p > 0.0f) {
        float thr = p->min_p * pr[0];
        int64_t m = 0;
        for (int64_t j = 0; j < n; j++)
            if (pr[j] >= thr) {
                pr[m] = pr[j];
                e[m] = e[j];
                m++;
            }
        n = m ? m : 1;
    }

    double z = 0;
    for (int64_t j = 0; j < n; j++) z += pr[j];
    double tu = nn_rng_u01(rng_state) * z, cum = 0;
    int32_t pick = e[n - 1].id;
    for (int64_t j = 0; j < n; j++) {
        cum += pr[j];
        if (cum > tu) {
            pick = e[j].id;
            break;
        }
    }
    free(pr);
    free(e);
    free(l);
    return pick;
}
