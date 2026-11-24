#include "kl.h"

#include <math.h>
#include <stdlib.h>

typedef struct {
    float val;
    int32_t idx;
} kl_item_t;

static int kl_worse(const kl_item_t *a, const kl_item_t *b) {
    if (a->val != b->val) return a->val < b->val;
    return a->idx > b->idx;
}

static void kl_sift_down(kl_item_t *h, int n, int i) {
    for (;;) {
        const int l = 2 * i + 1;
        const int r = l + 1;
        int w = i;
        if (l < n && kl_worse(&h[l], &h[w])) w = l;
        if (r < n && kl_worse(&h[r], &h[w])) w = r;
        if (w == i) return;
        const kl_item_t t = h[i];
        h[i] = h[w];
        h[w] = t;
        i = w;
    }
}

static int kl_cmp_desc(const void *pa, const void *pb) {
    const kl_item_t *a = pa;
    const kl_item_t *b = pb;
    if (a->val != b->val) return a->val > b->val ? -1 : 1;
    if (a->idx != b->idx) return a->idx < b->idx ? -1 : 1;
    return 0;
}

static int kl_cmp_asc(const void *pa, const void *pb) {
    const double a = *(const double *)pa;
    const double b = *(const double *)pb;
    return (a > b) - (a < b);
}

double kl_lse(const float *x, int64_t V) {
    double max = (double)x[0];
    for (int64_t i = 1; i < V; i++)
        if ((double)x[i] > max) max = (double)x[i];
    double sum = 0.0;
    for (int64_t i = 0; i < V; i++) sum += exp((double)x[i] - max);
    return max + log(sum);
}

void kl_topk(const float *x, int64_t V, int k, int32_t *ids, float *vals) {
    kl_item_t *h = malloc((size_t)k * sizeof *h);
    if (!h) abort();
    for (int i = 0; i < k; i++) {
        h[i].val = x[i];
        h[i].idx = (int32_t)i;
    }
    for (int i = k / 2 - 1; i >= 0; i--) kl_sift_down(h, k, i);
    for (int64_t i = k; i < V; i++) {
        const kl_item_t c = {x[i], (int32_t)i};
        if (kl_worse(&h[0], &c)) {
            h[0] = c;
            kl_sift_down(h, k, 0);
        }
    }
    qsort(h, (size_t)k, sizeof *h, kl_cmp_desc);
    for (int i = 0; i < k; i++) {
        ids[i] = h[i].idx;
        vals[i] = h[i].val;
    }
    free(h);
}

double kl_div(
    const int32_t *ids, const float *ref_vals, int k, double ref_lse, const float *x, double new_lse, double *p_tail) {
    double sp = 0.0, sq = 0.0, sum = 0.0;
    for (int i = 0; i < k; i++) {
        const double lp = (double)ref_vals[i] - ref_lse;
        const double lq = (double)x[ids[i]] - new_lse;
        const double p = exp(lp);
        sp += p;
        sq += exp(lq);
        sum += p * (lp - lq);
    }
    double pt = 1.0 - sp;
    if (pt < 0.0) pt = 0.0;
    double qt = 1.0 - sq;
    if (qt < 1e-12) qt = 1e-12;
    if (pt > 0.0) sum += pt * log(pt / qt);
    *p_tail = pt;
    return sum;
}

double kl_quantile(double *v, int64_t n, double q) {
    qsort(v, (size_t)n, sizeof *v, kl_cmp_asc);
    const int64_t i = (int64_t)floor(q * (double)(n - 1) + 0.5);
    return v[i];
}
