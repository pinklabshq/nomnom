/* ref_kernels - scalar f64-accumulating references for every GPU kernel. */
#include "ref_kernels.h"
#include <math.h>

void nn_ref_resid_rms(const float *y, float *x, const float *gamma, int64_t H,
                      float eps, int gamma_plus_one, int skip_resid, float *xn) {
    if (!skip_resid)
        for (int64_t i = 0; i < H; i++) x[i] += y[i];
    double ss = 0;
    for (int64_t i = 0; i < H; i++) ss += (double)x[i] * (double)x[i];
    const float rms = (float)(1.0 / sqrt((double)ss / (double)H + (double)eps));
    for (int64_t i = 0; i < H; i++) {
        const float g = gamma_plus_one ? gamma[i] + 1.0f : gamma[i];
        xn[i] = (float)((double)x[i] * (double)rms) * g;
    }
}

int64_t nn_ref_argmax(const float *x, int64_t n) {
    int64_t best = 0;
    for (int64_t i = 1; i < n; i++)
        if (x[i] > x[best]) best = i;    /* strict >: ties keep the smallest index */
    return best;
}
