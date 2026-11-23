#include "ref/ref_msgq.h"

#include <math.h>
#include <stdlib.h>

#include "ref/ref_kernels.h"

static double inv_rms(const float *x, int64_t D, float eps) {
    double ss = 0;
    for (int64_t i = 0; i < D; i++) ss += (double)x[i] * (double)x[i];
    return 1.0 / sqrt(ss / (double)D + (double)eps);
}

static double row_dot(const nn_ref_qmat *w, int64_t r, const float *v) {
    double acc = 0;
    for (int64_t c = 0; c < w->K; c++) acc += nn_ref_q_weight(w, r, c) * (double)v[c];
    return acc * (double)w->f;
}

void nn_ref_msg_gate_down_q(const float *x, const float *m, const nn_ref_qmat *down, int64_t D, float eps, float *z) {
    float *u = malloc((size_t)(2 * D) * sizeof *u);
    const double ix = inv_rms(x, D, eps), im = inv_rms(m, D, eps);
    for (int64_t k = 0; k < D; k++) {
        u[k] = nn_ref_bf16_round((float)((double)x[k] * ix));
        u[D + k] = nn_ref_bf16_round((float)((double)m[k] * im));
    }
    for (int64_t r = 0; r < down->N; r++) z[r] = nn_ref_bf16_round((float)row_dot(down, r, u));
    free(u);
}

void nn_ref_msg_gate_out_q(const float *x, const float *m, const nn_ref_qmat *f, const nn_ref_qmat *gn, const float *z,
                           float *out) {
    for (int64_t i = 0; i < f->N; i++)
        out[i] = (float)((1.0 - tanh(row_dot(f, i, z))) * (double)x[i] + tanh(row_dot(gn, i, z)) * (double)m[i]);
}
