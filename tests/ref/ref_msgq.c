#include "ref/ref_msgq.h"

#include <math.h>
#include <stdlib.h>

#include "ref/ref_kernels.h"

void nn_ref_msg_gate_down_q(const float *x, const float *m, const nn_ref_qmat *down, int64_t D, float eps, float *z) {
    float *u = malloc((size_t)(2 * D) * sizeof *u);
    nn_ref_msg_input(x, m, D, eps, u);
    for (int64_t r = 0; r < down->N; r++) z[r] = nn_ref_bf16_round((float)nn_ref_q_dot(down, r, u, NULL));
    free(u);
}

void nn_ref_msg_gate_out_q(
    const float *x, const float *m, const nn_ref_qmat *f, const nn_ref_qmat *gn, const float *z, float *out) {
    for (int64_t i = 0; i < f->N; i++)
        out[i] = (float)((1.0 - tanh(nn_ref_q_dot(f, i, z, NULL))) * (double)x[i] +
                         tanh(nn_ref_q_dot(gn, i, z, NULL)) * (double)m[i]);
}
