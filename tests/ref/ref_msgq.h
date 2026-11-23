/* ref_msgq - references for msg_gate_down_q / msg_gate_out_q: docs/inkling2.md P9 with NVFP4
 * controller weights, dequantized exactly (§5.2). */
#ifndef NN_REF_MSGQ_H
#define NN_REF_MSGQ_H

#include <stdint.h>

#include "ref/ref_quant.h"

/* down NVFP4 [R, 2D] -> z [R] (bf16-valued) */
void nn_ref_msg_gate_down_q(const float *x, const float *m, const nn_ref_qmat *down, int64_t D, float eps, float *z);
/* f, gn NVFP4 [D, R] with z -> out [D] */
void nn_ref_msg_gate_out_q(const float *x, const float *m, const nn_ref_qmat *f, const nn_ref_qmat *gn, const float *z,
                           float *out);

#endif /* NN_REF_MSGQ_H */
