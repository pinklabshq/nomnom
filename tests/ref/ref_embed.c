#include "ref/ref_embed.h"

#include "gpu/abi.h"
#include "ref/ref_kernels.h"
#include "ref/ref_quant.h"

void nn_ref_embed_gather(int nvfp4, const void *w, const uint8_t *scales, float factor, int64_t D, int64_t row,
                         float *out) {
    if (!nvfp4) {
        const uint16_t *r = (const uint16_t *)w + row * D;
        for (int64_t c = 0; c < D; c++) out[c] = nn_ref_bf16_to_f32(r[c]);
        return;
    }
    const nn_ref_qmat m = {NN_QFMT_NVFP4, row + 1, D, w, scales, factor};
    for (int64_t c = 0; c < D; c++) out[c] = (float)(nn_ref_q_weight(&m, row, c) * (double)factor);
}
