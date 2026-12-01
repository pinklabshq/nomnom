#include "ref/ref_embed.h"

#include "ref/ref_kernels.h"

void nn_ref_embed_gather(const void *w, int64_t D, int64_t row, float *out) {
    const uint16_t *r = (const uint16_t *)w + row * D;
    for (int64_t c = 0; c < D; c++) out[c] = nn_ref_bf16_to_f32(r[c]);
}
