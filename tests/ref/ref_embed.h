/* ref_embed - reference for embed_gather: one embedding row as f32 (docs/inkling2.md T1, §5.2). */
#ifndef NN_REF_EMBED_H
#define NN_REF_EMBED_H

#include <stdint.h>

/* nvfp4 = 0: w is bf16 [*, D]; nvfp4 = 1: w codes and scales as NVFP4 [*, D] with factor */
void nn_ref_embed_gather(int nvfp4, const void *w, const uint8_t *scales, float factor, int64_t D, int64_t row,
                         float *out);

#endif /* NN_REF_EMBED_H */
