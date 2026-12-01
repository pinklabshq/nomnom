/* ref_embed - reference for embed_gather: one BF16 embedding row as f32. */
#ifndef NN_REF_EMBED_H
#define NN_REF_EMBED_H

#include <stdint.h>

void nn_ref_embed_gather(const void *w, int64_t D, int64_t row, float *out);

#endif /* NN_REF_EMBED_H */
