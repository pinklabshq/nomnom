/* Flash Attention CPU skeleton.
 *
 * Optional drop-in replacements for the existing decode/prefill attention
 * loops. Both use position tiling + online softmax so the score matrix is
 * not fully materialized; the KV cache is accessed in cache-friendly tiles.
 *
 * Enabled with NN_FLASH_ATTN=1; off by default so tolerance gates continue
 * to use the reference loops.
 */
#ifndef NN_FLASHATTN_H
#define NN_FLASHATTN_H

#include <stddef.h>

void nn_flash_attention_decode(float *out, float *scores_scratch,
                               const float *q, const float *k_cache,
                               const float *v_cache,
                               int pos, int nh, int kvh, int hd,
                               int max_ctx, int H, float inv_scale);

void nn_flash_attention_prefill(float *out, float *scores_scratch,
                                const float *Q, const float *k_cache,
                                const float *v_cache,
                                int start_pos, int T, int nh, int kvh, int hd,
                                int max_ctx, int H, float inv_scale);

#endif /* NN_FLASHATTN_H */
