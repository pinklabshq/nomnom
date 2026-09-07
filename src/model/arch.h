/* arch - model family table: artifact header flags -> validated architecture
 * description consumed by the executor (design D9, model-coverage spec). */
#ifndef NN_ARCH_H
#define NN_ARCH_H

#include <stddef.h>
#include <stdint.h>
#include "nnq/nnq.h"

enum { NN_ACT_SILU = 0, NN_ACT_GELU_TANH = 1 };
enum { NN_ROPE_SCALE_NONE = 0, NN_ROPE_SCALE_LLAMA3, NN_ROPE_SCALE_SU, NN_ROPE_SCALE_LONGROPE };

typedef struct {
    char family[16];
    int64_t hidden, layers, ffn, heads, kv_heads, head_dim, vocab, max_ctx;
    int64_t qkv_rows;
    float eps, rope_theta;
    int rope_mode, rot;
    int rope_scale_type;
    float rope_factor, rope_low_freq, rope_high_freq;
    int64_t rope_original_ctx;
    int act;
    int attn_bias, qk_norm, tie_embeddings;
    int norm_offset_one, post_attn_norm, post_ffn_norm;
    float embed_scale, attn_softcap, final_softcap, attn_scale;
    int sliding_window, sliding_pattern;
} nn_arch_t;

/* layer tensor names the executor resolves; NULL when the family lacks them */
typedef struct {
    const char *embed, *lm_head, *final_norm;
    const char *input_norm, *qkv, *qkv_bias, *o, *post_norm, *gate_up, *down;
    const char *q_norm, *k_norm, *post_attn_norm, *post_ffn_norm;
} nn_arch_names_t;

int  nn_arch_from_nnq(const nnq_file_t *f, nn_arch_t *a, char *err, size_t errsz);
void nn_arch_names(const nn_arch_t *a, nn_arch_names_t *n);
/* fills table[ctx][D] (D/2 cos then D/2 sin per position) for the arch's rope */
void nn_arch_rope_table(const nn_arch_t *a, int64_t ctx, float *table);

#endif /* NN_ARCH_H */
