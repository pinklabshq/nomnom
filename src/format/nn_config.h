#ifndef NN_CONFIG_H
#define NN_CONFIG_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int64_t hidden_size, num_hidden_layers, num_attention_heads, num_key_value_heads, head_dim, d_rel, rel_extent,
        sliding_window_size, log_scaling_n_floor, sconv_kernel_size, n_layers_per_attn_res_block, n_routed_experts,
        num_experts_per_tok, intermediate_size, vocab_size, unpadded_vocab_size, eos_token_id, loop_core_start,
        loop_core_end, loop_num_passes, loop_gate_rank;
    double log_scaling_alpha, rms_norm_eps, qk_l2_clip_threshold, rel_l2_clip_threshold, mlp_gate_softcap,
        mlp_up_softcap, route_scale, final_logit_softcapping;
} nn_config_t;

typedef struct {
    const char *key;
    size_t off;
    int is_f64;
} nn_config_field_t;

extern const nn_config_field_t nn_config_fields[];
extern const int nn_n_config_fields;

/* 0, or -1 with err set when a value is outside what the engine can represent */
int nn_config_check(const nn_config_t *c, char *err, size_t errlen);

#endif
