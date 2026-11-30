#include "format/nn_config.h"

#include <math.h>
#include <string.h>

#include "format/fail.h"

#define CFG_INT_MAX (1ll << 24)

#define FIELD(name, is_f64) {#name, offsetof(nn_config_t, name), is_f64}
const nn_config_field_t nn_config_fields[] = {
    FIELD(hidden_size, 0),
    FIELD(num_hidden_layers, 0),
    FIELD(num_attention_heads, 0),
    FIELD(num_key_value_heads, 0),
    FIELD(head_dim, 0),
    FIELD(d_rel, 0),
    FIELD(rel_extent, 0),
    FIELD(sliding_window_size, 0),
    FIELD(log_scaling_n_floor, 0),
    FIELD(log_scaling_alpha, 1),
    FIELD(rms_norm_eps, 1),
    FIELD(qk_l2_clip_threshold, 1),
    FIELD(rel_l2_clip_threshold, 1),
    FIELD(sconv_kernel_size, 0),
    FIELD(n_layers_per_attn_res_block, 0),
    FIELD(n_routed_experts, 0),
    FIELD(num_experts_per_tok, 0),
    FIELD(intermediate_size, 0),
    FIELD(mlp_gate_softcap, 1),
    FIELD(mlp_up_softcap, 1),
    FIELD(route_scale, 1),
    FIELD(vocab_size, 0),
    FIELD(unpadded_vocab_size, 0),
    FIELD(final_logit_softcapping, 1),
    FIELD(eos_token_id, 0),
    FIELD(loop_core_start, 0),
    FIELD(loop_core_end, 0),
    FIELD(loop_num_passes, 0),
    FIELD(loop_gate_rank, 0),
};
#undef FIELD
const int nn_n_config_fields = (int)(sizeof nn_config_fields / sizeof nn_config_fields[0]);

int nn_config_check(const nn_config_t *c, char *err, size_t errlen) {
    for (int i = 0; i < nn_n_config_fields; i++) {
        const nn_config_field_t *fd = &nn_config_fields[i];
        const char *p = (const char *)c + fd->off;
        if (fd->is_f64) {
            double v;
            memcpy(&v, p, sizeof v);
            if (!isfinite(v)) return nn_fmt_fail(err, errlen, "config %s is not finite", fd->key);
            continue;
        }
        int64_t v;
        memcpy(&v, p, sizeof v);
        const int64_t lo =
            fd->off == offsetof(nn_config_t, loop_core_start) || fd->off == offsetof(nn_config_t, eos_token_id) ? 0 : 1;
        if (v < lo || v > CFG_INT_MAX)
            return nn_fmt_fail(err, errlen, "config %s = %lld out of range [%lld, %lld]", fd->key, (long long)v,
                               (long long)lo, (long long)CFG_INT_MAX);
    }
    if (c->loop_core_end <= c->loop_core_start || c->loop_core_end > c->num_hidden_layers)
        return nn_fmt_fail(err, errlen, "loop core [%lld, %lld) does not fit in %lld layers",
                           (long long)c->loop_core_start, (long long)c->loop_core_end, (long long)c->num_hidden_layers);
    if (c->unpadded_vocab_size > c->vocab_size)
        return nn_fmt_fail(err, errlen, "unpadded_vocab_size exceeds vocab_size");
    if (c->num_attention_heads % c->num_key_value_heads)
        return nn_fmt_fail(err, errlen, "num_attention_heads is not a multiple of num_key_value_heads");
    if (c->num_experts_per_tok > c->n_routed_experts)
        return nn_fmt_fail(err, errlen, "num_experts_per_tok exceeds n_routed_experts");
    if (c->hidden_size % 32 || c->intermediate_size % 32)
        return nn_fmt_fail(err, errlen,
                           "hidden_size and intermediate_size must be multiples of the 32-wide scale blocks");
    return 0;
}
