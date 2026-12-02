#include "gpu/kernels/quant.h"

constant int fc_embed_fmt [[function_constant(NN_FC_EMBED_FMT)]];
constant bool fc_embed_mutate [[function_constant(NN_FC_EMBED_MUTATE)]];
constant bool fc_embed_id [[function_constant(NN_FC_EMBED_ID)]];
constant bool embed_id = is_function_constant_defined(fc_embed_id) && fc_embed_id;
constant int embed_fmt = is_function_constant_defined(fc_embed_fmt) ? fc_embed_fmt : NN_EMBED_BF16;
constant bool embed_mutate = is_function_constant_defined(fc_embed_mutate) && fc_embed_mutate;

/* T1: one row of the table (quant.h q_embed_elem) */
kernel void embed_gather(device const uchar *w [[buffer(NN_EMBED_BUF_W)]],
                         device const uchar *s [[buffer(NN_EMBED_BUF_S)]],
                         device float *out [[buffer(NN_EMBED_BUF_OUT)]],
                         constant nn_embed_args &a [[buffer(NN_EMBED_BUF_ARGS)]],
                         device const int *id [[buffer(NN_EMBED_BUF_ID), function_constant(embed_id)]],
                         uint c [[thread_position_in_grid]]) {
    const uint D = (uint)a.D;
    if (c >= D) return;
    const ulong row = (ulong)(uint)(embed_id ? *id : a.row);
    out[c] = q_embed_elem(embed_fmt, w, s, row, c, D, (c & 1u) ^ (embed_mutate ? 1u : 0u), a.factor);
}
