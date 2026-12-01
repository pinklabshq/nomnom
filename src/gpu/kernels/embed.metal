constant bool fc_embed_mutate [[function_constant(NN_FC_EMBED_MUTATE)]];
constant bool fc_embed_id [[function_constant(NN_FC_EMBED_ID)]];
constant bool embed_id = is_function_constant_defined(fc_embed_id) && fc_embed_id;
constant bool embed_mutate = is_function_constant_defined(fc_embed_mutate) && fc_embed_mutate;

/* T1: one row of the table */
kernel void embed_gather(device const uchar *w [[buffer(NN_EMBED_BUF_W)]],
                         device const uchar *s [[buffer(NN_EMBED_BUF_S)]],
                         device float *out [[buffer(NN_EMBED_BUF_OUT)]],
                         constant nn_embed_args &a [[buffer(NN_EMBED_BUF_ARGS)]],
                         device const int *id [[buffer(NN_EMBED_BUF_ID), function_constant(embed_id)]],
                         uint c [[thread_position_in_grid]]) {
    const uint D = (uint)a.D;
    if (c >= D) return;
    const ulong row = (ulong)(uint)(embed_id ? *id : a.row);
    out[c] =
        as_type<float>(((device const ushort *)w)[row * D + (c & ~1u) + ((c & 1u) ^ (embed_mutate ? 1u : 0u))] << 16);
}
