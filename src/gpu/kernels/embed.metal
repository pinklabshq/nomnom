#include "gpu/kernels/quant.h"

constant int fc_embed_fmt [[function_constant(NN_FC_EMBED_FMT)]];
constant bool fc_embed_mutate [[function_constant(NN_FC_EMBED_MUTATE)]];
constant bool fc_embed_id [[function_constant(NN_FC_EMBED_ID)]];
constant bool embed_id = is_function_constant_defined(fc_embed_id) && fc_embed_id;
constant int embed_fmt = is_function_constant_defined(fc_embed_fmt) ? fc_embed_fmt : NN_EMBED_BF16;
constant bool embed_mutate = is_function_constant_defined(fc_embed_mutate) && fc_embed_mutate;

constant float embed_e2m1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                 -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

/* docs/inkling2.md §5.2: e2m1 * scale is exact in f32, so the factor rounds once. The fma (adding
 * -0, which keeps the sign of zero) stops fast math from reassociating into scale * factor first. */
kernel void embed_gather(device const uchar *w [[buffer(NN_EMBED_BUF_W)]],
                         device const uchar *s [[buffer(NN_EMBED_BUF_S)]],
                         device float *out [[buffer(NN_EMBED_BUF_OUT)]],
                         constant nn_embed_args &a [[buffer(NN_EMBED_BUF_ARGS)]],
                         device const int *id [[buffer(NN_EMBED_BUF_ID), function_constant(embed_id)]],
                         uint c [[thread_position_in_grid]]) {
    const uint D = (uint)a.D;
    if (c >= D) return;
    const ulong row = (ulong)(uint)(embed_id ? *id : a.row);
    const uint odd = (c & 1u) ^ (embed_mutate ? 1u : 0u);
    if (embed_fmt == NN_EMBED_NVFP4) {
        const uint b = w[row * (D / 2) + c / 2];
        const float ws = embed_e2m1[odd ? b >> 4 : b & 15u] * q_e4m3(s[row * (D / 16) + c / 16]);
        out[c] = fma(ws, a.factor, -0.0f);
    } else {
        const uint u = ((device const ushort *)w)[row * D + (c & ~1u) + odd];
        out[c] = as_type<float>(u << 16);
    }
}
