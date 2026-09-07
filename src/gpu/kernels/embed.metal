#include "common.h"

constant int fc_embed_class [[function_constant(NN_FC_EMBED_CLASS)]];
constant bool fc_embed_gp1 [[function_constant(NN_FC_EMBED_GAMMA_PLUS_ONE)]];
constant int fc_embed_out [[function_constant(NN_FC_EMBED_OUT)]];
constant int fc_embed_mutate_v [[function_constant(NN_FC_EMBED_MUTATE)]];
constant int fc_embed_mutate = is_function_constant_defined(fc_embed_mutate_v) ? fc_embed_mutate_v : 0;

static inline float embed_val(device const void *a, device const uint32_t *b, int64_t row, uint k, int H) {
    if (fc_embed_class == 2) {
        return (float)((device const bfloat *)a)[row * H + k];
    }
    uint bw = b[row * (H / 64) + (k >> 6)];
    float q;
    if (fc_embed_class == 1) {
        q = (float)((device const uchar *)a)[row * H + k];
    } else {
        uint word = ((device const uint32_t *)a)[row * (H / 8) + (k >> 3)];
        uint sh = fc_embed_mutate == 1 ? 4u * (7u - (k & 7u)) : 4u * (k & 7u);
        q = (float)((word >> sh) & 0xFu);
    }
    return deq_scale(bw) * q + deq_biasv(bw);
}

kernel void embed_gather(
    device const void *a [[buffer(0)]],
    device const uint32_t *b [[buffer(1)]],
    device const int32_t *tokens [[buffer(2)]],
    device float *x [[buffer(3)]],
    device const float *gamma [[buffer(4)]],
    device void *xn [[buffer(5)]],
    constant nn_embed_args &args [[buffer(6)]],
    uint ti [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint t [[threadgroup_position_in_grid]]) {
    const int H = args.H;
    int64_t tok = tokens[args.tok_off + (int)t];
    if (tok < 0 || tok >= args.V) tok = 0;
    device float *xr = x + (int64_t)t * H;
    float ss = 0;
    for (uint k = ti; k < (uint)H; k += tpg) {
        float v = embed_val(a, b, tok, k, H) * args.embed_scale;
        xr[k] = v;
        ss += v * v;
    }
    threadgroup float sh[NN_RMS_TG];
    sh[ti] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg / 2; s > 0; s /= 2) {
        if (ti < s) sh[ti] += sh[ti + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(sh[0] / (float)H + args.eps);
    for (uint k = ti; k < (uint)H; k += tpg) {
        float g = fc_embed_gp1 ? gamma[k] + 1.0f : gamma[k];
        float v = xr[k] * inv * g;
        int64_t o = (int64_t)t * H + k;
        if (fc_embed_out == NN_RMS_OUT_F16) ((device half *)xn)[o] = (half)v;
        else if (fc_embed_out == NN_RMS_OUT_BF16) ((device bfloat *)xn)[o] = (bfloat)v;
        else ((device float *)xn)[o] = v;
    }
}
