#include "gpu/kernels/common.h"
#include "gpu/kernels/sconv.h"

constant bool fc_sconv_mutate [[function_constant(NN_FC_SCONV_MUTATE)]];
constant bool sconv_mutate = is_function_constant_defined(fc_sconv_mutate) && fc_sconv_mutate;

/* §6: the conv output is bf16; r = h + a' stays f32, h_out = bf16(r + m') (M:901-910) */
kernel void sconv_res(device const float *x [[buffer(NN_SCONV_BUF_X)]],
                      device const bfloat4 *w [[buffer(NN_SCONV_BUF_W)]],
                      device float *st [[buffer(NN_SCONV_BUF_STATE)]],
                      device const float *base [[buffer(NN_SCONV_BUF_BASE)]],
                      device float *out [[buffer(NN_SCONV_BUF_OUT)]],
                      constant nn_sconv_args &a [[buffer(NN_SCONV_BUF_ARGS)]],
                      uint c [[thread_position_in_grid]]) {
    const uint C = (uint)a.C;
    if (c >= C) return;
    const float xt = x[c], xm3 = st[c], xm2 = st[C + c], xm1 = st[2 * C + c];
    const float y = sconv_p7(float4(w[c]), xm3, xm2, xm1, xt, sconv_mutate ? 0.0f : xt);
    st[c] = xm2;
    st[C + c] = xm1;
    st[2 * C + c] = xt;
    float o = a.has_base ? base[c] + y : y;
    if (a.round) o = bf16_round(o);
    out[c] = o;
}
