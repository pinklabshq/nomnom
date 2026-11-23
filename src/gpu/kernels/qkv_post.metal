#include "gpu/kernels/common.h"
#include "gpu/kernels/sconv.h"

constant bool fc_qr_mutate [[function_constant(NN_FC_QR_MUTATE)]];
constant bool fc_kv_mutate [[function_constant(NN_FC_KV_MUTATE)]];
constant bool qr_mutate = is_function_constant_defined(fc_qr_mutate) && fc_qr_mutate;
constant bool kv_mutate = is_function_constant_defined(fc_kv_mutate) && fc_kv_mutate;

/* P3: x * min(1, theta / (|x| + 1e-6)) with |x|^2 = ss, as M:183-187 computes it in f32 */
static inline float qkv_clip(float x, float ss, float theta) {
    return x * min(precise::divide(theta, precise::sqrt(ss) + 1e-6f), 1.0f);
}

/* One threadgroup per head. The relative-bias table is built here rather than per key in the
 * attention kernels: X * R MACs once instead of once per (key, head). */
kernel void qr_post(device const float *qin [[buffer(NN_QR_BUF_QIN)]],
                    device const float *rin [[buffer(NN_QR_BUF_RIN)]],
                    device const bfloat *qscale [[buffer(NN_QR_BUF_QSCALE)]],
                    device const bfloat *rscale [[buffer(NN_QR_BUF_RSCALE)]],
                    device const bfloat *proj [[buffer(NN_QR_BUF_PROJ)]],
                    device float *q [[buffer(NN_QR_BUF_Q)]],
                    device float *lrel [[buffer(NN_QR_BUF_LREL)]],
                    constant nn_qr_args &a [[buffer(NN_QR_BUF_ARGS)]],
                    uint h [[threadgroup_position_in_grid]],
                    uint ti [[thread_position_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint d = (uint)a.d, R = (uint)a.R;
    /* M:215-220: f32 math on the query position */
    const float tau = 1.0f + a.alpha * precise::log(max(precise::divide((float)(a.t + 1), a.n_floor), 1.0f));

    float qv = 0;
    if (ti < d) qv = qin[h * d + ti] * float(qscale[(qr_mutate ? 0 : h) * d + ti]);
    threadgroup float part[NN_QR_TG / 32];
    threadgroup float rr[32];
    const float s = simd_sum(qv * qv);
    if (lane == 0) part[sg] = s;

    if (sg == 0) {
        float rv = lane < R ? rin[h * R + lane] * float(rscale[h * R + lane]) : 0.0f;
        rv = bf16_round(qkv_clip(rv, simd_sum(rv * rv), a.theta_rel));
        if (a.log_scale) rv = bf16_round(rv * tau);
        rr[lane] = rv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ti < d) {
        float ss = 0;
        for (uint i = 0; i < d / 32; i++) ss += part[i];
        qv = bf16_round(qkv_clip(qv, ss, a.theta_qk));
        if (a.log_scale) qv = bf16_round(qv * tau);
        q[h * d + ti] = qv;
    }
    for (uint x = ti; x < (uint)a.X; x += NN_QR_TG) {
        float acc = 0;
        for (uint j = 0; j < R; j++) acc += rr[j] * float(proj[j * (uint)a.X + x]);
        lrel[h * (uint)a.X + x] = bf16_round(acc);
    }
}

/* One threadgroup per (kv head, k|v): the head's clip or RMS needs its d channels together. */
kernel void kv_post(device const float *xk [[buffer(NN_KV_BUF_XK)]],
                    device const float *xv [[buffer(NN_KV_BUF_XV)]],
                    device const bfloat *wk [[buffer(NN_KV_BUF_WK)]],
                    device const bfloat *wv [[buffer(NN_KV_BUF_WV)]],
                    device const float *dk [[buffer(NN_KV_BUF_DK)]],
                    device const float *dv [[buffer(NN_KV_BUF_DV)]],
                    device float *sk [[buffer(NN_KV_BUF_SK)]],
                    device float *sv [[buffer(NN_KV_BUF_SV)]],
                    device ushort *kc [[buffer(NN_KV_BUF_K)]],
                    device ushort *vc [[buffer(NN_KV_BUF_V)]],
                    constant nn_kv_args &a [[buffer(NN_KV_BUF_ARGS)]],
                    uint2 tg [[threadgroup_position_in_grid]],
                    uint2 tid [[thread_position_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const bool is_v = tg.y == 1;
    const uint g = tg.x, ti = tid.x, d = (uint)a.d, C = (uint)a.G * d, c = g * d + ti;
    device const float *x = is_v ? xv : xk;
    device const bfloat *w = is_v ? wv : wk;
    device float *st = is_v ? sv : sk;

    const float xt = x[c], xm3 = st[c], xm2 = st[C + c], xm1 = st[2 * C + c];
    float y;
    if (a.dynamic) {
        /* P8, ambiguities 7-8: lag 0 is the current token, taps shared per kv head, scale 1/3 */
        device const float *dl = (is_v ? dv : dk) + g * 4;
        const float w0 = float(w[c]) + dl[0], w1 = float(w[C + c]) + dl[1];
        const float w2 = float(w[2 * C + c]) + dl[2], w3 = float(w[3 * C + c]) + dl[3];
        y = bf16_round(precise::divide(w0 * xt + w1 * xm1 + w2 * xm2 + w3 * xm3 + xt, 3.0f));
    } else {
        float4 wc = float4(((device const bfloat4 *)w)[c]);
        if (kv_mutate) wc = wc.wzyx;
        y = sconv_p7(wc, xm3, xm2, xm1, xt, xt);
    }
    st[c] = xm2;
    st[C + c] = xm1;
    st[2 * C + c] = xt;

    threadgroup float part[32];
    const float s = simd_sum(y * y);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = 0;
    for (uint i = 0; i < d / 32; i++) ss += part[i];

    const float o = bf16_round(is_v ? y * precise::rsqrt(ss / (float)d + a.eps) : qkv_clip(y, ss, a.theta));
    device ushort *cache = is_v ? vc : kc;
    cache[((ulong)g * (uint)a.rows + (uint)a.row) * d + ti] = (ushort)(as_type<uint>(o) >> 16);
}
