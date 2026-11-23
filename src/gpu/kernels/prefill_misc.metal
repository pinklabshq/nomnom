#include "gpu/kernels/gemm.h"
#include "gpu/kernels/sconv.h"

constant int fc_pf_embed_fmt [[function_constant(NN_FC_PF_EMBED_FMT)]];
constant int pf_embed_fmt = is_function_constant_defined(fc_pf_embed_fmt) ? fc_pf_embed_fmt : NN_EMBED_BF16;

/* sconv_res for a run of NN_SCONVT_TOK tokens of one channel per thread. Only the first run reads the
 * conv state, and the same thread rewrites it, so no other threadgroup races with the update. */
kernel void sconv_res_T(device const float *x [[buffer(NN_SCONV_BUF_X)]],
                        device const bfloat4 *w [[buffer(NN_SCONV_BUF_W)]],
                        device float *st [[buffer(NN_SCONV_BUF_STATE)]],
                        device const float *base [[buffer(NN_SCONV_BUF_BASE)]],
                        device float *out [[buffer(NN_SCONV_BUF_OUT)]],
                        constant nn_sconvt_args &a [[buffer(NN_SCONV_BUF_ARGS)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint2 tid [[thread_position_in_threadgroup]]) {
    const uint C = (uint)a.C, c = tg.x * NN_SCONV_TG + tid.x;
    if (c >= C) return;
    const int T = a.T, t_first = (int)tg.y * NN_SCONVT_TOK, t_end = min(t_first + NN_SCONVT_TOK, T);
    /* input j of the chunk; j < 0 reaches back into the conv state (row 3 + j) */
    auto input = [&](int j) { return j >= 0 ? x[(long)j * a.ld + c] : st[(uint)(3 + j) * C + c]; };
    float xm3 = input(t_first - 3), xm2 = input(t_first - 2), xm1 = input(t_first - 1);
    if (t_first == 0) {
        const float n0 = input(T - 3), n1 = input(T - 2), n2 = input(T - 1);
        st[c] = n0;
        st[C + c] = n1;
        st[2 * C + c] = n2;
    }
    const float4 wc = float4(w[c]);
    for (int t = t_first; t < t_end; t++) {
        const long i = (long)t * a.ld + c;
        const float xt = x[i];
        /* §6: the conv output is bf16; r = h + a' stays f32, h_out = bf16(r + m') (M:901-910) */
        const float y = sconv_p7(wc, xm3, xm2, xm1, xt, pf_mutate == NN_PFM_SCONV ? 0.0f : xt);
        xm3 = xm2;
        xm2 = xm1;
        xm1 = xt;
        float o = a.has_base ? base[i] + y : y;
        if (a.round) o = bf16_round(o);
        out[i] = o;
    }
}

constant constexpr int pf_ns = NN_ATTN_RES_MAX_SRC;

/* attn_res (attn_res.metal) for query j of token t */
kernel void attn_res_T(device const float4 *src [[buffer(NN_ATTN_RES_BUF_SRC)]],
                       device const float4 *q [[buffer(NN_ATTN_RES_BUF_Q)]],
                       device float4 *out [[buffer(NN_ATTN_RES_BUF_OUT)]],
                       constant nn_attn_res_t_args &a [[buffer(NN_ATTN_RES_BUF_ARGS)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint2 tid [[thread_position_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint n4 = (uint)a.D / 4, j = tg.x, t = tg.y, ti = tid.x, ss4 = (uint)a.src_stride / 4;
    const int n = a.n;
    device const float4 *st = src + t * n4;
    device const float4 *qj = q + j * n4;

    float ss[pf_ns], dt[pf_ns];
    for (int s = 0; s < pf_ns; s++) ss[s] = dt[s] = 0;
    for (uint i = ti; i < n4; i += NN_ATTN_RES_TG) {
        const float4 qv = qj[i];
        for (int s = 0; s < pf_ns; s++) {
            if (s < n) {
                const float4 v = st[s * ss4 + i];
                ss[s] += dot(v, v);
                dt[s] += dot(qv, v);
            }
        }
    }

    threadgroup float part[NN_ATTN_RES_TG / 32][2 * pf_ns];
    for (int s = 0; s < pf_ns; s++) {
        const float a0 = simd_sum(ss[s]), a1 = simd_sum(dt[s]);
        if (lane == 0) {
            part[sg][s] = a0;
            part[sg][pf_ns + s] = a1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float scale = rsqrt((float)a.D);
    float inv[pf_ns], wt[pf_ns];
    for (int s = 0; s < pf_ns; s++) {
        float sss = 0, dts = 0;
        for (uint g = 0; g < NN_ATTN_RES_TG / 32; g++) {
            sss += part[g][s];
            dts += part[g][pf_ns + s];
        }
        inv[s] = rsqrt(sss / (float)a.D + a.eps);
        wt[s] = dts * inv[s] * scale;
    }
    float mx = wt[0];
    for (int s = 1; s < pf_ns; s++)
        if (s < n) mx = max(mx, wt[s]);
    float sum = 0;
    for (int s = 0; s < pf_ns; s++) {
        wt[s] = s < n ? exp(wt[s] - mx) : 0.0f;
        sum += wt[s];
    }
    for (int s = 0; s < pf_ns; s++) wt[s] = wt[s] / sum * (pf_mutate == NN_PFM_ATTN_RES ? 1.0f : inv[s]);

    device float4 *o = out + j * ((uint)a.out_stride / 4) + t * n4;
    for (uint i = ti; i < n4; i += NN_ATTN_RES_TG) {
        float4 acc = 0;
        for (int s = 0; s < pf_ns; s++)
            if (s < n) acc += wt[s] * st[s * ss4 + i];
        o[i] = acc;
    }
}

constant float pf_e2m1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                              -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

/* embed_gather (embed.metal) for token t: the same single rounding of e2m1 * scale * factor */
kernel void embed_gather_T(device const uchar *w [[buffer(NN_EMBEDT_BUF_W)]],
                           device const uchar *s [[buffer(NN_EMBEDT_BUF_S)]],
                           device float *out [[buffer(NN_EMBEDT_BUF_OUT)]],
                           device const int *ids [[buffer(NN_EMBEDT_BUF_IDS)]],
                           constant nn_embed_t_args &a [[buffer(NN_EMBEDT_BUF_ARGS)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint2 tid [[thread_position_in_threadgroup]]) {
    const uint D = (uint)a.D, c = tg.x * NN_EMBED_TG + tid.x;
    if (c >= D) return;
    const ulong row = (ulong)(uint)ids[tg.y];
    const uint odd = (c & 1u) ^ (pf_mutate == NN_PFM_EMBED ? 1u : 0u);
    device float *o = out + (ulong)tg.y * D;
    if (pf_embed_fmt == NN_EMBED_NVFP4) {
        const uint b = w[row * (D / 2) + c / 2];
        const float ws = pf_e2m1[odd ? b >> 4 : b & 15u] * q_e4m3(s[row * (D / 16) + c / 16]);
        o[c] = fma(ws, a.factor, -0.0f);
    } else {
        const uint u = ((device const ushort *)w)[row * D + (c & ~1u) + odd];
        o[c] = as_type<float>(u << 16);
    }
}

/* msg_gate_down's norms and bf16 input for gate g of token t (same reduction order: NN_MSG_TG threads) */
kernel void msg_norm_T(device const float4 *x [[buffer(NN_MSGT_BUF_X)]],
                       device const float4 *m [[buffer(NN_MSGT_BUF_M)]],
                       device float4 *u [[buffer(NN_MSGT_BUF_U)]],
                       constant nn_msgt_args &a [[buffer(NN_MSGT_BUF_ARGS)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint2 tid [[thread_position_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x, g = tg.y, n4 = (uint)a.D / 4, ti = tid.x;
    device const float4 *xg = x + (g * (uint)a.x_gs + t * (uint)a.x_ts) / 4;
    device const float4 *mg = m + (g * (uint)a.m_gs + t * (uint)a.m_ts) / 4;
    float sx = 0, sm = 0;
    for (uint i = ti; i < n4; i += NN_MSG_TG) {
        const float4 p = xg[i], q = mg[i];
        sx += dot(p, p);
        sm += dot(q, q);
    }
    threadgroup float2 part[NN_MSG_TG / 32];
    sx = simd_sum(sx);
    sm = simd_sum(sm);
    if (lane == 0) part[sg] = float2(sx, sm);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 ss = 0;
    for (uint s = 0; s < NN_MSG_TG / 32; s++) ss += part[s];
    float ix = rsqrt(ss.x / (float)a.D + a.eps), im = rsqrt(ss.y / (float)a.D + a.eps);
    if (pf_mutate == NN_PFM_MSG_NORM) {
        const float s = ix;
        ix = im;
        im = s;
    }
    device float4 *ug = u + (g * (uint)a.T + t) * 2 * n4;
    for (uint i = ti; i < n4; i += NN_MSG_TG) {
        ug[i] = bf16_round(xg[i] * ix);
        ug[n4 + i] = bf16_round(mg[i] * im);
    }
}

kernel void msg_mix_T(device const float4 *x [[buffer(NN_MSGT_BUF_X)]],
                      device const float4 *m [[buffer(NN_MSGT_BUF_M)]],
                      device const float4 *fz [[buffer(NN_MSGT_BUF_FZ)]],
                      device const float4 *gz [[buffer(NN_MSGT_BUF_GZ)]],
                      device float4 *out [[buffer(NN_MSGT_BUF_OUT)]],
                      constant nn_msgt_args &a [[buffer(NN_MSGT_BUF_ARGS)]],
                      uint3 tg [[threadgroup_position_in_grid]],
                      uint3 tid [[thread_position_in_threadgroup]]) {
    const uint n4 = (uint)a.D / 4, c = tg.x * NN_MSG_TG + tid.x, t = tg.y, g = tg.z;
    if (c >= n4) return;
    const uint zi = (g * (uint)a.T + t) * n4 + c;
    float4 f = fz[zi], h = gz[zi];
    if (pf_mutate == NN_PFM_MSG_MIX) {
        const float4 s = f;
        f = h;
        h = s;
    }
    const float4 xv = x[(g * (uint)a.x_gs + t * (uint)a.x_ts) / 4 + c];
    const float4 mv = m[(g * (uint)a.m_gs + t * (uint)a.m_ts) / 4 + c];
    float4 o;
    for (int i = 0; i < 4; i++) o[i] = (1.0f - precise::tanh(f[i])) * xv[i] + precise::tanh(h[i]) * mv[i];
    out[(g * (uint)a.o_gs + t * (uint)a.o_ts) / 4 + c] = o;
}
