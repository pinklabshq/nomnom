#include "gpu/kernels/attn_res.h"
#include "gpu/kernels/gemm.h"
#include "gpu/kernels/msg.h"
#include "gpu/kernels/prefill.h"
#include "gpu/kernels/quant.h"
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

/* attn_res (attn_res.h) for query j of token t */
kernel void attn_res_T(device const float4 *src [[buffer(NN_ATTN_RES_BUF_SRC)]],
                       device const float4 *q [[buffer(NN_ATTN_RES_BUF_Q)]],
                       device float4 *out [[buffer(NN_ATTN_RES_BUF_OUT)]],
                       constant nn_attn_rest_args &a [[buffer(NN_ATTN_RES_BUF_ARGS)]],
                       constant nn_attn_res_norm_args &na
                       [[buffer(NN_ATTN_RES_BUF_NORM), function_constant(attn_res_norm)]],
                       device const bfloat4 *g0 [[buffer(NN_ATTN_RES_BUF_GAMMA), function_constant(attn_res_norm)]],
                       device const bfloat4 *g1 [[buffer(NN_ATTN_RES_BUF_GAMMA + 1), function_constant(attn_res_norm)]],
                       device const bfloat4 *g2 [[buffer(NN_ATTN_RES_BUF_GAMMA + 2), function_constant(attn_res_norm)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint2 tid [[thread_position_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint n4 = (uint)a.D / 4, j = tg.x, t = tg.y;
    device float4 *o = out + j * ((uint)a.out_stride / 4) + t * n4;
    threadgroup float part[NN_ATTN_RES_TG / 32][2 * attn_res_ns];
    const float sq = attn_res_query(src + t * n4, (uint)a.src_stride / 4, q + j * n4, o, n4, a.n, a.D, a.eps,
                                    pf_mutate == NN_PFM_ATTN_RES, part, tid.x, sg, lane);
    threadgroup float nrm[NN_ATTN_RES_TG / 32];
    if (attn_res_norm) attn_res_rmsw(o, n4, a.D, sq, na.eps, j == 0 ? g0 : j == 1 ? g1 : g2, nrm, tid.x, sg, lane);
}

/* embed_gather for token t */
kernel void embed_gather_T(device const uchar *w [[buffer(NN_EMBEDT_BUF_W)]],
                           device const uchar *s [[buffer(NN_EMBEDT_BUF_S)]],
                           device float *out [[buffer(NN_EMBEDT_BUF_OUT)]],
                           device const int *ids [[buffer(NN_EMBEDT_BUF_IDS)]],
                           constant nn_embedt_args &a [[buffer(NN_EMBEDT_BUF_ARGS)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint2 tid [[thread_position_in_threadgroup]]) {
    const uint D = (uint)a.D, c = tg.x * NN_EMBED_TG + tid.x;
    if (c >= D) return;
    const uint odd = (c & 1u) ^ (pf_mutate == NN_PFM_EMBED ? 1u : 0u);
    out[(ulong)tg.y * D + c] = q_embed_elem(pf_embed_fmt, w, s, (ulong)(uint)ids[tg.y], c, D, odd, a.factor);
}

/* msg_gate_down's norms (msg.h) and bf16 input for gate g of token t */
kernel void msg_norm(device const float4 *x [[buffer(NN_MSGT_BUF_X)]],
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
    threadgroup float2 part[NN_MSG_TG / 32];
    float2 nrm = msg_inv_rms<NN_MSG_TG>(xg, mg, n4, a.D, a.eps, part, ti, sg, lane);
    if (pf_mutate == NN_PFM_MSG_NORM) nrm = nrm.yx;
    const float ix = nrm.x, im = nrm.y;
    device float4 *ug = u + (g * (uint)a.T + t) * 2 * n4;
    for (uint i = ti; i < n4; i += NN_MSG_TG) {
        ug[i] = bf16_round(xg[i] * ix);
        ug[n4 + i] = bf16_round(mg[i] * im);
    }
}

/* msg_gate_out over a tile of tokens: the F and Gn GEMMs as one, with rows interleaved (gm_wpair), and
 * the mix as the epilogue. Virtual row 2 i + j is row i of F (j = 0) or Gn (j = 1), so a lane's column
 * pair is (fz, gz) of one output. */
template <int FMT>
static inline void mgo_tiles(device const uchar *fw,
                             device const uchar *fs,
                             device const uchar *gw,
                             device const uchar *gs,
                             device const float *z,
                             device const float *x,
                             device const float *m,
                             device float *out,
                             constant nn_msgot_args &a,
                             threadgroup bfloat *xs,
                             threadgroup bfloat *ws,
                             uint3 tg,
                             uint tid,
                             uint sg,
                             uint lane) {
    const int g = (int)tg.z, m0 = (int)tg.x * NN_GEMM_BM, n0 = (int)tg.y * NN_GEMM_BN, R = a.R;
    const ulong wo = (ulong)g * a.w_bs, so = (ulong)g * a.s_bs;
    const gm_wpair W = {gm_wmat_at<FMT>(fw + wo, fs + so, R), gm_wmat_at<FMT>(gw + wo, gs + so, R)};
    constexpr int sgn = NN_GEMM_BN / 32, XU = (NN_GEMM_BM * gm_upr + NN_GEMM_TG - 1) / NN_GEMM_TG;
    const int r0 = (int)(sg / sgn) * 32, c0 = (int)(sg % sgn) * 32;
    int wrow[NN_GEMM_BN * gm_upr / NN_GEMM_TG];
    device const float *xrow[XU];
    for (int i = 0; i < NN_GEMM_BN * gm_upr / NN_GEMM_TG; i++)
        wrow[i] = min(n0 + gm_unit_row(tid, i, NN_GEMM_TG), 2 * a.D - 1);
    for (int i = 0; i < XU; i++)
        xrow[i] = z + (long)g * a.z_gs + (long)min(m0 + gm_unit_row(tid, i, NN_GEMM_TG), a.T - 1) * R;
    simdgroup_float8x8 acc[16];
    gm_block<FMT, NN_GEMM_BM, NN_GEMM_BN, NN_GEMM_TG, 4>(xrow, wrow, W, R, false, xs, ws, tid, r0, c0, acc);

    const int fr = gm_frag_row(lane), fc = gm_frag_col(lane);
    const float ff = FMT == NN_QFMT_NVFP4 ? a.ff[g] : 1.0f, fg = FMT == NN_QFMT_NVFP4 ? a.fg[g] : 1.0f;
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) {
        const int t = m0 + r0 + 8 * i + fr;
        if (t >= a.T) continue;
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; j++) {
            const int c = (n0 + c0 + 8 * j + fc) / 2;
            if (c >= a.D) continue;
            const auto v = acc[4 * i + j].thread_elements();
            float f = FMT == NN_QFMT_NVFP4 ? v[0] * ff : v[0], h = FMT == NN_QFMT_NVFP4 ? v[1] * fg : v[1];
            if (pf_mutate == NN_PFM_MSG_OUT) {
                const float sw = f;
                f = h;
                h = sw;
            }
            const float xv = x[(long)g * a.x_gs + (long)t * a.x_ts + c],
                        mv = m[(long)g * a.m_gs + (long)t * a.m_ts + c];
            out[(long)g * a.o_gs + (long)t * a.o_ts + c] = (1.0f - precise::tanh(f)) * xv + precise::tanh(h) * mv;
        }
    }
}

kernel void msg_gate_out_T(device const uchar *fw [[buffer(NN_MSGOT_BUF_F)]],
                           device const uchar *fs [[buffer(NN_MSGOT_BUF_FS)]],
                           device const uchar *gw [[buffer(NN_MSGOT_BUF_G)]],
                           device const uchar *gs [[buffer(NN_MSGOT_BUF_GS)]],
                           device const float *z [[buffer(NN_MSGOT_BUF_Z)]],
                           device const float *x [[buffer(NN_MSGOT_BUF_X)]],
                           device const float *m [[buffer(NN_MSGOT_BUF_M)]],
                           device float *out [[buffer(NN_MSGOT_BUF_OUT)]],
                           constant nn_msgot_args &a [[buffer(NN_MSGOT_BUF_ARGS)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat xs[NN_GEMM_BM * gm_ld], ws[NN_GEMM_BN * gm_ld];
    mgo_tiles<gm_bf16>(fw, fs, gw, gs, z, x, m, out, a, xs, ws, tg, tid, sg, lane);
}

kernel void msg_gate_out_q_T(device const uchar *fw [[buffer(NN_MSGOT_BUF_F)]],
                             device const uchar *fs [[buffer(NN_MSGOT_BUF_FS)]],
                             device const uchar *gw [[buffer(NN_MSGOT_BUF_G)]],
                             device const uchar *gs [[buffer(NN_MSGOT_BUF_GS)]],
                             device const float *z [[buffer(NN_MSGOT_BUF_Z)]],
                             device const float *x [[buffer(NN_MSGOT_BUF_X)]],
                             device const float *m [[buffer(NN_MSGOT_BUF_M)]],
                             device float *out [[buffer(NN_MSGOT_BUF_OUT)]],
                             constant nn_msgot_args &a [[buffer(NN_MSGOT_BUF_ARGS)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat xs[NN_GEMM_BM * gm_ld], ws[NN_GEMM_BN * gm_ld];
    mgo_tiles<NN_QFMT_NVFP4>(fw, fs, gw, gs, z, x, m, out, a, xs, ws, tg, tid, sg, lane);
}
