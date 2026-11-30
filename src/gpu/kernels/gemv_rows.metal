#include "gpu/kernels/mmr.h"
#include "gpu/kernels/rows.h"
#include "gpu/kernels/sconv.h"

constant bool fc_rows_sconv [[function_constant(NN_FC_ROWS_SCONV)]];
constant bool fc_rows_softcap [[function_constant(NN_FC_ROWS_SOFTCAP)]];
constant bool gr_sconv = is_function_constant_defined(fc_rows_sconv) && fc_rows_sconv;
constant bool gr_softcap = is_function_constant_defined(fc_rows_softcap) && fc_rows_softcap;

/* GR_RB blocks of 8 weight rows per simdgroup share each x fragment */
constant constexpr int gr_sgs = NN_GEMVR_TG / 32, gr_rb = 1;
static_assert(NN_GEMVR_ROWS_PER_TG == 8 * gr_rb * gr_sgs, "rows per threadgroup");

static inline int gr_find(constant nn_gemvr_args &a, uint tg, thread int &tile0) {
    int si = 0;
    while (si + 1 < a.nseg && (int)tg >= a.s[si].tiles) si++;
    tile0 = si ? a.s[si - 1].tiles : 0;
    return si;
}

static inline device const uchar *gr_pick(int si,
                                          device const uchar *p0,
                                          device const uchar *p1,
                                          device const uchar *p2,
                                          device const uchar *p3,
                                          device const uchar *p4) {
    return si == 0 ? p0 : si == 1 ? p1 : si == 2 ? p2 : si == 3 ? p3 : p4;
}

/* y = epilogue of row i's value v for row t: times f (NVFP4), bf16, then softcap, or the conv
 * epilogue (one lane walks the rows of channel i in order) */
template <int TB>
static inline void gr_rows(device const uchar *w,
                           device const uchar *s,
                           int si,
                           int tile0,
                           device const float *X,
                           device float *Y,
                           constant nn_gemvr_args &a,
                           device const bfloat4 *cw,
                           constant nn_row *rows,
                           device const float *base,
                           device bfloat *cap,
                           threadgroup float (*stage)[NN_ROWS_MAX],
                           uint tg,
                           uint sg,
                           uint lane) {
    const bool nv = fc_rows_fmt == NN_QFMT_NVFP4, mx = fc_rows_fmt == NN_QFMT_MXFP8;
    const int N = a.s[si].N, K = a.K, fr = gm_frag_row(lane), fc = gm_frag_col(lane);
    const int n0 = ((int)tg - tile0) * NN_GEMVR_ROWS_PER_TG + (int)sg * 8 * gr_rb;
    device const uchar *cp[gr_rb], *sp[gr_rb];
    for (int rb = 0; rb < gr_rb; rb++) {
        const ulong row = (ulong)min(n0 + 8 * rb + fr, N - 1);
        cp[rb] = w + row * (nv ? (ulong)K / 2 : mx ? (ulong)K : (ulong)K * 2);
        sp[rb] = nv || mx ? s + row * (nv ? (ulong)K / 16 : (ulong)K / 32) : s;
    }
    device const uint *xp = (device const uint *)X + a.s[si].x;
    const auto xpair = [&](int p) { return xp + (long)min(p, (rows_n - 1) / 2) * K; };
    simdgroup_float8x8 acc[gr_rb * TB];
    if (nv) mmr_dot<NN_QFMT_NVFP4, gr_rb, TB, true>(cp, sp, xpair, K, rows_mutate, lane, acc);
    else if (mx) mmr_dot<NN_QFMT_MXFP8, gr_rb, TB, true>(cp, sp, xpair, K, rows_mutate, lane, acc);
    else mmr_dot<NN_QFMT_BF16, gr_rb, TB, true>(cp, sp, xpair, K, rows_mutate, lane, acc);

    const float f = a.s[si].factor;
    if (!gr_sconv) {
#pragma clang loop unroll(full)
        for (int rb = 0; rb < gr_rb; rb++)
#pragma clang loop unroll(full)
            for (int tb = 0; tb < TB; tb++)
#pragma clang loop unroll(full)
                for (int e = 0; e < 2; e++) {
                    const int t = 8 * tb + fc + e, i = n0 + 8 * rb + fr;
                    if (t >= rows_n || i >= N) continue;
                    float v = acc[rb * TB + tb].thread_elements()[e];
                    if (nv) v *= f;
                    v = bf16_round(v);
                    /* docs/inkling2.md §3.5: logits are the bf16 matmul output, softcapped in f32 */
                    if (gr_softcap) v = a.softcap * precise::tanh(v / a.softcap);
                    Y[a.s[si].y + t * N + i] = v;
                }
        return;
    }
    /* L5-L6 as gemv_seg's epilogue: the conv input is the bf16 projection, r stays f32; lane c walks the
     * rows of channel n0 + c in order */
#pragma clang loop unroll(full)
    for (int rb = 0; rb < gr_rb; rb++)
#pragma clang loop unroll(full)
        for (int tb = 0; tb < TB; tb++)
#pragma clang loop unroll(full)
            for (int e = 0; e < 2; e++)
                stage[8 * rb + fr][8 * tb + fc + e] =
                    bf16_round(acc[rb * TB + tb].thread_elements()[e] * (nv ? f : 1.0f));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const int c = n0 + (int)lane;
    if (lane >= 8 * gr_rb || c >= N) return;
    const float4 wc = float4(cw[c]);
    rows_hist h;
    for (int t = 0; t < rows_n; t++) {
        const float v = stage[lane][t];
        if (a.cap) cap[(uint)t * (uint)N + (uint)c] = bfloat(v);
        if (rows[t].run == t) h.begin(rows_state(rows, t, a.conv_off), (uint)N, (uint)c);
        const float x1 = sconv_p7(wc, h.m3, h.m2, h.m1, v, v);
        h.push(v);
        Y[a.s[0].y + t * N + c] = a.has_base ? base[t * N + c] + x1 : x1;
        if (rows_run_end(rows, t, rows_n)) h.end(rows_state(rows, t, a.conv_off), (uint)N, (uint)c);
    }
}

kernel void gemv_rows(device const uchar *w0 [[buffer(NN_GEMVR_BUF_W)]],
                      device const uchar *w1 [[buffer(NN_GEMVR_BUF_W + 1)]],
                      device const uchar *w2 [[buffer(NN_GEMVR_BUF_W + 2)]],
                      device const uchar *w3 [[buffer(NN_GEMVR_BUF_W + 3)]],
                      device const uchar *w4 [[buffer(NN_GEMVR_BUF_W + 4)]],
                      device const uchar *s0 [[buffer(NN_GEMVR_BUF_S)]],
                      device const uchar *s1 [[buffer(NN_GEMVR_BUF_S + 1)]],
                      device const uchar *s2 [[buffer(NN_GEMVR_BUF_S + 2)]],
                      device const uchar *s3 [[buffer(NN_GEMVR_BUF_S + 3)]],
                      device const uchar *s4 [[buffer(NN_GEMVR_BUF_S + 4)]],
                      device const float *X [[buffer(NN_GEMVR_BUF_X)]],
                      device float *Y [[buffer(NN_GEMVR_BUF_Y)]],
                      constant nn_gemvr_args &a [[buffer(NN_GEMVR_BUF_ARGS)]],
                      device const bfloat4 *cw [[buffer(NN_GEMVR_BUF_CW), function_constant(gr_sconv)]],
                      constant nn_row *rows [[buffer(NN_GEMVR_BUF_ROWS), function_constant(gr_sconv)]],
                      device const float *base [[buffer(NN_GEMVR_BUF_BASE), function_constant(gr_sconv)]],
                      device bfloat *cap [[buffer(NN_GEMVR_BUF_CAP)]],
                      uint tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float stage[gr_sgs][8 * gr_rb][NN_ROWS_MAX];
    int tile0;
    const int si = gr_find(a, tg, tile0);
    device const uchar *w = gr_pick(si, w0, w1, w2, w3, w4), *s = gr_pick(si, s0, s1, s2, s3, s4);
    if (rows_n <= 8) gr_rows<1>(w, s, si, tile0, X, Y, a, cw, rows, base, cap, stage[sg], tg, sg, lane);
    else gr_rows<2>(w, s, si, tile0, X, Y, a, cw, rows, base, cap, stage[sg], tg, sg, lane);
}

kernel void rows_pack(device const float4 *x [[buffer(NN_PACKR_BUF_X)]],
                      device uint4 *xp [[buffer(NN_PACKR_BUF_XP)]],
                      constant nn_packr_args &a [[buffer(NN_PACKR_BUF_ARGS)]],
                      uint3 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    const uint K4 = (uint)a.K / 4, k = tg.x * NN_PACKR_TG + tid, r = 2 * tg.y;
    if (k >= K4) return;
    device const float4 *xb = x + tg.z * (a.xs / 4);
    const uint4 lo = as_type<uint4>(xb[r * K4 + k]);
    const uint4 hi = r + 1 < (uint)a.R ? as_type<uint4>(xb[(r + 1) * K4 + k]) : uint4(0);
    xp[tg.z * (a.ps / 4) + tg.y * K4 + k] =
        rows_mutate ? (hi >> 16) | (lo & 0xffff0000u) : (lo >> 16) | (hi & 0xffff0000u);
}
