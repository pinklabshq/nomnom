#include "gpu/kernels/quant.h"

constant int fc_qfmt [[function_constant(NN_FC_QFMT)]];
constant int moe_fmt = is_function_constant_defined(fc_qfmt) ? fc_qfmt : NN_QFMT_NVFP4;

/* lanes per row and rows per lane: K = D (w13) and K = I (w2) both give 9 chunks per lane at real
 * dims (2304 / 32 / 8, 1152 / 32 / 4) */
constant constexpr int w13_lpr = 8, w13_rows = 4;
constant constexpr int w2_lpr = 4, w2_rows = 4;
static_assert(NN_MOE_W13_ROWS_PER_TG == NN_MOE_TG / 32 * (32 / w13_lpr) * w13_rows, "w13 tile");
static_assert(NN_MOE_W2_ROWS_PER_TG == 32 / w2_lpr * w2_rows, "w2 tile");
static_assert(w13_rows % 2 == 0, "a lane holds whole gate/up pairs");

template <int LPR, int R>
static inline void moe_dot(device const uchar *codes, device const uchar *scales, int K, int first, int nrows,
                           device const float4 *x, uint sub, thread float *acc) {
    const bool nv = moe_fmt == NN_QFMT_NVFP4;
    const ulong cstride = nv ? (ulong)K / 2 : (ulong)K, sstride = nv ? (ulong)K / 16 : (ulong)K / 32;
    device const uchar *cp[R], *sp[R];
    for (int r = 0; r < R; r++) {
        const ulong row = (ulong)min(first + r, nrows - 1);
        cp[r] = codes + row * cstride;
        sp[r] = scales + row * sstride;
    }
    if (nv) q_rows_dot<NN_QFMT_NVFP4, LPR, R>(cp, sp, x, (uint)K / 32, sub, false, acc);
    else q_rows_dot<NN_QFMT_MXFP8, LPR, R>(cp, sp, x, (uint)K / 32, sub, false, acc);
}

kernel void moe_w13_act(
    device const uchar *w [[buffer(NN_MOE_BUF_W)]],
    device const float *factor [[buffer(NN_MOE_BUF_FACTOR)]],
    device const nn_route &route [[buffer(NN_MOE_BUF_ROUTE)]],
    device const float4 *y [[buffer(NN_MOE_BUF_X)]],
    device float *act [[buffer(NN_MOE_BUF_OUT)]],
    constant nn_moe_args &a [[buffer(NN_MOE_BUF_ARGS)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int j = (int)tg.y, e = route.ids[j];
    device const uchar *base = w + (ulong)e * a.expert_stride;
    const uint sub = lane % w13_lpr;
    const int first = (int)tg.x * NN_MOE_W13_ROWS_PER_TG + (int)(sg * 32 + lane - sub) / w13_lpr * w13_rows;
    float acc[w13_rows];
    moe_dot<w13_lpr, w13_rows>(base + a.w13_off, base + a.w13_scale_off, a.D, first, 2 * a.I, y, sub, acc);

    /* lane sub < w13_rows / 2 finishes pair sub: rows 2i (gate) and 2i + 1 (up), ambiguity 6 */
    const int i = first / 2 + (int)sub;
    if (sub >= (uint)w13_rows / 2 || i >= a.I) return;
    float gv = acc[0], uv = acc[1];
    for (int p = 1; p < w13_rows / 2; p++) {
        gv = sub == (uint)p ? acc[2 * p] : gv;
        uv = sub == (uint)p ? acc[2 * p + 1] : uv;
    }
    const float f = moe_fmt == NN_QFMT_NVFP4 ? factor[e] : 1.0f;
    /* §6: the expert GEMM output is bf16; the activation runs in f32 on it and rounds (M:768-771) */
    float g = bf16_round(f * gv), u = bf16_round(f * uv);
    if (q_mutate) { const float t = g; g = u; u = t; }
    const float gc = 4.0f * precise::tanh(g / 4.0f), uc = 25.0f * precise::tanh(u / 25.0f);
    act[j * a.I + i] = bf16_round(gc * (1.0f / (1.0f + precise::exp(-g))) * uc);
}

/* Simdgroup s computes the tile's rows for slots s, s + 4, ...; the slots meet in threadgroup memory
 * and are summed in slot order, which is ascending expert id (nn_route). */
kernel void moe_w2_acc(
    device const uchar *w [[buffer(NN_MOE_BUF_W)]],
    device const float *factor [[buffer(NN_MOE_BUF_FACTOR)]],
    device const nn_route &route [[buffer(NN_MOE_BUF_ROUTE)]],
    device const float4 *act [[buffer(NN_MOE_BUF_X)]],
    device float *out [[buffer(NN_MOE_BUF_OUT)]],
    constant nn_moe_args &a [[buffer(NN_MOE_BUF_ARGS)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[NN_MOE_MAX_K][NN_MOE_W2_ROWS_PER_TG];
    const uint sub = lane % w2_lpr;
    const int local = (int)(lane - sub) / w2_lpr * w2_rows;
    const int first = (int)tg * NN_MOE_W2_ROWS_PER_TG + local;
    for (int j = (int)sg; j < a.k; j += NN_MOE_TG / 32) {
        const int e = route.ids[j];
        device const uchar *base = w + (ulong)e * a.expert_stride;
        float acc[w2_rows];
        moe_dot<w2_lpr, w2_rows>(base + a.w2_off, base + a.w2_scale_off, a.I, first, a.D,
                                 act + (ulong)j * (uint)a.I / 4, sub, acc);
        if (sub < (uint)w2_rows) {
            float v = acc[0];
            for (int r = 1; r < w2_rows; r++) v = sub == (uint)r ? acc[r] : v;
            v *= moe_fmt == NN_QFMT_NVFP4 ? factor[e] : 1.0f;
            /* §6: each expert's down projection is a bf16 GEMM output before the f32 weighting */
            part[j][local + (int)sub] = q_mutate ? v : bf16_round(v);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int row = (int)tg * NN_MOE_W2_ROWS_PER_TG + (int)tid;
    if (tid >= (uint)NN_MOE_W2_ROWS_PER_TG || row >= a.D) return;
    float o = 0;
    for (int j = 0; j < a.k; j++) o += route.w[j] * part[j][tid];
    out[row] = bf16_round(o);
}
