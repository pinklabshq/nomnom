#include "gpu/kernels/moe.h"
#include "gpu/kernels/quant.h"
#include "gpu/kernels/sconv.h"

constant int fc_qfmt [[function_constant(NN_FC_QFMT)]];
constant bool fc_moe_sconv [[function_constant(NN_FC_MOE_SCONV)]];
constant bool moe_sconv = is_function_constant_defined(fc_moe_sconv) && fc_moe_sconv;

/* Summing lanes per row, loading lanes per summing lane (q_rows_dot's P) and rows per lane. Two rows
 * per lane leave room for enough resident simdgroups to cover the load latency. w2 gives each slot
 * its own simdgroup over a small tile, so its narrow output still spreads over 288 threadgroups at
 * real dims; it loads with 8 lanes per row but sums in the 4-lane order, which t_exec_real's decode
 * fixtures hold it to (a reordered sum flips a near-tied token). */
constant constexpr int moe_w13_lpr = 8, moe_w13_rl = 2;
constant constexpr int moe_w2_lpr = 4, moe_w2_pair = 2, moe_w2_rl = 2;
constant constexpr int moe_w2_group = moe_w2_lpr * moe_w2_pair;
static_assert(NN_MOE_W13_ROWS_PER_TG == NN_MOE_TG / 32 * (32 / moe_w13_lpr) * moe_w13_rl, "w13 tile");
static_assert(NN_MOE_W2_ROWS_PER_TG == 32 / moe_w2_group * moe_w2_rl, "w2 tile");
static_assert(moe_w2_rl <= moe_w2_lpr, "rows finish on summing lanes");
static_assert(NN_MOE_W2_TG / 32 == NN_MOE_MAX_K, "one simdgroup per slot");
static_assert(NN_MOE_W2_TG >= NN_MOE_W2_ROWS_PER_TG, "w2 sum");
static_assert(moe_w13_rl % 2 == 0, "a lane holds whole gate/up pairs");
static_assert(NN_MOE_W13_PRUNE_ROWS_PER_TG == NN_MOE_PRUNE_TG / 32 * (32 / moe_w13_lpr) * moe_w13_rl, "w13 tile");

template <int LPR, int R, int P>
static inline void moe_dot(device const uchar *codes,
                           device const uchar *scales,
                           int K,
                           int first,
                           device const float4 *x,
                           uint sub,
                           thread float *acc) {
    const bool nv = fc_qfmt == NN_QFMT_NVFP4;
    device const uchar *cp[R], *sp[R];
    for (int r = 0; r < R; r++) {
        const ulong row = (ulong)(first + r);
        cp[r] = codes + row * (ulong)(nv ? K / 2 : K);
        sp[r] = scales + row * (ulong)(nv ? K / 16 : K / 32);
    }
    if (nv) q_rows_dot<NN_QFMT_NVFP4, LPR, R, P>(cp, sp, x, (uint)K / 32, sub, false, acc);
    else q_rows_dot<NN_QFMT_MXFP8, LPR, R, P>(cp, sp, x, (uint)K / 32, sub, false, acc);
}

kernel void moe_w13_act(device const uchar *w [[buffer(NN_MOE_BUF_W)]],
                        device const uchar *s [[buffer(NN_MOE_BUF_S)]],
                        device const float *factor [[buffer(NN_MOE_BUF_FACTOR)]],
                        device const nn_route &route [[buffer(NN_MOE_BUF_ROUTE)]],
                        device const float4 *y [[buffer(NN_MOE_BUF_X)]],
                        device float *act [[buffer(NN_MOE_BUF_OUT)]],
                        constant nn_moe_args &a [[buffer(NN_MOE_BUF_ARGS)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const int j = (int)tg.y, e = route.ids[j];
    if (route_prune && e < 0) return;
    device const uchar *codes = w + (ulong)e * a.w13_stride;
    device const uchar *scales = s + (ulong)e * a.w13_scale_stride;
    const uint sub = lane % moe_w13_lpr;
    const int rpt = route_prune ? NN_MOE_W13_PRUNE_ROWS_PER_TG : NN_MOE_W13_ROWS_PER_TG;
    const int first = (int)tg.x * rpt + (int)(sg * 32 + lane - sub) / moe_w13_lpr * moe_w13_rl;
    float acc[moe_w13_rl];
    moe_dot<moe_w13_lpr, moe_w13_rl, 1>(codes, scales, a.D, first, y, sub, acc);

    /* lane sub < moe_w13_rl / 2 finishes pair sub: rows 2i (gate) and 2i + 1 (up), ambiguity 6 */
    const int i = first / 2 + (int)sub;
    if (sub >= (uint)moe_w13_rl / 2) return;
    float gv = acc[0], uv = acc[1];
    for (int p = 1; p < moe_w13_rl / 2; p++) {
        gv = sub == (uint)p ? acc[2 * p] : gv;
        uv = sub == (uint)p ? acc[2 * p + 1] : uv;
    }
    const float f = fc_qfmt == NN_QFMT_NVFP4 ? factor[e] : 1.0f;
    const float g = bf16_round(f * gv), u = bf16_round(f * uv);
    act[j * a.I + i] = q_mutate ? moe_act(u, g) : moe_act(g, u);
}

/* Simdgroup s computes the tile's rows for slot s; the slots meet in threadgroup memory and are summed
 * in slot order, which is ascending expert id (nn_route). */
kernel void moe_w2_acc(device const uchar *w [[buffer(NN_MOE_BUF_W)]],
                       device const uchar *s [[buffer(NN_MOE_BUF_S)]],
                       device const float *factor [[buffer(NN_MOE_BUF_FACTOR)]],
                       device const nn_route &route [[buffer(NN_MOE_BUF_ROUTE)]],
                       device const float4 *act [[buffer(NN_MOE_BUF_X)]],
                       device float *out [[buffer(NN_MOE_BUF_OUT)]],
                       constant nn_moe_args &a [[buffer(NN_MOE_BUF_ARGS)]],
                       device const bfloat4 *cw [[buffer(NN_MOE_BUF_CW), function_constant(moe_sconv)]],
                       device float *st [[buffer(NN_MOE_BUF_CSTATE), function_constant(moe_sconv)]],
                       device const float *base [[buffer(NN_MOE_BUF_CBASE), function_constant(moe_sconv)]],
                       uint tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[NN_MOE_MAX_K][NN_MOE_W2_ROWS_PER_TG];
    const uint sub = lane % moe_w2_group;
    const int local = (int)(lane - sub) / moe_w2_group * moe_w2_rl;
    const int first = (int)tg * NN_MOE_W2_ROWS_PER_TG + local;
    const int j = (int)sg;
    if (j < a.k && !(route_prune && route.ids[j] < 0)) {
        const int e = route.ids[j];
        device const uchar *codes = w + (ulong)e * a.w2_stride;
        device const uchar *scales = s + (ulong)e * a.w2_scale_stride;
        float acc[moe_w2_rl];
        moe_dot<moe_w2_lpr, moe_w2_rl, moe_w2_pair>(codes, scales, a.I, first, act + (ulong)j * (uint)a.I / 4, sub,
                                                    acc);
        if (sub < (uint)moe_w2_rl) {
            float v = acc[0];
            for (int r = 1; r < moe_w2_rl; r++) v = sub == (uint)r ? acc[r] : v;
            v *= fc_qfmt == NN_QFMT_NVFP4 ? factor[e] : 1.0f;
            /* §6: each expert's down projection is a bf16 GEMM output before the f32 weighting */
            part[j][local + (int)sub] = q_mutate ? v : bf16_round(v);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int row = (int)tg * NN_MOE_W2_ROWS_PER_TG + (int)tid;
    if (tid >= (uint)NN_MOE_W2_ROWS_PER_TG) return;
    float o = 0;
    for (int j = 0; j < a.k; j++)
        if (!(route_prune && route.ids[j] < 0)) o += route.w[j] * part[j][tid];
    o = bf16_round(o);
    if (moe_sconv) {
        /* L10-L11 as sconv_res with round 1: h = bf16(r + SConv(m)) */
        const uint D = (uint)a.D, c = (uint)row;
        const float xm3 = st[c], xm2 = st[D + c], xm1 = st[2 * D + c];
        const float x1 = sconv_p7(float4(cw[c]), xm3, xm2, xm1, o, o);
        st[c] = xm2;
        st[D + c] = xm1;
        st[2 * D + c] = o;
        o = bf16_round(base[c] + x1);
    }
    out[row] = o;
}
