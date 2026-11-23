#include "gpu/kernels/quant.h"

constant bool fc_gemvq_round [[function_constant(NN_FC_GEMVQ_ROUND)]];
constant bool fc_gemvq_softcap [[function_constant(NN_FC_GEMVQ_SOFTCAP)]];
constant bool gemvq_round = is_function_constant_defined(fc_gemvq_round) && fc_gemvq_round;
constant bool gemvq_softcap = is_function_constant_defined(fc_gemvq_softcap) && fc_gemvq_softcap;

/* 8 lanes per row and 4 rows per lane: a simdgroup covers 16 rows (for NVFP4, 128 contiguous bytes
 * per row per load), and each x chunk serves 4 rows. */
constant constexpr int gemvq_lpr = 8, gemvq_rows = 4;
static_assert(NN_GEMVQ_ROWS_PER_TG == NN_GEMVQ_TG / 32 * (32 / gemvq_lpr) * gemvq_rows, "gemvq tile");

template <int FMT>
static inline void gemv_q(device const uchar *w,
                          device const uchar *s,
                          device const float4 *x,
                          device float *y,
                          constant nn_gemvq_args &a,
                          uint tg,
                          uint sg,
                          uint lane) {
    const uint sub = lane % gemvq_lpr;
    const int first = (int)tg * NN_GEMVQ_ROWS_PER_TG + (int)(sg * 32 + lane - sub) / gemvq_lpr * gemvq_rows;
    const ulong cstride = FMT == NN_QFMT_NVFP4 ? (ulong)a.K / 2 : (ulong)a.K;
    const ulong sstride = FMT == NN_QFMT_NVFP4 ? (ulong)a.K / 16 : (ulong)a.K / 32;
    device const uchar *cp[gemvq_rows], *sp[gemvq_rows];
    for (int r = 0; r < gemvq_rows; r++) {
        const ulong row = (ulong)(a.row0 + min(first + r, a.N - 1));
        cp[r] = w + row * cstride;
        sp[r] = s + row * sstride;
    }
    float acc[gemvq_rows];
    q_rows_dot<FMT, gemvq_lpr, gemvq_rows>(cp, sp, x, (uint)a.K / 32, sub, q_mutate, acc);
    if (sub >= (uint)gemvq_rows || first + (int)sub >= a.N) return;
    float v = acc[0];
    for (int r = 1; r < gemvq_rows; r++) v = sub == (uint)r ? acc[r] : v;
    if (FMT == NN_QFMT_NVFP4) v *= a.factor;
    if (gemvq_round) v = bf16_round(v);
    /* docs/inkling2.md §3.5: logits are the bf16 matmul output, softcapped in f32 */
    if (gemvq_softcap) v = a.softcap * precise::tanh(v / a.softcap);
    y[first + sub] = v;
}

kernel void gemv_nvfp4(device const uchar *w [[buffer(NN_GEMVQ_BUF_W)]],
                       device const uchar *s [[buffer(NN_GEMVQ_BUF_S)]],
                       device const float4 *x [[buffer(NN_GEMVQ_BUF_X)]],
                       device float *y [[buffer(NN_GEMVQ_BUF_Y)]],
                       constant nn_gemvq_args &a [[buffer(NN_GEMVQ_BUF_ARGS)]],
                       uint tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    gemv_q<NN_QFMT_NVFP4>(w, s, x, y, a, tg, sg, lane);
}

kernel void gemv_mxfp8(device const uchar *w [[buffer(NN_GEMVQ_BUF_W)]],
                       device const uchar *s [[buffer(NN_GEMVQ_BUF_S)]],
                       device const float4 *x [[buffer(NN_GEMVQ_BUF_X)]],
                       device float *y [[buffer(NN_GEMVQ_BUF_Y)]],
                       constant nn_gemvq_args &a [[buffer(NN_GEMVQ_BUF_ARGS)]],
                       uint tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    gemv_q<NN_QFMT_MXFP8>(w, s, x, y, a, tg, sg, lane);
}
