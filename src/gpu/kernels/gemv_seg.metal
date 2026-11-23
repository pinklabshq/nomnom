#include "gpu/kernels/gemv.h"
#include "gpu/kernels/quant.h"
#include "gpu/kernels/sconv.h"

constant bool fc_seg_mutate [[function_constant(NN_FC_SEG_MUTATE)]];
constant bool fc_seg_sconv [[function_constant(NN_FC_SEG_SCONV)]];
constant bool seg_mutate = is_function_constant_defined(fc_seg_mutate) && fc_seg_mutate;
constant bool seg_sconv = is_function_constant_defined(fc_seg_sconv) && fc_seg_sconv;

/* Each row keeps the per-row summation order of the single-matrix kernel (its lanes per row and K
 * split), so a segment's output is bit-identical to gemv_nvfp4 / gemv_bf16 on it; the tile shape may
 * differ. NVFP4: 8 lanes per row as gemv_nvfp4, but 2 rows per lane and 32 rows per tile; with uq, wk,
 * wv (and the weight_proj rows) in one launch there are enough tiles to run near the bandwidth of a
 * large GEMV, where separately the small ones are latency bound. bf16: gemv_bf16's tile and
 * 4-simdgroup K split. */
constant constexpr int seg_lpr = 8, seg_rows = 2;
constant constexpr uint seg_ks = NN_GEMV_KSPLIT;
static_assert(NN_SEG_NVFP4_ROWS_PER_TG == NN_SEG_TG / 32 * (32 / seg_lpr) * seg_rows, "nvfp4 tile");
static_assert(NN_SEG_BF16_ROWS_PER_TG == NN_SEG_TG / 32 / seg_ks * NN_GEMV_ROWS_PER_SG, "bf16 tile");

/* the segment of threadgroup tg and its first tile */
static inline int seg_find(constant nn_seg_args &a, uint tg, thread int &tile0) {
    int si = 0;
    while (si + 1 < a.nseg && (int)tg >= a.s[si].tiles) si++;
    tile0 = si ? a.s[si - 1].tiles : 0;
    return si;
}

static inline device const uchar *seg_pick(int si,
                                           device const uchar *p0,
                                           device const uchar *p1,
                                           device const uchar *p2,
                                           device const uchar *p3,
                                           device const uchar *p4) {
    return si == 0 ? p0 : si == 1 ? p1 : si == 2 ? p2 : si == 3 ? p3 : p4;
}

/* row i of segment si gets bf16(f v), or with the epilogue r = [base +] SConv(that) (L5-L6: the
 * conv input is the bf16 projection, r stays f32, as sconv_res with round 0) */
static inline void seg_store(float v,
                             int i,
                             int si,
                             constant nn_seg_args &a,
                             device float *Y,
                             device const bfloat4 *cw,
                             device float *st,
                             device const float *base) {
    const float y = bf16_round(v * a.s[si].factor);
    if (!seg_sconv) {
        Y[a.s[si].y + i] = y;
        return;
    }
    const uint C = (uint)a.s[0].N, c = (uint)i;
    const float xm3 = st[c], xm2 = st[C + c], xm1 = st[2 * C + c];
    const float x1 = sconv_p7(float4(cw[c]), xm3, xm2, xm1, y, y);
    st[c] = xm2;
    st[C + c] = xm1;
    st[2 * C + c] = y;
    Y[a.s[0].y + i] = a.has_base ? base[c] + x1 : x1;
}

kernel void gemv_seg_nvfp4(device const uchar *w0 [[buffer(NN_SEG_BUF_W)]],
                           device const uchar *w1 [[buffer(NN_SEG_BUF_W + 1)]],
                           device const uchar *w2 [[buffer(NN_SEG_BUF_W + 2)]],
                           device const uchar *w3 [[buffer(NN_SEG_BUF_W + 3)]],
                           device const uchar *w4 [[buffer(NN_SEG_BUF_W + 4)]],
                           device const uchar *s0 [[buffer(NN_SEG_BUF_S)]],
                           device const uchar *s1 [[buffer(NN_SEG_BUF_S + 1)]],
                           device const uchar *s2 [[buffer(NN_SEG_BUF_S + 2)]],
                           device const uchar *s3 [[buffer(NN_SEG_BUF_S + 3)]],
                           device const uchar *s4 [[buffer(NN_SEG_BUF_S + 4)]],
                           device const float *X [[buffer(NN_SEG_BUF_X)]],
                           device float *Y [[buffer(NN_SEG_BUF_Y)]],
                           constant nn_seg_args &a [[buffer(NN_SEG_BUF_ARGS)]],
                           device const bfloat4 *cw [[buffer(NN_SEG_BUF_CW)]],
                           device float *st [[buffer(NN_SEG_BUF_CSTATE)]],
                           device const float *base [[buffer(NN_SEG_BUF_CBASE)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    int tile0;
    const int si = seg_find(a, tg, tile0);
    device const uchar *w = seg_pick(si, w0, w1, w2, w3, w4), *s = seg_pick(si, s0, s1, s2, s3, s4);
    const uint sub = lane % seg_lpr;
    const int N = a.s[si].N;
    const int first = ((int)tg - tile0) * NN_SEG_NVFP4_ROWS_PER_TG + (int)(sg * 32 + lane - sub) / seg_lpr * seg_rows;
    const ulong cstride = (ulong)a.K / 2, sstride = (ulong)a.K / 16;
    device const uchar *cp[seg_rows], *sp[seg_rows];
    for (int r = 0; r < seg_rows; r++) {
        const ulong row = (ulong)min(first + r, N - 1);
        cp[r] = w + row * cstride;
        sp[r] = s + row * sstride;
    }
    device const float4 *x = (device const float4 *)(X + (seg_mutate ? a.s[0].x : a.s[si].x));
    float acc[seg_rows];
    q_rows_dot<NN_QFMT_NVFP4, seg_lpr, seg_rows>(cp, sp, x, (uint)a.K / 32, sub, false, acc);
    if (sub >= (uint)seg_rows || first + (int)sub >= N) return;
    seg_store(sub ? acc[1] : acc[0], first + (int)sub, si, a, Y, cw, st, base);
}

kernel void gemv_seg_bf16(device const uchar *w0 [[buffer(NN_SEG_BUF_W)]],
                          device const uchar *w1 [[buffer(NN_SEG_BUF_W + 1)]],
                          device const uchar *w2 [[buffer(NN_SEG_BUF_W + 2)]],
                          device const uchar *w3 [[buffer(NN_SEG_BUF_W + 3)]],
                          device const uchar *w4 [[buffer(NN_SEG_BUF_W + 4)]],
                          device const float *X [[buffer(NN_SEG_BUF_X)]],
                          device float *Y [[buffer(NN_SEG_BUF_Y)]],
                          constant nn_seg_args &a [[buffer(NN_SEG_BUF_ARGS)]],
                          device const bfloat4 *cw [[buffer(NN_SEG_BUF_CW)]],
                          device float *st [[buffer(NN_SEG_BUF_CSTATE)]],
                          device const float *base [[buffer(NN_SEG_BUF_CBASE)]],
                          uint tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    constexpr int rows = NN_GEMV_ROWS_PER_SG;
    int tile0;
    const int si = seg_find(a, tg, tile0);
    device const uint4 *w = (device const uint4 *)seg_pick(si, w0, w1, w2, w3, w4);
    const int N = a.s[si].N, first = ((int)tg - tile0) * NN_SEG_BF16_ROWS_PER_TG;
    const uint kv = (uint)a.K / 8;
    device const uint4 *wr[rows];
    for (int r = 0; r < rows; r++) wr[r] = w + (ulong)min(first + r, N - 1) * kv;
    device const float4 *x = (device const float4 *)(X + (seg_mutate ? a.s[0].x : a.s[si].x));
    float acc[rows];
    bf16_rows_dot<rows, seg_ks>(wr, x, kv, sg, lane, false, acc);
    threadgroup float part[seg_ks][rows];
    for (int r = 0; r < rows; r++) {
        const float v = simd_sum(acc[r]);
        if (lane == 0) part[sg][r] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg || lane >= (uint)rows || first + (int)lane >= N) return;
    float v = 0;
    for (uint k = 0; k < seg_ks; k++) v += part[k][lane];
    seg_store(v, first + (int)lane, si, a, Y, cw, st, base);
}
