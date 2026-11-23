#include "gpu/kernels/quant.h"
#include "gpu/kernels/sconv.h"

constant int fc_qfmt [[function_constant(NN_FC_QFMT)]];
constant bool fc_moe_sconv [[function_constant(NN_FC_MOE_SCONV)]];
constant bool moe_sconv = is_function_constant_defined(fc_moe_sconv) && fc_moe_sconv;

/* lanes per row and rows per lane: K = D (w13) and K = I (w2) both give 9 chunks per lane at real
 * dims (2304 / 32 / 8, 1152 / 32 / 4) */
constant constexpr int w13_lpr = 8, w13_rows = 4;
constant constexpr int w2_lpr = 4, w2_rows = 4;
static_assert(NN_MOE_W13_ROWS_PER_TG == NN_MOE_TG / 32 * (32 / w13_lpr) * w13_rows, "w13 tile");
static_assert(NN_MOE_W2_ROWS_PER_TG == 32 / w2_lpr * w2_rows, "w2 tile");
static_assert(w13_rows % 2 == 0, "a lane holds whole gate/up pairs");

/* q_e2m1x8 in 19 ops instead of 23: each half2 takes its two nibbles with one shift for the
 * magnitudes and one for the signs */
static inline void moe_e2m1x8(uint w, thread float4 &lo, thread float4 &hi) {
    const half2 h0 = as_type<half2>(((w << 9) & 0x0e000e00u) | ((w << 12) & 0x80008000u));
    const half2 h1 = as_type<half2>(((w << 5) & 0x0e000e00u) | ((w << 8) & 0x80008000u));
    const half2 h2 = as_type<half2>(((w << 1) & 0x0e000e00u) | ((w << 4) & 0x80008000u));
    const half2 h3 = as_type<half2>(((w >> 3) & 0x0e000e00u) | (w & 0x80008000u));
    lo = float4(h0.x, h1.x, h2.x, h3.x);
    hi = float4(h0.y, h1.y, h2.y, h3.y);
}

/* q_e4m3(b) * 2^14 for both scale bytes of a chunk, through half as q_e4m3x4 */
static inline float2 moe_scales(uint sb) {
    const uint v = (sb & 0xffu) | ((sb & 0xff00u) << 8);
    float2 s = float2(as_type<half2>(((v & 0x007f007fu) << 7) | ((v & 0x00800080u) << 8))) * 0x1p22f;
    s.x = (v & 0x7fu) == 0x7fu ? as_type<float>(q_nan_bits) : s.x;
    s.y = (v & 0x7f0000u) == 0x7f0000u ? as_type<float>(q_nan_bits) : s.y;
    return s;
}

/* q_rows_dot<NN_QFMT_NVFP4> over rows first.. of a [*, K] matrix, bit for bit (its chunk update
 * compiles to acc + fma(s_hi, s1, s_lo * s0)), with fewer live registers: one row pointer and half
 * of x at a time. Decode is ALU-bound once the GPU clocks down; the registers saved keep more
 * simdgroups' loads in flight. */
template <int LPR, int R>
static inline void moe_rows_nv(device const uchar *codes,
                               device const uchar *scales,
                               uint K,
                               int first,
                               device const float4 *x,
                               uint sub,
                               thread float *acc) {
    const uint nchunk = K / 32;
    device const uint4 *cp = (device const uint4 *)codes + (ulong)first * nchunk + sub;
    device const ushort *sp = (device const ushort *)scales + (ulong)first * nchunk + sub;
    for (int r = 0; r < R; r++) acc[r] = 0;
    for (uint c = sub; c < nchunk; c += LPR, cp += LPR, sp += LPR) {
        uint4 u[R];
        uint sb[R];
        for (int r = 0; r < R; r++) {
            u[r] = cp[r * nchunk];
            sb[r] = sp[r * nchunk];
        }
        float s0[R];
        float4 xh[4];
        for (int i = 0; i < 4; i++) xh[i] = x[8 * c + i];
        for (int r = 0; r < R; r++) {
            float4 a, b, p, q;
            moe_e2m1x8(u[r].x, a, b);
            moe_e2m1x8(u[r].y, p, q);
            s0[r] = dot(a, xh[0]) + dot(b, xh[1]) + dot(p, xh[2]) + dot(q, xh[3]);
        }
        for (int i = 0; i < 4; i++) xh[i] = x[8 * c + 4 + i];
        for (int r = 0; r < R; r++) {
            float4 a, b, p, q;
            moe_e2m1x8(u[r].z, a, b);
            moe_e2m1x8(u[r].w, p, q);
            const float s1 = dot(a, xh[0]) + dot(b, xh[1]) + dot(p, xh[2]) + dot(q, xh[3]);
            const float2 sc = moe_scales(sb[r]);
            acc[r] = acc[r] + fma(sc.y, s1, sc.x * s0[r]);
        }
    }
    for (uint o = LPR / 2; o > 0; o >>= 1)
        for (int r = 0; r < R; r++) acc[r] += simd_shuffle_xor(acc[r], o);
}

template <int LPR, int R>
static inline void moe_dot(device const uchar *codes,
                           device const uchar *scales,
                           int K,
                           int first,
                           device const float4 *x,
                           uint sub,
                           thread float *acc) {
    if (fc_qfmt == NN_QFMT_NVFP4) {
        moe_rows_nv<LPR, R>(codes, scales, (uint)K, first, x, sub, acc);
        return;
    }
    device const uchar *cp[R], *sp[R];
    for (int r = 0; r < R; r++) {
        const ulong row = (ulong)(first + r);
        cp[r] = codes + row * (ulong)K;
        sp[r] = scales + row * ((ulong)K / 32);
    }
    q_rows_dot<NN_QFMT_MXFP8, LPR, R>(cp, sp, x, (uint)K / 32, sub, false, acc);
}

kernel void moe_w13_act(device const uchar *w [[buffer(NN_MOE_BUF_W)]],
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
    moe_dot<w13_lpr, w13_rows>(base + a.w13_off, base + a.w13_scale_off, a.D, first, y, sub, acc);

    /* lane sub < w13_rows / 2 finishes pair sub: rows 2i (gate) and 2i + 1 (up), ambiguity 6 */
    const int i = first / 2 + (int)sub;
    if (sub >= (uint)w13_rows / 2) return;
    float gv = acc[0], uv = acc[1];
    for (int p = 1; p < w13_rows / 2; p++) {
        gv = sub == (uint)p ? acc[2 * p] : gv;
        uv = sub == (uint)p ? acc[2 * p + 1] : uv;
    }
    const float f = fc_qfmt == NN_QFMT_NVFP4 ? factor[e] : 1.0f;
    /* §6: the expert GEMM output is bf16; the activation runs in f32 on it and rounds (M:768-771) */
    float g = bf16_round(f * gv), u = bf16_round(f * uv);
    if (q_mutate) {
        const float t = g;
        g = u;
        u = t;
    }
    const float gc = 4.0f * precise::tanh(precise::divide(g, 4.0f));
    const float uc = 25.0f * precise::tanh(precise::divide(u, 25.0f));
    act[j * a.I + i] = bf16_round(gc * precise::divide(1.0f, 1.0f + precise::exp(-g)) * uc);
}

/* Simdgroup s computes the tile's rows for slots s, s + 4, ...; the slots meet in threadgroup memory
 * and are summed in slot order, which is ascending expert id (nn_route). */
kernel void moe_w2_acc(device const uchar *w [[buffer(NN_MOE_BUF_W)]],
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
    const uint sub = lane % w2_lpr;
    const int local = (int)(lane - sub) / w2_lpr * w2_rows;
    const int first = (int)tg * NN_MOE_W2_ROWS_PER_TG + local;
    for (int j = (int)sg; j < a.k; j += NN_MOE_TG / 32) {
        const int e = route.ids[j];
        device const uchar *base = w + (ulong)e * a.expert_stride;
        float acc[w2_rows];
        moe_dot<w2_lpr, w2_rows>(base + a.w2_off, base + a.w2_scale_off, a.I, first, act + (ulong)j * (uint)a.I / 4,
                                 sub, acc);
        if (sub < (uint)w2_rows) {
            float v = acc[0];
            for (int r = 1; r < w2_rows; r++) v = sub == (uint)r ? acc[r] : v;
            v *= fc_qfmt == NN_QFMT_NVFP4 ? factor[e] : 1.0f;
            /* §6: each expert's down projection is a bf16 GEMM output before the f32 weighting */
            part[j][local + (int)sub] = q_mutate ? v : bf16_round(v);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int row = (int)tg * NN_MOE_W2_ROWS_PER_TG + (int)tid;
    if (tid >= (uint)NN_MOE_W2_ROWS_PER_TG) return;
    float o = 0;
    for (int j = 0; j < a.k; j++) o += route.w[j] * part[j][tid];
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
