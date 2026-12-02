#include "gpu/kernels/msg.h"
#include "gpu/kernels/quant.h"

constant bool fc_msgq_mutate [[function_constant(NN_FC_MSGQ_MUTATE)]];
constant bool msgq_mutate = is_function_constant_defined(fc_msgq_mutate) && fc_msgq_mutate;
constant bool fc_msg_rows [[function_constant(NN_FC_MSG_ROWS)]];
constant bool msg_rows = is_function_constant_defined(fc_msg_rows) && fc_msg_rows;

/* 8 NVFP4 weights (one code word) dotted with 8 inputs; the word's 16-element block scale is sc */
static inline float msgq_dot8(uint w, float sc, float4 u0, float4 u1) {
    if (msgq_mutate) w = ((w >> 4) & 0x0f0f0f0fu) | ((w << 4) & 0xf0f0f0f0u);
    float4 lo, hi;
    q_e2m1x8(w, lo, hi);
    return sc * 0x1p14f * (dot(lo, u0) + dot(hi, u1));
}

/* msg_gate_down with NVFP4 Down: the norms, the bf16 input chunks and the split of K are as there;
 * each lane decodes one 4-byte code word per row per 8-element chunk. */
kernel void msg_gate_down_q(device const float4 *x [[buffer(NN_MSGQ_BUF_X)]],
                            device const float4 *m [[buffer(NN_MSGQ_BUF_M)]],
                            device const uchar *wc [[buffer(NN_MSGQ_BUF_W)]],
                            device const uchar *ws [[buffer(NN_MSGQ_BUF_S)]],
                            device float *z [[buffer(NN_MSGQ_BUF_Z)]],
                            constant nn_msgq_args &a [[buffer(NN_MSGQ_BUF_ARGS)]],
                            constant nn_msgr_args &ra [[buffer(NN_MSGQ_BUF_ROWS), function_constant(msg_rows)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            uint3 tid [[thread_position_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint g = tg.y, n4 = (uint)a.D / 4, ti = tid.x;
    device const float4 *xg = x + (g * (uint)a.x_stride + (msg_rows ? tg.z * (uint)ra.rs : 0)) / 4;
    device const float4 *mg = m + (msg_rows ? g * (uint)ra.gs + tg.z * (uint)ra.rs : g * (uint)a.D) / 4;
    if (msg_rows) z += tg.z * (uint)ra.zrs;

    threadgroup float2 part[NN_MSG_DOWN_TG / 32];
    const float2 nrm = msg_inv_rms<NN_MSG_DOWN_TG>(xg, mg, n4, a.D, a.eps, part, ti, sg, lane);
    const float ix = nrm.x, im = nrm.y;

    const uint K = 2 * (uint)a.D, kc = K / 8, hx = (uint)a.D / 8;
    const uint row0 = tg.x * NN_MSG_DOWN_ROWS_PER_TG;
    device const uint *codes = (device const uint *)(wc + (ulong)g * a.w_stride);
    device const uchar *scales = ws + (ulong)g * a.s_stride;
    float acc[NN_MSG_DOWN_ROWS_PER_TG] = {0};
    for (uint c = ti; c < kc; c += NN_MSG_DOWN_TG) {
        const bool first = c < hx;
        device const float4 *src = first ? xg : mg;
        const uint e = 2 * (first ? c : c - hx);
        const float inv = first ? ix : im;
        const float4 u0 = bf16_round(src[e] * inv), u1 = bf16_round(src[e + 1] * inv);
        for (int r = 0; r < NN_MSG_DOWN_ROWS_PER_TG; r++) {
            const ulong row = row0 + (uint)r;
            acc[r] += msgq_dot8(codes[row * (K / 8) + c], q_e4m3(scales[row * (K / 16) + c / 2]), u0, u1);
        }
    }
    threadgroup float red[NN_MSG_DOWN_ROWS_PER_TG][NN_MSG_DOWN_TG / 32];
    for (int r = 0; r < NN_MSG_DOWN_ROWS_PER_TG; r++) {
        const float v = simd_sum(acc[r]);
        if (lane == 0) red[r][sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti < NN_MSG_DOWN_ROWS_PER_TG) {
        float v = 0;
        for (uint s = 0; s < NN_MSG_DOWN_TG / 32; s++) v += red[ti][s];
        /* §5.2: the factor applies once per output row, then the bf16 rounding of down_proj (§6) */
        z[g * (uint)a.R + row0 + ti] = bf16_round(v * a.f[g]);
    }
}

/* msg_gate_out with NVFP4 F and Gn: the R / 8 lanes of a row each decode one code word (8 of the
 * row's R weights) and its block scale. */
kernel void msg_gate_out_q(device const float *x [[buffer(NN_MSGQ_BUF_X)]],
                           device const float *m [[buffer(NN_MSGQ_BUF_M)]],
                           device const uchar *fc [[buffer(NN_MSGQ_BUF_W)]],
                           device const uchar *fs [[buffer(NN_MSGQ_BUF_S)]],
                           device const uchar *gc [[buffer(NN_MSGQ_BUF_W2)]],
                           device const uchar *gs [[buffer(NN_MSGQ_BUF_S2)]],
                           device const float4 *z [[buffer(NN_MSGQ_BUF_Z)]],
                           device float *out [[buffer(NN_MSGQ_BUF_OUT)]],
                           constant nn_msgq_args &a [[buffer(NN_MSGQ_BUF_ARGS)]],
                           constant nn_msgr_args &ra [[buffer(NN_MSGQ_BUF_ROWS), function_constant(msg_rows)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint g = tg.y, R = (uint)a.R, L = R / 8, part = lane % L;
    const uint rows_per_sg = 32 / L, rows_per_pass = rows_per_sg * (NN_MSG_TG / 32);
    const uint rs = msg_rows ? tg.z * (uint)ra.rs : 0, gstride = msg_rows ? (uint)ra.gs : (uint)a.D;
    device const float *xg = x + g * (uint)a.x_stride + rs;
    device const float *mg = m + g * gstride + rs;
    device float *og = out + g * gstride + rs;
    if (msg_rows) z += tg.z * (uint)ra.zrs / 4;
    device const uint *fw = (device const uint *)(fc + (ulong)g * a.w_stride);
    device const uint *gw = (device const uint *)(gc + (ulong)g * a.w_stride);
    device const uchar *fsc = fs + (ulong)g * a.s_stride, *gsc = gs + (ulong)g * a.s_stride;
    const float4 z0 = z[g * R / 4 + 2 * part], z1 = z[g * R / 4 + 2 * part + 1];

    const uint end = (tg.x + 1) * NN_MSG_OUT_ROWS_PER_TG;
    for (uint row = tg.x * NN_MSG_OUT_ROWS_PER_TG + sg * rows_per_sg + lane / L; row < end; row += rows_per_pass) {
        const uint si = row * (R / 16) + part / 2;
        float fz = msgq_dot8(fw[row * L + part], q_e4m3(fsc[si]), z0, z1);
        float gz = msgq_dot8(gw[row * L + part], q_e4m3(gsc[si]), z0, z1);
        for (uint o = L / 2; o > 0; o >>= 1) {
            fz += simd_shuffle_xor(fz, (ushort)o);
            gz += simd_shuffle_xor(gz, (ushort)o);
        }
        if (part == 0) og[row] = (1.0f - precise::tanh(fz * a.f[g])) * xg[row] + precise::tanh(gz * a.f2[g]) * mg[row];
    }
}
