#include "gpu/kernels/msg.h"
#include "gpu/kernels/rows.h"

/* msg_gate_down over rows_n rows. The norms keep msg_gate_down's thread order row by row; the K loop
 * then loads each slice of Down once and applies it to every row. */
kernel void msg_gate_down_rows(device const float4 *x [[buffer(NN_MSG_BUF_X)]],
                               device const float4 *m [[buffer(NN_MSG_BUF_M)]],
                               device const bfloat *down [[buffer(NN_MSG_BUF_DOWN)]],
                               device float *z [[buffer(NN_MSG_BUF_Z)]],
                               constant nn_msg_args &a [[buffer(NN_MSG_BUF_ARGS)]],
                               constant nn_msgr_args &ra [[buffer(NN_MSG_BUF_ROWS)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint2 tid [[thread_position_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint g = tg.y, n4 = (uint)a.D / 4, ti = tid.x;
    threadgroup float2 part[NN_MSG_DOWN_TG / 32];
    threadgroup float2 nrms[NN_ROWS_MAX];
    for (int r = 0; r < rows_n; r++) {
        const uint ro = (uint)r;
        device const float4 *xg = x + (g * (uint)a.x_stride + ro * (uint)ra.rs) / 4;
        device const float4 *mg = m + (g * (uint)ra.gs + ro * (uint)ra.rs) / 4;
        const float2 nrm = msg_inv_rms<NN_MSG_DOWN_TG>(xg, mg, n4, a.D, a.eps, part, ti, sg, lane);
        if (ti == 0) nrms[r] = nrm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint kv = (uint)a.D / 4, hx = (uint)a.D / 8;
    const uint row0 = tg.x * NN_MSG_DOWN_ROWS_PER_TG;
    device const uint4 *w = (device const uint4 *)(down + (ulong)g * (uint)a.down_stride) + (ulong)row0 * kv;
    float acc[NN_MSG_DOWN_ROWS_PER_TG][NN_ROWS_MAX];
    for (int rr = 0; rr < NN_MSG_DOWN_ROWS_PER_TG; rr++)
        for (int r = 0; r < rows_n; r++) acc[rr][r] = 0;
    for (uint c = ti; c < kv; c += NN_MSG_DOWN_TG) {
        float4 w0[NN_MSG_DOWN_ROWS_PER_TG], w1[NN_MSG_DOWN_ROWS_PER_TG];
        for (int rr = 0; rr < NN_MSG_DOWN_ROWS_PER_TG; rr++) bf16x8(w[rr * kv + c], w0[rr], w1[rr]);
        const bool first = c < hx;
        const uint e = 2 * (first ? c : c - hx);
        for (int r = 0; r < rows_n; r++) {
            const uint ro = (uint)r;
            const float2 nrm = nrms[r];
            device const float4 *xg = x + (g * (uint)a.x_stride + ro * (uint)ra.rs) / 4;
            device const float4 *mg = m + (g * (uint)ra.gs + ro * (uint)ra.rs) / 4;
            device const float4 *src = first ? (rows_mutate ? mg : xg) : (rows_mutate ? xg : mg);
            const float inv = first ? (rows_mutate ? nrm.y : nrm.x) : (rows_mutate ? nrm.x : nrm.y);
            const float4 u0 = bf16_round(src[e] * inv), u1 = bf16_round(src[e + 1] * inv);
            for (int rr = 0; rr < NN_MSG_DOWN_ROWS_PER_TG; rr++) acc[rr][r] += dot(w0[rr], u0) + dot(w1[rr], u1);
        }
    }
    threadgroup float red[NN_MSG_DOWN_ROWS_PER_TG][NN_ROWS_MAX][NN_MSG_DOWN_TG / 32];
    for (int rr = 0; rr < NN_MSG_DOWN_ROWS_PER_TG; rr++)
        for (int r = 0; r < rows_n; r++) {
            const float v = simd_sum(acc[rr][r]);
            if (lane == 0) red[rr][r][sg] = v;
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti < (uint)(NN_MSG_DOWN_ROWS_PER_TG * rows_n)) {
        const uint rr = ti / (uint)rows_n, r = ti % (uint)rows_n;
        float v = 0;
        for (uint s = 0; s < NN_MSG_DOWN_TG / 32; s++) v += red[rr][r][s];
        z[r * (uint)ra.zrs + g * (uint)a.R + row0 + rr] = bf16_round(v);
    }
}

/* msg_gate_out over rows_n rows: each output row's slices of F and Gn are loaded once, then dotted
 * with every row's z in msg_gate_out's lane and reduction order. */
kernel void msg_gate_out_rows(device const float *x [[buffer(NN_MSG_BUF_X)]],
                              device const float *m [[buffer(NN_MSG_BUF_M)]],
                              device const bfloat *f [[buffer(NN_MSG_BUF_F)]],
                              device const bfloat *gn [[buffer(NN_MSG_BUF_GN)]],
                              device const float4 *z [[buffer(NN_MSG_BUF_Z)]],
                              device float *out [[buffer(NN_MSG_BUF_OUT)]],
                              constant nn_msg_args &a [[buffer(NN_MSG_BUF_ARGS)]],
                              constant nn_msgr_args &ra [[buffer(NN_MSG_BUF_ROWS)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint g = tg.y, R = (uint)a.R, L = R / 8, part = lane % L;
    const uint rows_per_sg = 32 / L, rows_per_pass = rows_per_sg * (NN_MSG_TG / 32);
    device const uint4 *fg = (device const uint4 *)(f + (ulong)g * (uint)a.fg_stride);
    device const uint4 *gg = (device const uint4 *)(gn + (ulong)g * (uint)a.fg_stride);
    if (rows_mutate) {
        device const uint4 *t = fg;
        fg = gg;
        gg = t;
    }

    const uint end = (tg.x + 1) * NN_MSG_OUT_ROWS_PER_TG;
    for (uint row = tg.x * NN_MSG_OUT_ROWS_PER_TG + sg * rows_per_sg + lane / L; row < end; row += rows_per_pass) {
        float4 a0, a1, b0, b1;
        bf16x8(fg[row * L + part], a0, a1);
        bf16x8(gg[row * L + part], b0, b1);
        for (int r = 0; r < rows_n; r++) {
            const uint ro = (uint)r;
            const uint zb = (ro * (uint)ra.zrs + g * R) / 4 + 2 * part;
            const float4 z0 = z[zb], z1 = z[zb + 1];
            float fz = dot(a0, z0) + dot(a1, z1), gz = dot(b0, z0) + dot(b1, z1);
            for (uint o = L / 2; o > 0; o >>= 1) {
                fz += simd_shuffle_xor(fz, (ushort)o);
                gz += simd_shuffle_xor(gz, (ushort)o);
            }
            if (part == 0) {
                const uint at = g * (uint)ra.gs + ro * (uint)ra.rs + row;
                const uint xat = g * (uint)a.x_stride + ro * (uint)ra.rs + row;
                out[at] = (1.0f - precise::tanh(fz)) * x[xat] + precise::tanh(gz) * m[at];
            }
        }
    }
}
