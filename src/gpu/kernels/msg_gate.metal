#include "gpu/kernels/common.h"

constant bool fc_msg_down_mutate [[function_constant(NN_FC_MSG_DOWN_MUTATE)]];
constant bool fc_msg_out_mutate [[function_constant(NN_FC_MSG_OUT_MUTATE)]];
constant bool msg_down_mutate = is_function_constant_defined(fc_msg_down_mutate) && fc_msg_down_mutate;
constant bool msg_out_mutate = is_function_constant_defined(fc_msg_out_mutate) && fc_msg_out_mutate;

constant constexpr int msg_down_rps = NN_MSG_DOWN_ROWS_PER_TG / (NN_MSG_TG / 32);

/* Every threadgroup recomputes both norms (2 * D reads, cached) so the R rows of Down can
 * spread over R / NN_MSG_DOWN_ROWS_PER_TG threadgroups. docs/inkling2.md §6: down_proj takes
 * bf16 input, accumulates in f32 and returns bf16, which the gate then upcasts. */
kernel void msg_gate_down(device const float4 *x [[buffer(NN_MSG_BUF_X)]],
                          device const float4 *m [[buffer(NN_MSG_BUF_M)]],
                          device const bfloat *down [[buffer(NN_MSG_BUF_DOWN)]],
                          device float *z [[buffer(NN_MSG_BUF_Z)]],
                          constant nn_msg_args &a [[buffer(NN_MSG_BUF_ARGS)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint2 tid [[thread_position_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint g = tg.y, n4 = (uint)a.D / 4, ti = tid.x;
    device const float4 *xg = x + g * (uint)a.x_stride / 4;
    device const float4 *mg = m + g * n4;

    float sx = 0, sm = 0;
    for (uint i = ti; i < n4; i += NN_MSG_TG) {
        const float4 u = xg[i], v = mg[i];
        sx += dot(u, u);
        sm += dot(v, v);
    }
    threadgroup float2 part[NN_MSG_TG / 32];
    sx = simd_sum(sx);
    sm = simd_sum(sm);
    if (lane == 0) part[sg] = float2(sx, sm);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 ss = 0;
    for (uint s = 0; s < NN_MSG_TG / 32; s++) ss += part[s];
    const float ix = rsqrt(ss.x / (float)a.D + a.eps), im = rsqrt(ss.y / (float)a.D + a.eps);

    /* input chunk c covers elements 8c..8c+7 of [rms(x); rms(m)]; D % 8 == 0 keeps a chunk on one side */
    device const float4 *lo = msg_down_mutate ? mg : xg, *hi = msg_down_mutate ? xg : mg;
    const float il = msg_down_mutate ? im : ix, ih = msg_down_mutate ? ix : im;
    const uint kv = (uint)a.D / 4, hx = (uint)a.D / 8;
    const uint row0 = tg.x * NN_MSG_DOWN_ROWS_PER_TG + sg * msg_down_rps;
    device const uint4 *w = (device const uint4 *)(down + (ulong)g * (uint)a.down_stride) + (ulong)row0 * kv;
    float acc[msg_down_rps];
    for (int r = 0; r < msg_down_rps; r++) acc[r] = 0;
    for (uint c = lane; c < kv; c += 32) {
        const bool first = c < hx;
        device const float4 *src = first ? lo : hi;
        const uint e = 2 * (first ? c : c - hx);
        const float inv = first ? il : ih;
        const float4 u0 = bf16_round(src[e] * inv), u1 = bf16_round(src[e + 1] * inv);
        for (int r = 0; r < msg_down_rps; r++) {
            float4 w0, w1;
            bf16x8(w[r * kv + c], w0, w1);
            acc[r] += dot(w0, u0) + dot(w1, u1);
        }
    }
    for (int r = 0; r < msg_down_rps; r++) {
        const float v = simd_sum(acc[r]);
        if (lane == (uint)r) z[g * (uint)a.R + row0 + r] = bf16_round(v);
    }
}

/* L = R / 8 lanes share one output row: each holds 8 of the R z values and the matching 16-byte
 * slices of the F and Gn rows, so a simdgroup reads 32 / L whole rows per step, coalesced. */
kernel void msg_gate_out(device const float *x [[buffer(NN_MSG_BUF_X)]],
                         device const float *m [[buffer(NN_MSG_BUF_M)]],
                         device const bfloat *f [[buffer(NN_MSG_BUF_F)]],
                         device const bfloat *gn [[buffer(NN_MSG_BUF_GN)]],
                         device const float4 *z [[buffer(NN_MSG_BUF_Z)]],
                         device float *out [[buffer(NN_MSG_BUF_OUT)]],
                         constant nn_msg_args &a [[buffer(NN_MSG_BUF_ARGS)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint g = tg.y, L = (uint)a.R / 8, part = lane % L;
    const uint rows_per_sg = 32 / L, rows_per_pass = rows_per_sg * (NN_MSG_TG / 32);
    device const float *xg = x + g * (uint)a.x_stride;
    device const float *mg = m + g * (uint)a.D;
    device float *og = out + g * (uint)a.D;
    device const uint4 *fg = (device const uint4 *)(f + (ulong)g * (uint)a.fg_stride);
    device const uint4 *gg = (device const uint4 *)(gn + (ulong)g * (uint)a.fg_stride);
    if (msg_out_mutate) {
        device const uint4 *t = fg;
        fg = gg;
        gg = t;
    }
    const float4 z0 = z[g * (uint)a.R / 4 + 2 * part], z1 = z[g * (uint)a.R / 4 + 2 * part + 1];

    const uint end = (tg.x + 1) * NN_MSG_OUT_ROWS_PER_TG;
    for (uint row = tg.x * NN_MSG_OUT_ROWS_PER_TG + sg * rows_per_sg + lane / L; row < end; row += rows_per_pass) {
        float4 a0, a1, b0, b1;
        bf16x8(fg[row * L + part], a0, a1);
        bf16x8(gg[row * L + part], b0, b1);
        float fz = dot(a0, z0) + dot(a1, z1), gz = dot(b0, z0) + dot(b1, z1);
        for (uint o = L / 2; o > 0; o >>= 1) {
            fz += simd_shuffle_xor(fz, (ushort)o);
            gz += simd_shuffle_xor(gz, (ushort)o);
        }
        if (part == 0) og[row] = (1.0f - precise::tanh(fz)) * xg[row] + precise::tanh(gz) * mg[row];
    }
}
