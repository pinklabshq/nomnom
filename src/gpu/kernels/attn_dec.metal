#include "gpu/kernels/common.h"

constant bool fc_attn_qk_mutate [[function_constant(NN_FC_ATTN_QK_MUTATE)]];
constant bool fc_attn_pv_mutate [[function_constant(NN_FC_ATTN_PV_MUTATE)]];
constant bool fc_attn_out_mutate [[function_constant(NN_FC_ATTN_OUT_MUTATE)]];
constant bool attn_qk_mutate = is_function_constant_defined(fc_attn_qk_mutate) && fc_attn_qk_mutate;
constant bool attn_pv_mutate = is_function_constant_defined(fc_attn_pv_mutate) && fc_attn_pv_mutate;
constant bool attn_out_mutate = is_function_constant_defined(fc_attn_out_mutate) && fc_attn_out_mutate;

constant constexpr uint AD_NSG = NN_ATTN_TG / 32;
constant constexpr uint AD_MAXG = NN_ATTN_MAX_GROUP;
constant constexpr uint AD_QK_U = 4;
/* max/sum-exp seed: fast math assumes no infinities; logits are bounded by the clip (§3.3 notes) */
constant constexpr float AD_LOW = -1.0e30f;

static inline int attn_first_key(constant nn_attn_args &a) {
    const int w = attn_qk_mutate && a.window ? a.window + 1 : a.window;
    return w && a.t >= w ? a.t - w + 1 : 0;
}

static inline ulong attn_row(constant nn_attn_args &a, uint g, int s) {
    return (ulong)g * (uint)a.rows + (uint)(a.window ? s % a.window : s);
}

/* Logits and softmax are two passes because the reference rounds the normalized probabilities to
 * bf16 before p . V (M:134-135), which needs the global max and sum; an online softmax cannot
 * reproduce that rounding. Threadgroup (chunk, g) reads each key row of kv head g once for all
 * H / G query heads. d / 16 lanes share a key (16 dims each), so a simdgroup reads 32 / (d / 16)
 * consecutive rows per step. */
kernel void attn_dec_qk(
    device const float4 *q [[buffer(NN_ATTN_BUF_Q)]],
    device const bfloat *kc [[buffer(NN_ATTN_BUF_K)]],
    device const float *lrel [[buffer(NN_ATTN_BUF_LREL)]],
    device ushort *logits [[buffer(NN_ATTN_BUF_LOGITS)]],
    device float2 *stats [[buffer(NN_ATTN_BUF_STATS)]],
    constant nn_attn_args &a [[buffer(NN_ATTN_BUF_ARGS)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint g = tg.y, d = (uint)a.d, qg = (uint)(a.H / a.G);
    const uint L = d / 16, part = lane % L, kps = 32 / L;
    const int s0 = attn_first_key(a), n = a.t - s0 + 1;
    const int i0 = (int)tg.x * a.chunk, i1 = min(i0 + a.chunk, n);

    float4 qv[AD_MAXG][4];
    for (uint h = 0; h < AD_MAXG; h++)
        for (uint j = 0; j < 4; j++) qv[h][j] = h < qg ? q[((g * qg + h) * d + (j / 2) * (d / 2) + part * 8) / 4 + j % 2] : 0.0f;

    float m[AD_MAXG], l[AD_MAXG];
    for (uint h = 0; h < AD_MAXG; h++) { m[h] = AD_LOW; l[h] = 0; }

    /* AD_QK_U rows per lane in flight; lane part == h % L owns query head h's logit and stats */
    const int step = (int)(kps * AD_QK_U);
    for (int base = i0 + (int)sg * step; base < i1; base += (int)AD_NSG * step) {
        uint4 kr[AD_QK_U][2];
        for (uint u = 0; u < AD_QK_U; u++) {
            const int i = base + (int)(u * kps + lane / L);
            kr[u][0] = kr[u][1] = 0;
            if (i < i1) {
                device const uint4 *p = (device const uint4 *)(kc + attn_row(a, g, s0 + i) * d) + part;
                kr[u][0] = p[0];
                kr[u][1] = p[L];
            }
        }
        for (uint u = 0; u < AD_QK_U; u++) {
            const int i = base + (int)(u * kps + lane / L);
            float4 k0, k1, k2, k3;
            bf16x8(kr[u][0], k0, k1);
            bf16x8(kr[u][1], k2, k3);
            float acc[AD_MAXG];
            for (uint h = 0; h < AD_MAXG; h++) {
                acc[h] = dot(qv[h][0], k0) + dot(qv[h][1], k1) + dot(qv[h][2], k2) + dot(qv[h][3], k3);
                for (uint o = L / 2; o > 0; o >>= 1) acc[h] += simd_shuffle_xor(acc[h], (ushort)o);
            }
            if (i >= i1) continue;
            const int dist = a.t - (s0 + i);
            for (uint h = 0; h < AD_MAXG; h++) if (h < qg) {
                if (part != h % L) continue;
                const uint hq = g * qg + h;
                float lg = bf16_round(bf16_round(acc[h]) * a.scale);
                /* M:268-270: no bias (0, not masked) at distance >= X */
                if (dist < a.X) lg = bf16_round(lg + lrel[hq * (uint)a.X + (uint)dist]);
                logits[hq * (uint)n + (uint)i] = (ushort)(as_type<uint>(lg) >> 16);
                if (lg > m[h]) {
                    l[h] = l[h] * precise::exp(m[h] - lg) + 1.0f;
                    m[h] = lg;
                } else {
                    l[h] += precise::exp(lg - m[h]);
                }
            }
        }
    }

    threadgroup float2 red[AD_NSG][AD_MAXG];
    for (uint h = 0; h < AD_MAXG; h++) if (h < qg) {
        const float mx = simd_max(m[h]);
        const float ls = simd_sum(l[h] * precise::exp(m[h] - mx));
        if (lane == 0) red[sg][h] = float2(mx, ls);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < qg) {
        float mx = red[0][lane].x, ls = 0;
        for (uint s = 1; s < AD_NSG; s++) mx = max(mx, red[s][lane].x);
        for (uint s = 0; s < AD_NSG; s++) ls += red[s][lane].y * precise::exp(red[s][lane].x - mx);
        stats[tg.x * (uint)a.H + g * qg + lane] = float2(mx, ls);
    }
}

/* d / 8 lanes share a value row (8 dims each). Every threadgroup first merges all chunk stats and
 * the sink into the global max M and denominator Z, so p = bf16(exp(l - M) / Z) is exact here and
 * the partial sums need no rescaling when attn_dec_out adds them. */
kernel void attn_dec_pv(
    device const bfloat *vc [[buffer(NN_ATTN_BUF_V)]],
    device const float *sink [[buffer(NN_ATTN_BUF_SINK)]],
    device const ushort *logits [[buffer(NN_ATTN_BUF_LOGITS)]],
    device const float2 *stats [[buffer(NN_ATTN_BUF_STATS)]],
    device float4 *partial [[buffer(NN_ATTN_BUF_PART)]],
    constant nn_attn_args &a [[buffer(NN_ATTN_BUF_ARGS)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint g = tg.y, ti = tid.x, d = (uint)a.d, qg = (uint)(a.H / a.G), H = (uint)a.H;
    const int s0 = attn_first_key(a), n = a.t - s0 + 1;
    const int i0 = (int)tg.x * a.chunk, i1 = min(i0 + a.chunk, n);

    threadgroup float red[AD_NSG][AD_MAXG];
    float mx[AD_MAXG], M[AD_MAXG], Z[AD_MAXG];
    for (uint h = 0; h < AD_MAXG; h++) mx[h] = AD_LOW;
    for (uint j = ti; j < (uint)a.nsplit; j += NN_ATTN_TG)
        for (uint h = 0; h < AD_MAXG; h++) if (h < qg) mx[h] = max(mx[h], stats[j * H + g * qg + h].x);
    for (uint h = 0; h < AD_MAXG; h++) if (h < qg) {
        const float v = simd_max(mx[h]);
        if (lane == 0) red[sg][h] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 0; h < AD_MAXG; h++) if (h < qg) {
        M[h] = sink[g * qg + h];
        for (uint s = 0; s < AD_NSG; s++) M[h] = max(M[h], red[s][h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float zs[AD_MAXG];
    for (uint h = 0; h < AD_MAXG; h++) zs[h] = 0;
    for (uint j = ti; j < (uint)a.nsplit; j += NN_ATTN_TG)
        for (uint h = 0; h < AD_MAXG; h++) if (h < qg) {
            const float2 st = stats[j * H + g * qg + h];
            zs[h] += st.y * precise::exp(st.x - M[h]);
        }
    for (uint h = 0; h < AD_MAXG; h++) if (h < qg) {
        const float v = simd_sum(zs[h]);
        if (lane == 0) red[sg][h] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 0; h < AD_MAXG; h++) if (h < qg) {
        Z[h] = attn_pv_mutate ? 0.0f : precise::exp(sink[g * qg + h] - M[h]);
        for (uint s = 0; s < AD_NSG; s++) Z[h] += red[s][h];
    }

    /* Each lane turns one logit per head into p for 32 keys at a time; the d / 8 lanes of a value
     * row then take it by shuffle, so the exp and divide run once per (key, head), not per lane. */
    const uint L = d / 8, part = lane % L, kps = 32 / L;
    float4 acc[AD_MAXG][2];
    for (uint h = 0; h < AD_MAXG; h++) acc[h][0] = acc[h][1] = 0;
    for (int base = i0 + (int)sg * 32; base < i1; base += (int)AD_NSG * 32) {
        const int ik = base + (int)lane;
        float pk[AD_MAXG];
        for (uint h = 0; h < AD_MAXG; h++) if (h < qg) {
            pk[h] = 0;
            if (ik < i1) {
                const float lg = as_type<float>((uint)logits[(g * qg + h) * (uint)n + (uint)ik] << 16);
                pk[h] = bf16_round(precise::divide(precise::exp(lg - M[h]), Z[h]));
            }
        }
        for (uint j = 0; j < 32; j += kps) {
            const uint src = j + lane / L;
            const int i = base + (int)src;
            float4 v0 = 0, v1 = 0;
            if (i < i1) bf16x8(((device const uint4 *)(vc + attn_row(a, g, s0 + i) * d))[part], v0, v1);
            for (uint h = 0; h < AD_MAXG; h++) if (h < qg) {
                const float p = simd_shuffle(pk[h], (ushort)src);
                acc[h][0] += p * v0;
                acc[h][1] += p * v1;
            }
        }
    }
    for (uint h = 0; h < AD_MAXG; h++) if (h < qg)
        for (uint o = L; o < 32; o <<= 1) {
            acc[h][0] += simd_shuffle_xor(acc[h][0], (ushort)o);
            acc[h][1] += simd_shuffle_xor(acc[h][1], (ushort)o);
        }

    threadgroup float4 sum[AD_NSG][AD_MAXG][256 / 4];
    if (lane < L)
        for (uint h = 0; h < AD_MAXG; h++) if (h < qg) {
            sum[sg][h][2 * part] = acc[h][0];
            sum[sg][h][2 * part + 1] = acc[h][1];
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = ti; e < qg * d / 4; e += NN_ATTN_TG) {
        const uint h = e / (d / 4), c = e % (d / 4);
        float4 v = 0;
        for (uint s = 0; s < AD_NSG; s++) v += sum[s][h][c];
        partial[((tg.x * H + g * qg + h) * d) / 4 + c] = v;
    }
}

kernel void attn_dec_out(
    device const float *partial [[buffer(NN_ATTN_BUF_PART)]],
    device const float *gate [[buffer(NN_ATTN_BUF_GATE)]],
    device float *out [[buffer(NN_ATTN_BUF_OUT)]],
    constant nn_attn_args &a [[buffer(NN_ATTN_BUF_ARGS)]],
    uint h [[threadgroup_position_in_grid]],
    uint ti [[thread_position_in_threadgroup]]) {
    const uint d = (uint)a.d, e = h * d + ti, stride = (uint)a.H * d;
    float o = 0;
    for (uint j = 0; j < (uint)a.nsplit; j++) o += partial[j * stride + e];
    /* M:541-542: bf16 attention output times an f32 sigmoid gate, rounded to bf16 */
    const float gt = attn_out_mutate ? -gate[e] : gate[e];
    out[e] = bf16_round(bf16_round(o) * precise::divide(1.0f, 1.0f + precise::exp(-gt)));
}
