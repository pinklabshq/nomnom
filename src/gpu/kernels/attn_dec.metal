#include "gpu/kernels/common.h"

constant bool fc_attn_qk_mutate [[function_constant(NN_FC_ATTN_QK_MUTATE)]];
constant bool fc_attn_pv_mutate [[function_constant(NN_FC_ATTN_PV_MUTATE)]];
constant bool fc_attn_out_mutate [[function_constant(NN_FC_ATTN_OUT_MUTATE)]];
constant bool attn_qk_mutate = is_function_constant_defined(fc_attn_qk_mutate) && fc_attn_qk_mutate;
constant bool attn_pv_mutate = is_function_constant_defined(fc_attn_pv_mutate) && fc_attn_pv_mutate;
constant bool attn_out_mutate = is_function_constant_defined(fc_attn_out_mutate) && fc_attn_out_mutate;

constant constexpr uint AD_NSG = NN_ATTN_TG / 32;
constant constexpr uint AD_G = NN_ATTN_GROUP;
constant constexpr uint AD_U = 4; /* cache rows per lane in flight */
/* max/sum-exp seed: fast math assumes no infinities; logits are bounded by the clip (§3.3 notes) */
constant constexpr float AD_LOW = -1.0e30f;

static inline int attn_first_key(constant nn_attn_args &a) {
    const int w = attn_qk_mutate && a.window ? a.window + 1 : a.window;
    return w && a.t >= w ? a.t - w + 1 : 0;
}

/* cache row of position s in kv head g, in uint4 (8 x bf16) units */
static inline device const uint4 *attn_row(device const bfloat *c, constant nn_attn_args &a, uint g, int s) {
    return (device const uint4 *)(c + ((ulong)g * (uint)a.rows + (uint)(a.window ? s % a.window : s)) * (uint)a.d);
}

/* Logits and softmax are two passes because the reference rounds the normalized probabilities to
 * bf16 before p . V (M:134-135), which needs the global max and sum; an online softmax cannot
 * reproduce that rounding. Threadgroup (chunk, g) reads each key row of kv head g once for its
 * NN_ATTN_GROUP query heads. d / 8 lanes share a row (8 dims each), so one simdgroup load covers
 * 32 / (d / 8) consecutive rows. */
kernel void attn_dec_qk(device const float4 *q [[buffer(NN_ATTN_BUF_Q)]],
                        device const bfloat *kc [[buffer(NN_ATTN_BUF_K)]],
                        device const float *lrel [[buffer(NN_ATTN_BUF_LREL)]],
                        device ushort *logits [[buffer(NN_ATTN_BUF_LOGITS)]],
                        device float2 *stats [[buffer(NN_ATTN_BUF_STATS)]],
                        constant nn_attn_args &a [[buffer(NN_ATTN_BUF_ARGS)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint g = tg.y, d = (uint)a.d, L = d / 8, part = lane % L, kps = 32 / L;
    const int s0 = attn_first_key(a), n = a.t - s0 + 1;
    const int i0 = (int)tg.x * a.chunk, i1 = min(i0 + a.chunk, n);

    float4 q0[AD_G], q1[AD_G];
    for (uint h = 0; h < AD_G; h++) {
        q0[h] = q[((g * AD_G + h) * d + 8 * part) / 4];
        q1[h] = q[((g * AD_G + h) * d + 8 * part) / 4 + 1];
    }

    /* After the reduction every lane of a row holds all heads' dots; lane part < NN_ATTN_GROUP
     * keeps head part's logit and running (max, sum exp). Bias loads issue with the key loads. */
    const bool owner = part < AD_G;
    const uint hq = g * AD_G + min(part, AD_G - 1);
    float m = AD_LOW, l = 0;
    const int step = (int)(kps * AD_U);
    for (int base = i0 + (int)sg * step; base < i1; base += (int)AD_NSG * step) {
        uint4 kr[AD_U];
        float bias[AD_U];
        for (uint u = 0; u < AD_U; u++) {
            const int i = base + (int)(u * kps + lane / L), dist = a.t - (s0 + i);
            kr[u] = i < i1 ? attn_row(kc, a, g, s0 + i)[part] : uint4(0);
            /* M:268-270: no bias (0, not masked) at distance >= X */
            bias[u] = owner && i < i1 && dist < a.X ? lrel[hq * (uint)a.X + (uint)dist] : 0.0f;
        }
        for (uint u = 0; u < AD_U; u++) {
            const int i = base + (int)(u * kps + lane / L);
            float4 k0, k1;
            bf16x8(kr[u], k0, k1);
            float acc[AD_G];
            for (uint h = 0; h < AD_G; h++) {
                acc[h] = dot(q0[h], k0) + dot(q1[h], k1);
                for (uint o = L / 2; o > 0; o >>= 1) acc[h] += simd_shuffle_xor(acc[h], (ushort)o);
            }
            if (!owner || i >= i1) continue;
            float lg = acc[AD_G - 1];
            for (uint h = 0; h + 1 < AD_G; h++) lg = part == h ? acc[h] : lg;
            lg = bf16_round(bf16_round(bf16_round(lg) * a.scale) + bias[u]);
            logits[hq * (uint)n + (uint)i] = (ushort)(as_type<uint>(lg) >> 16);
            if (lg > m) {
                l = l * precise::exp(m - lg) + 1.0f;
                m = lg;
            } else {
                l += precise::exp(lg - m);
            }
        }
    }

    threadgroup float2 red[AD_NSG][AD_G];
    for (uint h = 0; h < AD_G; h++) {
        const float mx = simd_max(part == h ? m : AD_LOW);
        const float ls = simd_sum(part == h ? l * precise::exp(m - mx) : 0.0f);
        if (lane == 0) red[sg][h] = float2(mx, ls);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < AD_G) {
        float mx = red[0][lane].x, ls = 0;
        for (uint s = 1; s < AD_NSG; s++) mx = max(mx, red[s][lane].x);
        for (uint s = 0; s < AD_NSG; s++) ls += red[s][lane].y * precise::exp(red[s][lane].x - mx);
        stats[tg.x * (uint)a.H + g * AD_G + lane] = float2(mx, ls);
    }
}

/* Every threadgroup first merges all chunk stats and the sink into the global max M and
 * denominator Z, so p = bf16(exp(l - M) / Z) is final here and the partial sums need no rescaling
 * when attn_dec_out adds them. Each lane turns one logit per head into p for 32 keys at a time;
 * the d / 8 lanes of a value row take it by shuffle, so exp and divide run once per (key, head). */
kernel void attn_dec_pv(device const bfloat *vc [[buffer(NN_ATTN_BUF_V)]],
                        device const float *sink [[buffer(NN_ATTN_BUF_SINK)]],
                        device const ushort *logits [[buffer(NN_ATTN_BUF_LOGITS)]],
                        device const float2 *stats [[buffer(NN_ATTN_BUF_STATS)]],
                        device float4 *partial [[buffer(NN_ATTN_BUF_PART)]],
                        constant nn_attn_args &a [[buffer(NN_ATTN_BUF_ARGS)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint2 tid [[thread_position_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint g = tg.y, ti = tid.x, d = (uint)a.d, H = (uint)a.H, L = d / 8, part = lane % L, kps = 32 / L;
    const int s0 = attn_first_key(a), n = a.t - s0 + 1;
    const int i0 = (int)tg.x * a.chunk, i1 = min(i0 + a.chunk, n);

    threadgroup float red[AD_NSG][AD_G];
    float M[AD_G], Z[AD_G], v[AD_G];
    for (uint h = 0; h < AD_G; h++) v[h] = AD_LOW;
    for (uint j = ti; j < (uint)a.nsplit; j += NN_ATTN_TG)
        for (uint h = 0; h < AD_G; h++) v[h] = max(v[h], stats[j * H + g * AD_G + h].x);
    for (uint h = 0; h < AD_G; h++) {
        v[h] = simd_max(v[h]);
        if (lane == 0) red[sg][h] = v[h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 0; h < AD_G; h++) {
        M[h] = sink[g * AD_G + h];
        for (uint s = 0; s < AD_NSG; s++) M[h] = max(M[h], red[s][h]);
        v[h] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = ti; j < (uint)a.nsplit; j += NN_ATTN_TG)
        for (uint h = 0; h < AD_G; h++) {
            const float2 st = stats[j * H + g * AD_G + h];
            v[h] += st.y * precise::exp(st.x - M[h]);
        }
    for (uint h = 0; h < AD_G; h++) {
        v[h] = simd_sum(v[h]);
        if (lane == 0) red[sg][h] = v[h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 0; h < AD_G; h++) {
        Z[h] = attn_pv_mutate ? 0.0f : precise::exp(sink[g * AD_G + h] - M[h]);
        for (uint s = 0; s < AD_NSG; s++) Z[h] += red[s][h];
    }

    float4 acc0[AD_G], acc1[AD_G];
    for (uint h = 0; h < AD_G; h++) acc0[h] = acc1[h] = 0;
    for (int base = i0 + (int)sg * 32; base < i1; base += (int)AD_NSG * 32) {
        const int ik = base + (int)lane;
        float pk[AD_G];
        for (uint h = 0; h < AD_G; h++) {
            pk[h] = 0;
            if (ik < i1) {
                const float lg = as_type<float>((uint)logits[(g * AD_G + h) * (uint)n + (uint)ik] << 16);
                pk[h] = bf16_round(precise::divide(precise::exp(lg - M[h]), Z[h]));
            }
        }
        for (uint j0 = 0; j0 < 32; j0 += kps * AD_U) {
            uint4 vr[AD_U];
            for (uint u = 0; u < AD_U; u++) {
                const int i = base + (int)(j0 + u * kps + lane / L);
                vr[u] = i < i1 ? attn_row(vc, a, g, s0 + i)[part] : uint4(0);
            }
            for (uint u = 0; u < AD_U; u++) {
                float4 v0, v1;
                bf16x8(vr[u], v0, v1);
                const ushort src = (ushort)(j0 + u * kps + lane / L);
                for (uint h = 0; h < AD_G; h++) {
                    const float p = simd_shuffle(pk[h], src);
                    acc0[h] += p * v0;
                    acc1[h] += p * v1;
                }
            }
        }
    }
    for (uint h = 0; h < AD_G; h++)
        for (uint o = L; o < 32; o <<= 1) {
            acc0[h] += simd_shuffle_xor(acc0[h], (ushort)o);
            acc1[h] += simd_shuffle_xor(acc1[h], (ushort)o);
        }

    threadgroup float4 sum[AD_NSG][AD_G][256 / 4];
    if (lane < L)
        for (uint h = 0; h < AD_G; h++) {
            sum[sg][h][2 * part] = acc0[h];
            sum[sg][h][2 * part + 1] = acc1[h];
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = ti; e < AD_G * d / 4; e += NN_ATTN_TG) {
        const uint h = e / (d / 4), c = e % (d / 4);
        float4 s = 0;
        for (uint k = 0; k < AD_NSG; k++) s += sum[k][h][c];
        partial[((tg.x * H + g * AD_G + h) * d) / 4 + c] = s;
    }
}

kernel void attn_dec_out(device const float *partial [[buffer(NN_ATTN_BUF_PART)]],
                         device const float *gate [[buffer(NN_ATTN_BUF_GATE)]],
                         device float *out [[buffer(NN_ATTN_BUF_OUT)]],
                         constant nn_attn_args &a [[buffer(NN_ATTN_BUF_ARGS)]],
                         uint h [[threadgroup_position_in_grid]],
                         uint ti [[thread_position_in_threadgroup]]) {
    const uint d = (uint)a.d, e = h * d + ti, stride = (uint)a.H * d, ns = (uint)a.nsplit;
    float4 o4 = 0;
    uint j = 0;
    for (; j + 4 <= ns; j += 4)
        o4 += float4(partial[j * stride + e], partial[(j + 1) * stride + e], partial[(j + 2) * stride + e],
                     partial[(j + 3) * stride + e]);
    float o = o4.x + o4.y + o4.z + o4.w;
    for (; j < ns; j++) o += partial[j * stride + e];
    /* M:541-542: bf16 attention output times an f32 sigmoid gate, rounded to bf16 */
    const float gt = attn_out_mutate ? -gate[e] : gate[e];
    out[e] = bf16_round(bf16_round(o) * precise::divide(1.0f, 1.0f + precise::exp(-gt)));
}
