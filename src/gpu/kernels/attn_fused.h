/* The attention phases of attn_fused after q, r and the new K and V rows are ready, shared with
 * attn_rows so both give the same bits (docs/inkling2.md §3.3 A5-A8). */
#ifndef NN_KERNELS_ATTN_FUSED_H
#define NN_KERNELS_ATTN_FUSED_H

#include "gpu/kernels/attn.h"

constant constexpr uint af_nsg = NN_AF_TG / 32;
constant constexpr uint af_g = NN_ATTN_GROUP;
constant constexpr uint af_u = 4; /* cache rows per lane in flight */
constant constexpr uint af_maxd = 256;

/* the threadgroup max (sum) of each head's value; one barrier, red is not reused */
static inline void af_reduce3(thread float *v, bool is_max, threadgroup float (*red)[af_g], uint sg, uint lane) {
    for (uint h = 0; h < af_g; h++) {
        const float r = is_max ? simd_max(v[h]) : simd_sum(v[h]);
        if (lane == 0) red[sg][h] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 0; h < af_g; h++) {
        float r = red[0][h];
        for (uint i = 1; i < af_nsg; i++) r = is_max ? max(r, red[i][h]) : r + red[i][h];
        v[h] = r;
    }
}

/* Keys s0 .. t (n of them) of kv head g, against its NN_ATTN_GROUP query heads in qv (rounded) with
 * relative states rr: the bias, the logits, the two-pass softmax with the sink and p . V, then the
 * gated output of head g * NN_ATTN_GROUP + h, element e, to out[e] with gate[e]. kload(i, part) and
 * vload(i, part) return 8 dims (part) of key or value i. The caller ends with a barrier after writing
 * qv and rr. */
template <typename KL, typename VL>
static inline void af_attend(KL kload,
                             VL vload,
                             threadgroup float (*P)[NN_AF_MAX_KEYS],
                             threadgroup float (*qv)[af_maxd],
                             threadgroup float (*rr)[32],
                             threadgroup float (*red)[af_nsg][af_g],
                             threadgroup float4 *opart,
                             device const bfloat *proj,
                             int X,
                             float scale,
                             device const float *sinks,
                             device const float *gate,
                             device float *out,
                             bool drop_sink,
                             int t,
                             int s0,
                             int n,
                             uint g,
                             uint ti,
                             uint sg,
                             uint lane) {
    const uint d = (uint)attn_head_d, R = (uint)attn_rel_r;

    /* A5 bias per key, the qr_post table entry: bf16(r_h . proj[:, t - s]); 0 at distance >= X */
    for (int i = (int)ti; i < n; i += NN_AF_TG) {
        const int dist = t - (s0 + i);
        for (uint h = 0; h < af_g; h++) {
            float acc = 0;
            if (dist < X)
                for (uint j = 0; j < R; j++) acc += rr[h][j] * float(proj[j * (uint)X + (uint)dist]);
            P[h][i] = dist < X ? bf16_round(acc) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* A7 logits, attn_dec_qk's rounding: d / 8 lanes share a key row, lane part < NN_ATTN_GROUP
     * keeps head part's logit */
    {
        const uint L = d / 8, part = lane % L, kps = 32 / L;
        float4 q0[af_g], q1[af_g];
        for (uint h = 0; h < af_g; h++) {
            q0[h] = float4(qv[h][8 * part], qv[h][8 * part + 1], qv[h][8 * part + 2], qv[h][8 * part + 3]);
            q1[h] = float4(qv[h][8 * part + 4], qv[h][8 * part + 5], qv[h][8 * part + 6], qv[h][8 * part + 7]);
        }
        const int step = (int)(kps * af_u);
        for (int base = (int)sg * step; base < n; base += (int)af_nsg * step) {
            uint4 kr[af_u];
            for (uint u = 0; u < af_u; u++) {
                const int i = base + (int)(u * kps + lane / L);
                kr[u] = i < n ? kload(i, part) : uint4(0);
            }
            for (uint u = 0; u < af_u; u++) {
                const int i = base + (int)(u * kps + lane / L);
                float4 k0, k1;
                bf16x8(kr[u], k0, k1);
                float acc[af_g];
                for (uint h = 0; h < af_g; h++) {
                    acc[h] = dot(q0[h], k0) + dot(q1[h], k1);
                    for (uint o = L / 2; o > 0; o >>= 1) acc[h] += simd_shuffle_xor(acc[h], (ushort)o);
                }
                if (part >= af_g || i >= n) continue;
                float lg = acc[af_g - 1];
                for (uint h = 0; h + 1 < af_g; h++) lg = part == h ? acc[h] : lg;
                P[part][i] = bf16_round(bf16_round(bf16_round(lg) * scale) + P[part][i]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* A7 softmax over [l, sink]: p = bf16(exp(l - M) / Z); P holds exp(l - M) in between */
    float M[af_g], Z[af_g], sink[af_g];
    for (uint h = 0; h < af_g; h++) {
        sink[h] = sinks[h];
        M[h] = attn_low;
        for (int i = (int)ti; i < n; i += NN_AF_TG) M[h] = max(M[h], P[h][i]);
    }
    af_reduce3(M, true, red[0], sg, lane);
    for (uint h = 0; h < af_g; h++) {
        M[h] = max(M[h], sink[h]);
        Z[h] = 0;
        for (int i = (int)ti; i < n; i += NN_AF_TG) Z[h] += P[h][i] = precise::exp(P[h][i] - M[h]);
    }
    af_reduce3(Z, false, red[1], sg, lane);
    for (uint h = 0; h < af_g; h++) {
        Z[h] += drop_sink ? 0.0f : precise::exp(sink[h] - M[h]);
        for (int i = (int)ti; i < n; i += NN_AF_TG) P[h][i] = bf16_round(precise::divide(P[h][i], Z[h]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* A7 p . V: simdgroup sg owns 8-dim slices sg, sg + NSG, ... and, when there are fewer slices
     * than simdgroups, every nsub-th key; lane l takes keys l, l + 32 nsub, ... */
    const uint nslice = d / 8, nsub = nslice < af_nsg ? af_nsg / nslice : 1, sub = sg / nslice;
    for (uint sl = sg % nslice; sl < nslice; sl += af_nsg) {
        float4 o0[af_g], o1[af_g];
        for (uint h = 0; h < af_g; h++) o0[h] = o1[h] = 0;
        for (int i = (int)(sub * 32 + lane); i < n; i += (int)(32 * nsub)) {
            float4 v0, v1;
            bf16x8(vload(i, sl), v0, v1);
            for (uint h = 0; h < af_g; h++) {
                o0[h] += P[h][i] * v0;
                o1[h] += P[h][i] * v1;
            }
        }
        for (uint h = 0; h < af_g; h++) {
            o0[h] = simd_sum(o0[h]);
            o1[h] = simd_sum(o1[h]);
        }
        if (nsub > 1) {
            if (lane == 0)
                for (uint h = 0; h < af_g; h++) {
                    opart[(sg * af_g + h) * 2] = o0[h];
                    opart[(sg * af_g + h) * 2 + 1] = o1[h];
                }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sub) continue;
            for (uint k = 1; k < nsub; k++)
                for (uint h = 0; h < af_g; h++) {
                    o0[h] += opart[((sg + k * nslice) * af_g + h) * 2];
                    o1[h] += opart[((sg + k * nslice) * af_g + h) * 2 + 1];
                }
        }
        /* A8: lane 8 h + k writes dim k of the slice for head h */
        if (lane >= af_g * 8) continue;
        float o = 0;
        for (uint h = 0; h < af_g; h++)
            for (uint k = 0; k < 4; k++) {
                o = lane == 8 * h + k ? o0[h][k] : o;
                o = lane == 8 * h + 4 + k ? o1[h][k] : o;
            }
        const uint e = (g * af_g + lane / 8) * d + sl * 8 + lane % 8;
        out[e] = attn_gate_out(o, gate[e]);
    }
}

#endif
