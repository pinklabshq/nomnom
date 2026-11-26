#include "gpu/kernels/attn_fused.h"
#include "gpu/kernels/sconv.h"

constant bool fc_afc_mutate [[function_constant(NN_FC_AFC_MUTATE)]];
constant bool afc_mutate = is_function_constant_defined(fc_afc_mutate) && fc_afc_mutate;

static inline uint4 afc_row(device const bfloat *c, constant nn_af_args &a, uint g, int s, uint part) {
    return attn_kv_load8((device const uchar *)c,
                         ((ulong)g * (uint)a.rows + (uint)attn_cache_row(s, a.window)) * (uint)attn_head_d, part);
}

static inline uint4 afc_load(device const bfloat *c,
                             threadgroup const uint4 *fresh,
                             constant nn_af_args &a,
                             uint g,
                             int s0,
                             int i,
                             int n,
                             uint part) {
    return i == n - 1 ? fresh[part] : afc_row(c, a, g, s0 + i, part);
}

/* qk writes bf16 logits and slice statistics; pv normalizes with the merged statistics before P.V.
 * The last threadgroup of a head to finish pv sums the slices, through the router's counter handoff. */
kernel void attn_coop_qk(device const float *qin [[buffer(NN_AF_BUF_QIN)]],
                      device const bfloat *qscale [[buffer(NN_AF_BUF_QSCALE)]],
                      device const bfloat *rscale [[buffer(NN_AF_BUF_RSCALE)]],
                      device const bfloat *proj [[buffer(NN_AF_BUF_PROJ)]],
                      device const float *xk [[buffer(NN_AF_BUF_XK)]],
                      device const float *xv [[buffer(NN_AF_BUF_XV)]],
                      device const bfloat *wk [[buffer(NN_AF_BUF_WK)]],
                      device const bfloat *wv [[buffer(NN_AF_BUF_WV)]],
                      device float *sk [[buffer(NN_AF_BUF_SK)]],
                      device float *sv [[buffer(NN_AF_BUF_SV)]],
                      device bfloat *kc [[buffer(NN_AF_BUF_K)]],
                      device bfloat *vc [[buffer(NN_AF_BUF_V)]],
                      constant nn_afc_args &aa [[buffer(NN_AF_BUF_ARGS)]],
                      device ushort *logits [[buffer(NN_AF_BUF_COOP_LOGITS)]],
                      device float2 *stats [[buffer(NN_AF_BUF_COOP_STATS)]],
                      uint tgi [[threadgroup_position_in_grid]],
                      uint ti [[thread_position_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    constant nn_af_args &a = aa.af;
    const uint S = (uint)aa.nslices, g = tgi / S, slice = tgi % S;
    const uint d = (uint)attn_head_d, R = (uint)attn_rel_r, H = (uint)a.H, C = (uint)a.G * d;
    const int s0 = attn_first_key(a.t, a.window), n = a.t - s0 + 1;
    const int len0 = n / (int)S, rem = n % (int)S;
    const int i0 = (int)slice * len0 + min((int)slice, rem);
    const int len = len0 + ((int)slice < rem);
    const bool owner = slice == S - 1;

    threadgroup float P[af_g][NN_AF_MAX_KEYS];
    threadgroup float qv[af_g][af_maxd], kvy[2][af_maxd], rr[af_g][32], nrm[2 * af_g + 2];
    threadgroup uint4 fresh[2][af_maxd / 8];
    threadgroup float red[2][af_nsg][af_g];

    for (uint e = ti; e < af_g * d; e += NN_AF_TG) {
        const uint i = (g * af_g) * d + e;
        qv[e / d][e % d] = qin[i] * float(qscale[i]);
    }
    for (uint e = ti; e < af_g * R; e += NN_AF_TG) {
        const uint i = (g * af_g) * R + e;
        rr[e / R][e % R] = qin[2 * H * d + i] * float(rscale[i]);
    }
    if (owner)
        for (uint e = ti; e < 2 * d; e += NN_AF_TG) {
            const bool is_v = e >= d;
            const uint c = g * d + e % d;
            device const float *x = is_v ? xv : xk;
            device const bfloat *w = is_v ? wv : wk;
            device float *st = is_v ? sv : sk;
            const float xt = x[c], xm3 = st[c], xm2 = st[C + c], xm1 = st[2 * C + c];
            const float y = sconv_p7(float4(((device const bfloat4 *)w)[c]), xm3, xm2, xm1, xt, xt);
            st[c] = xm2;
            st[C + c] = xm1;
            st[2 * C + c] = xt;
            kvy[is_v][e % d] = y;
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2 * af_g + 2) {
        float s = 0;
        if (sg < af_g) {
            for (uint c = lane; c < d; c += 32) s += qv[sg][c] * qv[sg][c];
        } else if (sg < 2 * af_g) {
            const float v = lane < R ? rr[sg - af_g][lane] : 0.0f;
            s = v * v;
        } else if (owner) {
            for (uint c = lane; c < d; c += 32) s += kvy[sg - 2 * af_g][c] * kvy[sg - 2 * af_g][c];
        }
        s = simd_sum(s);
        if (lane == 0) nrm[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = ti; e < af_g * d; e += NN_AF_TG) {
        qv[e / d][e % d] = bf16_round(attn_clip(qv[e / d][e % d], nrm[e / d], a.theta_qk));
    }
    for (uint e = ti; e < af_g * R; e += NN_AF_TG) {
        rr[e / R][e % R] = bf16_round(attn_clip(rr[e / R][e % R], nrm[af_g + e / R], a.theta_rel));
    }
    if (owner)
        for (uint e = ti; e < 2 * d; e += NN_AF_TG) {
            const bool is_v = e >= d;
            const float y = kvy[is_v][e % d], ss = nrm[2 * af_g + is_v];
            const bfloat o =
                bfloat(attn_kv_round(is_v ? y * precise::rsqrt(ss / (float)d + a.eps) : attn_clip(y, ss, a.theta_qk)));
            attn_kv_store((device uchar *)(is_v ? vc : kc), ((ulong)g * (uint)a.rows + (uint)a.row) * d + e % d,
                          float(o));
            ((threadgroup bfloat *)fresh[is_v])[e % d] = o;
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = (int)ti; i < len; i += NN_AF_TG) {
        const int dist = a.t - (s0 + i0 + i);
        for (uint h = 0; h < af_g; h++) {
            float acc = 0;
            if (dist < a.X)
                for (uint j = 0; j < R; j++) acc += rr[h][j] * float(proj[j * (uint)a.X + (uint)dist]);
            P[h][i] = dist < a.X ? bf16_round(acc) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const uint L = d / 8, part = lane % L, kps = 32 / L;
        float4 q0[af_g], q1[af_g];
        for (uint h = 0; h < af_g; h++) {
            q0[h] = float4(qv[h][8 * part], qv[h][8 * part + 1], qv[h][8 * part + 2], qv[h][8 * part + 3]);
            q1[h] = float4(qv[h][8 * part + 4], qv[h][8 * part + 5], qv[h][8 * part + 6], qv[h][8 * part + 7]);
        }
        const int step = (int)(kps * af_u);
        for (int base = (int)sg * step; base < len; base += (int)af_nsg * step) {
            uint4 kr[af_u];
            for (uint u = 0; u < af_u; u++) {
                const int i = base + (int)(u * kps + lane / L);
                kr[u] = i < len ? afc_load(kc, fresh[0], a, g, s0, i0 + i, n, part) : uint4(0);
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
                if (part >= af_g || i >= len) continue;
                float lg = acc[af_g - 1];
                for (uint h = 0; h + 1 < af_g; h++) lg = part == h ? acc[h] : lg;
                lg = bf16_round(bf16_round(bf16_round(lg) * a.scale) + P[part][i]);
                P[part][i] = lg;
                logits[(g * af_g + part) * (uint)n + (uint)(i0 + i)] = (ushort)(as_type<uint>(lg) >> 16);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float M[af_g], Z[af_g];
    for (uint h = 0; h < af_g; h++) {
        M[h] = attn_low;
        for (int i = (int)ti; i < len; i += NN_AF_TG) M[h] = max(M[h], P[h][i]);
    }
    af_reduce3(M, true, red[0], sg, lane);
    for (uint h = 0; h < af_g; h++) {
        Z[h] = 0;
        for (int i = (int)ti; i < len; i += NN_AF_TG) Z[h] += P[h][i] = precise::exp(P[h][i] - M[h]);
    }
    af_reduce3(Z, false, red[1], sg, lane);
    if (ti < af_g) stats[(g * S + slice) * af_g + ti] = float2(M[ti], Z[ti]);
}

kernel void attn_coop_pv(device const float *qin [[buffer(NN_AF_BUF_QIN)]],
                         device const bfloat *vc [[buffer(NN_AF_BUF_V)]],
                         device float *out [[buffer(NN_AF_BUF_OUT)]],
                         constant nn_afc_args &aa [[buffer(NN_AF_BUF_ARGS)]],
                         device const ushort *logits [[buffer(NN_AF_BUF_COOP_LOGITS)]],
                         device const float2 *stats [[buffer(NN_AF_BUF_COOP_STATS)]],
                         coherent(device) device float *partials [[buffer(NN_AF_BUF_COOP_PART)]],
                         coherent(device) device atomic_uint *done [[buffer(NN_AF_BUF_COOP_DONE)]],
                         uint tgi [[threadgroup_position_in_grid]],
                         uint ti [[thread_position_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    constant nn_af_args &a = aa.af;
    const uint S = (uint)aa.nslices, g = tgi / S, slice = tgi % S;
    const uint d = (uint)attn_head_d, H = (uint)a.H;
    const int s0 = attn_first_key(a.t, a.window), n = a.t - s0 + 1;
    const int len0 = n / (int)S, rem = n % (int)S;
    const int i0 = (int)slice * len0 + min((int)slice, rem);
    const int len = len0 + ((int)slice < rem);

    threadgroup float P[af_g][NN_AF_MAX_KEYS];
    threadgroup float4 opart[af_nsg * af_g * 2];
    threadgroup float gm[af_g], gz[af_g];
    device const float *sink = qin + 2 * H * d + H * (uint)attn_rel_r + g * af_g;
    if (ti < af_g) {
        const uint h = ti;
        float mx = sink[h];
        for (uint s = 0; s < S; s++) mx = max(mx, stats[(g * S + s) * af_g + h].x);
        float zz = afc_mutate ? 0.0f : precise::exp(sink[h] - mx);
        for (uint s = 0; s < S; s++) {
            const float2 st = stats[(g * S + s) * af_g + h];
            zz += st.y * precise::exp(st.x - mx);
        }
        gm[h] = mx;
        gz[h] = zz;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (int i = (int)ti; i < len; i += NN_AF_TG)
        for (uint h = 0; h < af_g; h++) {
            const uint key = (uint)(i0 + i);
            const float lg = as_type<float>((uint)logits[(g * af_g + h) * (uint)n + key] << 16);
            P[h][i] = bf16_round(precise::divide(precise::exp(lg - gm[h]), gz[h]));
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint nslice = d / 8, nsub = nslice < af_nsg ? af_nsg / nslice : 1, sub = sg / nslice;
    for (uint sl = sg % nslice; sl < nslice; sl += af_nsg) {
        float4 o0[af_g], o1[af_g];
        for (uint h = 0; h < af_g; h++) o0[h] = o1[h] = 0;
        for (int i = (int)(sub * 32 + lane); i < len; i += (int)(32 * nsub)) {
            float4 v0, v1;
            bf16x8(afc_row(vc, a, g, s0 + i0 + i, sl), v0, v1);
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
        if (lane >= af_g * 8) continue;
        float o = 0;
        for (uint h = 0; h < af_g; h++)
            for (uint k = 0; k < 4; k++) {
                o = lane == 8 * h + k ? o0[h][k] : o;
                o = lane == 8 * h + 4 + k ? o1[h][k] : o;
            }
        partials[((g * S + slice) * af_g + lane / 8) * d + sl * 8 + lane % 8] = o;
    }

    threadgroup bool last;
    threadgroup_barrier(mem_flags::mem_device);
    if (ti == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        last = atomic_fetch_add_explicit(done + g, 1u, memory_order_relaxed) == S - 1u;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!last) return;

    device const float *gate = qin + H * d;
    for (uint e = ti; e < af_g * d; e += NN_AF_TG) {
        const uint h = e / d, c = e % d;
        float o = 0;
        for (uint s = 0; s < S; s++) o += partials[(g * S + s) * af_g * d + h * d + c];
        const uint eo = (g * af_g + h) * d + c;
        out[eo] = attn_gate_out(o, gate[eo]);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (ti == 0) atomic_store_explicit(done + g, 0u, memory_order_relaxed);
}
