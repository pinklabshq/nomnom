#include "gpu/kernels/common.h"
#include "gpu/kernels/sconv.h"

constant bool fc_af_mutate [[function_constant(NN_FC_AF_MUTATE)]];
constant bool af_mutate = is_function_constant_defined(fc_af_mutate) && fc_af_mutate;

constant constexpr uint AF_NSG = NN_AF_TG / 32;
constant constexpr uint AF_G = NN_ATTN_GROUP;
constant constexpr uint AF_U = 4; /* cache rows per lane in flight */
constant constexpr uint AF_MAXD = 256;
constant constexpr float AF_LOW = -1.0e30f;

/* P3 as qkv_post's */
static inline float af_clip(float x, float ss, float theta) {
    return x * min(precise::divide(theta, precise::sqrt(ss) + 1e-6f), 1.0f);
}

/* 8 dims (16 bytes) of row i, position s0 + i, of kv head g in a cache half */
static inline uint4 af_row(device const bfloat *c, constant nn_af_args &a, uint g, int s0, int i, uint part) {
    const int s = s0 + i;
    return (
        (device const uint4 *)(c + ((ulong)g * (uint)a.rows + (uint)(a.window ? s % a.window : s)) * (uint)a.d))[part];
}

/* 8 dims (16 bytes) of key or value i: the row of position s0 + i in the cache, or for the newest key
 * (i == n - 1) the copy this threadgroup keeps, so the cache write needs no device-memory barrier */
static inline uint4 af_load(device const bfloat *c,
                            threadgroup const uint4 *fresh,
                            constant nn_af_args &a,
                            uint g,
                            int s0,
                            int i,
                            int n,
                            uint part) {
    return i == n - 1 ? fresh[part] : af_row(c, a, g, s0, i, part);
}

/* the threadgroup max (sum) of each head's value; one barrier, red is not reused */
static inline void af_reduce3(thread float *v, bool is_max, threadgroup float (*red)[AF_G], uint sg, uint lane) {
    for (uint h = 0; h < AF_G; h++) {
        const float r = is_max ? simd_max(v[h]) : simd_sum(v[h]);
        if (lane == 0) red[sg][h] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 0; h < AF_G; h++) {
        float r = red[0][h];
        for (uint i = 1; i < AF_NSG; i++) r = is_max ? max(r, red[i][h]) : r + red[i][h];
        v[h] = r;
    }
}

/* At short context the five attention launches of a visit (qr_post, kv_post, attn_dec_qk, _pv, _out)
 * are each one or a few threadgroups deep, so their cost is launch latency. Here kv head g's
 * threadgroup does all of it: it appends its own head's K and V rows, then attends with its
 * NN_ATTN_GROUP query heads. The two-pass softmax keeps the reference's bf16 rounding of the
 * normalized probabilities (M:134-135) because all logits fit in threadgroup memory. Phases are
 * separated by as few barriers as the dependencies allow: they, not the arithmetic, set the latency. */
kernel void attn_fused(device const float *qin [[buffer(NN_AF_BUF_QIN)]],
                       device const bfloat *qscale [[buffer(NN_AF_BUF_QSCALE)]],
                       device const bfloat *rscale [[buffer(NN_AF_BUF_RSCALE)]],
                       device const bfloat *proj [[buffer(NN_AF_BUF_PROJ)]],
                       device const float *xk [[buffer(NN_AF_BUF_XK)]],
                       device const float *xv [[buffer(NN_AF_BUF_XV)]],
                       device const bfloat *wk [[buffer(NN_AF_BUF_WK)]],
                       device const bfloat *wv [[buffer(NN_AF_BUF_WV)]],
                       device const float *dk [[buffer(NN_AF_BUF_DK)]],
                       device const float *dv [[buffer(NN_AF_BUF_DV)]],
                       device float *sk [[buffer(NN_AF_BUF_SK)]],
                       device float *sv [[buffer(NN_AF_BUF_SV)]],
                       device bfloat *kc [[buffer(NN_AF_BUF_K)]],
                       device bfloat *vc [[buffer(NN_AF_BUF_V)]],
                       device float *out [[buffer(NN_AF_BUF_OUT)]],
                       constant nn_af_args &a [[buffer(NN_AF_BUF_ARGS)]],
                       uint g [[threadgroup_position_in_grid]],
                       uint ti [[thread_position_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint d = (uint)a.d, R = (uint)a.R, H = (uint)a.H, C = (uint)a.G * d;
    const int s0 = a.window && a.t >= a.window ? a.t - a.window + 1 : 0, n = a.t - s0 + 1;

    threadgroup float P[AF_G][NN_AF_MAX_KEYS];
    threadgroup float qv[AF_G][AF_MAXD], kvy[2][AF_MAXD], rr[AF_G][32], nrm[2 * AF_G + 2];
    threadgroup uint4 fresh[2][AF_MAXD / 8];
    threadgroup float red[2][AF_NSG][AF_G];
    threadgroup float4 opart[AF_NSG * AF_G * 2];

    /* A1, A5 inputs; A2-A3 short convs, P7 / P8 (kv_post) */
    for (uint e = ti; e < AF_G * d; e += NN_AF_TG) {
        const uint i = (g * AF_G) * d + e;
        qv[e / d][e % d] = qin[i] * float(qscale[i]);
    }
    for (uint e = ti; e < AF_G * R; e += NN_AF_TG) {
        const uint i = (g * AF_G) * R + e;
        rr[e / R][e % R] = qin[2 * H * d + i] * float(rscale[i]);
    }
    for (uint e = ti; e < 2 * d; e += NN_AF_TG) {
        const bool is_v = e >= d;
        const uint c = g * d + e % d;
        device const float *x = is_v ? xv : xk;
        device const bfloat *w = is_v ? wv : wk;
        device float *st = is_v ? sv : sk;
        const float xt = x[c], xm3 = st[c], xm2 = st[C + c], xm1 = st[2 * C + c];
        float y;
        if (a.global) {
            device const float *dl = (is_v ? dv : dk) + g * 4;
            const float w0 = float(w[c]) + dl[0], w1 = float(w[C + c]) + dl[1];
            const float w2 = float(w[2 * C + c]) + dl[2], w3 = float(w[3 * C + c]) + dl[3];
            y = bf16_round(precise::divide(w0 * xt + w1 * xm1 + w2 * xm2 + w3 * xm3 + xt, 3.0f));
        } else {
            y = sconv_p7(float4(((device const bfloat4 *)w)[c]), xm3, xm2, xm1, xt, xt);
        }
        st[c] = xm2;
        st[C + c] = xm1;
        st[2 * C + c] = xt;
        kvy[is_v][e % d] = y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* sums of squares: q heads, r heads, k, v, one simdgroup each */
    if (sg < 2 * AF_G + 2) {
        float s = 0;
        if (sg < AF_G) {
            for (uint c = lane; c < d; c += 32) s += qv[sg][c] * qv[sg][c];
        } else if (sg < 2 * AF_G) {
            const float v = lane < R ? rr[sg - AF_G][lane] : 0.0f;
            s = v * v;
        } else {
            for (uint c = lane; c < d; c += 32) s += kvy[sg - 2 * AF_G][c] * kvy[sg - 2 * AF_G][c];
        }
        s = simd_sum(s);
        if (lane == 0) nrm[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tau = 1.0f + a.alpha * precise::log(max(precise::divide((float)(a.t + 1), a.n_floor), 1.0f));
    for (uint e = ti; e < AF_G * d; e += NN_AF_TG) {
        float q = bf16_round(af_clip(qv[e / d][e % d], nrm[e / d], a.theta_qk));
        if (a.global) q = bf16_round(q * tau);
        qv[e / d][e % d] = q;
    }
    for (uint e = ti; e < AF_G * R; e += NN_AF_TG) {
        float r = bf16_round(af_clip(rr[e / R][e % R], nrm[AF_G + e / R], a.theta_rel));
        if (a.global) r = bf16_round(r * tau);
        rr[e / R][e % R] = r;
    }
    for (uint e = ti; e < 2 * d; e += NN_AF_TG) {
        const bool is_v = e >= d;
        const float y = kvy[is_v][e % d], ss = nrm[2 * AF_G + is_v];
        const bfloat o =
            bfloat(bf16_round(is_v ? y * precise::rsqrt(ss / (float)d + a.eps) : af_clip(y, ss, a.theta_qk)));
        (is_v ? vc : kc)[((ulong)g * (uint)a.rows + (uint)a.row) * d + e % d] = o;
        ((threadgroup bfloat *)fresh[is_v])[e % d] = o;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* A5 bias per key, the qr_post table entry: bf16(r_h . proj[:, t - s]); 0 at distance >= X */
    for (int i = (int)ti; i < n; i += NN_AF_TG) {
        const int dist = a.t - (s0 + i);
        for (uint h = 0; h < AF_G; h++) {
            float acc = 0;
            if (dist < a.X)
                for (uint j = 0; j < R; j++) acc += rr[h][j] * float(proj[j * (uint)a.X + (uint)dist]);
            P[h][i] = dist < a.X ? bf16_round(acc) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* A7 logits, attn_dec_qk's rounding: d / 8 lanes share a key row, lane part < NN_ATTN_GROUP
     * keeps head part's logit */
    {
        const uint L = d / 8, part = lane % L, kps = 32 / L;
        float4 q0[AF_G], q1[AF_G];
        for (uint h = 0; h < AF_G; h++) {
            q0[h] = float4(qv[h][8 * part], qv[h][8 * part + 1], qv[h][8 * part + 2], qv[h][8 * part + 3]);
            q1[h] = float4(qv[h][8 * part + 4], qv[h][8 * part + 5], qv[h][8 * part + 6], qv[h][8 * part + 7]);
        }
        const int step = (int)(kps * AF_U);
        for (int base = (int)sg * step; base < n; base += (int)AF_NSG * step) {
            uint4 kr[AF_U];
            for (uint u = 0; u < AF_U; u++) {
                const int i = base + (int)(u * kps + lane / L);
                kr[u] = i < n ? af_load(kc, fresh[0], a, g, s0, i, n, part) : uint4(0);
            }
            for (uint u = 0; u < AF_U; u++) {
                const int i = base + (int)(u * kps + lane / L);
                float4 k0, k1;
                bf16x8(kr[u], k0, k1);
                float acc[AF_G];
                for (uint h = 0; h < AF_G; h++) {
                    acc[h] = dot(q0[h], k0) + dot(q1[h], k1);
                    for (uint o = L / 2; o > 0; o >>= 1) acc[h] += simd_shuffle_xor(acc[h], (ushort)o);
                }
                if (part >= AF_G || i >= n) continue;
                float lg = acc[AF_G - 1];
                for (uint h = 0; h + 1 < AF_G; h++) lg = part == h ? acc[h] : lg;
                P[part][i] = bf16_round(bf16_round(bf16_round(lg) * a.scale) + P[part][i]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* A7 softmax over [l, sink]: p = bf16(exp(l - M) / Z); P holds exp(l - M) in between */
    float M[AF_G], Z[AF_G], sink[AF_G];
    for (uint h = 0; h < AF_G; h++) {
        sink[h] = qin[2 * H * d + H * R + g * AF_G + h];
        M[h] = AF_LOW;
        for (int i = (int)ti; i < n; i += NN_AF_TG) M[h] = max(M[h], P[h][i]);
    }
    af_reduce3(M, true, red[0], sg, lane);
    for (uint h = 0; h < AF_G; h++) {
        M[h] = max(M[h], sink[h]);
        Z[h] = 0;
        for (int i = (int)ti; i < n; i += NN_AF_TG) Z[h] += P[h][i] = precise::exp(P[h][i] - M[h]);
    }
    af_reduce3(Z, false, red[1], sg, lane);
    for (uint h = 0; h < AF_G; h++) {
        Z[h] += af_mutate ? 0.0f : precise::exp(sink[h] - M[h]);
        for (int i = (int)ti; i < n; i += NN_AF_TG) P[h][i] = bf16_round(precise::divide(P[h][i], Z[h]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* A7 p . V: simdgroup sg owns 8-dim slices sg, sg + NSG, ... and, when there are fewer slices
     * than simdgroups, every nsub-th key; lane l takes keys l, l + 32 nsub, ... */
    const uint nslice = d / 8, nsub = nslice < AF_NSG ? AF_NSG / nslice : 1, sub = sg / nslice;
    for (uint sl = sg % nslice; sl < nslice; sl += AF_NSG) {
        float4 o0[AF_G], o1[AF_G];
        for (uint h = 0; h < AF_G; h++) o0[h] = o1[h] = 0;
        for (int i = (int)(sub * 32 + lane); i < n; i += (int)(32 * nsub)) {
            float4 v0, v1;
            bf16x8(af_load(vc, fresh[1], a, g, s0, i, n, sl), v0, v1);
            for (uint h = 0; h < AF_G; h++) {
                o0[h] += P[h][i] * v0;
                o1[h] += P[h][i] * v1;
            }
        }
        for (uint h = 0; h < AF_G; h++) {
            o0[h] = simd_sum(o0[h]);
            o1[h] = simd_sum(o1[h]);
        }
        if (nsub > 1) {
            if (lane == 0)
                for (uint h = 0; h < AF_G; h++) {
                    opart[(sg * AF_G + h) * 2] = o0[h];
                    opart[(sg * AF_G + h) * 2 + 1] = o1[h];
                }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sub) continue;
            for (uint k = 1; k < nsub; k++)
                for (uint h = 0; h < AF_G; h++) {
                    o0[h] += opart[((sg + k * nslice) * AF_G + h) * 2];
                    o1[h] += opart[((sg + k * nslice) * AF_G + h) * 2 + 1];
                }
        }
        /* A8, M:541-542: bf16 attention output times an f32 sigmoid gate, rounded to bf16; lane
         * 8 h + k writes dim k of the slice for head h */
        if (lane >= AF_G * 8) continue;
        float o = 0;
        for (uint h = 0; h < AF_G; h++)
            for (uint k = 0; k < 4; k++) {
                o = lane == 8 * h + k ? o0[h][k] : o;
                o = lane == 8 * h + 4 + k ? o1[h][k] : o;
            }
        const uint e = (g * AF_G + lane / 8) * d + sl * 8 + lane % 8;
        const float gt = qin[H * d + e];
        out[e] = bf16_round(bf16_round(o) * precise::divide(1.0f, 1.0f + precise::exp(-gt)));
    }
}
