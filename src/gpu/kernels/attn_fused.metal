#include "gpu/kernels/attn_fused.h"
#include "gpu/kernels/sconv.h"

constant bool fc_af_mutate [[function_constant(NN_FC_AF_MUTATE)]];
constant bool af_mutate = is_function_constant_defined(fc_af_mutate) && fc_af_mutate;

/* 8 dims (16 bytes) of row i, position s0 + i, of kv head g in a cache half */
static inline uint4 af_row(device const bfloat *c, constant nn_af_args &a, uint g, int s0, int i, uint part) {
    return attn_kv_load8((device const uchar *)c,
                         ((ulong)g * (uint)a.rows + (uint)attn_cache_row(s0 + i, a.window)) * (uint)attn_head_d, part);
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
    const uint d = (uint)attn_head_d, R = (uint)attn_rel_r, H = (uint)a.H, C = (uint)a.G * d;
    const int s0 = attn_first_key(a.t, a.window), n = a.t - s0 + 1;

    threadgroup float P[af_g][NN_AF_MAX_KEYS];
    threadgroup float qv[af_g][af_maxd], kvy[2][af_maxd], rr[af_g][32], nrm[2 * af_g + 2];
    threadgroup uint4 fresh[2][af_maxd / 8];
    threadgroup float red[2][af_nsg][af_g];
    threadgroup float4 opart[af_nsg * af_g * 2];

    /* A1, A5 inputs; A2-A3 short convs, P7 / P8 (kv_post) */
    for (uint e = ti; e < af_g * d; e += NN_AF_TG) {
        const uint i = (g * af_g) * d + e;
        qv[e / d][e % d] = qin[i] * float(qscale[i]);
    }
    for (uint e = ti; e < af_g * R; e += NN_AF_TG) {
        const uint i = (g * af_g) * R + e;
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
            y = sconv_p8(float(w[c]) + dl[0], float(w[C + c]) + dl[1], float(w[2 * C + c]) + dl[2],
                         float(w[3 * C + c]) + dl[3], xm3, xm2, xm1, xt);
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
    if (sg < 2 * af_g + 2) {
        float s = 0;
        if (sg < af_g) {
            for (uint c = lane; c < d; c += 32) s += qv[sg][c] * qv[sg][c];
        } else if (sg < 2 * af_g) {
            const float v = lane < R ? rr[sg - af_g][lane] : 0.0f;
            s = v * v;
        } else {
            for (uint c = lane; c < d; c += 32) s += kvy[sg - 2 * af_g][c] * kvy[sg - 2 * af_g][c];
        }
        s = simd_sum(s);
        if (lane == 0) nrm[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tau = attn_tau(a.t, a.alpha, a.n_floor);
    for (uint e = ti; e < af_g * d; e += NN_AF_TG) {
        float q = bf16_round(attn_clip(qv[e / d][e % d], nrm[e / d], a.theta_qk));
        if (a.global) q = bf16_round(q * tau);
        qv[e / d][e % d] = q;
    }
    for (uint e = ti; e < af_g * R; e += NN_AF_TG) {
        float r = bf16_round(attn_clip(rr[e / R][e % R], nrm[af_g + e / R], a.theta_rel));
        if (a.global) r = bf16_round(r * tau);
        rr[e / R][e % R] = r;
    }
    for (uint e = ti; e < 2 * d; e += NN_AF_TG) {
        const bool is_v = e >= d;
        const float y = kvy[is_v][e % d], ss = nrm[2 * af_g + is_v];
        const bfloat o =
            bfloat(attn_kv_round(is_v ? y * precise::rsqrt(ss / (float)d + a.eps) : attn_clip(y, ss, a.theta_qk)));
        attn_kv_store((device uchar *)(is_v ? vc : kc), ((ulong)g * (uint)a.rows + (uint)a.row) * d + e % d, float(o));
        ((threadgroup bfloat *)fresh[is_v])[e % d] = o;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    af_attend([&](int i, uint part) { return af_load(kc, fresh[0], a, g, s0, i, n, part); },
              [&](int i, uint part) { return af_load(vc, fresh[1], a, g, s0, i, n, part); }, P, qv, rr, red, opart,
              proj, a.X, a.scale, qin + 2 * H * d + H * R + g * af_g, qin + H * d, out, af_mutate, a.t, s0, n, g, ti,
              sg, lane);
}
