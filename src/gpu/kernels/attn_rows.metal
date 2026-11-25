#include "gpu/kernels/attn_fused.h"
#include "gpu/kernels/rows.h"
#include "gpu/kernels/sconv.h"

/* the visit's K (is_v 0) or V half of row r's cache */
static inline device bfloat *ar_cache(constant nn_row *rows, constant nn_attnr_args &a, int r, bool is_v) {
    return (device bfloat *)(rows[r].kv + a.kv_off + (is_v ? a.v_off : 0u));
}

/* staged row i (step row index) of kv head g: K rows, then V rows at + R G d */
static inline device bfloat *ar_staged(device bfloat *st, constant nn_attnr_args &a, int i, bool is_v, uint g) {
    return st + (((ulong)(is_v ? a.R : 0) + (ulong)i) * (ulong)a.G + g) * (uint)attn_head_d;
}

/* attn_fused's K and V append for the rows of one run, in order: the conv history passes from row to
 * row, and the clip and RMS reduce over the head's channels exactly as attn_fused does */
kernel void kv_rows(device const float *xk [[buffer(NN_KVR_BUF_XK)]],
                    device const float *xv [[buffer(NN_KVR_BUF_XV)]],
                    device const bfloat *wk [[buffer(NN_KVR_BUF_WK)]],
                    device const bfloat *wv [[buffer(NN_KVR_BUF_WV)]],
                    device const float *dk [[buffer(NN_KVR_BUF_DK)]],
                    device const float *dv [[buffer(NN_KVR_BUF_DV)]],
                    device bfloat *st [[buffer(NN_KVR_BUF_ST)]],
                    constant nn_attnr_args &a [[buffer(NN_KVR_BUF_ARGS)]],
                    constant nn_row *rows [[buffer(NN_KVR_BUF_ROWS)]],
                    device bfloat *capk [[buffer(NN_KVR_BUF_CAPK)]],
                    device bfloat *capv [[buffer(NN_KVR_BUF_CAPV)]],
                    uint3 tg [[threadgroup_position_in_grid]],
                    uint ti [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const int r0 = (int)tg.z;
    if (rows[r0].run != r0) return;
    const bool is_v = tg.y == 1;
    const uint g = tg.x, d = (uint)attn_head_d, C = (uint)a.G * d, c = g * d + ti;
    device const float *x = is_v ? xv : xk;
    device const bfloat *w = is_v ? wv : wk;
    device const float *dl = is_v ? dv : dk;
    const uint soff = a.conv_off[is_v];
    threadgroup float yv[af_maxd], nrm;

    rows_hist h;
    h.begin(rows_state(rows, r0, soff), C, c);
    int r = r0;
    for (; r < a.R && rows[r].run == r0 && (a.cap || rows[r].t < a.tmax); r++) {
        const float xt = x[(uint)r * C + c];
        if (a.cap) (is_v ? capv : capk)[(uint)r * C + c] = bfloat(xt);
        if (rows[r].t >= a.tmax) continue;
        float y;
        if (a.global) {
            device const float *dr = dl + (uint)r * (uint)a.G * 4 + g * 4;
            y = sconv_p8(float(w[c]) + dr[0], float(w[C + c]) + dr[1], float(w[2 * C + c]) + dr[2],
                         float(w[3 * C + c]) + dr[3], h.m3, h.m2, h.m1, xt);
        } else {
            float4 wc = float4(((device const bfloat4 *)w)[c]);
            if (rows_mutate) wc = wc.wzyx;
            y = sconv_p7(wc, h.m3, h.m2, h.m1, xt, xt);
        }
        h.push(xt);
        yv[ti] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float s = 0;
            for (uint i = lane; i < d; i += 32) s += yv[i] * yv[i];
            s = simd_sum(s);
            if (lane == 0) nrm = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float ss = nrm;
        const bfloat o =
            bfloat(attn_kv_round(is_v ? y * precise::rsqrt(ss / (float)d + a.eps) : attn_clip(y, ss, a.theta_qk)));
        if (a.staged) ar_staged(st, a, r, is_v, g)[ti] = o;
        else
            ar_cache(rows, a, r,
                     is_v)[((ulong)g * (uint)a.crows + (uint)attn_cache_row(rows[r].t, a.window)) * d + ti] = o;
    }
    if (r > r0) h.end(rows_state(rows, r - 1, soff), C, c);
}

/* attn_fused's attention for one row: q and r prepared as there, keys from the row's cache, or for
 * positions of its own run in a staged (local) visit from the staging rows */
kernel void attn_rows(device const float *qg [[buffer(NN_AR_BUF_QIN)]],
                      device const bfloat *qscale [[buffer(NN_AR_BUF_QSCALE)]],
                      device const bfloat *rscale [[buffer(NN_AR_BUF_RSCALE)]],
                      device const bfloat *proj [[buffer(NN_AR_BUF_PROJ)]],
                      device bfloat *st [[buffer(NN_AR_BUF_ST)]],
                      device float *out [[buffer(NN_AR_BUF_OUT)]],
                      constant nn_attnr_args &a [[buffer(NN_AR_BUF_ARGS)]],
                      constant nn_row *rows [[buffer(NN_AR_BUF_ROWS)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint ti [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const int r = (int)tg.y, t = rows[r].t;
    if (t >= a.tmax) return;
    const uint g = tg.x, d = (uint)attn_head_d, R = (uint)attn_rel_r, H = (uint)a.H;
    const int s0 = attn_first_key(t, a.window), n = t - s0 + 1;
    device const float *qin = qg + (uint)r * (uint)a.nq;

    threadgroup float P[af_g][NN_AF_MAX_KEYS];
    threadgroup float qv[af_g][af_maxd], rr[af_g][32], nrm[2 * af_g];
    threadgroup float red[2][af_nsg][af_g];
    threadgroup float4 opart[af_nsg * af_g * 2];

    /* A1, A5 inputs */
    for (uint e = ti; e < af_g * d; e += NN_AF_TG) {
        const uint i = (g * af_g) * d + e;
        qv[e / d][e % d] = qin[i] * float(qscale[i]);
    }
    for (uint e = ti; e < af_g * R; e += NN_AF_TG) {
        const uint i = (g * af_g) * R + e;
        rr[e / R][e % R] = qin[2 * H * d + i] * float(rscale[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2 * af_g) {
        float s = 0;
        if (sg < af_g) {
            for (uint c = lane; c < d; c += 32) s += qv[sg][c] * qv[sg][c];
        } else {
            const float v = lane < R ? rr[sg - af_g][lane] : 0.0f;
            s = v * v;
        }
        s = simd_sum(s);
        if (lane == 0) nrm[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tau = attn_tau(t, a.alpha, a.n_floor);
    for (uint e = ti; e < af_g * d; e += NN_AF_TG) {
        float q = bf16_round(attn_clip(qv[e / d][e % d], nrm[e / d], a.theta_qk));
        if (a.global) q = bf16_round(q * tau);
        qv[e / d][e % d] = q;
    }
    for (uint e = ti; e < af_g * R; e += NN_AF_TG) {
        float v = bf16_round(attn_clip(rr[e / R][e % R], nrm[af_g + e / R], a.theta_rel));
        if (a.global) v = bf16_round(v * tau);
        rr[e / R][e % R] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int run = rows[r].run, t0 = rows[run].t;
    const bool staged = a.staged && !rows_mutate;
    device const bfloat *kc = ar_cache(rows, a, r, false), *vc = ar_cache(rows, a, r, true);
    const auto load = [&](device const bfloat *cache, bool is_v, int i, uint part) {
        const int s = s0 + i;
        device const bfloat *row = staged && s >= t0
                                       ? ar_staged(st, a, run + (s - t0), is_v, g)
                                       : cache + ((ulong)g * (uint)a.crows + (uint)attn_cache_row(s, a.window)) * d;
        return ((device const uint4 *)row)[part];
    };
    af_attend([&](int i, uint part) { return load(kc, false, i, part); },
              [&](int i, uint part) { return load(vc, true, i, part); }, P, qv, rr, red, opart, proj, a.X, a.scale,
              qin + 2 * H * d + H * R + g * af_g, qin + H * d, out + (uint)r * H * d, false, t, s0, n, g, ti, sg, lane);
}

/* the staged K and V rows into each row's ring, except a row that a later row of its run replaces */
kernel void kv_commit_rows(device bfloat *st [[buffer(NN_KVR_BUF_ST)]],
                           constant nn_attnr_args &a [[buffer(NN_KVR_BUF_ARGS)]],
                           constant nn_row *rows [[buffer(NN_KVR_BUF_ROWS)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           uint ti [[thread_index_in_threadgroup]]) {
    const int r = (int)tg.z;
    const bool is_v = tg.y == 1;
    const uint d8 = (uint)attn_head_d / 8, e = tg.x * NN_KVCR_TG + ti;
    if (e >= (uint)a.G * d8) return;
    int last = r;
    while (last + 1 < a.R && rows[last + 1].run == rows[r].run) last++;
    if (rows[last].t - rows[r].t >= a.crows) return;
    const uint g = e / d8, part = e % d8;
    const uint row = (uint)attn_cache_row(rows[r].t + (rows_mutate ? 1 : 0), a.window);
    device uint4 *dst =
        (device uint4 *)(ar_cache(rows, a, r, is_v) + ((ulong)g * (uint)a.crows + row) * (uint)attn_head_d);
    dst[part] = ((device const uint4 *)ar_staged(st, a, r, is_v, g))[part];
}

/* rows first .. first + n - 1 between their cache ring rows and the snapshot rows indexed by step row */
kernel void kv_ring_rows(device bfloat *snap [[buffer(NN_KVR_BUF_ST)]],
                         constant nn_attnr_args &a [[buffer(NN_KVR_BUF_ARGS)]],
                         constant nn_row *rows [[buffer(NN_KVR_BUF_ROWS)]],
                         constant nn_ringr_args &z [[buffer(NN_KVR_BUF_RING)]],
                         uint3 tg [[threadgroup_position_in_grid]],
                         uint ti [[thread_index_in_threadgroup]]) {
    const int r = (int)tg.z;
    if (r < z.first || r >= z.first + z.n) return;
    const bool is_v = tg.y == 1;
    const uint d8 = (uint)attn_head_d / 8, e = tg.x * NN_KVCR_TG + ti;
    if (e >= (uint)a.G * d8) return;
    const uint g = e / d8, part = e % d8;
    const uint row = (uint)attn_cache_row(rows[r].t + (rows_mutate ? 1 : 0), a.window);
    device uint4 *cache =
        (device uint4 *)(ar_cache(rows, a, r, is_v) + ((ulong)g * (uint)a.crows + row) * (uint)attn_head_d);
    device uint4 *shot = (device uint4 *)(snap + (((ulong)r * 2 + (is_v ? 1 : 0)) * (uint)a.G + g) * (uint)attn_head_d);
    if (z.restore) cache[part] = shot[part];
    else shot[part] = cache[part];
}
