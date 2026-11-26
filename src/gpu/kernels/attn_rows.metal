#include "gpu/kernels/attn_fused.h"
#include "gpu/kernels/rows.h"
#include "gpu/kernels/sconv.h"

/* the visit's K (is_v 0) or V half of row r's cache */
static inline device uchar *ar_cache(constant nn_row *rows, constant nn_attnr_args &a, int r, bool is_v) {
    return (device uchar *)(rows[r].kv + a.kv_off + (is_v ? a.v_off : 0u));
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
    threadgroup float yv[af_maxd], nrm, part[2][32];

    rows_hist h;
    h.begin(rows_state(rows, r0, soff), C, c);
    int r = r0;
    for (; r < a.R && rows[r].run == r0; r++) {
        const float xt = x[(uint)r * C + c];
        if (a.cap) (is_v ? capv : capk)[(uint)r * C + c] = bfloat(xt);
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
        const bool split = rows[r].t >= a.tmax;
        if (split) {
            const float ps = simd_sum(y * y);
            if (lane == 0) part[r & 1][sg] = ps;
        } else {
            yv[ti] = y;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float s = 0;
                for (uint i = lane; i < d; i += 32) s += yv[i] * yv[i];
                s = simd_sum(s);
                if (lane == 0) nrm = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ss = nrm;
        if (split) {
            ss = 0;
            for (uint i = 0; i < d / 32; i++) ss += part[r & 1][i];
        }
        const bfloat o =
            bfloat(attn_kv_round(is_v ? y * precise::rsqrt(ss / (float)d + a.eps) : attn_clip(y, ss, a.theta_qk)));
        if (a.staged) ar_staged(st, a, r, is_v, g)[ti] = o;
        else
            attn_kv_store(ar_cache(rows, a, r, is_v),
                          (ulong)(((ulong)g * (uint)a.crows + (uint)attn_cache_row(rows[r].t, a.window)) * d + ti),
                          float(o));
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
    device const uchar *kc = ar_cache(rows, a, r, false), *vc = ar_cache(rows, a, r, true);
    const auto load = [&](device const uchar *cache, bool is_v, int i, uint part) {
        const int s = s0 + i;
        if (staged && s >= t0) return ((device const uint4 *)(ar_staged(st, a, run + (s - t0), is_v, g)))[part];
        return attn_kv_load8(cache, ((ulong)g * (uint)a.crows + (uint)attn_cache_row(s, a.window)) * (uint)d, part);
    };
    af_attend([&](int i, uint part) { return load(kc, false, i, part); },
              [&](int i, uint part) { return load(vc, true, i, part); }, P, qv, rr, red, opart, proj, a.X, a.scale,
              qin + 2 * H * d + H * R + g * af_g, qin + H * d, out + (uint)r * H * d, false, t, s0, n, g, ti, sg, lane);
}


kernel void qr_rows(device const float *qin [[buffer(NN_QR_BUF_QIN)]],
                    device const float *rin [[buffer(NN_QR_BUF_RIN)]],
                    device const bfloat *qscale [[buffer(NN_QR_BUF_QSCALE)]],
                    device const bfloat *rscale [[buffer(NN_QR_BUF_RSCALE)]],
                    device const bfloat *proj [[buffer(NN_QR_BUF_PROJ)]],
                    device float *q [[buffer(NN_QR_BUF_Q)]],
                    device float *lrel [[buffer(NN_QR_BUF_LREL)]],
                    constant nn_attnr_args &a [[buffer(NN_QR_BUF_ARGS)]],
                    constant nn_row *rows [[buffer(NN_QR_BUF_ROWS)]],
                    uint3 tg [[threadgroup_position_in_grid]],
                    uint3 tid [[thread_position_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const int r = (int)tg.z;
    if (rows[r].t < a.tmax) return;
    const uint ti = tid.x, h = tg.x, d = (uint)attn_head_d, R = (uint)attn_rel_r, H = (uint)a.H;
    const uint rq = (uint)r * (uint)a.nq;
    const float tau = attn_tau(rows[r].t, a.alpha, a.n_floor);

    float qv = 0;
    if (ti < d) qv = qin[rq + h * d + ti] * float(qscale[h * d + ti]);
    threadgroup float part[NN_QR_TG / 32];
    threadgroup float rr[32];
    const float s = simd_sum(qv * qv);
    if (lane == 0) part[sg] = s;

    if (sg == 0) {
        float rv = lane < R ? rin[rq + h * R + lane] * float(rscale[h * R + lane]) : 0.0f;
        rv = bf16_round(attn_clip(rv, simd_sum(rv * rv), a.theta_rel));
        rv = bf16_round(rv * tau);
        rr[lane] = rv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ti < d) {
        float ss = 0;
        for (uint i = 0; i < d / 32; i++) ss += part[i];
        qv = bf16_round(attn_clip(qv, ss, a.theta_qk));
        qv = bf16_round(qv * tau);
        q[(ulong)r * H * d + h * d + ti] = qv;
    }
    for (uint x = ti; x < (uint)a.X; x += NN_QR_TG) {
        float acc = 0;
        for (uint j = 0; j < R; j++) acc += rr[j] * float(proj[j * (uint)a.X + x]);
        lrel[((ulong)r * H + h) * (uint)a.X + x] = bf16_round(acc);
    }
}

static inline int adr_chunk(int nkeys) {
    int c = (nkeys + NN_ATTN_MAX_SPLIT - 1) / NN_ATTN_MAX_SPLIT;
    return (c + NN_ATTN_MIN_CHUNK - 1) / NN_ATTN_MIN_CHUNK * NN_ATTN_MIN_CHUNK;
}

static inline int adr_nsplit(int nkeys) {
    const int c = adr_chunk(nkeys);
    return (nkeys + c - 1) / c;
}

static inline uint4 adr_row(device const uchar *c, constant nn_attnr_args &a, uint g, int s, uint part) {
    return attn_kv_load8(c,
                         ((ulong)g * (uint)a.crows + (uint)attn_cache_row(s, a.window)) * (uint)attn_head_d,
                         part);
}

kernel void attn_dec_qk_rows(device const float4 *q [[buffer(NN_ATTN_BUF_Q)]],
                             device const float *lrel [[buffer(NN_ATTN_BUF_LREL)]],
                             device ushort *logits [[buffer(NN_ATTN_BUF_LOGITS)]],
                             device float2 *stats [[buffer(NN_ATTN_BUF_STATS)]],
                             constant nn_attnr_args &a [[buffer(NN_ATTN_BUF_ARGS)]],
                             constant nn_row *rows [[buffer(NN_ATTN_BUF_ROWS)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const int r = (int)tg.z, t = rows[r].t;
    if (t < a.tmax) return;
    const int s0 = attn_first_key(t, a.window), n = t - s0 + 1;
    const int chunk = adr_chunk(n), nsplit = adr_nsplit(n);
    if ((int)tg.x >= nsplit) return;
    const uint g = tg.y, d = (uint)attn_head_d, H = (uint)a.H, L = d / 8, part = lane % L, kps = 32 / L;
    const int i0 = (int)tg.x * chunk, i1 = min(i0 + chunk, n);
    q += ((ulong)r * H * d) / 4;
    lrel += (ulong)r * H * (uint)a.X;
    logits += (ulong)r * H * (uint)a.crows;
    stats += (ulong)r * NN_ATTN_MAX_SPLIT * H;
    device const uchar *kc = rows[r].kv + a.kv_off;

    float4 q0[NN_ATTN_GROUP], q1[NN_ATTN_GROUP];
    for (uint h = 0; h < NN_ATTN_GROUP; h++) {
        q0[h] = q[((g * NN_ATTN_GROUP + h) * d + 8 * part) / 4];
        q1[h] = q[((g * NN_ATTN_GROUP + h) * d + 8 * part) / 4 + 1];
    }

    const bool owner = part < NN_ATTN_GROUP;
    const uint hq = g * NN_ATTN_GROUP + min(part, (uint)NN_ATTN_GROUP - 1);
    float m = attn_low, l = 0;
    const int step = (int)(kps * 4);
    for (int base = i0 + (int)sg * step; base < i1; base += (int)(NN_ATTN_TG / 32) * step) {
        uint4 kr[4];
        float bias[4];
        for (uint u = 0; u < 4; u++) {
            const int i = base + (int)(u * kps + lane / L), dist = t - (s0 + i);
            kr[u] = i < i1 ? adr_row(kc, a, g, s0 + i, part) : uint4(0);
            bias[u] = owner && i < i1 && dist < a.X ? lrel[hq * (uint)a.X + (uint)dist] : 0.0f;
        }
        for (uint u = 0; u < 4; u++) {
            const int i = base + (int)(u * kps + lane / L);
            float4 k0, k1;
            bf16x8(kr[u], k0, k1);
            float acc[NN_ATTN_GROUP];
            for (uint h = 0; h < NN_ATTN_GROUP; h++) {
                acc[h] = dot(q0[h], k0) + dot(q1[h], k1);
                for (uint o = L / 2; o > 0; o >>= 1) acc[h] += simd_shuffle_xor(acc[h], (ushort)o);
            }
            if (!owner || i >= i1) continue;
            float lg = acc[NN_ATTN_GROUP - 1];
            for (uint h = 0; h + 1 < NN_ATTN_GROUP; h++) lg = part == h ? acc[h] : lg;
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

    threadgroup float2 red[NN_ATTN_TG / 32][NN_ATTN_GROUP];
    for (uint h = 0; h < NN_ATTN_GROUP; h++) {
        const float mx = simd_max(part == h ? m : attn_low);
        const float ls = simd_sum(part == h ? l * precise::exp(m - mx) : 0.0f);
        if (lane == 0) red[sg][h] = float2(mx, ls);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < NN_ATTN_GROUP) {
        float mx = red[0][lane].x, ls = 0;
        for (uint s = 1; s < NN_ATTN_TG / 32; s++) mx = max(mx, red[s][lane].x);
        for (uint s = 0; s < NN_ATTN_TG / 32; s++) ls += red[s][lane].y * precise::exp(red[s][lane].x - mx);
        stats[tg.x * H + g * NN_ATTN_GROUP + lane] = float2(mx, ls);
    }
}

kernel void attn_dec_pv_rows(device const float *sink [[buffer(NN_ATTN_BUF_SINK)]],
                             device const ushort *logits [[buffer(NN_ATTN_BUF_LOGITS)]],
                             device const float2 *stats [[buffer(NN_ATTN_BUF_STATS)]],
                             device float4 *partial [[buffer(NN_ATTN_BUF_PART)]],
                             constant nn_attnr_args &a [[buffer(NN_ATTN_BUF_ARGS)]],
                             constant nn_row *rows [[buffer(NN_ATTN_BUF_ROWS)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             uint3 tid [[thread_position_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const int r = (int)tg.z, t = rows[r].t;
    if (t < a.tmax) return;
    const int s0 = attn_first_key(t, a.window), n = t - s0 + 1;
    const int chunk = adr_chunk(n), nsplit = adr_nsplit(n);
    if ((int)tg.x >= nsplit) return;
    const uint g = tg.y, ti = tid.x, d = (uint)attn_head_d, H = (uint)a.H, L = d / 8, part = lane % L, kps = 32 / L;
    const int i0 = (int)tg.x * chunk, i1 = min(i0 + chunk, n);
    sink += (ulong)r * (uint)a.nq;
    logits += (ulong)r * H * (uint)a.crows;
    stats += (ulong)r * NN_ATTN_MAX_SPLIT * H;
    partial += ((ulong)r * NN_ATTN_MAX_SPLIT * H * d) / 4;
    device const uchar *vc = rows[r].kv + a.kv_off + a.v_off;

    threadgroup float red[NN_ATTN_TG / 32][NN_ATTN_GROUP];
    float M[NN_ATTN_GROUP], Z[NN_ATTN_GROUP], v[NN_ATTN_GROUP];
    for (uint h = 0; h < NN_ATTN_GROUP; h++) v[h] = attn_low;
    for (uint j = ti; j < (uint)nsplit; j += NN_ATTN_TG)
        for (uint h = 0; h < NN_ATTN_GROUP; h++) v[h] = max(v[h], stats[j * H + g * NN_ATTN_GROUP + h].x);
    for (uint h = 0; h < NN_ATTN_GROUP; h++) {
        v[h] = simd_max(v[h]);
        if (lane == 0) red[sg][h] = v[h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 0; h < NN_ATTN_GROUP; h++) {
        M[h] = sink[g * NN_ATTN_GROUP + h];
        for (uint s = 0; s < NN_ATTN_TG / 32; s++) M[h] = max(M[h], red[s][h]);
        v[h] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = ti; j < (uint)nsplit; j += NN_ATTN_TG)
        for (uint h = 0; h < NN_ATTN_GROUP; h++) {
            const float2 st = stats[j * H + g * NN_ATTN_GROUP + h];
            v[h] += st.y * precise::exp(st.x - M[h]);
        }
    for (uint h = 0; h < NN_ATTN_GROUP; h++) {
        v[h] = simd_sum(v[h]);
        if (lane == 0) red[sg][h] = v[h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 0; h < NN_ATTN_GROUP; h++) {
        Z[h] = precise::exp(sink[g * NN_ATTN_GROUP + h] - M[h]);
        for (uint s = 0; s < NN_ATTN_TG / 32; s++) Z[h] += red[s][h];
    }

    float4 acc0[NN_ATTN_GROUP], acc1[NN_ATTN_GROUP];
    for (uint h = 0; h < NN_ATTN_GROUP; h++) acc0[h] = acc1[h] = 0;
    for (int base = i0 + (int)sg * 32; base < i1; base += (int)(NN_ATTN_TG / 32) * 32) {
        const int ik = base + (int)lane;
        float pk[NN_ATTN_GROUP];
        for (uint h = 0; h < NN_ATTN_GROUP; h++) {
            pk[h] = 0;
            if (ik < i1) {
                const float lg = as_type<float>((uint)logits[(g * NN_ATTN_GROUP + h) * (uint)n + (uint)ik] << 16);
                pk[h] = bf16_round(precise::divide(precise::exp(lg - M[h]), Z[h]));
            }
        }
        for (uint j0 = 0; j0 < 32; j0 += kps * 4) {
            uint4 vr[4];
            for (uint u = 0; u < 4; u++) {
                const int i = base + (int)(j0 + u * kps + lane / L);
                vr[u] = i < i1 ? adr_row(vc, a, g, s0 + i, part) : uint4(0);
            }
            for (uint u = 0; u < 4; u++) {
                float4 v0, v1;
                bf16x8(vr[u], v0, v1);
                const ushort src = (ushort)(j0 + u * kps + lane / L);
                for (uint h = 0; h < NN_ATTN_GROUP; h++) {
                    const float p = simd_shuffle(pk[h], src);
                    acc0[h] += p * v0;
                    acc1[h] += p * v1;
                }
            }
        }
    }
    for (uint h = 0; h < NN_ATTN_GROUP; h++)
        for (uint o = L; o < 32; o <<= 1) {
            acc0[h] += simd_shuffle_xor(acc0[h], (ushort)o);
            acc1[h] += simd_shuffle_xor(acc1[h], (ushort)o);
        }

    threadgroup float4 sum[NN_ATTN_TG / 32][NN_ATTN_GROUP][256 / 4];
    if (lane < L)
        for (uint h = 0; h < NN_ATTN_GROUP; h++) {
            sum[sg][h][2 * part] = acc0[h];
            sum[sg][h][2 * part + 1] = acc1[h];
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = ti; e < NN_ATTN_GROUP * d / 4; e += NN_ATTN_TG) {
        const uint h = e / (d / 4), c = e % (d / 4);
        float4 s = 0;
        for (uint k = 0; k < NN_ATTN_TG / 32; k++) s += sum[k][h][c];
        partial[((tg.x * H + g * NN_ATTN_GROUP + h) * d) / 4 + c] = s;
    }
}

kernel void attn_dec_out_rows(device const float *partial [[buffer(NN_ATTN_BUF_PART)]],
                              device const float *gate [[buffer(NN_ATTN_BUF_GATE)]],
                              device float *out [[buffer(NN_ATTN_BUF_OUT)]],
                              constant nn_attnr_args &a [[buffer(NN_ATTN_BUF_ARGS)]],
                              constant nn_row *rows [[buffer(NN_ATTN_BUF_ROWS)]],
                              uint3 tg [[threadgroup_position_in_grid]],
                              uint3 tid [[thread_position_in_threadgroup]]) {
    const int r = (int)tg.z, t = rows[r].t;
    if (t < a.tmax) return;
    const int n = t - attn_first_key(t, a.window) + 1;
    const uint ti = tid.x, h = tg.x, d = (uint)attn_head_d, e = h * d + ti, stride = (uint)a.H * d;
    const uint ns = (uint)adr_nsplit(n);
    partial += (ulong)r * NN_ATTN_MAX_SPLIT * (uint)a.H * d;
    gate += (ulong)r * (uint)a.nq;
    out += (ulong)r * (uint)a.H * d;
    float4 o4 = 0;
    uint j = 0;
    for (; j + 4 <= ns; j += 4)
        o4 += float4(partial[j * stride + e], partial[(j + 1) * stride + e], partial[(j + 2) * stride + e],
                     partial[(j + 3) * stride + e]);
    float o = o4.x + o4.y + o4.z + o4.w;
    for (; j < ns; j++) o += partial[j * stride + e];
    out[e] = attn_gate_out(o, gate[e]);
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
    device const bfloat *src = ar_staged(st, a, r, is_v, g) + (ulong)part * 8;
    if (attn_kv_fp8) {
        for (uint j = 0; j < 8; j++)
            attn_kv_store(ar_cache(rows, a, r, is_v),
                          (ulong)(((ulong)g * (uint)a.crows + row) * (uint)attn_head_d + part * 8 + j), float(src[j]));
    } else {
        device uint4 *dst =
            (device uint4 *)(ar_cache(rows, a, r, is_v) + ((ulong)g * (uint)a.crows + row) * (uint)attn_head_d * 2);
        dst[part] = ((device const uint4 *)src)[0];
    }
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
        (device uint4 *)(ar_cache(rows, a, r, is_v) + ((ulong)g * (uint)a.crows + row) * (uint)attn_head_d * 2);
    device uint4 *shot = (device uint4 *)(snap + (((ulong)r * 2 + (is_v ? 1 : 0)) * (uint)a.G + g) * (uint)attn_head_d);
    if (z.restore) cache[part] = shot[part];
    else shot[part] = cache[part];
}
