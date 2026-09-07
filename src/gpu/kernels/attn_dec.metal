#include "attn_common.h"

/* lane layout: LPK = D/E lanes share one key (E elements each); a simdgroup
 * scores KPS = 32/LPK keys per step; each lane keeps U keys in flight and the
 * next block's rows are prefetched into registers while the current one is scored */
#ifndef ATTN_UMUL
#define ATTN_UMUL 16
#endif
#ifndef ATTN_PREFETCH
#define ATTN_PREFETCH 0
#endif

static constexpr int attn_pick_e(int D, int G) {
    for (int e = D; e >= 1; e--)
        if (D % e == 0 && (D / e) <= 32 && (((D / e) & (D / e - 1)) == 0) && G * e <= 64) return e;
    return D / 32;
}

static constexpr int attn_pick_u(int E) {
    const int u = ATTN_UMUL / E;
    return u < 1 ? 1 : (u > 8 ? 8 : u);
}

static constexpr int attn_smem_f4(int D, int G) { return (G * D + 10 * D + 16 + 3) / 4; }

template <int E>
static inline void load_row(device const half *p, thread float *out) {
    if (E % 4 == 0) {
        device const half4 *p4 = (device const half4 *)p;
        UNROLL for (int i = 0; i < E / 4; i++) {
            const float4 f = float4(p4[i]);
            out[4 * i] = f.x; out[4 * i + 1] = f.y; out[4 * i + 2] = f.z; out[4 * i + 3] = f.w;
        }
    } else if (E % 2 == 0) {
        device const half2 *p2 = (device const half2 *)p;
        UNROLL for (int i = 0; i < E / 2; i++) {
            const float2 f = float2(p2[i]);
            out[2 * i] = f.x; out[2 * i + 1] = f.y;
        }
    } else {
        UNROLL for (int i = 0; i < E; i++) out[i] = (float)p[i];
    }
}

/* rows base + u*STEP + sub for u < U; keys >= end are clamped to a valid row and flagged */
template <int E, int U, int STEP>
static inline void load_block(device const half *Kg, device const half *Vg, int base, int sub, int end, int D,
                              thread float *kf, thread float *vf, thread bool *ok) {
    UNROLL for (int u = 0; u < U; u++) {
        const int key = base + u * STEP + sub;
        ok[u] = key < end;
        const size_t kk = (size_t)(ok[u] ? key : end - 1) * D;
        load_row<E>(Kg + kk, kf + u * E);
        load_row<E>(Vg + kk, vf + u * E);
    }
}

template <int G, int E, int LPK, int U>
static inline void attn_block(thread const float *q, thread float *m, thread float *l, thread float *o,
                              thread const float *kf, thread const float *vf, thread const bool *ok, float cap) {
    UNROLL for (int h = 0; h < G; h++) {
        float sc[U];
        UNROLL for (int u = 0; u < U; u++) {
            float acc = 0.0f;
            UNROLL for (int e = 0; e < E; e++) acc = fma(q[h * E + e], kf[u * E + e], acc);
            sc[u] = acc;
        }
        UNROLL for (int off = 1; off < LPK; off <<= 1)
            UNROLL for (int u = 0; u < U; u++) sc[u] += simd_shuffle_xor(sc[u], (ushort)off);
        float bm = ATTN_NEG;
        UNROLL for (int u = 0; u < U; u++) {
            sc[u] = attn_softcap(sc[u], cap);
            bm = ok[u] ? max(bm, sc[u]) : bm;
        }
        const float mn = max(m[h], bm);
        const float c = exp(m[h] - mn);
        l[h] *= c;
        UNROLL for (int e = 0; e < E; e++) o[h * E + e] *= c;
        UNROLL for (int u = 0; u < U; u++) {
            const float p = ok[u] ? exp(sc[u] - mn) : 0.0f;
            l[h] += p;
            UNROLL for (int e = 0; e < E; e++) o[h * E + e] = fma(p, vf[u * E + e], o[h * E + e]);
        }
        m[h] = mn;
    }
}

template <int D, int G>
static inline void attn_dec_body(device const float *qkv, device const float *rope, device half *K, device half *V,
                                 device float *partials, device half *att, constant nn_attn_dec_args &a,
                                 uint tid, uint2 tgp, threadgroup float4 *smem4) {
    constexpr int E = attn_pick_e(D, G);
    constexpr int LPK = D / E;
    constexpr int KPS = 32 / LPK;
    constexpr int U = attn_pick_u(E);
    constexpr int STEP = 8 * KPS;
    threadgroup float *tq = (threadgroup float *)smem4;
    threadgroup float *tk = tq + G * D;
    threadgroup float *tv = tk + D;
    threadgroup float *tmo = tv + D;
    threadgroup float *tmm = tmo + 8 * D;
    threadgroup float *tml = tmm + 8;

    const int mutate = attn_mutate();
    const int g = (int)tgp.x, s = (int)tgp.y;
    const int pos = a.pos, ctx = a.ctx;
    const int sg = (int)tid / 32, lane = (int)tid % 32;
    const int sub = lane / LPK, j = lane % LPK;
    const int half_rot = a.rot / 2;
    device const float *cs = rope + (size_t)pos * D;

    for (int idx = (int)tid; idx < (G + 1) * (D / 2); idx += NN_ATTN_TG) {
        const int hh = idx / (D / 2), p = idx - hh * (D / 2);
        const int2 dd = rope_dims(p, a.rope_mode, a.rot, mutate);
        const int head = hh < G ? (mutate == 2 ? g + hh * a.n_kv : g * G + hh) : a.n_heads + g;
        device const float *src = qkv + head * D;
        float2 r = float2(src[dd.x], src[dd.y]);
        if (p < half_rot) r = rope_rotate(r.x, r.y, cs[p], cs[D / 2 + p]);
        if (hh < G) { tq[hh * D + dd.x] = r.x * a.scale; tq[hh * D + dd.y] = r.y * a.scale; }
        else { tk[dd.x] = r.x; tk[dd.y] = r.y; }
    }
    for (int d = (int)tid; d < D; d += NN_ATTN_TG) tv[d] = qkv[(a.n_heads + a.n_kv + g) * D + d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s == 0) {
        const size_t row = ((size_t)g * ctx + pos) * D;
        for (int d = (int)tid; d < D; d += NN_ATTN_TG) { K[row + d] = (half)tk[d]; V[row + d] = (half)tv[d]; }
    }

    float q[G * E], o[G * E], m[G], l[G];
    UNROLL for (int h = 0; h < G; h++) {
        UNROLL for (int e = 0; e < E; e++) { q[h * E + e] = tq[h * D + j * E + e]; o[h * E + e] = 0.0f; }
        m[h] = ATTN_NEG; l[h] = 0.0f;
    }

    const int L = (pos + a.n_split - 1) / a.n_split;
    const int start = s * L, end = min((s + 1) * L, pos);
    device const half *Kg = K + (size_t)g * ctx * D + j * E;
    device const half *Vg = V + (size_t)g * ctx * D + j * E;
    float kf[U * E], vf[U * E];
    bool ok[U];
    int base = start + sg * KPS;
#if ATTN_PREFETCH
    if (base < end) load_block<E, U, STEP>(Kg, Vg, base, sub, end, D, kf, vf, ok);
    for (; base < end; base += STEP * U) {
        float kn[U * E], vn[U * E];
        bool okn[U];
        const int nb = base + STEP * U;
        if (nb < end) load_block<E, U, STEP>(Kg, Vg, nb, sub, end, D, kn, vn, okn);
        attn_block<G, E, LPK, U>(q, m, l, o, kf, vf, ok, a.softcap);
        UNROLL for (int i = 0; i < U * E; i++) { kf[i] = kn[i]; vf[i] = vn[i]; }
        UNROLL for (int u = 0; u < U; u++) ok[u] = okn[u];
    }
#else
    for (; base < end; base += STEP * U) {
        load_block<E, U, STEP>(Kg, Vg, base, sub, end, D, kf, vf, ok);
        attn_block<G, E, LPK, U>(q, m, l, o, kf, vf, ok, a.softcap);
    }
#endif
    const bool last = s == a.n_split - 1;
    if (last && sg == 0 && sub == 0) {
        float kc[E], vc[E];
        const bool okc[1] = { true };
        UNROLL for (int e = 0; e < E; e++) { kc[e] = tk[j * E + e]; vc[e] = tv[j * E + e]; }
        attn_block<G, E, LPK, 1>(q, m, l, o, kc, vc, okc, a.softcap);
    }
    if (mutate == 1 && last && sg == 1 && sub == 0 && pos + 1 < ctx) {
        float kc[E], vc[E];
        const bool okc[1] = { true };
        load_row<E>(Kg + (size_t)(pos + 1) * D, kc);
        load_row<E>(Vg + (size_t)(pos + 1) * D, vc);
        attn_block<G, E, LPK, 1>(q, m, l, o, kc, vc, okc, a.softcap);
    }

    UNROLL for (int h = 0; h < G; h++) {
        float mm = m[h];
        UNROLL for (int off = LPK; off < 32; off <<= 1) mm = max(mm, simd_shuffle_xor(mm, (ushort)off));
        const float c = exp(m[h] - mm);
        float ll = l[h] * c;
        UNROLL for (int off = LPK; off < 32; off <<= 1) ll += simd_shuffle_xor(ll, (ushort)off);
        UNROLL for (int e = 0; e < E; e++) {
            float v = o[h * E + e] * c;
            UNROLL for (int off = LPK; off < 32; off <<= 1) v += simd_shuffle_xor(v, (ushort)off);
            o[h * E + e] = v;
        }
        m[h] = mm; l[h] = ll;
    }

    const int stride = 2 + D;
    UNROLL for (int h = 0; h < G; h++) {
        if (sub == 0) { UNROLL for (int e = 0; e < E; e++) tmo[sg * D + j * E + e] = o[h * E + e]; }
        if (lane == 0) { tmm[sg] = m[h]; tml[sg] = l[h]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((int)tid < D) {
            float M = tmm[0];
            UNROLL for (int i = 1; i < 8; i++) M = max(M, tmm[i]);
            float Ls = 0.0f, O = 0.0f;
            UNROLL for (int i = 0; i < 8; i++) {
                const float w = exp(tmm[i] - M);
                Ls = fma(tml[i], w, Ls);
                O = fma(tmo[i * D + (int)tid], w, O);
            }
            const int head = mutate == 2 ? g + h * a.n_kv : g * G + h;
            if (a.n_split == 1) {
                att[head * D + (int)tid] = (half)(O / Ls);
            } else {
                device float *P = partials + ((size_t)s * a.n_heads + head) * stride;
                P[2 + (int)tid] = O;
                if (tid == 0) { P[0] = M; P[1] = Ls; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define ATTN_DEC_CASE(DD, GG) \
    if (fc_attn_d == DD && fc_attn_g == GG) { \
        threadgroup float4 smem[attn_smem_f4(DD, GG)]; \
        attn_dec_body<DD, GG>(qkv, rope, K, V, partials, att, a, tid, tgp, smem); \
        return; \
    }

kernel void attn_dec(
    device const float *qkv [[buffer(0)]],
    device const float *rope [[buffer(1)]],
    device half *K [[buffer(2)]],
    device half *V [[buffer(3)]],
    device float *partials [[buffer(4)]],
    device half *att [[buffer(5)]],
    constant nn_attn_dec_args &a [[buffer(6)]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
    const uint tid = tid2.x;
    ATTN_DEC_CASE(64, 1) ATTN_DEC_CASE(64, 2) ATTN_DEC_CASE(64, 3) ATTN_DEC_CASE(64, 4) ATTN_DEC_CASE(64, 6) ATTN_DEC_CASE(64, 8) ATTN_DEC_CASE(64, 16)
    ATTN_DEC_CASE(96, 1) ATTN_DEC_CASE(96, 2) ATTN_DEC_CASE(96, 4) ATTN_DEC_CASE(96, 6) ATTN_DEC_CASE(96, 8) ATTN_DEC_CASE(96, 16)
    ATTN_DEC_CASE(128, 1) ATTN_DEC_CASE(128, 2) ATTN_DEC_CASE(128, 4) ATTN_DEC_CASE(128, 6) ATTN_DEC_CASE(128, 8) ATTN_DEC_CASE(128, 16)
    ATTN_DEC_CASE(256, 1) ATTN_DEC_CASE(256, 2) ATTN_DEC_CASE(256, 4) ATTN_DEC_CASE(256, 6) ATTN_DEC_CASE(256, 8) ATTN_DEC_CASE(256, 16)
}

/* one threadgroup: (m, l) of every partial -> threadgroup memory, per-head weights,
 * then each thread merges two outputs at a time with all n_split rows in flight */
kernel void attn_merge(
    device const float *partials [[buffer(0)]],
    device half *att [[buffer(1)]],
    constant nn_attn_dec_args &a [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]) {
    const int D = a.D, ns = a.n_split, stride = 2 + D, sstride = a.n_heads * stride, nout = a.n_heads * D;
    threadgroup float wgt[NN_ATTN_MAX_SPLIT * 64], wl[NN_ATTN_MAX_SPLIT * 64], inv_l[64];
    for (int i = (int)tid; i < a.n_heads * ns; i += (int)tpg) {
        const int h = i / ns, s = i - h * ns;
        device const float *p = partials + (s * a.n_heads + h) * stride;
        wgt[h * NN_ATTN_MAX_SPLIT + s] = p[0];
        wl[h * NN_ATTN_MAX_SPLIT + s] = p[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int h = (int)tid; h < a.n_heads; h += (int)tpg) {
        threadgroup float *w = wgt + h * NN_ATTN_MAX_SPLIT;
        float M = ATTN_NEG;
        for (int s = 0; s < ns; s++) M = max(M, w[s]);
        float Ls = 0.0f;
        for (int s = 0; s < ns; s++) {
            const float e = exp(w[s] - M);
            Ls = fma(wl[h * NN_ATTN_MAX_SPLIT + s], e, Ls);
            w[s] = e;
        }
        inv_l[h] = 1.0f / Ls;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = (int)tid; idx < nout; idx += 2 * (int)tpg) {
        const int idx2 = idx + (int)tpg;
        const bool two = idx2 < nout;
        const int h = idx / D, d = idx - h * D;
        const int h2 = two ? idx2 / D : h, d2 = two ? idx2 - h2 * D : d;
        device const float *po = partials + h * stride + 2 + d;
        device const float *po2 = partials + h2 * stride + 2 + d2;
        float o[NN_ATTN_MAX_SPLIT], o2[NN_ATTN_MAX_SPLIT];
        UNROLL for (int s = 0; s < NN_ATTN_MAX_SPLIT; s++) {
            o[s] = s < ns ? po[s * sstride] : 0.0f;
            o2[s] = s < ns ? po2[s * sstride] : 0.0f;
        }
        float O = 0.0f, O2 = 0.0f;
        UNROLL for (int s = 0; s < NN_ATTN_MAX_SPLIT; s++) {
            const float w = s < ns ? wgt[h * NN_ATTN_MAX_SPLIT + s] : 0.0f;
            const float w2 = s < ns ? wgt[h2 * NN_ATTN_MAX_SPLIT + s] : 0.0f;
            O = fma(o[s], w, O);
            O2 = fma(o2[s], w2, O2);
        }
        att[idx] = (half)(O * inv_l[h]);
        if (two) att[idx2] = (half)(O2 * inv_l[h2]);
    }
}
