#include "gpu/kernels/gemm.h"
#include "gpu/kernels/sconv.h"

/* P3, as qkv_clip in qkv_post.metal */
static inline float ap_clip(float x, float ss, float theta) {
    return x * min(precise::divide(theta, precise::sqrt(ss) + 1e-6f), 1.0f);
}

/* qr_post for token t of the chunk: one threadgroup per (head, token) */
kernel void qr_post_T(device const float *qin [[buffer(NN_QR_BUF_QIN)]],
                      device const float *rin [[buffer(NN_QR_BUF_RIN)]],
                      device const bfloat *qscale [[buffer(NN_QR_BUF_QSCALE)]],
                      device const bfloat *rscale [[buffer(NN_QR_BUF_RSCALE)]],
                      device float *q [[buffer(NN_QRT_BUF_Q)]],
                      device float *r [[buffer(NN_QRT_BUF_R)]],
                      constant nn_qrt_args &a [[buffer(NN_QRT_BUF_ARGS)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint2 tid [[thread_position_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x, t = tg.y, d = (uint)a.d, R = (uint)a.R, ti = tid.x;
    /* M:215-220: f32 math on the query position */
    const float tau = 1.0f + a.alpha * precise::log(max(precise::divide((float)(a.t0 + (int)t + 1), a.n_floor), 1.0f));
    const float qv = qin[(long)t * a.ldqin + h * d + ti] * float(qscale[(pf_mutate == NN_PFM_QR ? 0 : h) * d + ti]);
    threadgroup float part[32];
    const float s = simd_sum(qv * qv);
    if (lane == 0) part[sg] = s;
    if (sg == 0) {
        float rv = lane < R ? rin[(long)t * a.ldrin + h * R + lane] * float(rscale[h * R + lane]) : 0.0f;
        rv = bf16_round(ap_clip(rv, simd_sum(rv * rv), a.theta_rel));
        if (a.log_scale) rv = bf16_round(rv * tau);
        if (lane < R) r[(long)t * a.ldr + h * R + lane] = rv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = 0;
    for (uint i = 0; i < d / 32; i++) ss += part[i];
    float qo = bf16_round(ap_clip(qv, ss, a.theta_qk));
    if (a.log_scale) qo = bf16_round(qo * tau);
    q[(long)t * a.ldq + h * d + ti] = qo;
}

/* kv_post for a run of NN_KVT_TOK tokens: a thread owns one channel and slides the conv window along
 * the run; per token the head's d channels meet for the clip or RMS. Only the first run reads the
 * conv state, and the same threads then rewrite it, so no other threadgroup races with the update. */
kernel void kv_post_T(device const float *xk [[buffer(NN_KV_BUF_XK)]],
                      device const float *xv [[buffer(NN_KV_BUF_XV)]],
                      device const bfloat *wk [[buffer(NN_KV_BUF_WK)]],
                      device const bfloat *wv [[buffer(NN_KV_BUF_WV)]],
                      device const float *dk [[buffer(NN_KV_BUF_DK)]],
                      device const float *dv [[buffer(NN_KV_BUF_DV)]],
                      device float *sk [[buffer(NN_KV_BUF_SK)]],
                      device float *sv [[buffer(NN_KV_BUF_SV)]],
                      device ushort *kc [[buffer(NN_KV_BUF_K)]],
                      device ushort *vc [[buffer(NN_KV_BUF_V)]],
                      constant nn_kvt_args &a [[buffer(NN_KV_BUF_ARGS)]],
                      uint3 tg [[threadgroup_position_in_grid]],
                      uint3 tid [[thread_position_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const bool is_v = tg.y == 1;
    const uint g = tg.x, ti = tid.x, d = (uint)a.d, C = (uint)a.G * d, c = g * d + ti;
    const int T = a.T, t_first = (int)tg.z * NN_KVT_TOK, t_end = min(t_first + NN_KVT_TOK, T);
    device const float *x = (is_v ? xv : xk) + c;
    device const bfloat *w = is_v ? wv : wk;
    device float *st = is_v ? sv : sk;
    device const float *dl = (is_v ? dv : dk) + g * 4;

    /* input j of the chunk; j < 0 reaches back into the conv state (row 3 + j) */
    auto input = [&](int j) { return j >= 0 ? x[(long)j * a.ldx] : st[(uint)(3 + j) * C + c]; };
    float xm3 = input(t_first - 3), xm2 = input(t_first - 2), xm1 = input(t_first - 1);
    if (t_first == 0) {
        const float n0 = input(T - 3), n1 = input(T - 2), n2 = input(T - 1);
        st[c] = n0;
        st[C + c] = n1;
        st[2 * C + c] = n2;
    }

    float4 ws = 0;
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    if (a.dynamic) {
        s0 = float(w[c]);
        s1 = float(w[C + c]);
        s2 = float(w[2 * C + c]);
        s3 = float(w[3 * C + c]);
    } else {
        ws = float4(((device const bfloat4 *)w)[c]);
        if (pf_mutate == NN_PFM_KV) ws = ws.wzyx;
    }
    device ushort *cache = (is_v ? vc : kc) + ((ulong)g * (uint)a.crows) * d + ti;
    threadgroup float part[2][32];
    for (int t = t_first; t < t_end; t++) {
        const float xt = x[(long)t * a.ldx];
        float y;
        if (a.dynamic) {
            /* P8, ambiguities 7-8: lag 0 is the current token, taps shared per kv head, scale 1/3 */
            device const float *dt = dl + (long)t * a.ldd;
            const float w0 = s0 + dt[0], w1 = s1 + dt[1], w2 = s2 + dt[2], w3 = s3 + dt[3];
            y = bf16_round(precise::divide(w0 * xt + w1 * xm1 + w2 * xm2 + w3 * xm3 + xt, 3.0f));
        } else {
            y = sconv_p7(ws, xm3, xm2, xm1, xt, xt);
        }
        xm3 = xm2;
        xm2 = xm1;
        xm1 = xt;
        /* parts alternate by token, so one barrier per token suffices */
        const float sy = simd_sum(y * y);
        if (lane == 0) part[t & 1][sg] = sy;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ss = 0;
        for (uint i = 0; i < d / 32; i++) ss += part[t & 1][i];
        const float o = bf16_round(is_v ? y * precise::rsqrt(ss / (float)d + a.eps) : ap_clip(y, ss, a.theta));
        cache[(ulong)t * d] = (ushort)(as_type<uint>(o) >> 16);
    }
}

/* Copies one 16-byte piece of a chunk row into the cache. */
kernel void kv_commit_T(device const uint4 *kc [[buffer(NN_KVC_BUF_KC)]],
                        device const uint4 *vc [[buffer(NN_KVC_BUF_VC)]],
                        device uint4 *k [[buffer(NN_KVC_BUF_K)]],
                        device uint4 *v [[buffer(NN_KVC_BUF_V)]],
                        constant nn_kvc_args &a [[buffer(NN_KVC_BUF_ARGS)]],
                        uint3 tg [[threadgroup_position_in_grid]],
                        uint3 tid [[thread_position_in_threadgroup]]) {
    const int pr = a.d / 8, n = min(a.T, a.rows), i = (int)(tg.x * NN_KVC_TG + tid.x);
    if (i >= n * pr) return;
    const int s = a.t0 + a.T - n + i / pr, part = i % pr, g = (int)tg.y;
    const int w = pf_mutate == NN_PFM_KV_COMMIT && a.window ? a.window + 1 : a.window;
    const long row = w ? s % w : s;
    device const uint4 *src = tg.z ? vc : kc;
    device uint4 *dst = tg.z ? v : k;
    dst[((long)g * a.rows + row) * pr + part] = src[((long)g * a.crows + (s - a.t0)) * pr + part];
}

/* ---- attn_prefill -----------------------------------------------------------------------------
 * Threadgroup (query block, kv head g); simdgroup s owns 8 queries (half s / 3 of the block) of query
 * head 3g + s % 3, all simdgroups sharing the staged keys and values. S = Q K^T and O += P V run on
 * simdgroup matrices: q, k, p and v are bf16 values, so products are exact and sums f32 (§6).
 * As in attn_dec, the probabilities are rounded to bf16 after normalization (M:134-135), which needs
 * each row's final max and denominator first: pass 1 runs the keys for them (online, on the rounded
 * logits), pass 2 recomputes the same logits and accumulates bf16(exp(l - M) / Z) V. */
constant constexpr int ap_kb = 32;                /* keys per block */
constant constexpr int ap_nd = ap_kb + NN_APF_QB; /* distances one key block spans for the block */
constant constexpr float ap_low = -1.0e30f;       /* fast math: no infinities; logits are bounded (§3.3) */
static_assert(NN_APF_TG == 32 * 2 * NN_ATTN_GROUP && NN_APF_QB == 16, "two halves of 8 queries per head");

static inline int ap_first_key(int t, int window) { return window && t >= window ? t - window + 1 : 0; }

/* stage keys kb .. kb + ap_kb - 1 of head g (zeros past hi) from the cache or the chunk */
static inline void ap_stage(device const uint4 *cache,
                            device const uint4 *chunk,
                            threadgroup bfloat *dst,
                            constant nn_apf_args &a,
                            int g,
                            int kb,
                            int hi,
                            int ld,
                            uint tid) {
    const int pr = a.d / 8;
    for (int u = (int)tid; u < ap_kb * pr; u += NN_APF_TG) {
        const int i = u / pr, part = u % pr, s = kb + i;
        uint4 v = 0;
        if (s <= hi) {
            const long row =
                s < a.t0 ? ((long)g * a.rows + (a.window ? s % a.window : s)) : ((long)g * a.crows + (s - a.t0));
            v = (s < a.t0 ? cache : chunk)[row * pr + part];
        }
        *(threadgroup uint4 *)(dst + i * ld + 8 * part) = v;
    }
}

template <int DF>
static inline void ap_body(device const float *q,
                           device const float *r,
                           device const bfloat *proj,
                           device const float *sink,
                           device const float *gate,
                           device const uint4 *kcache,
                           device const uint4 *vcache,
                           device const uint4 *kchunk,
                           device const uint4 *vchunk,
                           device float *out,
                           constant nn_apf_args &a,
                           threadgroup bfloat *ks,
                           threadgroup bfloat *vs,
                           threadgroup float *pj,
                           uint2 tg,
                           uint tid,
                           uint sg,
                           uint lane) {
    constexpr int d = 8 * DF, ld = d + 8;
    const int g = (int)tg.y, h = g * NN_ATTN_GROUP + (int)sg % NN_ATTN_GROUP, R = a.R;
    const int fr = gm_frag_row(lane), fc = gm_frag_col(lane);
    const int tq0 = a.t0 + (int)tg.x * NN_APF_QB, tlast = min(tq0 + NN_APF_QB - 1, a.t0 + a.T - 1);
    const int tq = tq0 + (int)(sg / NN_ATTN_GROUP) * 8 + fr, t = min(tq, tlast), ri = t - a.t0;
    const int wm = pf_mutate == NN_PFM_ATTN && a.window ? a.window + 1 : a.window;
    const int s0 = ap_first_key(t, wm), lo = ap_first_key(tq0, wm);

    simdgroup_bfloat8x8 qf[DF];
#pragma clang loop unroll(full)
    for (int f = 0; f < DF; f++) {
        const float2 v = *(device const float2 *)(q + (long)ri * a.ldq + h * d + 8 * f + fc);
        reinterpret_cast<thread vec<bfloat, 2> &>(qf[f].thread_elements()) = vec<bfloat, 2>(bfloat(v.x), bfloat(v.y));
    }
    float rr[16];
#pragma clang loop unroll(full)
    for (int j = 0; j < 16; j++) rr[j] = j < R ? r[(long)ri * a.ldr + h * R + j] : 0.0f;
    const float sk = sink[(long)ri * a.ldsink + h];

    /* this lane's logits of key block kb: columns 8c + fc + e */
    auto logits = [&](int kb, thread float *lg, thread bool *ok) {
        const int dmin = tq0 - kb - (ap_kb - 1);
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; c++) {
            simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
#pragma clang loop unroll(full)
            for (int f = 0; f < DF; f++) {
                simdgroup_bfloat8x8 kf;
                simdgroup_load(kf, ks + 8 * c * ld + 8 * f, ld, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, qf[f], kf, acc);
            }
            const auto v = acc.thread_elements();
#pragma clang loop unroll(full)
            for (int e = 0; e < 2; e++) {
                const int s = kb + 8 * c + fc + e, dist = t - s;
                /* the bias as qr_post's lrel, f32 over j in order, then bf16 (M:263); none at
                 * distance >= X (M:268-270) */
                float b = 0;
                if (dist < a.X) {
                    threadgroup const float *pr = pj + (dist - dmin) * 16;
#pragma clang loop unroll(full)
                    for (int j = 0; j < 16; j++) b += rr[j] * pr[j];
                }
                const float l = bf16_round(bf16_round(bf16_round(v[e]) * a.scale) + bf16_round(b));
                ok[2 * c + e] = s >= s0 && s <= t;
                lg[2 * c + e] = l;
            }
        }
    };

    /* proj[:, dist] for the block's distances, as rows of 16 (zeros past R or outside [0, X)) */
    auto stage_proj = [&](int kb) {
        const int dmin = tq0 - kb - (ap_kb - 1);
        for (int u = (int)tid; u < ap_nd * 16; u += NN_APF_TG) {
            const int i = u / 16, j = u % 16, dist = dmin + i;
            pj[u] = j < R && dist >= 0 && dist < a.X ? float(proj[j * a.X + dist]) : 0.0f;
        }
    };

    float m = ap_low, l = 0;
    for (int kb = lo; kb <= tlast; kb += ap_kb) {
        ap_stage(kcache, kchunk, ks, a, g, kb, tlast, ld, tid);
        stage_proj(kb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float lg[8];
        bool ok[8];
        logits(kb, lg, ok);
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; i++) {
            if (!ok[i]) continue;
            if (lg[i] > m) {
                l = l * precise::exp(m - lg[i]) + 1.0f;
                m = lg[i];
            } else {
                l += precise::exp(lg[i] - m);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    /* the four lanes of a row differ in lane bits 0 and 3 */
    float M = max(simd_shuffle_xor(m, (ushort)1), m);
    M = max(simd_shuffle_xor(M, (ushort)8), M);
    float Z = l * precise::exp(m - M);
    Z += simd_shuffle_xor(Z, (ushort)1);
    Z += simd_shuffle_xor(Z, (ushort)8);
    const float Mf = max(M, sk);
    Z = Z * precise::exp(M - Mf) + precise::exp(sk - Mf);

    simdgroup_float8x8 of[DF];
#pragma clang loop unroll(full)
    for (int f = 0; f < DF; f++) of[f] = simdgroup_float8x8(0.0f);
    for (int kb = lo; kb <= tlast; kb += ap_kb) {
        ap_stage(kcache, kchunk, ks, a, g, kb, tlast, ld, tid);
        ap_stage(vcache, vchunk, vs, a, g, kb, tlast, ld, tid);
        stage_proj(kb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float lg[8];
        bool ok[8];
        logits(kb, lg, ok);
        simdgroup_bfloat8x8 pf[4];
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; c++) {
            float2 p;
#pragma clang loop unroll(full)
            for (int e = 0; e < 2; e++)
                p[e] = ok[2 * c + e] ? bf16_round(precise::divide(precise::exp(lg[2 * c + e] - Mf), Z)) : 0.0f;
            reinterpret_cast<thread vec<bfloat, 2> &>(pf[c].thread_elements()) =
                vec<bfloat, 2>(bfloat(p.x), bfloat(p.y));
        }
#pragma clang loop unroll(full)
        for (int f = 0; f < DF; f++)
#pragma clang loop unroll(full)
            for (int c = 0; c < 4; c++) {
                simdgroup_bfloat8x8 vf;
                simdgroup_load(vf, vs + 8 * c * ld + 8 * f, ld);
                simdgroup_multiply_accumulate(of[f], pf[c], vf, of[f]);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tq > tlast) return;
#pragma clang loop unroll(full)
    for (int f = 0; f < DF; f++) {
        const auto v = of[f].thread_elements();
        const long o = (long)ri * a.ldo + h * d + 8 * f + fc;
        const float2 gt = *(device const float2 *)(gate + (long)ri * a.ldgate + h * d + 8 * f + fc);
#pragma clang loop unroll(full)
        for (int e = 0; e < 2; e++) /* M:541-542: bf16 attention output times an f32 sigmoid gate, rounded to bf16 */
            out[o + e] = bf16_round(bf16_round(v[e]) * precise::divide(1.0f, 1.0f + precise::exp(-gt[e])));
    }
}

kernel void attn_prefill(device const float *q [[buffer(NN_APF_BUF_Q)]],
                         device const float *r [[buffer(NN_APF_BUF_R)]],
                         device const bfloat *proj [[buffer(NN_APF_BUF_PROJ)]],
                         device const float *sink [[buffer(NN_APF_BUF_SINK)]],
                         device const float *gate [[buffer(NN_APF_BUF_GATE)]],
                         device const uint4 *kcache [[buffer(NN_APF_BUF_K)]],
                         device const uint4 *vcache [[buffer(NN_APF_BUF_V)]],
                         device const uint4 *kchunk [[buffer(NN_APF_BUF_KC)]],
                         device const uint4 *vchunk [[buffer(NN_APF_BUF_VC)]],
                         device float *out [[buffer(NN_APF_BUF_OUT)]],
                         constant nn_apf_args &a [[buffer(NN_APF_BUF_ARGS)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat ks[ap_kb * (128 + 8)], vs[ap_kb * (128 + 8)];
    threadgroup float pj[ap_nd * 16];
    if (a.d == 128)
        ap_body<16>(q, r, proj, sink, gate, kcache, vcache, kchunk, vchunk, out, a, ks, vs, pj, tg, tid, sg, lane);
    else if (a.d == 64)
        ap_body<8>(q, r, proj, sink, gate, kcache, vcache, kchunk, vchunk, out, a, ks, vs, pj, tg, tid, sg, lane);
    else ap_body<4>(q, r, proj, sink, gate, kcache, vcache, kchunk, vchunk, out, a, ks, vs, pj, tg, tid, sg, lane);
}
