#include "gpu/kernels/gemm.h"

constant int fc_pf_qfmt [[function_constant(NN_FC_PF_QFMT)]];

/* router's selection (router.metal) for one token per threadgroup, from logits computed by a GEMM */
kernel void route_T(device const float *z [[buffer(NN_ROUTET_BUF_Z)]],
                    device const float *bias [[buffer(NN_ROUTET_BUF_BIAS)]],
                    device int *ids [[buffer(NN_ROUTET_BUF_IDS)]],
                    device float *wout [[buffer(NN_ROUTET_BUF_W)]],
                    constant nn_route_t_args &a [[buffer(NN_ROUTET_BUF_ARGS)]],
                    uint t [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float pm[NN_ROUTER_TG / 32], ssel[NN_MOE_MAX_K];
    threadgroup uint pi[NN_ROUTER_TG / 32], pc[NN_ROUTER_TG / 32];
    static_assert(NN_ROUTER_TG >= NN_ROUTER_MAX_E, "one thread per expert");
    const bool live = (int)tid < a.E;
    const float st = live ? precise::divide(1.0f, 1.0f + precise::exp(-z[(long)t * a.ldz + tid])) : 0.0f;
    const float vt = live ? st + bias[tid] : -FLT_MAX;

    /* M2: k rounds of argmax over s + bias, ties to the lower id */
    float cur = vt;
    bool sel = false;
    for (int r = 0; r < a.k; r++) {
        const float m = simd_max(cur);
        const uint idx = simd_min(cur == m ? tid : 0xffffu);
        if (lane == 0) {
            pm[sg] = m;
            pi[sg] = idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bm = pm[0];
        uint bi = pi[0];
        for (uint g = 1; g < NN_ROUTER_TG / 32; g++)
            if (pm[g] > bm) {
                bm = pm[g];
                bi = pi[g];
            }
        if (tid == bi) {
            sel = true;
            cur = -FLT_MAX;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const simd_vote vote = simd_ballot(sel);
    const uint below = popcount((uint)((ulong)vote & ((1ul << lane) - 1)));
    if (lane == 0) pc[sg] = popcount((uint)(ulong)vote);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sel) {
        uint n = below;
        for (uint g = 0; g < sg; g++) n += pc[g];
        ids[t * (uint)a.k + n] = (int)tid;
        /* ambiguity 21: the weights use the unbiased score */
        ssel[n] = pf_mutate == NN_PFM_ROUTE ? vt : st;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float sum = 0;
        for (int j = 0; j < a.k; j++) sum += ssel[j];
        for (int j = 0; j < a.k; j++)
            wout[t * (uint)a.k + (uint)j] = precise::divide(ssel[j], sum + 1e-20f) * a.route_scale;
    }
}

/* Threads (e, part) count and then list expert e's entries among tokens [part T / P, (part + 1) T / P);
 * prefix sums over the parts and the experts place each run, so every list comes out in token order
 * without a sort. */
constant constexpr int mg_parts = NN_MGRP_TG / NN_ROUTER_MAX_E;

kernel void moe_group(device const int *ids [[buffer(NN_MGRP_BUF_IDS)]],
                      device nn_moe_group_hdr &hdr [[buffer(NN_MGRP_BUF_HDR)]],
                      device int *off [[buffer(NN_MGRP_BUF_OFF)]],
                      device int *list [[buffer(NN_MGRP_BUF_LIST)]],
                      device int4 *tiles [[buffer(NN_MGRP_BUF_TILES)]],
                      constant nn_moe_group_args &a [[buffer(NN_MGRP_BUF_ARGS)]],
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int cnt[NN_ROUTER_MAX_E][mg_parts], toff[NN_ROUTER_MAX_E + 1], tbase[NN_ROUTER_MAX_E];
    const int e = (int)tid / mg_parts, part = (int)tid % mg_parts, k = a.k;
    const int t0 = a.T * part / mg_parts, t1 = a.T * (part + 1) / mg_parts;
    int c = 0;
    if (e < a.E)
        for (int p = t0 * k; p < t1 * k; p++) c += ids[p] == e;
    cnt[e][part] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int o = 0, nt = 0;
        for (int i = 0; i < a.E; i++) {
            int n = 0;
            for (int j = 0; j < mg_parts; j++) n += cnt[i][j];
            toff[i] = o;
            tbase[i] = nt;
            o += n;
            nt += (n + NN_MOET_BM - 1) / NN_MOET_BM;
        }
        toff[a.E] = o;
        hdr.ntiles = (uint)nt;
        hdr.grid13[0] = hdr.grid2[0] = (uint)nt;
        hdr.grid13[1] = (uint)a.ncol13;
        hdr.grid2[1] = (uint)a.ncol2;
        hdr.grid13[2] = hdr.grid2[2] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e >= a.E) return;
    int at = toff[e];
    for (int j = 0; j < part; j++) at += cnt[e][j];
    /* the mutation lists each part's entries backwards */
    const bool rev = pf_mutate == NN_PFM_GROUP;
    for (int i = t0 * k; i < t1 * k; i++) {
        const int p = rev ? t0 * k + t1 * k - 1 - i : i;
        if (ids[p] == e) list[at++] = p;
    }
    if (part != 0) return;
    off[e] = toff[e];
    if (e == a.E - 1) off[a.E] = toff[a.E];
    const int n = toff[e + 1] - toff[e];
    for (int b = 0; b * NN_MOET_BM < n; b++)
        tiles[tbase[e] + b] = int4(e, toff[e] + b * NN_MOET_BM, min(NN_MOET_BM, n - b * NN_MOET_BM), 0);
}

static inline ushort mt_bits(float v) { return (ushort)(as_type<uint>(v) >> 16); }

/* A tile is up to NN_MOET_BM entries of one expert against NN_MOET_BN weight rows; its entries are
 * gathered rows of y (w13) or consecutive rows of act (w2), xrow_of(r) giving the X row of tile row r.
 * The simdgroups sit side by side along the weight rows, each 8 MI x 32, and a tile of at most 8
 * entries runs with MI = 1: the MMA work an expert with few tokens wastes stays small. */
static_assert(NN_MOET_TG == NN_MOET_BN && NN_MOET_BM == 16, "simdgroups side by side; MI 1 or 2");

template <int FMT, int MI, typename XT, typename XROW>
static inline void mt_tile(device const uchar *base,
                           uint wo,
                           uint so,
                           int K,
                           int nrows,
                           XROW xrow_of,
                           threadgroup bfloat *xs,
                           threadgroup bfloat *ws,
                           uint col_tile,
                           uint tid,
                           uint sg,
                           thread simdgroup_float8x8 *acc) {
    const gm_wmat W = gm_wmat_at<FMT>(base + wo, base + so, K);
    constexpr int BM = 8 * MI, XU = (BM * gm_upr + NN_MOET_TG - 1) / NN_MOET_TG, WU = NN_MOET_BN * gm_upr / NN_MOET_TG;
    int wrow[WU];
    device const XT *xrow[XU];
    for (int i = 0; i < WU; i++) wrow[i] = min((int)col_tile * NN_MOET_BN + gm_unit_row(tid, i, NN_MOET_TG), nrows - 1);
    for (int i = 0; i < XU; i++) xrow[i] = xrow_of(min(gm_unit_row(tid, i, NN_MOET_TG), BM - 1));
    gm_block<FMT, BM, NN_MOET_BN, NN_MOET_TG, MI>(xrow, wrow, W, K, false, xs, ws, tid, 0, (int)sg * 32, acc);
}

template <int FMT, int MI>
static inline void mt_w13(device const uchar *w,
                          device const float *factor,
                          device const int *list,
                          device const int4 *tiles,
                          constant nn_moe_t_args &a,
                          device const float *y,
                          device ushort *act,
                          threadgroup bfloat *xs,
                          threadgroup bfloat *ws,
                          uint2 tg,
                          uint tid,
                          uint sg,
                          uint lane) {
    const int4 tl = tiles[tg.x];
    const int e = tl.x, p0 = tl.y, n = tl.z, I = a.I;
    device const uchar *base = w + (ulong)e * a.expert_stride;
    simdgroup_float8x8 acc[4 * MI];
    const auto xrow_of = [&](int r) { return y + (long)(list[p0 + min(r, n - 1)] / a.k) * a.ldx; };
    mt_tile<FMT, MI, float>(base, a.w13_off, a.w13_scale_off, a.D, 2 * I, xrow_of, xs, ws, tg.y, tid, sg, acc);

    /* lane holds columns c, c + 1 with c even: rows 2i (gate) and 2i + 1 (up) of one entry (ambiguity 6) */
    const int fr = gm_frag_row(lane), fc = gm_frag_col(lane);
    const float f = FMT == NN_QFMT_NVFP4 ? factor[e] : 1.0f;
#pragma clang loop unroll(full)
    for (int i = 0; i < MI; i++) {
        const int r = 8 * i + fr;
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; j++) {
            const int col = (int)tg.y * NN_MOET_BN + (int)sg * 32 + 8 * j + fc;
            if (r >= n || col >= 2 * I) continue;
            const auto v = acc[4 * i + j].thread_elements();
            /* §6: the expert GEMM output is bf16; the activation runs in f32 on it and rounds (M:768-771) */
            float g = bf16_round(f * v[0]), u = bf16_round(f * v[1]);
            if (pf_mutate == NN_PFM_W13) {
                const float t = g;
                g = u;
                u = t;
            }
            const float gc = 4.0f * precise::tanh(precise::divide(g, 4.0f));
            const float uc = 25.0f * precise::tanh(precise::divide(u, 25.0f));
            act[(long)(p0 + r) * I + col / 2] =
                mt_bits(bf16_round(gc * precise::divide(1.0f, 1.0f + precise::exp(-g)) * uc));
        }
    }
}

template <int FMT, int MI>
static inline void mt_w2(device const uchar *w,
                         device const float *factor,
                         device const int *list,
                         device const int4 *tiles,
                         constant nn_moe_t_args &a,
                         device const ushort *act,
                         device ushort *dout,
                         threadgroup bfloat *xs,
                         threadgroup bfloat *ws,
                         uint2 tg,
                         uint tid,
                         uint sg,
                         uint lane) {
    const int4 tl = tiles[tg.x];
    const int e = tl.x, p0 = tl.y, n = tl.z, D = a.D;
    device const uchar *base = w + (ulong)e * a.expert_stride;
    simdgroup_float8x8 acc[4 * MI];
    const auto xrow_of = [&](int r) { return act + (long)(p0 + min(r, n - 1)) * a.I; };
    mt_tile<FMT, MI, ushort>(base, a.w2_off, a.w2_scale_off, a.I, D, xrow_of, xs, ws, tg.y, tid, sg, acc);

    const int fr = gm_frag_row(lane), fc = gm_frag_col(lane);
    const float f = FMT == NN_QFMT_NVFP4 ? factor[e] : 1.0f;
#pragma clang loop unroll(full)
    for (int i = 0; i < MI; i++) {
        const int r = 8 * i + fr;
        device ushort *orow = dout + (long)list[p0 + min(r, n - 1)] * D;
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; j++) {
            const int col = (int)tg.y * NN_MOET_BN + (int)sg * 32 + 8 * j + fc;
            if (r >= n || col >= D) continue;
            const auto v = acc[4 * i + j].thread_elements();
/* §6: each expert's down projection is a bf16 GEMM output before the f32 weighting; the
 * mutation truncates instead */
#pragma clang loop unroll(full)
            for (int k = 0; k < 2; k++)
                orow[col + k] = mt_bits(pf_mutate == NN_PFM_W2 ? f * v[k] : bf16_round(f * v[k]));
        }
    }
}

kernel void moe_w13_T(device const uchar *w [[buffer(NN_MOET_BUF_W)]],
                      device const float *factor [[buffer(NN_MOET_BUF_FACTOR)]],
                      device const int *list [[buffer(NN_MOET_BUF_LIST)]],
                      device const int4 *tiles [[buffer(NN_MOET_BUF_TILES)]],
                      device const nn_moe_group_hdr &hdr [[buffer(NN_MOET_BUF_HDR)]],
                      device const float *y [[buffer(NN_MOET_BUF_X)]],
                      device ushort *act [[buffer(NN_MOET_BUF_OUT)]],
                      constant nn_moe_t_args &a [[buffer(NN_MOET_BUF_ARGS)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    if (tg.x >= hdr.ntiles) return;
    threadgroup bfloat xs[NN_MOET_BM * gm_ld], ws[NN_MOET_BN * gm_ld];
    const bool two = tiles[tg.x].z > 8;
    if (fc_pf_qfmt == NN_QFMT_NVFP4) {
        if (two) mt_w13<NN_QFMT_NVFP4, 2>(w, factor, list, tiles, a, y, act, xs, ws, tg, tid, sg, lane);
        else mt_w13<NN_QFMT_NVFP4, 1>(w, factor, list, tiles, a, y, act, xs, ws, tg, tid, sg, lane);
    } else {
        if (two) mt_w13<NN_QFMT_MXFP8, 2>(w, factor, list, tiles, a, y, act, xs, ws, tg, tid, sg, lane);
        else mt_w13<NN_QFMT_MXFP8, 1>(w, factor, list, tiles, a, y, act, xs, ws, tg, tid, sg, lane);
    }
}

kernel void moe_w2_T(device const uchar *w [[buffer(NN_MOET_BUF_W)]],
                     device const float *factor [[buffer(NN_MOET_BUF_FACTOR)]],
                     device const int *list [[buffer(NN_MOET_BUF_LIST)]],
                     device const int4 *tiles [[buffer(NN_MOET_BUF_TILES)]],
                     device const nn_moe_group_hdr &hdr [[buffer(NN_MOET_BUF_HDR)]],
                     device const ushort *act [[buffer(NN_MOET_BUF_X)]],
                     device ushort *dout [[buffer(NN_MOET_BUF_OUT)]],
                     constant nn_moe_t_args &a [[buffer(NN_MOET_BUF_ARGS)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    if (tg.x >= hdr.ntiles) return;
    threadgroup bfloat xs[NN_MOET_BM * gm_ld], ws[NN_MOET_BN * gm_ld];
    const bool two = tiles[tg.x].z > 8;
    if (fc_pf_qfmt == NN_QFMT_NVFP4) {
        if (two) mt_w2<NN_QFMT_NVFP4, 2>(w, factor, list, tiles, a, act, dout, xs, ws, tg, tid, sg, lane);
        else mt_w2<NN_QFMT_NVFP4, 1>(w, factor, list, tiles, a, act, dout, xs, ws, tg, tid, sg, lane);
    } else {
        if (two) mt_w2<NN_QFMT_MXFP8, 2>(w, factor, list, tiles, a, act, dout, xs, ws, tg, tid, sg, lane);
        else mt_w2<NN_QFMT_MXFP8, 1>(w, factor, list, tiles, a, act, dout, xs, ws, tg, tid, sg, lane);
    }
}

kernel void moe_sum_T(device const ushort4 *dout [[buffer(NN_MOET_BUF_X)]],
                      device const float *rw [[buffer(NN_MOET_BUF_RW)]],
                      device float *out [[buffer(NN_MOET_BUF_OUT)]],
                      constant nn_moe_t_args &a [[buffer(NN_MOET_BUF_ARGS)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    const uint c4 = tg.x * NN_MOE_SUM_TG + tid, t = tg.y, D4 = (uint)a.D / 4, k = (uint)a.k;
    if (c4 >= D4) return;
    float4 o = 0;
    for (uint j = 0; j < k; j++) {
        const ushort4 b = dout[(t * k + j) * D4 + c4];
        o += rw[t * k + j] * float4(as_type<float>((uint)b.x << 16), as_type<float>((uint)b.y << 16),
                                    as_type<float>((uint)b.z << 16), as_type<float>((uint)b.w << 16));
    }
    ((device float4 *)(out + (long)t * a.ldo))[c4] = pf_mutate == NN_PFM_MOE_SUM ? o : bf16_round(o);
}
