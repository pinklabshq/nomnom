#include "gpu/kernels/gemm.h"
#include "gpu/kernels/moe.h"

constant int fc_pf_qfmt [[function_constant(NN_FC_PF_QFMT)]];

/* router's selection (moe.h route_select) for one token per threadgroup, from logits computed by a GEMM */
kernel void route_T(device const float *z [[buffer(NN_ROUTET_BUF_Z)]],
                    device const float *bias [[buffer(NN_ROUTET_BUF_BIAS)]],
                    device int *ids [[buffer(NN_ROUTET_BUF_IDS)]],
                    device float *wout [[buffer(NN_ROUTET_BUF_W)]],
                    constant nn_routet_args &a [[buffer(NN_ROUTET_BUF_ARGS)]],
                    uint t [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float pm[NN_ROUTER_TG / 32], ssel[NN_MOE_MAX_K];
    threadgroup uint pi[NN_ROUTER_TG / 32], pc[NN_ROUTER_TG / 32];
    const bool live = (int)tid < a.E;
    const float st = live ? precise::divide(1.0f, 1.0f + precise::exp(-z[(long)t * a.ldz + tid])) : 0.0f;
    const float vt = live ? st + bias[tid] : -FLT_MAX;
    const int slot = route_select(st, vt, a.k, pf_mutate == NN_PFM_ROUTE, pm, pi, pc, ssel, tid, sg, lane);
    if (slot >= 0) ids[t * (uint)a.k + (uint)slot] = (int)tid;
    if (tid == 0) {
        const float den = route_denom(ssel, a.k);
        for (int j = 0; j < a.k; j++) wout[t * (uint)a.k + (uint)j] = precise::divide(ssel[j], den) * a.route_scale;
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
 * The simdgroups sit side by side along the weight rows, each 8 MI x 32 with MI = ceil(entries / 8):
 * the MMA work an expert with few tokens wastes stays small. */
static_assert(NN_MOET_TG == NN_MOET_BN && NN_MOET_BM == 32, "simdgroups side by side; MI 1 to 4");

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
                          constant nn_moet_args &a,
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
            const float g = bf16_round(f * v[0]), u = bf16_round(f * v[1]);
            act[(long)(p0 + r) * I + col / 2] = mt_bits(pf_mutate == NN_PFM_W13 ? moe_act(u, g) : moe_act(g, u));
        }
    }
}

template <int FMT, int MI>
static inline void mt_w2(device const uchar *w,
                         device const float *factor,
                         device const int *list,
                         device const int4 *tiles,
                         constant nn_moet_args &a,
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

/* the instantiation of a tile's MI (1 to 4) */
template <int FMT>
static inline void mt_w13_fill(int mi,
                               device const uchar *w,
                               device const float *factor,
                               device const int *list,
                               device const int4 *tiles,
                               constant nn_moet_args &a,
                               device const float *y,
                               device ushort *act,
                               threadgroup bfloat *xs,
                               threadgroup bfloat *ws,
                               uint2 tg,
                               uint tid,
                               uint sg,
                               uint lane) {
    if (mi == 1) mt_w13<FMT, 1>(w, factor, list, tiles, a, y, act, xs, ws, tg, tid, sg, lane);
    else if (mi == 2) mt_w13<FMT, 2>(w, factor, list, tiles, a, y, act, xs, ws, tg, tid, sg, lane);
    else if (mi == 3) mt_w13<FMT, 3>(w, factor, list, tiles, a, y, act, xs, ws, tg, tid, sg, lane);
    else mt_w13<FMT, 4>(w, factor, list, tiles, a, y, act, xs, ws, tg, tid, sg, lane);
}

template <int FMT>
static inline void mt_w2_fill(int mi,
                              device const uchar *w,
                              device const float *factor,
                              device const int *list,
                              device const int4 *tiles,
                              constant nn_moet_args &a,
                              device const ushort *act,
                              device ushort *dout,
                              threadgroup bfloat *xs,
                              threadgroup bfloat *ws,
                              uint2 tg,
                              uint tid,
                              uint sg,
                              uint lane) {
    if (mi == 1) mt_w2<FMT, 1>(w, factor, list, tiles, a, act, dout, xs, ws, tg, tid, sg, lane);
    else if (mi == 2) mt_w2<FMT, 2>(w, factor, list, tiles, a, act, dout, xs, ws, tg, tid, sg, lane);
    else if (mi == 3) mt_w2<FMT, 3>(w, factor, list, tiles, a, act, dout, xs, ws, tg, tid, sg, lane);
    else mt_w2<FMT, 4>(w, factor, list, tiles, a, act, dout, xs, ws, tg, tid, sg, lane);
}

kernel void moe_w13_T(device const uchar *w [[buffer(NN_MOET_BUF_W)]],
                      device const float *factor [[buffer(NN_MOET_BUF_FACTOR)]],
                      device const int *list [[buffer(NN_MOET_BUF_LIST)]],
                      device const int4 *tiles [[buffer(NN_MOET_BUF_TILES)]],
                      device const nn_moe_group_hdr &hdr [[buffer(NN_MOET_BUF_HDR)]],
                      device const float *y [[buffer(NN_MOET_BUF_X)]],
                      device ushort *act [[buffer(NN_MOET_BUF_OUT)]],
                      constant nn_moet_args &a [[buffer(NN_MOET_BUF_ARGS)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    if (tg.x >= hdr.ntiles) return;
    threadgroup bfloat xs[NN_MOET_BM * gm_ld], ws[NN_MOET_BN * gm_ld];
    const int mi = (tiles[tg.x].z + 7) / 8;
    if (fc_pf_qfmt == NN_QFMT_NVFP4)
        mt_w13_fill<NN_QFMT_NVFP4>(mi, w, factor, list, tiles, a, y, act, xs, ws, tg, tid, sg, lane);
    else mt_w13_fill<NN_QFMT_MXFP8>(mi, w, factor, list, tiles, a, y, act, xs, ws, tg, tid, sg, lane);
}

kernel void moe_w2_T(device const uchar *w [[buffer(NN_MOET_BUF_W)]],
                     device const float *factor [[buffer(NN_MOET_BUF_FACTOR)]],
                     device const int *list [[buffer(NN_MOET_BUF_LIST)]],
                     device const int4 *tiles [[buffer(NN_MOET_BUF_TILES)]],
                     device const nn_moe_group_hdr &hdr [[buffer(NN_MOET_BUF_HDR)]],
                     device const ushort *act [[buffer(NN_MOET_BUF_X)]],
                     device ushort *dout [[buffer(NN_MOET_BUF_OUT)]],
                     constant nn_moet_args &a [[buffer(NN_MOET_BUF_ARGS)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    if (tg.x >= hdr.ntiles) return;
    threadgroup bfloat xs[NN_MOET_BM * gm_ld], ws[NN_MOET_BN * gm_ld];
    const int mi = (tiles[tg.x].z + 7) / 8;
    if (fc_pf_qfmt == NN_QFMT_NVFP4)
        mt_w2_fill<NN_QFMT_NVFP4>(mi, w, factor, list, tiles, a, act, dout, xs, ws, tg, tid, sg, lane);
    else mt_w2_fill<NN_QFMT_MXFP8>(mi, w, factor, list, tiles, a, act, dout, xs, ws, tg, tid, sg, lane);
}

kernel void moe_sum(device const ushort4 *dout [[buffer(NN_MOET_BUF_X)]],
                    device const float *rw [[buffer(NN_MOET_BUF_RW)]],
                    device float *out [[buffer(NN_MOET_BUF_OUT)]],
                    constant nn_moet_args &a [[buffer(NN_MOET_BUF_ARGS)]],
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
