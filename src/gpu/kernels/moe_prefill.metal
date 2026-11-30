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
    if (!route_prune) {
        if (slot >= 0) ids[t * (uint)a.k + (uint)slot] = (int)tid;
        if (tid == 0) {
            const float den = route_denom(ssel, a.k);
            for (int j = 0; j < a.k; j++) wout[t * (uint)a.k + (uint)j] = precise::divide(ssel[j], den) * a.route_scale;
        }
        return;
    }
    threadgroup float wsel[NN_MOE_MAX_K];
    threadgroup uint keep;
    if (tid == 0) {
        const float den = route_denom(ssel, a.k);
        for (int j = 0; j < a.k; j++) wsel[j] = precise::divide(ssel[j], den) * a.route_scale;
        keep = route_keep(wsel, a.k, a.keep_k, a.min_rel, a.min_abs, a.mass);
        float tot = 0, kt = 0;
        for (int j = 0; j < a.k; j++) {
            tot += wsel[j];
            kt += keep >> j & 1u ? wsel[j] : 0.0f;
        }
        const float sc = a.renorm ? precise::divide(tot, kt) : 1.0f;
        for (int j = 0; j < a.k; j++) wout[t * (uint)a.k + (uint)j] = keep >> j & 1u ? wsel[j] * sc : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot >= 0) ids[t * (uint)a.k + (uint)slot] = keep >> slot & 1u ? (int)tid : -1;
}

/* Simdgroup g owns part g of the entries (a contiguous range) and takes it 32 at a time, one entry per
 * lane: it counts each expert's entries, then lists them, a lane placing its entry after the earlier
 * lanes' entries of the same expert. Prefix sums over the parts and the experts place each run, so
 * every list comes out in entry (token) order without a sort. */
constant constexpr int mg_parts = NN_MGRP_TG / 32;

kernel void moe_group(device const int *ids [[buffer(NN_MGRP_BUF_IDS)]],
                      device nn_moe_group_hdr &hdr [[buffer(NN_MGRP_BUF_HDR)]],
                      device int *off [[buffer(NN_MGRP_BUF_OFF)]],
                      device int *list [[buffer(NN_MGRP_BUF_LIST)]],
                      device int4 *tiles [[buffer(NN_MGRP_BUF_TILES)]],
                      constant nn_moe_group_args &a [[buffer(NN_MGRP_BUF_ARGS)]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_int cnt[mg_parts][NN_ROUTER_MAX_E];
    threadgroup int toff[NN_ROUTER_MAX_E + 1], tbase[NN_ROUTER_MAX_E + 1], gsum[NN_ROUTER_MAX_E / 32][2];
    const int n_ent = a.T * a.k, p0 = n_ent * (int)sg / mg_parts, p1 = n_ent * ((int)sg + 1) / mg_parts;
    for (int i = (int)tid; i < mg_parts * NN_ROUTER_MAX_E; i += NN_MGRP_TG)
        atomic_store_explicit(&cnt[0][0] + i, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c0 = p0; c0 < p1; c0 += 32) {
        const int p = c0 + (int)lane;
        if (p < p1 && !(route_prune && ids[p] < 0))
            atomic_fetch_add_explicit(&cnt[sg][ids[p]], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* thread e < NN_ROUTER_MAX_E turns expert e's part counts into starts and scans the totals and tile
     * counts over the experts */
    const int e = (int)tid;
    int n = 0, nt = 0, o = 0, ot = 0;
    if (e < NN_ROUTER_MAX_E) {
        for (int j = 0; j < mg_parts; j++) {
            const int c = atomic_load_explicit(&cnt[j][e], memory_order_relaxed);
            atomic_store_explicit(&cnt[j][e], n, memory_order_relaxed);
            n += c;
        }
        nt = (n + NN_MOET_BM - 1) / NN_MOET_BM;
        o = simd_prefix_exclusive_sum(n);
        ot = simd_prefix_exclusive_sum(nt);
        if (lane == 31) {
            gsum[sg][0] = o + n;
            gsum[sg][1] = ot + nt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e < NN_ROUTER_MAX_E) {
        for (uint g = 0; g < sg; g++) {
            o += gsum[g][0];
            ot += gsum[g][1];
        }
        toff[e] = o;
        tbase[e] = ot;
        if (e == NN_ROUTER_MAX_E - 1) {
            toff[NN_ROUTER_MAX_E] = o + n;
            tbase[NN_ROUTER_MAX_E] = ot + nt;
        }
        for (int j = 0; j < mg_parts; j++) atomic_fetch_add_explicit(&cnt[j][e], o, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* the mutation places a run's entries backwards within each group of 32 */
    const bool rev = pf_mutate == NN_PFM_GROUP;
    for (int c0 = p0; c0 < p1; c0 += 32) {
        const int p = c0 + (int)lane, ex = p < p1 ? ids[p] : -1;
        int before = 0, after = 0;
        for (ushort j = 0; j < 32; j++) {
            const int other = simd_shuffle(ex, j);
            before += other == ex && j < lane;
            after += other == ex && j > lane;
        }
        if (ex >= 0) {
            const int at = atomic_load_explicit(&cnt[sg][ex], memory_order_relaxed);
            list[at + (rev ? after : before)] = p;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (ex >= 0 && after == 0) atomic_fetch_add_explicit(&cnt[sg][ex], before + 1, memory_order_relaxed);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        const uint ntiles = (uint)tbase[NN_ROUTER_MAX_E];
        hdr.ntiles = ntiles;
        hdr.grid13[0] = hdr.grid2[0] = ntiles;
        hdr.grid13[1] = (uint)a.ncol13;
        hdr.grid2[1] = (uint)a.ncol2;
        hdr.grid13[2] = hdr.grid2[2] = 1;
    }
    if (e >= a.E) return;
    off[e] = toff[e];
    if (e == a.E - 1) off[a.E] = toff[a.E];
    const int ne = toff[e + 1] - toff[e];
    for (int b = 0; b * NN_MOET_BM < ne; b++)
        tiles[tbase[e] + b] = int4(e, toff[e] + b * NN_MOET_BM, min(NN_MOET_BM, ne - b * NN_MOET_BM), 0);
}

static inline ushort mt_bits(float v) { return (ushort)(as_type<uint>(v) >> 16); }

/* A tile is up to NN_MOET_BM entries of one expert against NN_MOET_BN weight rows; its entries are
 * gathered rows of y (w13) or consecutive rows of act (w2), xrow_of(r) giving the X row of tile row r.
 * The simdgroups sit side by side along the weight rows, each 8 MI x 32 with MI = ceil(entries / 8):
 * the MMA work an expert with few tokens wastes stays small. */
static_assert(NN_MOET_TG == NN_MOET_BN && NN_MOET_BM == 32, "simdgroups side by side; MI 1 to 4");

template <int FMT, int MI, typename XT, typename XROW>
static inline void mt_tile(device const uchar *codes,
                           device const uchar *scales,
                           int K,
                           int nrows,
                           XROW xrow_of,
                           threadgroup bfloat *xs,
                           threadgroup bfloat *ws,
                           uint col_tile,
                           uint tid,
                           uint sg,
                           thread simdgroup_float8x8 *acc) {
    const gm_wmat W = gm_wmat_at<FMT>(codes, scales, K);
    constexpr int BM = 8 * MI, XU = (BM * gm_upr + NN_MOET_TG - 1) / NN_MOET_TG, WU = NN_MOET_BN * gm_upr / NN_MOET_TG;
    int wrow[WU];
    device const XT *xrow[XU];
    for (int i = 0; i < WU; i++) wrow[i] = min((int)col_tile * NN_MOET_BN + gm_unit_row(tid, i, NN_MOET_TG), nrows - 1);
    for (int i = 0; i < XU; i++) xrow[i] = xrow_of(min(gm_unit_row(tid, i, NN_MOET_TG), BM - 1));
    gm_block<FMT, BM, NN_MOET_BN, NN_MOET_TG, MI>(xrow, wrow, W, K, false, xs, ws, tid, 0, (int)sg * 32, acc);
}

template <int FMT, int MI>
static inline void mt_w13(device const uchar *w,
                          device const uchar *s,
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
    device const uchar *codes = w + (ulong)e * a.w13_stride;
    device const uchar *scales = s + (ulong)e * a.w13_scale_stride;
    simdgroup_float8x8 acc[4 * MI];
    const auto xrow_of = [&](int r) { return y + (long)(list[p0 + min(r, n - 1)] / a.k) * a.ldx; };
    mt_tile<FMT, MI, float>(codes, scales, a.D, 2 * I, xrow_of, xs, ws, tg.y, tid, sg, acc);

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
                         device const uchar *s,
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
    device const uchar *codes = w + (ulong)e * a.w2_stride;
    device const uchar *scales = s + (ulong)e * a.w2_scale_stride;
    simdgroup_float8x8 acc[4 * MI];
    const auto xrow_of = [&](int r) { return act + (long)(p0 + min(r, n - 1)) * a.I; };
    mt_tile<FMT, MI, ushort>(codes, scales, a.I, D, xrow_of, xs, ws, tg.y, tid, sg, acc);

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
                               device const uchar *s,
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
    if (mi == 1) mt_w13<FMT, 1>(w, s, factor, list, tiles, a, y, act, xs, ws, tg, tid, sg, lane);
    else if (mi == 2) mt_w13<FMT, 2>(w, s, factor, list, tiles, a, y, act, xs, ws, tg, tid, sg, lane);
    else if (mi == 3) mt_w13<FMT, 3>(w, s, factor, list, tiles, a, y, act, xs, ws, tg, tid, sg, lane);
    else mt_w13<FMT, 4>(w, s, factor, list, tiles, a, y, act, xs, ws, tg, tid, sg, lane);
}

template <int FMT>
static inline void mt_w2_fill(int mi,
                              device const uchar *w,
                              device const uchar *s,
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
    if (mi == 1) mt_w2<FMT, 1>(w, s, factor, list, tiles, a, act, dout, xs, ws, tg, tid, sg, lane);
    else if (mi == 2) mt_w2<FMT, 2>(w, s, factor, list, tiles, a, act, dout, xs, ws, tg, tid, sg, lane);
    else if (mi == 3) mt_w2<FMT, 3>(w, s, factor, list, tiles, a, act, dout, xs, ws, tg, tid, sg, lane);
    else mt_w2<FMT, 4>(w, s, factor, list, tiles, a, act, dout, xs, ws, tg, tid, sg, lane);
}

kernel void moe_w13_T(device const uchar *w [[buffer(NN_MOET_BUF_W)]],
                      device const uchar *s [[buffer(NN_MOET_BUF_S)]],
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
        mt_w13_fill<NN_QFMT_NVFP4>(mi, w, s, factor, list, tiles, a, y, act, xs, ws, tg, tid, sg, lane);
    else mt_w13_fill<NN_QFMT_MXFP8>(mi, w, s, factor, list, tiles, a, y, act, xs, ws, tg, tid, sg, lane);
}

kernel void moe_w2_T(device const uchar *w [[buffer(NN_MOET_BUF_W)]],
                     device const uchar *s [[buffer(NN_MOET_BUF_S)]],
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
        mt_w2_fill<NN_QFMT_NVFP4>(mi, w, s, factor, list, tiles, a, act, dout, xs, ws, tg, tid, sg, lane);
    else mt_w2_fill<NN_QFMT_MXFP8>(mi, w, s, factor, list, tiles, a, act, dout, xs, ws, tg, tid, sg, lane);
}

kernel void moe_sum(device const ushort4 *dout [[buffer(NN_MOET_BUF_X)]],
                    device const float *rw [[buffer(NN_MOET_BUF_RW)]],
                    device const int *rid [[buffer(NN_MOET_BUF_IDS), function_constant(route_prune)]],
                    device float *out [[buffer(NN_MOET_BUF_OUT)]],
                    constant nn_moet_args &a [[buffer(NN_MOET_BUF_ARGS)]],
                    uint2 tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    const uint c4 = tg.x * NN_MOE_SUM_TG + tid, t = tg.y, D4 = (uint)a.D / 4, k = (uint)a.k;
    if (c4 >= D4) return;
    float4 o = 0;
    for (uint j = 0; j < k; j++) {
        if (route_prune && rid[t * k + j] < 0) continue;
        const ushort4 b = dout[(t * k + j) * D4 + c4];
        o += rw[t * k + j] * float4(as_type<float>((uint)b.x << 16), as_type<float>((uint)b.y << 16),
                                    as_type<float>((uint)b.z << 16), as_type<float>((uint)b.w << 16));
    }
    ((device float4 *)(out + (long)t * a.ldo))[c4] = pf_mutate == NN_PFM_MOE_SUM ? o : bf16_round(o);
}
