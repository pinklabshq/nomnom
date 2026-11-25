#include "gpu/kernels/mmr.h"
#include "gpu/kernels/moe.h"
#include "gpu/kernels/rows.h"
#include "gpu/kernels/sconv.h"

/* A threadgroup reads its rows of one expert once for every entry of the expert's tile. Small tiles
 * (rows_n <= 4) run the decode expert kernels' lanes per (row, entry): moe_w13_act's 8 lanes per row,
 * moe_w2_acc's 4 summing lanes with a loading partner; their cost grows with the entries. Larger tiles
 * run the simdgroup-matrix core, whose cost is that of 8 or 16 entries. */
static_assert(NN_MOE_TG == 128 && NN_MOE_W13_ROWS_PER_TG == 32 && NN_MOEW2R_ROWS_PER_TG == 32 &&
                  NN_MOE_W2_ROWS_PER_TG == 8 && NN_MOEW2R_SMALL_TG == 32,
              "moe rows tiles");

/* router's logits (router.metal) for every row from one pass over W */
kernel void router_rows(device const uint4 *w [[buffer(NN_ROUTERR_BUF_W)]],
                        device const float4 *y [[buffer(NN_ROUTERR_BUF_Y)]],
                        device float *z [[buffer(NN_ROUTERR_BUF_Z)]],
                        constant nn_routerr_args &a [[buffer(NN_ROUTERR_BUF_ARGS)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const int e = (int)tg * NN_ROUTER_ROWS_PER_TG + (int)sg;
    if (e >= a.E) return;
    const uint kv = (uint)a.D / 8, y4 = rows_mutate ? 0 : (uint)a.D / 4;
    device const uint4 *row = w + (ulong)e * kv;
    float acc[NN_ROWS_MAX];
    for (int t = 0; t < NN_ROWS_MAX; t++) acc[t] = 0;
    uint c = lane;
    for (; c + 64 < kv; c += 96) {
        const uint4 u[3] = {row[c], row[c + 32], row[c + 64]};
        for (uint k = 0; k < 3; k++) {
            float4 w0, w1;
            bf16x8(u[k], w0, w1);
            const uint o = 2 * c + 64 * k;
#pragma clang loop unroll(full)
            for (int t = 0; t < NN_ROWS_MAX; t++)
                if (t < rows_n) acc[t] += dot(w0, y[t * y4 + o]) + dot(w1, y[t * y4 + o + 1]);
        }
    }
    for (; c < kv; c += 32) {
        float4 w0, w1;
        bf16x8(row[c], w0, w1);
#pragma clang loop unroll(full)
        for (int t = 0; t < NN_ROWS_MAX; t++)
            if (t < rows_n) acc[t] += dot(w0, y[t * y4 + 2 * c]) + dot(w1, y[t * y4 + 2 * c + 1]);
    }
#pragma clang loop unroll(full)
    for (int t = 0; t < NN_ROWS_MAX; t++) {
        if (t >= rows_n) continue;
        const float v = simd_sum(acc[t]);
        if (lane == 0) z[t * a.E + e] = v;
    }
}

/* RL rows from `first` of one expert matrix (K columns) against the tile's n entries, whose inputs start
 * at x + xo[t] */
template <int LPR, int RL, int P, int NT>
static inline void mr_dot(device const uchar *codes,
                          device const uchar *scales,
                          int K,
                          int first,
                          device const float4 *x,
                          const thread uint *xo,
                          int n,
                          uint sub,
                          thread float *acc) {
    const bool nv = fc_rows_fmt == NN_QFMT_NVFP4;
    device const uchar *cp[RL], *sp[RL];
    for (int r = 0; r < RL; r++) {
        const ulong row = (ulong)(first + r);
        cp[r] = codes + row * (ulong)(nv ? K / 2 : K);
        sp[r] = scales + row * (ulong)(nv ? K / 16 : K / 32);
    }
    const auto xrow = [&](int t) { return x + xo[t]; };
    if (nv) q_rows_dot_n<NN_QFMT_NVFP4, LPR, RL, P, NT>(cp, sp, xrow, n, (uint)K / 32, sub, false, acc);
    else q_rows_dot_n<NN_QFMT_MXFP8, LPR, RL, P, NT>(cp, sp, xrow, n, (uint)K / 32, sub, false, acc);
}

template <int NT>
static inline void mr_w13(device const uchar *w,
                          device const float *factor,
                          device const int *list,
                          int4 tl,
                          device const float *y,
                          device float *act,
                          constant nn_moer_args &a,
                          uint2 tg,
                          uint sg,
                          uint lane) {
    const int e = tl.x, p0 = tl.y, n = min(tl.z, NT);
    device const uchar *base = w + (ulong)e * a.expert_stride;
    const uint sub = lane % 8;
    const int first = (int)tg.x * NN_MOE_W13_ROWS_PER_TG + (int)(sg * 32 + lane - sub) / 8 * 2;
    uint xo[NT];
#pragma clang loop unroll(full)
    for (int t = 0; t < NT; t++) xo[t] = (uint)(list[p0 + min(t, n - 1)] / a.k) * (uint)a.D / 4;
    float acc[2 * NT];
    mr_dot<8, 2, 1, NT>(base + a.w13_off, base + a.w13_scale_off, a.D, first, (device const float4 *)y, xo, n, sub,
                        acc);

    /* lane sub 0 finishes the pair: rows 2i (gate) and 2i + 1 (up), ambiguity 6 */
    if (sub) return;
    const int i = first / 2;
    const float f = fc_rows_fmt == NN_QFMT_NVFP4 ? factor[e] : 1.0f;
#pragma clang loop unroll(full)
    for (int t = 0; t < NT; t++) {
        if (t >= n) continue;
        const float g = bf16_round(f * acc[t]), u = bf16_round(f * acc[NT + t]);
        act[(long)(p0 + t) * a.I + i] = rows_mutate ? moe_act(u, g) : moe_act(g, u);
    }
}

template <int NT>
static inline void mr_w2(device const uchar *w,
                         device const float *factor,
                         device const int *list,
                         int4 tl,
                         device const float *act,
                         device float *dout,
                         constant nn_moer_args &a,
                         uint2 tg,
                         uint lane) {
    const int e = tl.x, p0 = tl.y, n = min(tl.z, NT);
    device const uchar *base = w + (ulong)e * a.expert_stride;
    const uint sub = lane % 8;
    const int first = (int)tg.x * NN_MOE_W2_ROWS_PER_TG + (int)(lane - sub) / 8 * 2;
    uint xo[NT];
#pragma clang loop unroll(full)
    for (int t = 0; t < NT; t++) xo[t] = (uint)(p0 + min(t, n - 1)) * (uint)a.I / 4;
    float acc[2 * NT];
    mr_dot<4, 2, 2, NT>(base + a.w2_off, base + a.w2_scale_off, a.I, first, (device const float4 *)act, xo, n, sub,
                        acc);

    if (sub >= 2) return;
    const float f = fc_rows_fmt == NN_QFMT_NVFP4 ? factor[e] : 1.0f;
#pragma clang loop unroll(full)
    for (int t = 0; t < NT; t++) {
        if (t >= n) continue;
        const float v = (sub ? acc[NT + t] : acc[t]) * f;
        /* §6: each expert's down projection is a bf16 GEMM output before the f32 weighting */
        dout[(long)list[p0 + t] * a.D + first + (int)sub] = rows_mutate ? v : bf16_round(v);
    }
}

/* rows n0 .. n0 + 7 of an expert matrix (frag_row's at the lane) on simdgroup matrices; xin as mmr_dot's
 * with PX */
template <int TB, bool PX, typename XI>
static inline void mr_mma(device const uchar *codes,
                          device const uchar *scales,
                          int K,
                          int n0,
                          XI xin,
                          uint lane,
                          thread simdgroup_float8x8 *acc) {
    const bool nv = fc_rows_fmt == NN_QFMT_NVFP4;
    const ulong row = (ulong)(n0 + gm_frag_row(lane));
    device const uchar *cp[1] = {codes + row * (ulong)(nv ? K / 2 : K)};
    device const uchar *sp[1] = {scales + row * (ulong)(nv ? K / 16 : K / 32)};
    if (nv) mmr_dot<NN_QFMT_NVFP4, 1, TB, PX>(cp, sp, xin, K, rows_mutate, lane, acc);
    else mmr_dot<NN_QFMT_MXFP8, 1, TB, PX>(cp, sp, xin, K, rows_mutate, lane, acc);
}

template <int TB>
static inline void mr_w13_mma(device const uchar *w,
                              device const float *factor,
                              device const int *list,
                              int4 tl,
                              device const float *y,
                              device float *act,
                              constant nn_moer_args &a,
                              threadgroup float (*stage)[NN_ROWS_MAX],
                              uint2 tg,
                              uint sg,
                              uint lane) {
    const int e = tl.x, p0 = tl.y, n = tl.z;
    device const uchar *base = w + (ulong)e * a.expert_stride;
    const int n0 = (int)tg.x * NN_MOE_W13_ROWS_PER_TG + (int)sg * 8;
    const auto xrow = [&](int t) { return y + (long)(list[p0 + min(t, n - 1)] / a.k) * a.D; };
    simdgroup_float8x8 acc[TB];
    mr_mma<TB, false>(base + a.w13_off, base + a.w13_scale_off, a.D, n0, xrow, lane, acc);
    const float f = fc_rows_fmt == NN_QFMT_NVFP4 ? factor[e] : 1.0f;
    const int fr = gm_frag_row(lane), fc = gm_frag_col(lane);
    for (int tb = 0; tb < TB; tb++)
        for (int k = 0; k < 2; k++) stage[fr][8 * tb + fc + k] = bf16_round(f * acc[tb].thread_elements()[k]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    /* lane (pair, entry): rows 2 pair (gate) and 2 pair + 1 (up), ambiguity 6; written as bf16 row pairs
     * for mr_w2_mma */
    const int pair = (int)lane % 4;
    device ushort *ap = (device ushort *)(act + (long)p0 * a.I);
    for (int tb = 0; tb < TB; tb++) {
        const int t = 8 * tb + (int)lane / 4;
        if (t >= n) continue;
        const float g = stage[2 * pair][t], u = stage[2 * pair + 1][t];
        const float v = rows_mutate ? moe_act(u, g) : moe_act(g, u);
        ap[2 * ((long)(t / 2) * a.I + n0 / 2 + pair) + t % 2] = (ushort)(as_type<uint>(v) >> 16);
    }
}

template <int TB>
static inline void mr_w2_mma(device const uchar *w,
                             device const float *factor,
                             device const int *list,
                             int4 tl,
                             device const float *act,
                             device float *dout,
                             constant nn_moer_args &a,
                             uint2 tg,
                             uint sg,
                             uint lane) {
    const int e = tl.x, p0 = tl.y, n = tl.z;
    device const uchar *base = w + (ulong)e * a.expert_stride;
    const int n0 = (int)tg.x * NN_MOEW2R_ROWS_PER_TG + (int)sg * 8;
    device const uint *ap = (device const uint *)act + (long)p0 * a.I;
    const auto xpair = [&](int p) { return ap + (long)min(p, (n - 1) / 2) * a.I; };
    simdgroup_float8x8 acc[TB];
    mr_mma<TB, true>(base + a.w2_off, base + a.w2_scale_off, a.I, n0, xpair, lane, acc);
    const float f = fc_rows_fmt == NN_QFMT_NVFP4 ? factor[e] : 1.0f;
    const int fr = gm_frag_row(lane), fc = gm_frag_col(lane);
    for (int tb = 0; tb < TB; tb++)
        for (int k = 0; k < 2; k++) {
            const int t = 8 * tb + fc + k;
            /* §6: each expert's down projection is a bf16 GEMM output before the f32 weighting */
            if (t < n) dout[(long)list[p0 + t] * a.D + n0 + fr] = bf16_round(acc[tb].thread_elements()[k] * f);
        }
}

kernel void moe_w13_rows(device const uchar *w [[buffer(NN_MOER_BUF_W)]],
                         device const float *factor [[buffer(NN_MOER_BUF_FACTOR)]],
                         device const int *list [[buffer(NN_MOER_BUF_LIST)]],
                         device const int4 *tiles [[buffer(NN_MOER_BUF_TILES)]],
                         device const float *y [[buffer(NN_MOER_BUF_X)]],
                         device float *act [[buffer(NN_MOER_BUF_OUT)]],
                         constant nn_moer_args &a [[buffer(NN_MOER_BUF_ARGS)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float stage[NN_MOE_TG / 32][8][NN_ROWS_MAX];
    const int4 tl = tiles[tg.y];
    if (rows_n <= 2) mr_w13<2>(w, factor, list, tl, y, act, a, tg, sg, lane);
    else if (rows_n <= 4) mr_w13<4>(w, factor, list, tl, y, act, a, tg, sg, lane);
    else if (rows_n <= 8) mr_w13_mma<1>(w, factor, list, tl, y, act, a, stage[sg], tg, sg, lane);
    else mr_w13_mma<2>(w, factor, list, tl, y, act, a, stage[sg], tg, sg, lane);
}

kernel void moe_w2_rows(device const uchar *w [[buffer(NN_MOER_BUF_W)]],
                        device const float *factor [[buffer(NN_MOER_BUF_FACTOR)]],
                        device const int *list [[buffer(NN_MOER_BUF_LIST)]],
                        device const int4 *tiles [[buffer(NN_MOER_BUF_TILES)]],
                        device const float *act [[buffer(NN_MOER_BUF_X)]],
                        device float *dout [[buffer(NN_MOER_BUF_OUT)]],
                        constant nn_moer_args &a [[buffer(NN_MOER_BUF_ARGS)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const int4 tl = tiles[tg.y];
    if (rows_n <= 2) mr_w2<2>(w, factor, list, tl, act, dout, a, tg, lane);
    else if (rows_n <= 4) mr_w2<4>(w, factor, list, tl, act, dout, a, tg, lane);
    else if (rows_n <= 8) mr_w2_mma<1>(w, factor, list, tl, act, dout, a, tg, sg, lane);
    else mr_w2_mma<2>(w, factor, list, tl, act, dout, a, tg, sg, lane);
}

/* Thread e lists expert e's entries in row order; the experts' offsets come from a prefix sum over the
 * threadgroup, and each selected expert takes the next tile of its size class. */
static_assert(NN_ROWS_MAX * NN_MOE_MAX_K <= NN_ROUTER_MAX_E, "one bitset word per 32 entries");

kernel void moe_group_rows(device const int *ids [[buffer(NN_MOER_BUF_IDS)]],
                           device nn_moer_hdr &hdr [[buffer(NN_MOER_BUF_HDR)]],
                           device int *list [[buffer(NN_MOER_BUF_LIST)]],
                           device int4 *tiles [[buffer(NN_MOER_BUF_TILES)]],
                           constant nn_moer_args &a [[buffer(NN_MOER_BUF_ARGS)]],
                           uint e [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup int sgsum[NN_ROUTER_MAX_E / 32];
    threadgroup atomic_uint match[NN_ROUTER_MAX_E * 4];
    threadgroup atomic_int ncls[NN_MOE_CLASSES];
    const int nk = a.R * a.k;
    for (uint i = e; i < NN_ROUTER_MAX_E * 4; i += NN_ROUTER_MAX_E)
        atomic_store_explicit(&match[i], 0u, memory_order_relaxed);
    if (e < NN_MOE_CLASSES) atomic_store_explicit(&ncls[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((int)e < nk) {
        const int id = ids[e];
        if (id >= 0 && id < a.E) atomic_fetch_or_explicit(&match[id * 4 + e / 32], 1u << (e % 32), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint bits[4] = {0, 0, 0, 0};
    int n = 0;
    if ((int)e < a.E) {
        for (int i = 0; i < 4; i++) {
            bits[i] = atomic_load_explicit(&match[e * 4 + i], memory_order_relaxed);
            n += popcount(bits[i]);
        }
    }
    const int pre = simd_prefix_exclusive_sum(n);
    if (lane == 31) sgsum[sg] = pre + n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int off = pre;
    for (uint i = 0; i < sg; i++) off += sgsum[i];
    if (n) {
        int at = off;
        for (int i = 0; i < 4; i++) {
            uint b = bits[i];
            while (b) {
                list[at++] = i * 32 + (int)ctz(b);
                b &= b - 1;
            }
        }
        const int c = n <= 4 ? 0 : n <= 8 ? 1 : 2;
        const int slot = atomic_fetch_add_explicit(&ncls[c], 1, memory_order_relaxed);
        tiles[c * NN_ROUTER_MAX_E + slot] = int4((int)e, off, rows_mutate ? max(n - 1, 1) : n, 0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e >= NN_MOE_CLASSES) return;
    const uint nt = (uint)atomic_load_explicit(&ncls[e], memory_order_relaxed);
    hdr.grid13[e][0] = (uint)a.ncol13;
    hdr.grid2[e][0] = (uint)(e == 0 ? 4 * a.ncol2 : a.ncol2);
    hdr.grid13[e][1] = hdr.grid2[e][1] = nt;
    hdr.grid13[e][2] = hdr.grid2[e][2] = 1;
}

/* moe_w2_acc's weighted sum and MLP conv epilogue per row: one thread per channel walks the rows in
 * order, so a run's conv history passes from row to row in registers */
kernel void moe_sum_rows(device const float *dout [[buffer(NN_MOER_BUF_X)]],
                         device const float *rw [[buffer(NN_MOER_BUF_RW)]],
                         device const bfloat4 *cw [[buffer(NN_MOER_BUF_CW)]],
                         constant nn_row *rows [[buffer(NN_MOER_BUF_ROWS)]],
                         device float *out [[buffer(NN_MOER_BUF_OUT)]],
                         device bfloat *cap [[buffer(NN_MOER_BUF_CAP)]],
                         constant nn_moer_args &a [[buffer(NN_MOER_BUF_ARGS)]],
                         uint c [[thread_position_in_grid]]) {
    const uint D = (uint)a.D, k = (uint)a.k;
    if (c >= D) return;
    const float4 wc = float4(cw[c]);
    rows_hist h;
    for (int t = 0; t < a.R; t++) {
        float o = 0;
        for (uint j = 0; j < k; j++) o += rw[(uint)t * k + j] * dout[((uint)t * k + j) * D + c];
        o = bf16_round(o);
        if (a.cap) cap[(uint)t * D + c] = bfloat(o);
        if (rows[t].run == t || rows_mutate) h.begin(rows_state(rows, t, a.conv_off), D, c);
        /* L10-L11 as sconv_res with round 1: h = bf16(r + SConv(m)) */
        const float x1 = sconv_p7(wc, h.m3, h.m2, h.m1, o, o);
        h.push(o);
        out[(uint)t * D + c] = bf16_round(out[(uint)t * D + c] + x1);
        if (rows_run_end(rows, t, a.R)) h.end(rows_state(rows, t, a.conv_off), D, c);
    }
}
