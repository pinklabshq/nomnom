#include "gpu/kernels/gemm.h"

constant bool fc_gemm_round [[function_constant(NN_FC_GEMM_ROUND)]];
constant bool fc_gemm_softcap [[function_constant(NN_FC_GEMM_SOFTCAP)]];
constant bool gemm_round = is_function_constant_defined(fc_gemm_round) && fc_gemm_round;
constant bool gemm_softcap = is_function_constant_defined(fc_gemm_softcap) && fc_gemm_softcap;

constant constexpr int gemm_sgn = NN_GEMM_BN / 32;
static_assert(NN_GEMM_TG == 32 * (NN_GEMM_BM / 32) * gemm_sgn, "one simdgroup per 32 x 32 block");

/* Grid x runs over token tiles, so the threadgroups in flight share weight tiles: W is read from
 * memory about once while the smaller X stays in cache. */
template <int FMT>
static inline void gemm_tiles(device const uchar *w,
                              device const uchar *s,
                              device const float *x,
                              device float *y,
                              constant nn_gemm_args &a,
                              coherent(device) device float *part,
                              device atomic_uint *cnt,
                              threadgroup bfloat *xs,
                              threadgroup bfloat *ws,
                              threadgroup bool &last,
                              uint3 tg,
                              uint3 ntg,
                              uint tid,
                              uint sg,
                              uint lane) {
    const int S = max(a.ksplit, 1), b = (int)tg.z / S, sp = (int)tg.z % S;
    const int m0 = (int)tg.x * NN_GEMM_BM, n0 = (int)tg.y * NN_GEMM_BN;
    const int ks = (a.K + S * gm_bk - 1) / (S * gm_bk) * gm_bk, kb = min(sp * ks, a.K), K = min(ks, a.K - kb);
    x += (long)b * a.x_bs + kb;
    y += (long)b * a.y_bs;
    const ulong cb = FMT == NN_QFMT_NVFP4 ? (ulong)kb / 2 : FMT == NN_QFMT_MXFP8 ? (ulong)kb : (ulong)kb * 2;
    const ulong sb = FMT == NN_QFMT_NVFP4 ? (ulong)kb / 16 : (ulong)kb / 32;
    const gm_wmat W = gm_wmat_at<FMT>(w + (ulong)b * a.w_bs + cb, s + (ulong)b * a.s_bs + sb, a.K);
    const bool mutate = pf_mutate == NN_PFM_GEMM;
    const int r0 = (int)(sg / gemm_sgn) * 32, c0 = (int)(sg % gemm_sgn) * 32;

    int wrow[NN_GEMM_BN * gm_upr / NN_GEMM_TG];
    device const float *xrow[(NN_GEMM_BM * gm_upr + NN_GEMM_TG - 1) / NN_GEMM_TG];
    for (int i = 0; i < NN_GEMM_BN * gm_upr / NN_GEMM_TG; i++)
        wrow[i] = a.row0 + min(n0 + gm_unit_row(tid, i, NN_GEMM_TG), a.N - 1);
    for (int i = 0; i < (NN_GEMM_BM * gm_upr + NN_GEMM_TG - 1) / NN_GEMM_TG; i++)
        xrow[i] = x + (long)min(m0 + gm_unit_row(tid, i, NN_GEMM_TG), a.T - 1) * a.ldx;
    simdgroup_float8x8 acc[16];
    gm_block<FMT, NN_GEMM_BM, NN_GEMM_BN, NN_GEMM_TG, 4>(xrow, wrow, W, K, mutate, xs, ws, tid, r0, c0, acc);

    const int fr = gm_frag_row(lane), fc = gm_frag_col(lane);
    if (S > 1) {
        /* the last of the tile's S threadgroups, found with a device-scope counter, adds the partials */
        const uint nt = ntg.x * ntg.y, tl = tg.y * ntg.x + tg.x, tsz = NN_GEMM_BM * NN_GEMM_BN;
        coherent(device) device float *own = part + ((ulong)((uint)b * (uint)S + (uint)sp) * nt + tl) * tsz;
#pragma clang loop unroll(full)
        for (int i = 0; i < 16; i++)
#pragma clang loop unroll(full)
            for (int e = 0; e < 2; e++)
                own[(r0 + 8 * (i / 4) + fr) * NN_GEMM_BN + c0 + 8 * (i % 4) + fc + e] = acc[i].thread_elements()[e];
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            last = atomic_fetch_add_explicit(cnt + (uint)b * nt + tl, 1u, memory_order_relaxed) == (uint)S - 1;
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (!last) return;
        coherent(device) device const float *p0 = part + ((ulong)b * (ulong)S * nt + tl) * tsz;
#pragma clang loop unroll(full)
        for (int i = 0; i < 16; i++)
#pragma clang loop unroll(full)
            for (int e = 0; e < 2; e++) {
                const int idx = (r0 + 8 * (i / 4) + fr) * NN_GEMM_BN + c0 + 8 * (i % 4) + fc + e;
                float v = 0;
                for (int q = 0; q < S; q++) v += p0[(ulong)q * nt * tsz + (ulong)idx];
                acc[i].thread_elements()[e] = v;
            }
        if (tid == 0) atomic_store_explicit(cnt + (uint)b * nt + tl, 0u, memory_order_relaxed);
    }

    const float f = FMT == NN_QFMT_NVFP4 ? a.factor[b] : 1.0f;
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) {
        const int t = m0 + r0 + 8 * i + fr;
        if (t >= a.T) continue;
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; j++) {
            const auto v = acc[4 * i + j].thread_elements();
#pragma clang loop unroll(full)
            for (int e = 0; e < 2; e++) {
                const int n = n0 + c0 + 8 * j + fc + e;
                if (n >= a.N) continue;
                float o = FMT == NN_QFMT_NVFP4 ? v[e] * f : v[e];
                if (gemm_round) o = bf16_round(o);
                /* docs/inkling2.md §3.5: logits are the bf16 matmul output, softcapped in f32 */
                if (gemm_softcap) o = a.softcap * precise::tanh(o / a.softcap);
                y[(long)t * a.ldy + n] = o;
            }
        }
    }
}

kernel void gemm_bf16(device const uchar *w [[buffer(NN_GEMM_BUF_W)]],
                      device const uchar *s [[buffer(NN_GEMM_BUF_S)]],
                      device const float *x [[buffer(NN_GEMM_BUF_X)]],
                      device float *y [[buffer(NN_GEMM_BUF_Y)]],
                      constant nn_gemm_args &a [[buffer(NN_GEMM_BUF_ARGS)]],
                      coherent(device) device float *part [[buffer(NN_GEMM_BUF_PART)]],
                      device atomic_uint *cnt [[buffer(NN_GEMM_BUF_CNT)]],
                      uint3 tg [[threadgroup_position_in_grid]],
                      uint3 ntg [[threadgroups_per_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat xs[NN_GEMM_BM * gm_ld], ws[NN_GEMM_BN * gm_ld];
    threadgroup bool last;
    gemm_tiles<gm_bf16>(w, s, x, y, a, part, cnt, xs, ws, last, tg, ntg, tid, sg, lane);
}

kernel void gemm_nvfp4(device const uchar *w [[buffer(NN_GEMM_BUF_W)]],
                       device const uchar *s [[buffer(NN_GEMM_BUF_S)]],
                       device const float *x [[buffer(NN_GEMM_BUF_X)]],
                       device float *y [[buffer(NN_GEMM_BUF_Y)]],
                       constant nn_gemm_args &a [[buffer(NN_GEMM_BUF_ARGS)]],
                       coherent(device) device float *part [[buffer(NN_GEMM_BUF_PART)]],
                       device atomic_uint *cnt [[buffer(NN_GEMM_BUF_CNT)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       uint3 ntg [[threadgroups_per_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat xs[NN_GEMM_BM * gm_ld], ws[NN_GEMM_BN * gm_ld];
    threadgroup bool last;
    gemm_tiles<NN_QFMT_NVFP4>(w, s, x, y, a, part, cnt, xs, ws, last, tg, ntg, tid, sg, lane);
}

kernel void gemm_mxfp8(device const uchar *w [[buffer(NN_GEMM_BUF_W)]],
                       device const uchar *s [[buffer(NN_GEMM_BUF_S)]],
                       device const float *x [[buffer(NN_GEMM_BUF_X)]],
                       device float *y [[buffer(NN_GEMM_BUF_Y)]],
                       constant nn_gemm_args &a [[buffer(NN_GEMM_BUF_ARGS)]],
                       coherent(device) device float *part [[buffer(NN_GEMM_BUF_PART)]],
                       device atomic_uint *cnt [[buffer(NN_GEMM_BUF_CNT)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       uint3 ntg [[threadgroups_per_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat xs[NN_GEMM_BM * gm_ld], ws[NN_GEMM_BN * gm_ld];
    threadgroup bool last;
    gemm_tiles<NN_QFMT_MXFP8>(w, s, x, y, a, part, cnt, xs, ws, last, tg, ntg, tid, sg, lane);
}
