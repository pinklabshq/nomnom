#include "gpu/kernels/common.h"
#include "gpu/kernels/quant.h"

static_assert(NN_UTOPK_MAX_K <= NN_GEMVQ_ROWS_PER_TG, "unembed rerank covers every candidate");

constant bool fc_uproxy_mutate [[function_constant(NN_FC_UPROXY_MUTATE)]];
constant bool up_mutate = is_function_constant_defined(fc_uproxy_mutate) && fc_uproxy_mutate;

kernel void unembed_proxy_x(device const float *x [[buffer(NN_UPX_BUF_X)]],
                            device half *y [[buffer(NN_UPX_BUF_Y)]],
                            constant nn_upx_args &a [[buffer(NN_UPX_BUF_ARGS)]],
                            uint i [[thread_position_in_grid]]) {
    if ((int)i < a.D) y[i] = (half)(x[i] + (up_mutate ? 1.0f : 0.0f));
}

/* ap_chunk_h(AP_U2H) of bench/probes/aluprobe.metal at 627b45b. */
static inline float u2h_chunk(device const uchar *cp, device const uchar *sp, uint c, thread const half2 *xh) {
    const device uint *p = (device const uint *)(cp + c * 8);
    const uint w0 = p[0], w1 = p[1];
    half2 a0 = 0, a1 = 0, x0 = 0, x1 = 0;
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; j++) {
        a0 = fma(as_type<half2>(((w0 >> (2 * j)) & 0x00030003u) | 0x64006400u) - half2(1024.0h), xh[j], a0);
        a1 = fma(as_type<half2>(((w1 >> (2 * j)) & 0x00030003u) | 0x64006400u) - half2(1024.0h), xh[8 + j], a1);
        x0 += xh[j];
        x1 += xh[8 + j];
    }
    const half off = up_mutate ? -1.0h : -1.5h;
    a0 = fma(half2(off), x0, a0);
    a1 = fma(half2(off), x1, a1);
    const float s0 = q_e4m3((uint)sp[c * 2]);
    const float s1 = q_e4m3((uint)sp[c * 2 + 1]);
    return fma(s1, float(a1.x) + float(a1.y), s0 * (float(a0.x) + float(a0.y)));
}

kernel void unembed_proxy(device const uchar *codes [[buffer(NN_UPROXY_BUF_CODES)]],
                          device const uchar *scales [[buffer(NN_UPROXY_BUF_SCALES)]],
                          device const half2 *xh2 [[buffer(NN_UPROXY_BUF_X)]],
                          device float *y [[buffer(NN_UPROXY_BUF_Y)]],
                          constant nn_uproxy_args &a [[buffer(NN_UPROXY_BUF_ARGS)]],
                          uint tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg * (NN_UPROXY_TG / 32u) + sg) * 2u;
    if ((int)r0 >= a.N) return;
    const uint r1 = min(r0 + 1u, (uint)a.N - 1u);
    const int cb = a.K / 4, sb = a.K / 16;
    device const uchar *c0 = codes + (ulong)r0 * (ulong)cb, *c1 = codes + (ulong)r1 * (ulong)cb;
    device const uchar *q0 = scales + (ulong)r0 * (ulong)sb, *q1 = scales + (ulong)r1 * (ulong)sb;
    float acc0 = 0, acc1 = 0;
    const uint nch = (uint)a.K / 32u;
    for (uint c = lane; c < nch; c += 32u) {
        half2 xh[16];
#pragma clang loop unroll(full)
        for (int i = 0; i < 16; i++) xh[i] = xh2[16u * c + (uint)i];
        acc0 += u2h_chunk(c0, q0, c, xh);
        acc1 += u2h_chunk(c1, q1, c, xh);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        y[r0] = acc0;
        if (r1 != r0) y[r1] = acc1;
    }
}

/* below every proxy and softcapped logit; fast math rules out infinities (docs/kernels.md §1.2) */
constant constexpr float utopk_low = -1.0e30f;

static inline bool utopk_better(float v, uint i, float bv, uint bi) {
    if (v != bv) return v > bv;
    return up_mutate ? i > bi : i < bi;
}

static inline bool utopk_worse(float v, uint i, float bv, uint bi) {
    if (v != bv) return v < bv;
    return up_mutate ? i < bi : i > bi;
}

kernel void unembed_topk(device const float *logits [[buffer(NN_UTOPK_BUF_LOGITS)]],
                         device float *vals [[buffer(NN_UTOPK_BUF_VALS)]],
                         device uint *ids [[buffer(NN_UTOPK_BUF_IDS)]],
                         constant nn_utopk_args &a [[buffer(NN_UTOPK_BUF_ARGS)]],
                         uint b [[threadgroup_position_in_grid]],
                         uint nb [[threadgroups_per_grid]],
                         uint ti [[thread_position_in_threadgroup]]) {
    constexpr uint nloc = NN_UTOPK_TG * NN_UTOPK_LOCAL;
    threadgroup float tv[nloc];
    threadgroup uint tu[nloc];
    const uint len = ((uint)a.V + nb - 1u) / nb, lo = b * len, hi = min((uint)a.V, lo + len);
    float lv[NN_UTOPK_LOCAL];
    uint li[NN_UTOPK_LOCAL];
    int n = 0;
    for (uint i = lo + ti; i < hi; i += NN_UTOPK_TG) {
        const float v = logits[i];
        const uint id = i;
        if (n == NN_UTOPK_LOCAL && !utopk_better(v, id, lv[n - 1], li[n - 1])) continue;
        int j = n < NN_UTOPK_LOCAL ? n++ : NN_UTOPK_LOCAL - 1;
        for (; j > 0 && utopk_better(v, id, lv[j - 1], li[j - 1]); j--) {
            lv[j] = lv[j - 1];
            li[j] = li[j - 1];
        }
        lv[j] = v;
        li[j] = id;
    }
    for (uint j = 0; j < NN_UTOPK_LOCAL; j++) {
        const uint q = ti * NN_UTOPK_LOCAL + j;
        tv[q] = (int)j < n ? lv[j] : utopk_low;
        tu[q] = (int)j < n ? li[j] : 0xffffffffu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint size = 2; size <= nloc; size <<= 1) {
        for (uint stride = size >> 1; stride; stride >>= 1) {
            for (uint i = ti; i < nloc; i += NN_UTOPK_TG) {
                const uint j = i ^ stride;
                if (j > i) {
                    const bool asc = (i & size) == 0;
                    const bool sw =
                        asc ? utopk_worse(tv[j], tu[j], tv[i], tu[i]) : utopk_worse(tv[i], tu[i], tv[j], tu[j]);
                    if (sw) {
                        const float v = tv[i];
                        const uint u = tu[i];
                        tv[i] = tv[j];
                        tu[i] = tu[j];
                        tv[j] = v;
                        tu[j] = u;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (ti < (uint)a.K) {
        const uint src = nloc - 1u - ti;
        vals[(ulong)b * NN_UTOPK_MAX_K + ti] = tv[src];
        ids[(ulong)b * NN_UTOPK_MAX_K + ti] = tu[src];
    }
}

kernel void unembed_topk_merge(device float *vals [[buffer(NN_UTOPK_BUF_VALS)]],
                               device uint *ids [[buffer(NN_UTOPK_BUF_IDS)]],
                               device float *outv [[buffer(NN_UTOPK_BUF_OUTV)]],
                               device uint *outi [[buffer(NN_UTOPK_BUF_OUTI)]],
                               constant nn_utopk_args &a [[buffer(NN_UTOPK_BUF_ARGS)]],
                               uint ti [[thread_position_in_threadgroup]]) {
    uint width = 1;
    while (width < (uint)a.nslices) width <<= 1;
    const uint K = (uint)a.K;
    for (uint p = (uint)a.nslices + ti; p < width; p += NN_UTOPK_TG)
        for (uint j = 0; j < K; j++) {
            vals[(ulong)p * NN_UTOPK_MAX_K + j] = utopk_low;
            ids[(ulong)p * NN_UTOPK_MAX_K + j] = 0xffffffffu;
        }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint step = 1; step < width; step <<= 1) {
        const uint pairs = width / (2u * step);
        for (uint pair = ti; pair < pairs; pair += NN_UTOPK_TG) {
            const uint abase = 2u * pair * step, bbase = abase + step;
            float av[NN_UTOPK_MAX_K];
            uint ai[NN_UTOPK_MAX_K];
            for (uint j = 0; j < K; j++) {
                av[j] = vals[(ulong)abase * NN_UTOPK_MAX_K + j];
                ai[j] = ids[(ulong)abase * NN_UTOPK_MAX_K + j];
            }
            uint ap = 0, bp = 0;
            for (uint o = 0; o < K; o++) {
                const float bv = vals[(ulong)bbase * NN_UTOPK_MAX_K + bp];
                const uint bi = ids[(ulong)bbase * NN_UTOPK_MAX_K + bp];
                float v;
                uint id;
                if (bp < K && (ap == K || utopk_better(bv, bi, av[ap], ai[ap]))) {
                    v = bv;
                    id = bi;
                    bp++;
                } else {
                    v = av[ap];
                    id = ai[ap];
                    ap++;
                }
                vals[(ulong)abase * NN_UTOPK_MAX_K + o] = v;
                ids[(ulong)abase * NN_UTOPK_MAX_K + o] = id;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
    if (ti < K) {
        outv[ti] = vals[ti];
        outi[ti] = ids[ti];
    }
}

kernel void unembed_rerank(device const uchar *w [[buffer(NN_URERANK_BUF_W)]],
                           device const uchar *s [[buffer(NN_URERANK_BUF_S)]],
                           device const float4 *x [[buffer(NN_URERANK_BUF_X)]],
                           device const uint *cids [[buffer(NN_URERANK_BUF_CIDS)]],
                           device float *exact [[buffer(NN_URERANK_BUF_EXACT)]],
                           device int32_t *ring [[buffer(NN_URERANK_BUF_RING)]],
                           device float4 *snap [[buffer(NN_URERANK_BUF_SNAP)]],
                           constant nn_urerank_args &a [[buffer(NN_URERANK_BUF_ARGS)]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint ti [[thread_position_in_threadgroup]]) {
    constexpr int lpr = 8, rows = 4;
    const uint sub = lane % lpr;
    const int first = (int)(sg * 32u + lane - sub) / lpr * rows;
    device const uchar *cp[rows], *sp[rows];
    uint cid[rows];
    for (int r = 0; r < rows; r++) {
        const int pos = min(first + r, a.K - 1);
        const uint id = cids[pos];
        cid[r] = id;
        const ulong row = id == 0xffffffffu ? 0 : (ulong)id;
        cp[r] = w + row * (ulong)(a.D / 2);
        sp[r] = s + row * (ulong)(a.D / 16);
    }
    for (int i = ti; i < a.D / 4; i += NN_GEMVQ_TG) snap[i] = x[i];
    float acc[rows];
    q_rows_dot<NN_QFMT_NVFP4, lpr, rows>(cp, sp, x, (uint)a.D / 32u, sub, q_mutate, acc);
    threadgroup float rv[NN_UTOPK_MAX_K];
    threadgroup uint ri[NN_UTOPK_MAX_K];
    if (sub < rows && first + (int)sub < a.K) {
        float v = acc[0];
        for (int r = 1; r < rows; r++) v = sub == (uint)r ? acc[r] : v;
        v *= a.factor;
        v = bf16_round(v);
        v = a.softcap * precise::tanh(v / a.softcap);
        const int pos = first + (int)sub;
        if (cid[sub] == 0xffffffffu) v = utopk_low;
        exact[pos] = v;
        rv[pos] = v;
        ri[pos] = cid[sub];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (ti == 0) {
        float best = utopk_low;
        uint besti = 0xffffffffu;
        for (int i = 0; i < a.K; i++) {
            const uint id = ri[i];
            if (id == 0xffffffffu) continue;
            const bool tie = up_mutate ? id > besti : id < besti;
            if (rv[i] > best || (rv[i] == best && tie)) {
                best = rv[i];
                besti = id;
            }
        }
        ring[a.ring_slot] = (int32_t)besti;
    }
}
