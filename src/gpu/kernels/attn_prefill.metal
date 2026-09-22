#include "attn_common.h"

/* one threadgroup = 4 simdgroups x 8 query rows; K/V tiles of TK keys staged as
 * half (exact copies of the f16 cache), q converted bfloat -> half, P half, f32 accumulate */
#define PF_TG 128

static constexpr int pf_tk(int D) { return D == 256 ? 16 : 32; }
static constexpr int pf_smem_f4(int D) { return pf_tk(D) * D / 4 + 8 * pf_tk(D) + 4 * pf_tk(D) + 64; }

static inline half bf16_bits_to_half(uint b) {
    return (half)clamp(as_type<float>(b << 16), -65504.0f, 65504.0f);
}

static inline uint4 bf16x8_to_h8(uint4 w) {
    uint4 o;
    o.x = (uint)as_type<ushort>(bf16_bits_to_half(w.x & 0xFFFFu)) | ((uint)as_type<ushort>(bf16_bits_to_half(w.x >> 16)) << 16);
    o.y = (uint)as_type<ushort>(bf16_bits_to_half(w.y & 0xFFFFu)) | ((uint)as_type<ushort>(bf16_bits_to_half(w.y >> 16)) << 16);
    o.z = (uint)as_type<ushort>(bf16_bits_to_half(w.z & 0xFFFFu)) | ((uint)as_type<ushort>(bf16_bits_to_half(w.z >> 16)) << 16);
    o.w = (uint)as_type<ushort>(bf16_bits_to_half(w.w & 0xFFFFu)) | ((uint)as_type<ushort>(bf16_bits_to_half(w.w >> 16)) << 16);
    return o;
}

template <int D>
static inline void attn_prefill_body(device const bfloat *q, device const half *K, device const half *V,
                                     device bfloat *att, constant nn_attn_prefill_args &a,
                                     uint tid, uint2 tgp, threadgroup float4 *smem4) {
    constexpr int TK = pf_tk(D);
    constexpr int KB = TK / 8, DB = D / 8, CPL = TK / 4;
    constexpr int OUT_COLS = TK * D / 32;
    threadgroup half *kt = (threadgroup half *)smem4;
    threadgroup half *vt = kt + TK * D;
    threadgroup float *ss = (threadgroup float *)(smem4 + TK * D / 4);
    threadgroup half *ps = (threadgroup half *)(ss + 4 * 8 * TK);
    threadgroup float *dg = (threadgroup float *)(ps + 4 * 8 * TK);

    const int mutate = attn_mutate();
    const int sg = (int)tid / 32, lane = (int)tid % 32, r = lane / 4, cq = lane % 4;
    const int h = (int)tgp.y, G = a.n_heads / a.n_kv;
    const int kvh = mutate == 2 ? h % a.n_kv : h / G;
    const int t0 = (int)tgp.x * 32;
    const int nkeys = min(a.pos0 + a.T, a.ctx);
    const int causal_extra = mutate == 1 ? 1 : 0;
    device const half *Kg = K + (size_t)kvh * a.ctx * D;
    device const half *Vg = V + (size_t)kvh * a.ctx * D;

    threadgroup uint4 *qt4 = (threadgroup uint4 *)smem4;
    for (int i = (int)tid; i < 32 * D / 8; i += PF_TG) {
        const int rr = i / (D / 8), c = (i - rr * (D / 8)) * 8;
        const int t = t0 + rr;
        uint4 v = uint4(0);
        if (t < a.T) v = bf16x8_to_h8(*(device const uint4 *)(q + ((size_t)t * a.n_heads + h) * D + c));
        qt4[(rr * D + c) / 8] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 Qf[DB];
    UNROLL for (int db = 0; db < DB; db++) simdgroup_load(Qf[db], kt + sg * 8 * D + db * 8, D);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 O[DB];
    UNROLL for (int db = 0; db < DB; db++) O[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int i = lane; i < 64; i += 32) dg[sg * 64 + i] = 0.0f;

    const int tq = t0 + sg * 8 + r;
    const int qpos = a.pos0 + min(tq, a.T - 1);
    const int klim = qpos + causal_extra;
    const int klo = a.window > 0 ? max(0, qpos - a.window + 1) : 0;
    float m_r = ATTN_NEG, l_r = 0.0f;

    const int tg_qmin = a.pos0 + t0, tg_qmax = a.pos0 + min(t0 + 31, a.T - 1);
    const int key_lo = a.window > 0 ? max(0, tg_qmin - a.window + 1) : 0;
    const int key_hi = min(tg_qmax + causal_extra, nkeys - 1);

    threadgroup uint4 *kt4 = (threadgroup uint4 *)kt;
    threadgroup uint4 *vt4 = (threadgroup uint4 *)vt;
    threadgroup float *srow = ss + (sg * 8 + r) * TK + cq * CPL;
    threadgroup half *prow = ps + (sg * 8 + r) * TK + cq * CPL;

    for (int kb0 = (key_lo / TK) * TK; kb0 <= key_hi; kb0 += TK) {
        for (int i = (int)tid; i < TK * D / 8; i += PF_TG) {
            const int kr = i / (D / 8), c = (i - kr * (D / 8)) * 8;
            const int key = kb0 + kr;
            uint4 kw = uint4(0), vw = uint4(0);
            if (key < nkeys) {
                kw = *(device const uint4 *)(Kg + (size_t)key * D + c);
                vw = *(device const uint4 *)(Vg + (size_t)key * D + c);
            }
            kt4[(kr * D + c) / 8] = kw;
            vt4[(kr * D + c) / 8] = vw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S[KB];
        UNROLL for (int kb = 0; kb < KB; kb++) S[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        UNROLL for (int kb = 0; kb < KB; kb++)
            UNROLL for (int db = 0; db < DB; db++) {
                simdgroup_half8x8 Kf;
                simdgroup_load(Kf, kt + kb * 8 * D + db * 8, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S[kb], Qf[db], Kf, S[kb]);
            }
        UNROLL for (int kb = 0; kb < KB; kb++) simdgroup_store(S[kb], ss + sg * 8 * TK + kb * 8, TK);
        /* threadgroup-wide barriers only: the 32-lane "software simdgroup" the
         * smem layout assumes is not guaranteed to match the hardware
         * simdgroup width on every Apple GPU (nondeterministic corruption on
         * M1, issue #60), and attn_dec - which passes everywhere - uses
         * threadgroup barriers exclusively. */
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sv[CPL];
        bool ok[CPL];
        float bm = ATTN_NEG;
        UNROLL for (int c = 0; c < CPL; c++) {
            const int key = kb0 + cq * CPL + c;
            const float sc = attn_softcap(srow[c] * a.scale, a.softcap);
            ok[c] = key >= klo && key <= klim && key < nkeys;
            sv[c] = sc;
            bm = ok[c] ? max(bm, sc) : bm;
        }
        bm = max(bm, simd_shuffle_xor(bm, (ushort)1));
        bm = max(bm, simd_shuffle_xor(bm, (ushort)2));
        const float mn = max(m_r, bm), corr = exp(m_r - mn);
        float psum = 0.0f;
        UNROLL for (int c = 0; c < CPL; c++) {
            const half p = (half)(ok[c] ? exp(sv[c] - mn) : 0.0f);
            prow[c] = p;
            psum += (float)p;
        }
        psum += simd_shuffle_xor(psum, (ushort)1);
        psum += simd_shuffle_xor(psum, (ushort)2);
        l_r = l_r * corr + psum;
        m_r = mn;
        if (cq == 0) dg[sg * 64 + r * 8 + r] = corr;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 Dm;
        simdgroup_load(Dm, dg + sg * 64, 8);
        UNROLL for (int db = 0; db < DB; db++) {
            /* rescale O by exp(m_old - m_new) per row. The result must NOT
             * alias the accumulator: with a nonzero input the M1 toolchain
             * miscompiles the aliased form (issue #60), corrupting every
             * threadgroup that runs more than one softmax tile. */
            simdgroup_float8x8 rescaled;
            simdgroup_multiply(rescaled, Dm, O[db]);
            O[db] = rescaled;
        }
        UNROLL for (int kb = 0; kb < KB; kb++) {
            simdgroup_half8x8 Pf;
            simdgroup_load(Pf, ps + sg * 8 * TK + kb * 8, TK);
            UNROLL for (int db = 0; db < DB; db++) {
                simdgroup_half8x8 Vf;
                simdgroup_load(Vf, vt + kb * 8 * D + db * 8, D);
                simdgroup_multiply_accumulate(O[db], Pf, Vf, O[db]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *ot = (threadgroup float *)smem4;
    for (int c0 = 0; c0 < D; c0 += OUT_COLS) {
        UNROLL for (int db = c0 / 8; db < (c0 + OUT_COLS) / 8; db++)
            simdgroup_store(O[db], ot + sg * 8 * OUT_COLS + (db * 8 - c0), OUT_COLS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = lane; i < 8 * OUT_COLS; i += 32) {
            const int rr = i / OUT_COLS, cc = i - rr * OUT_COLS;
            const int t = t0 + sg * 8 + rr;
            const float lr = simd_shuffle(l_r, (ushort)(rr * 4));
            if (t < a.T)
                att[((size_t)t * a.n_heads + h) * D + c0 + cc] = (bfloat)(ot[(sg * 8 + rr) * OUT_COLS + cc] / lr);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define ATTN_PF_CASE(DD) \
    if (fc_attn_d == DD) { \
        threadgroup float4 smem[pf_smem_f4(DD)]; \
        attn_prefill_body<DD>(q, K, V, att, a, tid, tgp, smem); \
        return; \
    }

kernel void attn_prefill(
    device const bfloat *q [[buffer(0)]],
    device const half *K [[buffer(1)]],
    device const half *V [[buffer(2)]],
    device bfloat *att [[buffer(3)]],
    constant nn_attn_prefill_args &a [[buffer(4)]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
    const uint tid = tid2.x;
    ATTN_PF_CASE(64) ATTN_PF_CASE(96) ATTN_PF_CASE(128) ATTN_PF_CASE(256)
}
