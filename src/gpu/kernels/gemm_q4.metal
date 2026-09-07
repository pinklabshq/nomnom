#include "common.h"

constant bool gemm_fc_bias   [[function_constant(NN_FC_GEMM_BIAS)]];
constant int  gemm_fc_epi    [[function_constant(NN_FC_GEMM_EPI)]];
constant int  gemm_fc_tile   [[function_constant(NN_FC_GEMM_TILE)]];
constant int  gemm_fc_mutate [[function_constant(NN_FC_GEMM_MUTATE)]];

/* weight staging: 0 = Q4 nibbles staged exactly as bf16(128 + q), scale/bias applied per
 * 64-group on the accumulators; 1 = Q4 dequantized to bf16 in the loader; 2 = bf16 weights */
#define GEMM_W_Q4_EXACT 0
#define GEMM_W_Q4_DEQ   1
#define GEMM_W_BF16     2
#define GEMM_W_Q8       3

static inline uint4 gemm_q4_expand8(uint w) {
    const uint base = 0x43004300u;
    return uint4(base | (w & 0xFu) | ((w << 12) & 0x000F0000u),
                 base | ((w >> 8) & 0xFu) | ((w << 4) & 0x000F0000u),
                 base | ((w >> 16) & 0xFu) | ((w >> 4) & 0x000F0000u),
                 base | ((w >> 24) & 0xFu) | ((w >> 12) & 0x000F0000u));
}

static inline uint gemm_pack_bf16(float lo, float hi) {
    return (uint)as_type<ushort>((bfloat)lo) | ((uint)as_type<ushort>((bfloat)hi) << 16);
}

static inline uint4 gemm_q4_dequant8(uint w, float s, float b) {
    uint4 r;
    r.x = gemm_pack_bf16(s * (float)(w & 0xFu) + b, s * (float)((w >> 4) & 0xFu) + b);
    r.y = gemm_pack_bf16(s * (float)((w >> 8) & 0xFu) + b, s * (float)((w >> 12) & 0xFu) + b);
    r.z = gemm_pack_bf16(s * (float)((w >> 16) & 0xFu) + b, s * (float)((w >> 20) & 0xFu) + b);
    r.w = gemm_pack_bf16(s * (float)((w >> 24) & 0xFu) + b, s * (float)((w >> 28) & 0xFu) + b);
    return r;
}

static inline uint4 gemm_q8_dequant8(uint lo, uint hi, float s, float b) {
    uint4 r;
    r.x = gemm_pack_bf16(s * (float)(lo & 0xFFu) + b, s * (float)((lo >> 8) & 0xFFu) + b);
    r.y = gemm_pack_bf16(s * (float)((lo >> 16) & 0xFFu) + b, s * (float)((lo >> 24) & 0xFFu) + b);
    r.z = gemm_pack_bf16(s * (float)(hi & 0xFFu) + b, s * (float)((hi >> 8) & 0xFFu) + b);
    r.w = gemm_pack_bf16(s * (float)((hi >> 16) & 0xFFu) + b, s * (float)((hi >> 24) & 0xFFu) + b);
    return r;
}

/* gelu_tanh as g * sigmoid(2k(g + 0.044715 g^3)): finite for every g, unlike tanh() under fast math */
static inline float gemm_gelu(float g) {
    const float z = 1.5957691216057308f * (g + 0.044715f * g * g * g);
    return g / (1.0f + exp(-z));
}

static inline float gemm_bf16_sum8(uint4 v) {
    const float2 a = float2(as_type<bfloat2>(v.x)) + float2(as_type<bfloat2>(v.y));
    const float2 b = float2(as_type<bfloat2>(v.z)) + float2(as_type<bfloat2>(v.w));
    const float2 c = a + b;
    return c.x + c.y;
}

static inline uint4 gemm_load_bf16x8(device const bfloat *src, bool vec) {
    if (vec) return *reinterpret_cast<device const uint4 *>(src);
    device const ushort *u = reinterpret_cast<device const ushort *>(src);
    return uint4((uint)u[0] | ((uint)u[1] << 16), (uint)u[2] | ((uint)u[3] << 16),
                 (uint)u[4] | ((uint)u[5] << 16), (uint)u[6] | ((uint)u[7] << 16));
}

/* One BM x BN output tile computed as PASSES passes over BN/PASSES weight rows, so every
 * simdgroup accumulates a 32x16 sub-tile (8 fragments) per pass. MUL epilogues use two
 * passes over one 128-row gate|up block: pass 0 = gate rows, pass 1 = up rows. */
template <int BM, int BN, int BK, int SGM, int SGN, int PASSES, bool MUL, int WMODE>
static inline void gemm_tile(device const uint *A, device const uint *B, device const bfloat *X,
                             device const float *bias, device void *Yv, constant nn_gemm_args &args,
                             threadgroup bfloat *sx, threadgroup bfloat *sw, threadgroup float *ss,
                             threadgroup float *sb, threadgroup float *sxs,
                             uint2 tg, uint tid_u, uint sgid, uint lane) {
    constexpr int NT = 32 * SGM * SGN;
    constexpr int BNP = BN / PASSES;
    constexpr int TM = BM / SGM, TN = BNP / SGN;
    constexpr int FM = TM / 8, FN = TN / 8;
    constexpr int XCH = BK / 8;
    constexpr int WCH = (WMODE == GEMM_W_BF16 || WMODE == GEMM_W_Q8) ? BK / 8 : BK / 16;
    constexpr int WSPAN = (WMODE == GEMM_W_BF16 || WMODE == GEMM_W_Q8) ? 8 : 16;
    constexpr bool EXACT = WMODE == GEMM_W_Q4_EXACT;

    const int tid = (int)tid_u;
    const int T = args.T, N = args.N, K = args.K;
    const int ldx = args.ldx, ldy = args.ldy;
    const int m0 = (int)tg.y * BM, n0 = (int)tg.x * BN;
    const int sm0 = ((int)sgid / SGN) * TM, sn0 = ((int)sgid % SGN) * TN;
    const int lr = (int)(((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
    const int lc = (int)(((lane >> 3) & 1u) * 4u + (lane & 1u) * 2u);
    const int mut = is_function_constant_defined(gemm_fc_mutate) ? gemm_fc_mutate : 0;
    const int ngroups = K / 64;
    const bool xvec = (ldx & 7) == 0;
    const int kwords = K / 8, gwords = K / 64;

    simdgroup_float8x8 acc[PASSES][FM][FN], P[FM][FN];
    float accf[PASSES][FM][FN][2];
    #pragma unroll
    for (int p = 0; p < PASSES; p++)
        #pragma unroll
        for (int i = 0; i < FM; i++)
            #pragma unroll
            for (int j = 0; j < FN; j++) {
                acc[p][i][j] = simdgroup_float8x8(0.0f);
                accf[p][i][j][0] = 0.0f;
                accf[p][i][j][1] = 0.0f;
            }
    #pragma unroll
    for (int i = 0; i < FM; i++)
        #pragma unroll
        for (int j = 0; j < FN; j++) P[i][j] = simdgroup_float8x8(0.0f);

    for (int pass = 0; pass < PASSES; pass++) {
        const int nb = n0 + pass * BNP;
        float xs_acc[FM];
        #pragma unroll
        for (int i = 0; i < FM; i++) xs_acc[i] = 0.0f;

        for (int k0 = 0; k0 < K; k0 += BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int g = k0 / 64;
            if (mut == 2) g = (g + 1) % ngroups;
            const bool gstart = (k0 % 64) == 0;

            if (EXACT && gstart) {
                for (int r = tid; r < BNP; r += NT) {
                    const int n = nb + r;
                    const uint bw = (n < N) ? B[(ulong)n * gwords + g] : 0u;
                    const float s = deq_scale(bw);
                    ss[r] = s;
                    sb[r] = deq_biasv(bw) - 128.0f * s;
                }
            }

            for (int e = tid; e < BM * XCH; e += NT) {
                const int r = e / XCH, c = e % XCH;
                const int t = m0 + r;
                uint4 v = uint4(0u);
                if (t < T) v = gemm_load_bf16x8(X + (ulong)t * ldx + k0 + c * 8, xvec);
                *reinterpret_cast<threadgroup uint4 *>(sx + r * BK + c * 8) = v;
                if (EXACT) {
                    float rs = gemm_bf16_sum8(v);
                    rs += simd_shuffle_xor(rs, 1);
                    if (XCH >= 4) rs += simd_shuffle_xor(rs, 2);
                    if (XCH >= 8) rs += simd_shuffle_xor(rs, 4);
                    if (c == 0) sxs[r] = rs;
                }
            }

            for (int e = tid; e < BNP * WCH; e += NT) {
                const int r = e / WCH, c = e % WCH;
                const int n = nb + r;
                threadgroup uint4 *dst = reinterpret_cast<threadgroup uint4 *>(sw + r * BK + c * WSPAN);
                if (WMODE == GEMM_W_BF16) {
                    device const bfloat *W = reinterpret_cast<device const bfloat *>(A);
                    dst[0] = (n < N) ? *reinterpret_cast<device const uint4 *>(W + (ulong)n * K + k0 + c * 8) : uint4(0u);
                } else if (WMODE == GEMM_W_Q8) {
                    if (n < N) {
                        const int kw8 = K / 4;
                        const uint2 w8 = *reinterpret_cast<device const uint2 *>(A + (ulong)n * kw8 + (k0 + c * 8) / 4);
                        const uint bw = B[(ulong)n * gwords + g];
                        const float s = deq_scale(bw), b = deq_biasv(bw);
                        dst[0] = gemm_q8_dequant8(w8.x, w8.y, s, b);
                    } else {
                        dst[0] = uint4(0u);
                    }
                } else if (n < N) {
                    const uint2 w = *reinterpret_cast<device const uint2 *>(A + (ulong)n * kwords + k0 / 8 + c * 2);
                    if (EXACT) {
                        dst[0] = gemm_q4_expand8(w.x);
                        dst[1] = gemm_q4_expand8(w.y);
                    } else {
                        const uint bw = B[(ulong)n * gwords + g];
                        const float s = deq_scale(bw), b = deq_biasv(bw);
                        dst[0] = gemm_q4_dequant8(w.x, s, b);
                        dst[1] = gemm_q4_dequant8(w.y, s, b);
                    }
                } else {
                    dst[0] = uint4(0u);
                    dst[1] = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (int kk = 0; kk < BK; kk += 8) {
                simdgroup_bfloat8x8 a[FM], b[FN];
                #pragma unroll
                for (int i = 0; i < FM; i++) simdgroup_load(a[i], sx + (sm0 + 8 * i) * BK + kk, BK);
                #pragma unroll
                for (int j = 0; j < FN; j++) simdgroup_load(b[j], sw + (sn0 + 8 * j) * BK + kk, BK, ulong2(0, 0), true);
                #pragma unroll
                for (int i = 0; i < FM; i++)
                    #pragma unroll
                    for (int j = 0; j < FN; j++) {
                        if (!EXACT) simdgroup_multiply_accumulate(acc[pass][i][j], a[i], b[j], acc[pass][i][j]);
                        else if (kk == 0 && gstart) simdgroup_multiply(P[i][j], a[i], b[j]);
                        else simdgroup_multiply_accumulate(P[i][j], a[i], b[j], P[i][j]);
                    }
            }

            if (EXACT) {
                #pragma unroll
                for (int i = 0; i < FM; i++) xs_acc[i] += sxs[sm0 + 8 * i + lr];
                if (((k0 + BK) % 64) == 0) {
                    #pragma unroll
                    for (int j = 0; j < FN; j++) {
                        const int cl = sn0 + 8 * j + lc;
                        const float2 s = float2(ss[cl], ss[cl + 1]), bp = float2(sb[cl], sb[cl + 1]);
                        #pragma unroll
                        for (int i = 0; i < FM; i++) {
                            const float2 pv = float2(P[i][j].thread_elements()[0], P[i][j].thread_elements()[1]);
                            accf[pass][i][j][0] = fma(s.x, pv.x, fma(bp.x, xs_acc[i], accf[pass][i][j][0]));
                            accf[pass][i][j][1] = fma(s.y, pv.y, fma(bp.y, xs_acc[i], accf[pass][i][j][1]));
                        }
                    }
                    #pragma unroll
                    for (int i = 0; i < FM; i++) xs_acc[i] = 0.0f;
                }
            }
        }
    }

    if (!EXACT) {
        #pragma unroll
        for (int p = 0; p < PASSES; p++)
            #pragma unroll
            for (int i = 0; i < FM; i++)
                #pragma unroll
                for (int j = 0; j < FN; j++) {
                    accf[p][i][j][0] = acc[p][i][j].thread_elements()[0];
                    accf[p][i][j][1] = acc[p][i][j].thread_elements()[1];
                }
    }

    device float *Yf = reinterpret_cast<device float *>(Yv);
    device bfloat *Yb = reinterpret_cast<device bfloat *>(Yv);
    if (MUL) {
        const int ocol0 = (n0 / 128) * 64;
        #pragma unroll
        for (int j = 0; j < FN; j++)
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                const int col = sn0 + 8 * j + lc + e;
                const int ng = n0 + col, nu = n0 + BNP + col;
                const bool nok = ng < N || mut == 1;
                const float bg = (gemm_fc_bias && ng < N) ? bias[ng] : 0.0f;
                const float bu = (gemm_fc_bias && nu < N) ? bias[nu] : 0.0f;
                #pragma unroll
                for (int i = 0; i < FM; i++) {
                    const int t = m0 + sm0 + 8 * i + lr;
                    if (t >= T || !nok) continue;
                    const float gv = accf[0][i][j][e] + bg;
                    const float uv = accf[PASSES - 1][i][j][e] + bu;
                    const float act = (gemm_fc_epi == NN_GEMM_EPI_SILU_MUL) ? silu_f(gv) : gemm_gelu(gv);
                    Yb[(ulong)t * ldy + ocol0 + col] = (bfloat)(act * uv);
                }
            }
        return;
    }
    #pragma unroll
    for (int p = 0; p < PASSES; p++)
        #pragma unroll
        for (int j = 0; j < FN; j++)
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                const int n = n0 + p * BNP + sn0 + 8 * j + lc + e;
                const bool nok = n < N || mut == 1;
                const float bv = (gemm_fc_bias && n < N) ? bias[n] : 0.0f;
                #pragma unroll
                for (int i = 0; i < FM; i++) {
                    const int t = m0 + sm0 + 8 * i + lr;
                    if (t >= T || !nok) continue;
                    const float v = accf[p][i][j][e] + bv;
                    const ulong o = (ulong)t * ldy + n;
                    if (gemm_fc_epi == NN_GEMM_EPI_STORE_F32) Yf[o] = v;
                    else if (gemm_fc_epi == NN_GEMM_EPI_STORE_BF16) Yb[o] = (bfloat)v;
                    else Yf[o] += v;
                }
            }
}

#define GEMM_RUN(BM, BN, BK, SGM, SGN, PASSES, MUL, WMODE)                                        \
    do {                                                                                          \
        threadgroup bfloat sx[BM * BK];                                                           \
        threadgroup bfloat sw[(BN / PASSES) * BK];                                                \
        threadgroup float ss[BN / PASSES], sb[BN / PASSES], sxs[BM];                              \
        gemm_tile<BM, BN, BK, SGM, SGN, PASSES, MUL, WMODE>(A, B, X, bias, Y, args, sx, sw, ss,   \
                                                            sb, sxs, tg, tid, sgid, lane);        \
    } while (0)

#define GEMM_KERNEL(NAME, WMODE)                                                                  \
    kernel void NAME(device const uint *A [[buffer(0)]],                                          \
                     device const uint *B [[buffer(1)]],                                          \
                     device const bfloat *X [[buffer(2)]],                                        \
                     device const float *bias [[buffer(3)]],                                      \
                     device void *Y [[buffer(4)]],                                                \
                     constant nn_gemm_args &args [[buffer(5)]],                                   \
                     uint2 tg [[threadgroup_position_in_grid]],                                   \
                     uint tid [[thread_index_in_threadgroup]],                                    \
                     uint sgid [[simdgroup_index_in_threadgroup]],                                \
                     uint lane [[thread_index_in_simdgroup]]) {                                   \
        const bool mul = gemm_fc_epi == NN_GEMM_EPI_SILU_MUL || gemm_fc_epi == NN_GEMM_EPI_GELU_MUL; \
        if (gemm_fc_tile == NN_GEMM_TILE_64x128) {                                                \
            if (mul) GEMM_RUN(64, 128, 64, 2, 4, 2, true, WMODE);                                 \
            else if (WMODE == GEMM_W_Q4_EXACT) GEMM_RUN(64, 128, 64, 2, 4, 2, false, WMODE);      \
            else GEMM_RUN(64, 128, 32, 2, 4, 1, false, WMODE);                                    \
        } else {                                                                                  \
            if (mul) GEMM_RUN(32, 128, 64, 1, 4, 2, true, WMODE);                                 \
            else GEMM_RUN(32, 64, 64, 1, 4, 1, false, WMODE);                                     \
        }                                                                                         \
    }

GEMM_KERNEL(gemm_q4_bf16, GEMM_W_Q4_EXACT)
GEMM_KERNEL(gemm_q4_bf16_deq, GEMM_W_Q4_DEQ)
GEMM_KERNEL(gemm_q8_bf16, GEMM_W_Q8)
/* pre-dequantized weights: buffer 0 holds bf16 W[N][K]; buffer 1 is unused */
GEMM_KERNEL(gemm_bf16, GEMM_W_BF16)
