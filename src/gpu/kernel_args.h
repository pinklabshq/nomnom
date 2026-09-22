/* kernel_args - argument structs and function-constant indices shared by the
 * host (exec.m, tests, ubench) and the Metal kernels. Plain C types only. */
#ifndef NN_KERNEL_ARGS_H
#define NN_KERNEL_ARGS_H

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

/* ---- ring / sync ------------------------------------------------------- */
#define NN_RING_SLOTS 8

/* ---- gemv_q4 / gemv_q8 --------------------------------------------------
 * buffers: 0 region A, 1 region B, 2 x (half), 3 bias (float; dummy when
 * FC_GEMV_BIAS is false), 4 y (float or half per epilogue), 5 args.
 * Threadgroup = NN_GEMV_TG threads (4 simdgroups); a plain call covers
 * NN_GEMV_ROWS_PER_TG rows; the interleaved gate/up epilogues cover
 * NN_GEMV_MUL_OUT_PER_TG outputs (2x that many weight rows) per threadgroup.
 * gemv_q4_nb: x holds B rows with stride ldx elements; y gets B rows, ldy. */
typedef struct {
    int32_t N, K;
    int32_t B, ldx, ldy;
} nn_gemv_args;

#define NN_GEMV_TG 128
#define NN_GEMV_ROWS_PER_TG 16
#define NN_GEMV_MUL_OUT_PER_TG 8

/* function-constant indices are GLOBAL: the Makefile compiles all kernels as
 * one translation unit (kernels_all.metal), so every index below must be
 * unique or the Metal compiler rejects the concatenation. */
#define NN_FC_GEMV_BIAS 0          /* bool */
#define NN_FC_GEMV_EPI 1           /* int: NN_EPI_* */
#define NN_EPI_STORE_F32 0
#define NN_EPI_STORE_F16 1
#define NN_EPI_SILU_MUL 2          /* interleaved gate/up blocks of 64 -> half */
#define NN_EPI_GELU_MUL 3
#define NN_FC_GEMV_MUTATE 2        /* int, tests only: 1 swaps the nibble order */
/* gemv_q8 shares gemv_q4's argument layout but needs its own indices: all
 * kernels compile as one translation unit (see note at top). */
#define NN_FC_GEMV_Q8_BIAS 20      /* bool */
#define NN_FC_GEMV_Q8_EPI 21       /* int: NN_EPI_* */

/* ---- gemm_q4_bf16 / gemm_q8_bf16 ---------------------------------------
 * Y[T][N] = X[T][K] . W[N][K]^T (+bias) (+epilogue)
 * buffers: 0 region A, 1 region B, 2 X (bfloat, row stride ldx), 3 bias,
 * 4 Y (bfloat / float / float residual target per epilogue, row stride ldy),
 * 5 args. Grid: (ceil(N/tile_n), ceil(T/tile_m)) threadgroups. */
typedef struct {
    int32_t T, N, K, ldx, ldy;
} nn_gemm_args;

#define NN_FC_GEMM_BIAS 3
#define NN_FC_GEMM_EPI 4           /* NN_GEMM_EPI_* */
#define NN_FC_GEMM_TILE 5          /* 0 = 32x64, 1 = 64x128 */
#define NN_FC_GEMM_MUTATE 6        /* int, tests only: 1 drops the N guard, 2 shifts the scale group */
#define NN_GEMM_EPI_STORE_F32 0
#define NN_GEMM_EPI_STORE_BF16 1
#define NN_GEMM_EPI_RESID_F32 2    /* Y[t][n] += acc */
#define NN_GEMM_EPI_SILU_MUL 3     /* interleaved gate/up -> bfloat [T][N/2] */
#define NN_GEMM_EPI_GELU_MUL 4
#define NN_GEMM_TILE_32x64 0
#define NN_GEMM_TILE_64x128 1
#define NN_GEMM_TG_32x64 128       /* threads per threadgroup per tile variant */
#define NN_GEMM_TG_64x128 256

/* ---- attn_dec / attn_merge ----------------------------------------------
 * attn_dec buffers: 0 qkv (float [n_heads+2*n_kv][D], unroped), 1 cos/sin
 * table (float [ctx][D]: D/2 cos then D/2 sin), 2 K slab (half [n_kv][ctx][D]),
 * 3 V slab, 4 partials (float [n_split][n_heads][2+D]: m, l, o), 5 att out
 * (half [n_heads*D]; written directly when n_split == 1), 6 args.
 * Grid: (n_kv, n_split) threadgroups of NN_ATTN_TG threads.
 * attn_merge buffers: 0 partials, 1 att (half), 2 args. n_heads threadgroups. */
typedef struct {
    int32_t n_heads, n_kv, D, ctx;
    int32_t pos, n_split;
    int32_t rope_mode, rot;      /* NN_ROPE_NEOX pairs (i, i+rot/2); NN_ROPE_GPTJ pairs (2i, 2i+1); rot <= D */
    float scale, softcap;
} nn_attn_dec_args;

#define NN_ROPE_NEOX 0
#define NN_ROPE_GPTJ 1

#define NN_ATTN_TG 256
#define NN_ATTN_MAX_SPLIT 32
#define NN_ATTN_MERGE_TG 256
#define NN_FC_ATTN_D 7             /* int: 64, 96, 128, 256 */
#define NN_FC_ATTN_G 8             /* int: heads per kv head */
#define NN_FC_ATTN_SOFTCAP 9       /* bool */
#define NN_FC_ATTN_MUTATE 10       /* int, tests only: 1 causal +1, 2 head%n_kv group map, 3 rope pair (i, i+1) */

/* ---- rope_kvstore (prefill) --------------------------------------------
 * buffers: 0 qkv (float [T][(n_heads+2*n_kv)*D]), 1 cos/sin table, 2 K slab,
 * 3 V slab, 4 q out (bfloat [T][n_heads][D], roped), 5 args.
 * Rows t map to cache positions pos0 + t. Grid: T threadgroups. */
typedef struct {
    int32_t T, pos0, n_heads, n_kv, D, ctx;
    int32_t rope_mode, rot;
} nn_rope_args;

#define NN_ROPE_TG 256

/* ---- attn_prefill --------------------------------------------------------
 * buffers: 0 q (bfloat [T][n_heads][D]), 1 K slab, 2 V slab, 3 att out
 * (bfloat [T][n_heads*D]), 4 args. Keys attended: [0, pos0 + t] for row t,
 * further limited to (key > pos0 + t - window) when window > 0.
 * Grid: (ceil(T/32), n_heads) threadgroups. */
typedef struct {
    int32_t T, pos0, n_heads, n_kv, D, ctx, window;
    float scale, softcap;
} nn_attn_prefill_args;

#define NN_ATTN_PREFILL_TG 128

/* ---- resid_rms -----------------------------------------------------------
 * buffers: 0 y (float [T][H]; ignored with FC skip_resid), 1 x (float [T][H],
 * updated in place), 2 gamma (float [H]), 3 xn out ([T][H], type per FC),
 * 4 args. Grid: T threadgroups of NN_RMS_TG threads. */
typedef struct {
    int32_t H, T, ldx;
    float eps;
} nn_rms_args;

#define NN_RMS_TG 256
#define NN_FC_RMS_SKIP_RESID 11    /* bool */
#define NN_FC_RMS_GAMMA_PLUS_ONE 12 /* bool */
#define NN_FC_RMS_OUT 13            /* NN_RMS_OUT_* */
#define NN_RMS_OUT_F16 0
#define NN_RMS_OUT_BF16 1
#define NN_RMS_OUT_F32 2
#define NN_FC_RMS_MUTATE 14

/* ---- embed_gather --------------------------------------------------------
 * buffers: 0 embedding region A (or BF16 rows), 1 region B, 2 tokens
 * (int32; row t reads tokens[tok_off + t]), 3 x out (float [T][H]),
 * 4 gamma0 (float [H]), 5 xn out ([T][H], type per FC), 6 args.
 * Fused first RMSNorm. Grid: T threadgroups of NN_RMS_TG threads. */
typedef struct {
    int32_t H, V, tok_off, T;
    float eps, embed_scale;
} nn_embed_args;

#define NN_FC_EMBED_CLASS 15       /* 0 = Q4A_G64, 1 = Q8A_G64, 2 = BF16 */
#define NN_FC_EMBED_GAMMA_PLUS_ONE 16
#define NN_FC_EMBED_OUT 17         /* NN_RMS_OUT_* */
#define NN_FC_EMBED_MUTATE 18

/* ---- argmax --------------------------------------------------------------
 * buffers: 0 logits (float [V]), 1 token ring (int32), 2 seq (uint32),
 * 3 args. One threadgroup of NN_ARGMAX_TG threads. Writes ring[ring_slot]
 * then seq = seq_value as its last store. */
typedef struct {
    int32_t V, ring_slot;
    uint32_t seq_value;
} nn_argmax_args;

#define NN_ARGMAX_TG 1024
#define NN_FC_ARGMAX_MUTATE 19

#endif /* NN_KERNEL_ARGS_H */
