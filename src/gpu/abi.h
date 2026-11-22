/* abi - the host <-> Metal kernel contract: argument structs, buffer indices and
 * function-constant indices. Included by both C (host, tests) and MSL.
 * Activations live in device memory as f32; where docs/inkling2.md §6 rounds to bf16, kernels
 * store bf16_round(v) (round-to-nearest-even) in that f32. Weights are bf16, row-major [N, K]
 * exactly as in the checkpoint. Reductions accumulate in f32. Buffer offsets bound by the host
 * must be 16-byte aligned (kernels load 16-byte vectors). Function-constant indices are global:
 * tools/gen_kernels_src.py concatenates every kernel into one source, which is compiled as one
 * unit. MUTATE constants plant a known bug for tests. */
#ifndef NN_ABI_H
#define NN_ABI_H

#ifdef __METAL_VERSION__
#define NN_ABI_SIZE(T, n) static_assert(sizeof(T) == (n), #T " size")
#else
#include <stdint.h>
#define NN_ABI_SIZE(T, n) _Static_assert(sizeof(T) == (n), #T " size")
#endif

enum nn_fc {
    NN_FC_GEMV_ROUND = 0,      /* bool: y = bf16_round(y) */
    NN_FC_GEMV_SOFTCAP = 1,    /* bool: y = softcap * tanh(y / softcap), applied after ROUND */
    NN_FC_GEMV_MUTATE = 2,     /* bool */
    NN_FC_RMSW_MUTATE = 3,     /* bool */
    NN_FC_ATTN_RES_MUTATE = 4, /* bool */
    NN_FC_MSG_DOWN_MUTATE = 5, /* bool */
    NN_FC_MSG_OUT_MUTATE = 6,  /* bool */
};

/* ---- gemv_bf16 -----------------------------------------------------------
 * y[i] = W[row0 + i, :] . x for i < N. W bf16 [*, K], x f32 [K], y f32 [N]. K % 32 == 0.
 * Grid: ceil(N / NN_GEMV_ROWS_PER_TG) threadgroups of NN_GEMV_TG threads. */
enum { NN_GEMV_BUF_W = 0, NN_GEMV_BUF_X = 1, NN_GEMV_BUF_Y = 2, NN_GEMV_BUF_ARGS = 3 };
typedef struct {
    int32_t N, K, row0;
    float softcap;
} nn_gemv_args;
NN_ABI_SIZE(nn_gemv_args, 16);

#define NN_GEMV_TG 128
#define NN_GEMV_ROWS_PER_SG 4
#define NN_GEMV_KSPLIT 4
#define NN_GEMV_ROWS_PER_TG (NN_GEMV_TG / 32 / NN_GEMV_KSPLIT * NN_GEMV_ROWS_PER_SG)

/* ---- rmsnorm_w -----------------------------------------------------------
 * out[b] = bf16_round(gamma_b * x[b] / sqrt(mean(x[b]^2) + eps)) for b < n.
 * x, out f32 [n, D]; gamma_b = gamma + b * gamma_stride, bf16 [D] (stride 0 shares one gamma).
 * D % 4 == 0. Grid: n threadgroups of NN_RMSW_TG threads. */
enum { NN_RMSW_BUF_X = 0, NN_RMSW_BUF_GAMMA = 1, NN_RMSW_BUF_OUT = 2, NN_RMSW_BUF_ARGS = 3 };
typedef struct {
    int32_t D, n, gamma_stride;
    float eps;
} nn_rmsw_args;
NN_ABI_SIZE(nn_rmsw_args, 16);

#define NN_RMSW_TG 256

/* ---- attn_res (docs/inkling2.md P6) --------------------------------------
 * src f32 [n, D] packed, 1 <= n <= NN_ATTN_RES_MAX_SRC; q f32 [nq, D]; out f32 [nq, D].
 * The executor keeps B ++ [h] as consecutive D-vectors in one buffer and binds it at the
 * offset of the first source. D % 4 == 0. Grid: nq threadgroups of NN_ATTN_RES_TG threads. */
enum { NN_ATTN_RES_BUF_SRC = 0, NN_ATTN_RES_BUF_Q = 1, NN_ATTN_RES_BUF_OUT = 2, NN_ATTN_RES_BUF_ARGS = 3 };
typedef struct {
    int32_t D, n, nq;
    float eps;
} nn_attn_res_args;
NN_ABI_SIZE(nn_attn_res_args, 16);

#define NN_ATTN_RES_TG 256
#define NN_ATTN_RES_MAX_SRC 6

/* ---- msg_gate_down, msg_gate_out (docs/inkling2.md P9) --------------------
 * ng gates per launch, gate g = threadgroup y. x_g = x + g * x_stride (0 shares x), m_g = m + g*D,
 * z_g = z + g*R, out_g = out + g*D; Down_g = down + g * down_stride (bf16 [R, 2D]); F_g, Gn_g =
 * f/gn + g * fg_stride (bf16 [D, R]). D % 32 == 0; R / 8 is a power of two <= 32.
 * msg_gate_down: z = f32(bf16(Down . bf16([rms(x); rms(m)]))).
 *   Grid: (R / NN_MSG_DOWN_ROWS_PER_TG, ng) threadgroups of NN_MSG_TG threads.
 * msg_gate_out: out = (1 - tanh(F z)) * x + tanh(Gn z) * m.
 *   Grid: (D / NN_MSG_OUT_ROWS_PER_TG, ng) threadgroups of NN_MSG_TG threads. */
enum {
    NN_MSG_BUF_X = 0,
    NN_MSG_BUF_M = 1,
    NN_MSG_BUF_DOWN = 2,
    NN_MSG_BUF_F = 2,
    NN_MSG_BUF_GN = 3,
    NN_MSG_BUF_Z = 4,
    NN_MSG_BUF_OUT = 5,
    NN_MSG_BUF_ARGS = 6,
};
typedef struct {
    int32_t D, R, x_stride, down_stride, fg_stride;
    float eps;
} nn_msg_args;
NN_ABI_SIZE(nn_msg_args, 24);

#define NN_MSG_TG 128
#define NN_MSG_DOWN_ROWS_PER_TG 8
#define NN_MSG_OUT_ROWS_PER_TG 32

/* ---- argmax --------------------------------------------------------------
 * logits f32 [V]; ring int32; seq uint32. One threadgroup of NN_ARGMAX_TG threads.
 * Writes ring[ring_slot] then seq = seq_value as its last store. */
enum { NN_ARGMAX_BUF_LOGITS = 0, NN_ARGMAX_BUF_RING = 1, NN_ARGMAX_BUF_SEQ = 2, NN_ARGMAX_BUF_ARGS = 3 };
typedef struct {
    int32_t V, ring_slot;
    uint32_t seq_value;
} nn_argmax_args;
NN_ABI_SIZE(nn_argmax_args, 12);

#define NN_ARGMAX_TG 1024

#endif /* NN_ABI_H */
