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
    int32_t D, gamma_stride;
    float eps;
} nn_rmsw_args;
NN_ABI_SIZE(nn_rmsw_args, 12);

#define NN_RMSW_TG 256

/* ---- attn_res (docs/inkling2.md P6) --------------------------------------
 * src f32 [n, D] packed, 1 <= n <= NN_ATTN_RES_MAX_SRC; q f32 [nq, D]; out f32 [nq, D].
 * The executor keeps B ++ [h] as consecutive D-vectors in one buffer and binds it at the
 * offset of the first source. D % 4 == 0. Grid: nq threadgroups of NN_ATTN_RES_TG threads. */
enum { NN_ATTN_RES_BUF_SRC = 0, NN_ATTN_RES_BUF_Q = 1, NN_ATTN_RES_BUF_OUT = 2, NN_ATTN_RES_BUF_ARGS = 3 };
typedef struct {
    int32_t D, n;
    float eps;
} nn_attn_res_args;
NN_ABI_SIZE(nn_attn_res_args, 12);

#define NN_ATTN_RES_TG 256
#define NN_ATTN_RES_MAX_SRC 5 /* B ++ [h] = [e, P1, P2, P3, P4] at most */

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

/* ==== attention block (docs/inkling2.md §3.3, L5-L11) ======================================
 * Decode of one token at position t through one visit, after the gemv_bf16 (rounded) projections
 * u_q -> [q (H d) | gate (H d) | r (H R) | sink (H)], u_k -> k0, u_v -> v0 and, for global visits,
 * u_k -> dk, u_v -> dv (weight_proj, G x 4 each):
 *   qr_post -> q, lrel;  kv_post -> K, V rows of position t;  attn_dec_qk, attn_dec_pv,
 *   attn_dec_out -> bf16(o * sigmoid(gate)), the wo input.  sconv_res handles L5/L6 and L10/L11.
 * KV cache, one region per visit (offsets and sizes in gpu/kv_layout.h): [K | V], each half bf16
 * [G][rows][d]. A local visit is a ring of rows = W (position s in row s mod W, so it holds
 * t-W+1..t); a global visit is linear (row s), rows = its context capacity.
 * Conv state, one per conv (k, v, attn, mlp) per visit: f32 [3][C], row 0 = x_{t-3}, row 2 = x_{t-1},
 * zeroed at sequence start. It holds raw conv inputs, which are bf16-valued (§4.1). */
enum nn_fc_attn {
    NN_FC_QR_MUTATE = 32,     /* bool */
    NN_FC_KV_MUTATE = 33,     /* bool */
    NN_FC_ATTN_QK_MUTATE = 34, /* bool */
    NN_FC_ATTN_PV_MUTATE = 35, /* bool */
    NN_FC_ATTN_OUT_MUTATE = 36, /* bool */
    NN_FC_SCONV_MUTATE = 37,  /* bool */
};

/* ---- qr_post (A1, A5) ----------------------------------------------------
 * Per head h: q_h = bf16(clip(q_h * qscale_h, theta_qk)), r_h = bf16(clip(r_h * rscale_h, theta_rel));
 * log_scale (global visits) then multiplies both by tau(t) (P5) and rounds again (§6).
 * lrel[h, x] = bf16(r_h . proj[:, x]) for x < X (M:263, a bf16 matmul).
 * qin f32 [H d], rin f32 [H R]; qscale bf16 [H, d]; rscale bf16 [H, R]; proj bf16 [R, X];
 * q f32 [H d], lrel f32 [H, X]. d <= NN_QR_TG, d % 32 == 0, R <= 32.
 * Grid: H threadgroups of NN_QR_TG threads. */
enum {
    NN_QR_BUF_QIN = 0,
    NN_QR_BUF_RIN = 1,
    NN_QR_BUF_QSCALE = 2,
    NN_QR_BUF_RSCALE = 3,
    NN_QR_BUF_PROJ = 4,
    NN_QR_BUF_Q = 5,
    NN_QR_BUF_LREL = 6,
    NN_QR_BUF_ARGS = 7,
};
typedef struct {
    int32_t d, R, X, t, log_scale;
    float theta_qk, theta_rel, alpha, n_floor;
} nn_qr_args;
NN_ABI_SIZE(nn_qr_args, 36);

#define NN_QR_TG 256

/* ---- kv_post (A2-A4, P7, P8) ---------------------------------------------
 * Threadgroup (g, y): kv head g of the key (y = 0) or value (y = 1). For channel c = g d + i:
 *   static:  x1 = bf16((sum_j w[c, j] x_{t-3+j} + x_t) / sqrt(5)), w bf16 [G d, 4] (*_sconv.weight)
 *   dynamic: x1 = bf16((sum_l (w[l, c] + delta[g, l]) x_{t-l} + x_t) / 3), w bf16 [4, G d] (static_w),
 *            delta f32 [G, 4] (the weight_proj gemv output)
 *   key: k_g = bf16(clip(x1_g, theta)); value: v_g = bf16(rms(x1_g)) with eps.
 * Writes cache row `row` of head g (bf16 [G][rows][d], the visit's K or V half) and shifts the
 * conv state. x f32 [G d]. delta is unread when dynamic == 0. d % 32 == 0, d <= 1024.
 * Grid: (G, 2) threadgroups of d threads. */
enum {
    NN_KV_BUF_XK = 0,
    NN_KV_BUF_XV = 1,
    NN_KV_BUF_WK = 2,
    NN_KV_BUF_WV = 3,
    NN_KV_BUF_DK = 4,
    NN_KV_BUF_DV = 5,
    NN_KV_BUF_SK = 6,
    NN_KV_BUF_SV = 7,
    NN_KV_BUF_K = 8,
    NN_KV_BUF_V = 9,
    NN_KV_BUF_ARGS = 10,
};
typedef struct {
    int32_t G, d, rows, row, dynamic;
    float theta, eps;
} nn_kv_args;
NN_ABI_SIZE(nn_kv_args, 28);

/* ---- attn_dec_qk, attn_dec_pv, attn_dec_out (A7, A8 up to the wo input) ---
 * Keys s0..t, s0 = nn_attn_first_key(t, window); key i = s - s0 lives in cache row s (global,
 * window == 0) or s mod window (local). The n keys split into nsplit chunks of `chunk` keys
 * (nn_attn_split). Query head h uses kv head h / NN_ATTN_GROUP; H == NN_ATTN_GROUP * G.
 * Rounding follows M:126-135 and M:541: l = bf16(bf16(bf16(q . k) * scale) + bias),
 * p = bf16(softmax([l, sink])), o = bf16(sum p v), out = bf16(o * sigmoid(gate)).
 * attn_dec_qk: logits (bf16 bits [H][n]) and per-chunk (max, sum exp) stats f32 [nsplit][H][2].
 * attn_dec_pv: merges the stats with the sink into the softmax denominator, writes the chunk's
 *   partial sum p v to part f32 [nsplit][H][d].  Grids: (nsplit, G) threadgroups of NN_ATTN_TG.
 * attn_dec_out: sums the partials. Grid: H threadgroups of d threads.
 * q f32 [H d]; K, V: the visit's halves; lrel f32 [H, X]; sink f32 [H]; gate f32 [H d];
 * out f32 [H d]. d / 8 is a power of two, NN_ATTN_GROUP <= d / 8 <= 32. */
enum {
    NN_ATTN_BUF_Q = 0,
    NN_ATTN_BUF_K = 1,
    NN_ATTN_BUF_V = 2,
    NN_ATTN_BUF_LREL = 3,
    NN_ATTN_BUF_SINK = 4,
    NN_ATTN_BUF_GATE = 5,
    NN_ATTN_BUF_LOGITS = 6,
    NN_ATTN_BUF_STATS = 7,
    NN_ATTN_BUF_PART = 8,
    NN_ATTN_BUF_OUT = 9,
    NN_ATTN_BUF_ARGS = 10,
};
typedef struct {
    int32_t H, d, X, t, window, rows, chunk, nsplit;
    float scale; /* (float)(1 / sqrt(d)) */
} nn_attn_args;
NN_ABI_SIZE(nn_attn_args, 36);

#define NN_ATTN_TG 128
#define NN_ATTN_GROUP 3 /* query heads per kv head (§1.1: 24 / 8) */

/* ---- sconv_res (P7; L5-L6, L10-L11) ---------------------------------------
 * x1 = bf16((sum_j w[c, j] x_{t-3+j} + x_t) / sqrt(5)), w bf16 [C, 4]; shifts the conv state;
 * out = base + x1 (has_base) or x1, then bf16-rounded when round != 0. Attention side:
 * x = a, base = h (has_base = 0 at a block boundary), round = 0 gives r (f32, §6); MLP side:
 * x = m, base = r, round = 1 gives h_out. out may alias base. Grid: ceil(C / NN_SCONV_TG)
 * threadgroups of NN_SCONV_TG threads. */
enum {
    NN_SCONV_BUF_X = 0,
    NN_SCONV_BUF_W = 1,
    NN_SCONV_BUF_STATE = 2,
    NN_SCONV_BUF_BASE = 3,
    NN_SCONV_BUF_OUT = 4,
    NN_SCONV_BUF_ARGS = 5,
};
typedef struct {
    int32_t C, has_base, round;
} nn_sconv_args;
NN_ABI_SIZE(nn_sconv_args, 12);

#define NN_SCONV_TG 256

/* ---- quantized weights: router, MoE experts, dense NVFP4/MXFP8 GEMV (docs/inkling2.md §3.4, §5)
 * NVFP4 [N, K]: codes U8 [N, K/2] (element c in byte c/2, even c in the low nibble), scales e4m3fn
 * [N, K/16]; w = e2m1 * e4m3(scale) * f, f applied once per output row (§5.2).
 * MXFP8 [N, K]: values e4m3fn [N, K], scales ue8m0 [N, K/32]; w = e4m3(v) * 2^(scale - 127).
 * K % 32 == 0. Code/value rows are read in 16-byte vectors, so the code base must be 16-byte
 * aligned; NVFP4 scales are read in pairs (2-byte aligned base). Reserved encodings: e4m3 0x7F/0xFF
 * (values or scales) and ue8m0 255 produce NaN; ue8m0 >= 247 decodes to inf (the scale is >= 2^120
 * there, and zero codes give 0 * inf = NaN; the loader should reject it). Function-constant indices 64.. belong here. */
enum nn_fc_quant {
    NN_FC_QFMT = 64,          /* int, required: NN_QFMT_*, the expert format of moe_w13_act / moe_w2_acc */
    NN_FC_Q_MUTATE = 65,      /* bool, read by every kernel in this block */
    NN_FC_GEMVQ_ROUND = 66,   /* bool: as NN_FC_GEMV_ROUND, for gemv_nvfp4 / gemv_mxfp8 */
    NN_FC_GEMVQ_SOFTCAP = 67, /* bool: as NN_FC_GEMV_SOFTCAP */
};
enum { NN_QFMT_NVFP4 = 0, NN_QFMT_MXFP8 = 1 };

#define NN_MOE_MAX_K 8
#define NN_ROUTER_MAX_E 128

/* Router output, read by the expert kernels on the GPU. ids ascend (the reference's topk is
 * unsorted, ambiguity 21; ascending ids give HF's eager expert-loop summation order). z holds the
 * router logits; done is the router's cross-threadgroup counter: zero it once at allocation, the
 * router leaves it zero. */
typedef struct {
    int32_t ids[NN_MOE_MAX_K];
    float w[NN_MOE_MAX_K];
    float z[NN_ROUTER_MAX_E];
    uint32_t done;
    uint32_t pad[3];
} nn_route;
NN_ABI_SIZE(nn_route, 592);

/* ---- router (M1-M3) -------------------------------------------------------
 * z = W y (W bf16 [E, D]), s = sigmoid(z), ids = top-k of s + bias (ties: lower id wins),
 * w_e = route_scale * s_e / (sum_ids s + 1e-20). k <= E <= NN_ROUTER_MAX_E, k <= NN_MOE_MAX_K,
 * D % 8 == 0. Grid: ceil(E / NN_ROUTER_ROWS_PER_TG) threadgroups of NN_ROUTER_TG threads; the
 * last threadgroup to finish selects. */
enum { NN_ROUTER_BUF_W = 0, NN_ROUTER_BUF_BIAS = 1, NN_ROUTER_BUF_Y = 2, NN_ROUTER_BUF_ROUTE = 3, NN_ROUTER_BUF_ARGS = 4 };
typedef struct {
    int32_t E, D, k;
    float route_scale;
} nn_router_args;
NN_ABI_SIZE(nn_router_args, 16);

#define NN_ROUTER_TG 128
#define NN_ROUTER_ROWS_PER_TG (NN_ROUTER_TG / 32)

/* ---- moe_w13_act, moe_w2_acc (M4-M5) ----------------------------------------
 * Expert e of the layer is the block at w + e * expert_stride holding w13 [2I, D] (gate/up rows
 * interleaved, ambiguity 6) and w2 [D, I], codes and scales at the given byte offsets. factor f32
 * [E] holds the launched matrix's f_e (w13 and w2 have their own amax and denominator; NVFP4 only,
 * bind any buffer for MXFP8). Slot j of the route uses expert ids[j].
 * D % 32 == 0, I % 32 == 0, k <= NN_MOE_MAX_K.
 * moe_w13_act: act[j, i] = bf16(softcap(g, 4) sigmoid(g) softcap(u, 25)), g = bf16(W13 row 2i . y),
 *   u = bf16(W13 row 2i+1 . y). y f32 [D], act f32 [k, I].
 *   Grid: (ceil(2I / NN_MOE_W13_ROWS_PER_TG), k) threadgroups of NN_MOE_TG threads.
 * moe_w2_acc: out = bf16(sum_j w_j bf16(W2_{ids[j]} . act[j])), summed in f32 in slot order.
 *   act f32 [k, I], out f32 [D].
 *   Grid: ceil(D / NN_MOE_W2_ROWS_PER_TG) threadgroups of NN_MOE_TG threads. */
enum {
    NN_MOE_BUF_W = 0,
    NN_MOE_BUF_FACTOR = 1,
    NN_MOE_BUF_ROUTE = 2,
    NN_MOE_BUF_X = 3,
    NN_MOE_BUF_OUT = 4,
    NN_MOE_BUF_ARGS = 5,
};
typedef struct {
    int32_t D, I, k;
    uint32_t expert_stride, w13_off, w13_scale_off, w2_off, w2_scale_off;
} nn_moe_args;
NN_ABI_SIZE(nn_moe_args, 32);

#define NN_MOE_TG 128
#define NN_MOE_W13_ROWS_PER_TG 64
#define NN_MOE_W2_ROWS_PER_TG 32

/* ---- gemv_nvfp4, gemv_mxfp8 ---------------------------------------------------
 * y[i] = epilogue(W[row0 + i, :] . x) for i < N, x f32 [K], y f32 [N]; epilogue as gemv_bf16:
 * times factor (NVFP4 only), then bf16 rounding (NN_FC_GEMVQ_ROUND), then softcap. Rows of the
 * codes and scales buffers are contiguous at the strides above. K % 32 == 0.
 * Grid: ceil(N / NN_GEMVQ_ROWS_PER_TG) threadgroups of NN_GEMVQ_TG threads. */
enum { NN_GEMVQ_BUF_W = 0, NN_GEMVQ_BUF_S = 1, NN_GEMVQ_BUF_X = 2, NN_GEMVQ_BUF_Y = 3, NN_GEMVQ_BUF_ARGS = 4 };
typedef struct {
    int32_t N, K, row0;
    float softcap, factor;
} nn_gemvq_args;
NN_ABI_SIZE(nn_gemvq_args, 20);

#define NN_GEMVQ_TG 128
#define NN_GEMVQ_ROWS_PER_TG 64

/* ---- embed_gather (T1) ------------------------------------------------------
 * out[c] = f32 element (row, c) of the embedding table, c < D. NN_FC_EMBED_FMT selects the table:
 * NN_EMBED_BF16 (bf16 [V, D]; S unread) or NN_EMBED_NVFP4 (codes and scales laid out as the NVFP4
 * [N, K] above, value e2m1 * e4m3(scale) * factor). D % 16 == 0.
 * Grid: ceil(D / NN_EMBED_TG) threadgroups of NN_EMBED_TG threads. */
enum nn_fc_embed {
    NN_FC_EMBED_FMT = 96,    /* int: NN_EMBED_* */
    NN_FC_EMBED_MUTATE = 97, /* bool */
};
enum { NN_EMBED_BF16 = 0, NN_EMBED_NVFP4 = 1 };
enum { NN_EMBED_BUF_W = 0, NN_EMBED_BUF_S = 1, NN_EMBED_BUF_OUT = 2, NN_EMBED_BUF_ARGS = 3 };
typedef struct {
    int32_t D, row;
    float factor;
} nn_embed_args;
NN_ABI_SIZE(nn_embed_args, 12);

#define NN_EMBED_TG 256

/* ---- msg_gate_down_q, msg_gate_out_q (P9 with NVFP4 controllers, the q4 build) ------------------
 * As msg_gate_down / msg_gate_out (same z and out conventions, grids and tile constants) with Down
 * [R, 2D] and F, Gn [D, R] NVFP4, laid out as the NVFP4 [N, K] above. Gate g's codes and scales sit
 * at + g * w_stride and + g * s_stride bytes (F and Gn share the strides); its factors are f[g]
 * (Down, or F) and f2[g] (Gn). D % 32 == 0; R / 8 is a power of two <= 32, R % 16 == 0. */
enum { NN_FC_MSGQ_MUTATE = 98 }; /* bool */
enum {
    NN_MSGQ_BUF_X = 0,
    NN_MSGQ_BUF_M = 1,
    NN_MSGQ_BUF_W = 2,
    NN_MSGQ_BUF_S = 3,
    NN_MSGQ_BUF_W2 = 4,
    NN_MSGQ_BUF_S2 = 5,
    NN_MSGQ_BUF_Z = 6,
    NN_MSGQ_BUF_OUT = 7,
    NN_MSGQ_BUF_ARGS = 8,
};
#define NN_MSGQ_MAX_GATES 4
typedef struct {
    int32_t D, R, x_stride;
    uint32_t w_stride, s_stride;
    float eps;
    float f[NN_MSGQ_MAX_GATES], f2[NN_MSGQ_MAX_GATES];
} nn_msgq_args;
NN_ABI_SIZE(nn_msgq_args, 56);

#endif /* NN_ABI_H */
