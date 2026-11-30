/* abi - the host <-> Metal kernel contract: argument structs, buffer indices and
 * function-constant indices. Included by both C (host, tests) and MSL.
 * Activations live in device memory as f32; where docs/inkling2.md §6 rounds to bf16, kernels
 * store bf16_round(v) (round-to-nearest-even) in that f32. Weights are row-major [N, K] in bf16 or
 * in the NVFP4 / MXFP8 layouts below, as the .nnq file stores them. Reductions accumulate in f32. Buffer offsets bound
 * by the host must be 16-byte aligned (kernels load 16-byte vectors). Function-constant indices are global:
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
 *   Grid: (R / NN_MSG_DOWN_ROWS_PER_TG, ng) threadgroups of NN_MSG_DOWN_TG threads.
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
    NN_MSG_BUF_ROWS = 7,
};
typedef struct {
    int32_t D, R, x_stride, down_stride, fg_stride;
    float eps;
} nn_msg_args;
NN_ABI_SIZE(nn_msg_args, 24);

#define NN_MSG_TG 128
#define NN_MSG_DOWN_TG 256
#define NN_MSG_DOWN_ROWS_PER_TG 2
#define NN_MSG_OUT_ROWS_PER_TG 32

/* ---- msg_gate_down_rows, msg_gate_out_rows (docs/inkling2.md P9): BF16 gates over rows_n = NN_FC_ROWS rows ----------
 * The values, rounding points, tiling and strides of msg_gate_down / msg_gate_out, with the row layout
 * of nn_msgr_args: gate g of row r reads x + g x_stride + r rs and m + g gs + r rs, writes
 * z + r zrs + g R and out + g gs + r rs (elements), 1 <= rows_n <= NN_ROWS_MAX. A threadgroup loads
 * each of its weights once and applies it to every row. Grids: the one-row grids at z = 1; nn_msgr_args
 * binds at NN_MSG_BUF_ROWS. Limits as msg_gate_down / msg_gate_out. */

/* ---- argmax --------------------------------------------------------------
 * ring[ring_slot] = the first index of the largest of logits f32 [V]; ring int32.
 * Grid: NN_ARGMAX_TGS threadgroups of NN_ARGMAX_TG threads. Threadgroup b leaves the best of its
 * contiguous slice of V in part, and the threadgroup that finishes last (part->done, a device-scope
 * counter as the router's) reduces the slices: zero done at allocation and after a command buffer that
 * failed mid-kernel (a context reset, or the failed multi-row step), argmax leaves it zero.
 * argmax_rows does the same for each row r of logits f32 [R][V], writing ring[ring_slot + r] with
 * part[r] as that row's slices. Grid: (NN_ARGMAX_TGS, R) threadgroups of NN_ARGMAX_TG threads. Its
 * mutation is NN_FC_ROWS_MUTATE. */
enum { NN_ARGMAX_BUF_LOGITS = 0, NN_ARGMAX_BUF_RING = 1, NN_ARGMAX_BUF_ARGS = 2, NN_ARGMAX_BUF_PART = 3 };
typedef struct {
    int32_t V, ring_slot;
} nn_argmax_args;
NN_ABI_SIZE(nn_argmax_args, 8);

#define NN_ARGMAX_TG 256
#define NN_ARGMAX_TGS 256

typedef struct {
    float v[NN_ARGMAX_TGS];
    uint32_t i[NN_ARGMAX_TGS];
    uint32_t done;
    uint32_t pad[3];
} nn_argmax_part;
NN_ABI_SIZE(nn_argmax_part, 2064);

/* ==== attention block (docs/inkling2.md §3.3, L5-L11) ======================================
 * Decode of one token at position t through one visit, after the gemv_bf16 (rounded) projections
 * u_q -> [q (H d) | gate (H d) | r (H R) | sink (H)], u_k -> k0, u_v -> v0 and, for global visits,
 * u_k -> dk, u_v -> dv (weight_proj, G x 4 each):
 *   qr_post -> q, lrel;  kv_post -> K, V rows of position t;  attn_dec_qk, attn_dec_pv,
 *   attn_dec_out -> bf16(o * sigmoid(gate)), the wo input.  sconv_res handles L5/L6 and L10/L11.
 * KV cache, one region per visit (offsets and sizes in gpu/kv_layout.h): [K | V], each half bf16
 * [G][rows][d], rows = nn_kv_rows. A local visit is a ring (position s in row s mod W, so it holds
 * t-W+1..t) of min(W, context capacity) rows: below W positions no row wraps. A global visit is
 * linear (row s), rows = its context capacity.
 * Conv state, one per conv (k, v, attn, mlp) per visit: f32 [3][C], row 0 = x_{t-3}, row 2 = x_{t-1},
 * zeroed at sequence start. It holds raw conv inputs, which are bf16-valued (§4.1).
 * The head dim d and the relative-state rank R are function constants (NN_FC_HEAD_D, NN_FC_REL_R),
 * not arguments: with them known, the per-row and per-key loops unroll. */
enum nn_fc_attn {
    NN_FC_QR_MUTATE = 32,       /* bool */
    NN_FC_KV_MUTATE = 33,       /* bool */
    NN_FC_ATTN_QK_MUTATE = 34,  /* bool */
    NN_FC_ATTN_PV_MUTATE = 35,  /* bool */
    NN_FC_ATTN_OUT_MUTATE = 36, /* bool */
    NN_FC_SCONV_MUTATE = 37,    /* bool */
    NN_FC_HEAD_D = 38,          /* int: d, required by qr_post, kv_post, attn_dec_* and attn_fused */
    NN_FC_REL_R = 39,           /* int: R, required by qr_post and attn_fused */
    NN_FC_KV_FP8 = 40,          /* bool (experimental, lossy): K and V rows rounded to e4m3 values */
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
    NN_QR_BUF_ROWS = 8,
};
typedef struct {
    int32_t X, t, log_scale;
    float theta_qk, theta_rel, alpha, n_floor;
} nn_qr_args;
NN_ABI_SIZE(nn_qr_args, 28);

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
    int32_t G, rows, row, dynamic;
    float theta, eps;
} nn_kv_args;
NN_ABI_SIZE(nn_kv_args, 24);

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
    NN_ATTN_BUF_ROWS = 11,
};
typedef struct {
    int32_t H, X, t, window, rows, chunk, nsplit;
    float scale; /* (float)(1 / sqrt(d)) */
} nn_attn_args;
NN_ABI_SIZE(nn_attn_args, 32);

#define NN_ATTN_TG 128
#define NN_ATTN_GROUP 3 /* query heads per kv head (§1.1: 24 / 8) */
#define NN_ATTN_MAX_SPLIT 128
#define NN_ATTN_MIN_CHUNK 64

/* ---- sconv_res (P7 with the residual add) -----------------------------------
 * x1 = bf16((sum_j w[c, j] x_{t-3+j} + x_t) / sqrt(5)), w bf16 [C, 4]; shifts the conv state;
 * out = base + x1 (has_base) or x1, then bf16-rounded when round != 0. Attention side (L5-L6):
 * x = a, base = h (has_base = 0 at a block boundary), round = 0 gives r (f32, §6); MLP side
 * (L10-L11): x = m, base = r, round = 1 gives h_out. out may alias base. The decode graph runs
 * these as the epilogues of gemv_seg_* (NN_FC_SEG_SCONV) and moe_w2_acc (NN_FC_MOE_SCONV), which
 * share sconv_p7; this launch is their reference. Grid: ceil(C / NN_SCONV_TG) threadgroups of
 * NN_SCONV_TG threads. */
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

/* ---- MoE and quantized weights: router, experts, dense NVFP4/MXFP8 GEMV (docs/inkling2.md §3.4, §5)
 * The router's W is bf16; it sits in this block because its nn_route output is the experts' input
 * and its mutation shares NN_FC_Q_MUTATE.
 * NVFP4 [N, K]: codes U8 [N, K/2] (element c in byte c/2, even c in the low nibble), scales e4m3fn
 * [N, K/16]; w = e2m1 * e4m3(scale) * f, f applied once per output row (§5.2).
 * MXFP8 [N, K]: values e4m3fn [N, K], scales ue8m0 [N, K/32]; w = e4m3(v) * 2^(scale - 127).
 * K % 32 == 0. Code/value rows are read in 16-byte vectors, so the code base must be 16-byte
 * aligned; NVFP4 scales are read in pairs (2-byte aligned base). Reserved encodings: e4m3 0x7F/0xFF
 * (values or scales) and ue8m0 255 produce NaN. ue8m0 >= NN_UE8M0_LIMIT (scales >= 2^120) is out of
 * range: the kernels decode it to inf, so zero codes give 0 * inf = NaN. The converter never writes
 * such a scale and the loader rejects one in a dense MXFP8 tensor; expert blocks, which native files
 * copy from the checkpoint, are not scanned. NVFP4 and u2h scales are instead always scanned at open
 * (dense tensors and expert blocks), so the scale decoders skip their e4m3 NaN tests unless
 * NN_FC_Q_CHECK_NAN asks for them (unit tests that feed reserved codes do). MXFP8 element codes are
 * still tested in the loop. NN_QFMT_BF16 is plain row-major bf16 (2K bytes per row), not an expert
 * format. Function-constant indices 64.. belong here. */
enum nn_fc_quant {
    NN_FC_QFMT = 64,          /* int, required: NN_QFMT_*, the expert format of moe_w13_act / moe_w2_acc */
    NN_FC_Q_MUTATE = 65,      /* bool, read by every kernel in this block */
    NN_FC_GEMVQ_ROUND = 66,   /* bool: as NN_FC_GEMV_ROUND, for gemv_nvfp4 / gemv_mxfp8 */
    NN_FC_GEMVQ_SOFTCAP = 67, /* bool: as NN_FC_GEMV_SOFTCAP */
    NN_FC_ROUTE_PRUNE = 68,   /* bool: router drops slots by nn_router_args; the experts skip them */
    NN_FC_UPROXY_MUTATE = 69, /* bool: the experimental unembedding proxy kernels plant a bug */
    NN_FC_Q_CHECK_NAN = 70,   /* bool: decode reserved e4m3 scale codes to NaN; off: the loader scanned them */
};
enum { NN_QFMT_NVFP4 = 0, NN_QFMT_MXFP8 = 1, NN_QFMT_BF16 = 2 };
#define NN_UE8M0_LIMIT 247

#define NN_MOE_MAX_K 8
#define NN_ROUTER_MAX_E 128

/* Router output, read by the expert kernels on the GPU. ids ascend (the reference's topk is
 * unsorted, ambiguity 21; ascending ids give HF's eager expert-loop summation order). z holds the
 * router logits; done is the router's cross-threadgroup counter: zero it at allocation and on a context
 * reset (a command buffer that failed mid-kernel can leave it counting), the router leaves it zero. */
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
 * last threadgroup to finish selects.
 * NN_FC_ROUTE_PRUNE (experimental, lossy): after selection, slots are ranked by weight (ties: lower
 * slot) and the first always kept; rank r > 0 is kept while r < keep_k (0: no limit), its weight is
 * at least min_rel times the first's and at least min_abs of the selected total, and the kept mass
 * before it is below mass (0: no limit). A dropped slot gets id -1 and weight 0; with renorm the kept
 * weights are scaled to the selected total. moe_w13_act and moe_w2_acc built with the same constant
 * skip slots with id -1. */
enum {
    NN_ROUTER_BUF_W = 0,
    NN_ROUTER_BUF_BIAS = 1,
    NN_ROUTER_BUF_Y = 2,
    NN_ROUTER_BUF_ROUTE = 3,
    NN_ROUTER_BUF_ARGS = 4
};
typedef struct {
    int32_t E, D, k;
    float route_scale;
    int32_t keep_k;
    float min_rel, min_abs, mass;
    int32_t renorm, pad[3];
} nn_router_args;
NN_ABI_SIZE(nn_router_args, 48);

#define NN_ROUTER_TG 128
#define NN_ROUTER_ROWS_PER_TG (NN_ROUTER_TG / 32)

/* ---- moe_w13_act, moe_w2_acc (M4-M5) ----------------------------------------
 * The launched matrix's codes bind at NN_MOE_BUF_W and its scales at NN_MOE_BUF_S, each at the base
 * of expert 0's part; part p of expert e is at binding_p + e * stride_p bytes. w13 is [2I, D]
 * (gate/up rows interleaved, ambiguity 6), w2 [D, I]. factor f32 [E] holds the launched matrix's
 * f_e (w13 and w2 have their own amax and denominator; NVFP4 only, bind any buffer for MXFP8).
 * Slot j of the route uses expert ids[j].
 * D % 32 == 0, I % 32 == 0, k <= NN_MOE_MAX_K.
 * moe_w13_act: act[j, i] = bf16(softcap(g, 4) sigmoid(g) softcap(u, 25)), g = bf16(W13 row 2i . y),
 *   u = bf16(W13 row 2i+1 . y). y f32 [D], act f32 [k, I].
 *   Grid: (ceil(2I / NN_MOE_W13_ROWS_PER_TG), k) threadgroups of NN_MOE_TG threads.
 * moe_w2_acc: out = bf16(sum_j w_j bf16(W2_{ids[j]} . act[j])), summed in f32 in slot order.
 *   act f32 [k, I], out f32 [D].
 *   Grid: ceil(D / NN_MOE_W2_ROWS_PER_TG) threadgroups of NN_MOE_W2_TG threads. */
enum {
    NN_MOE_BUF_W = 0,
    NN_MOE_BUF_S = 1,
    NN_MOE_BUF_FACTOR = 2,
    NN_MOE_BUF_ROUTE = 3,
    NN_MOE_BUF_X = 4,
    NN_MOE_BUF_OUT = 5,
    NN_MOE_BUF_ARGS = 6,
};
typedef struct {
    int32_t D, I, k;
    uint32_t w13_stride, w13_scale_stride;
    uint32_t w2_stride, w2_scale_stride;
} nn_moe_args;
NN_ABI_SIZE(nn_moe_args, 28);

#define NN_MOE_TG 128
#define NN_MOE_W13_ROWS_PER_TG 32
#define NN_MOE_W2_TG 256
#define NN_MOE_W2_ROWS_PER_TG 8
/* with NN_FC_ROUTE_PRUNE fewer experts remain, so w13 runs threadgroups of NN_MOE_PRUNE_TG threads and
 * NN_MOE_W13_PRUNE_ROWS_PER_TG rows to give the GPU more of them; each row keeps its lanes and
 * summation order */
#define NN_MOE_PRUNE_TG 64
#define NN_MOE_W13_PRUNE_ROWS_PER_TG 16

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

/* ---- msg_gate_down_q, msg_gate_out_q with NN_FC_MSG_ROWS: row grid.z of R rows ----------------------
 * Gate g of row r reads x + g x_stride + r rs and m + g gs + r rs, and writes z + r zrs + g R_rank and
 * out + g gs + r rs (elements); the values are the one-row launch's. */
enum { NN_MSGQ_BUF_ROWS = 9 };
typedef struct {
    int32_t gs, rs, zrs, pad;
} nn_msgr_args;
NN_ABI_SIZE(nn_msgr_args, 16);

/* ==== fused decode (docs/inkling2.md §3.2-§3.4): fewer dependent launches per visit ===============
 * Function-constant indices 160.. belong here. */
enum nn_fc_fused {
    NN_FC_SEG_MUTATE = 160,    /* bool */
    NN_FC_SEG_SCONV = 161,     /* bool: gemv_seg_* epilogue sconv_res (attention side) */
    NN_FC_ATTN_RES_NORM = 162, /* bool: attn_res also applies rmsnorm_w to each output */
    NN_FC_MOE_SCONV = 163,     /* bool: moe_w2_acc epilogue sconv_res (MLP side) */
    NN_FC_AF_MUTATE = 164,     /* bool */
    NN_FC_EMBED_ID = 165,      /* bool: embed_gather reads the row from NN_EMBED_BUF_ID */
    NN_FC_AFC_MUTATE = 166,    /* bool */
};

/* ---- embed_gather with NN_FC_EMBED_ID: row = int32 at NN_EMBED_BUF_ID (args.row unread), the token a
 * previous launch picked on the GPU */
enum { NN_EMBED_BUF_ID = 4 };

/* ---- gemv_seg_bf16, gemv_seg_nvfp4 ------------------------------------------------------------
 * Up to NN_SEG_MAX GEMVs of one K and format in one launch. Segment s: y[y_s + i] = bf16(f_s W_s[i, :]
 * . x[x_s ..]) for i < N_s (f_s = 1 for bf16), x and y f32 element offsets into the X and Y buffers.
 * W_s binds at NN_SEG_BUF_W + s and (NVFP4) its scales at NN_SEG_BUF_S + s, in the layouts above.
 * Segment s owns threadgroups [tiles_{s-1}, tiles_s), tiles_s = sum_{i <= s} ceil(N_i / rows per TG).
 * With NN_FC_SEG_SCONV (one segment, N = C) the epilogue is sconv_res's: y is the conv input, the
 * conv weight, state and base bind at the NN_SEG_BUF_C* indices, and out = [base +] SConv(y) goes
 * to Y + y_0 unrounded (r = h + a', L5-L6). K % 32 == 0.
 * Grid: tiles_{nseg-1} threadgroups of NN_SEG_TG threads. */
#define NN_SEG_MAX 5
enum {
    NN_SEG_BUF_W = 0,
    NN_SEG_BUF_S = NN_SEG_BUF_W + NN_SEG_MAX,
    NN_SEG_BUF_X = NN_SEG_BUF_S + NN_SEG_MAX,
    NN_SEG_BUF_Y,
    NN_SEG_BUF_ARGS,
    NN_SEG_BUF_CW,
    NN_SEG_BUF_CSTATE,
    NN_SEG_BUF_CBASE,
};
typedef struct {
    int32_t tiles, N, x, y;
    float factor;
    int32_t pad[3];
} nn_seg;
typedef struct {
    int32_t K, nseg, has_base, pad;
    nn_seg s[NN_SEG_MAX];
} nn_seg_args;
NN_ABI_SIZE(nn_seg_args, 16 + 32 * NN_SEG_MAX);

#define NN_SEG_TG 128
#define NN_SEG_BF16_ROWS_PER_TG 4
#define NN_SEG_NVFP4_ROWS_PER_TG 32

/* ---- attn_res, attn_res_T with NN_FC_ATTN_RES_NORM -------------------------------------------------
 * out_j = bf16(gamma_j * rms(AttnRes_j)) with rmsnorm_w's eps from nn_attn_res_norm_args; gamma_j
 * binds at NN_ATTN_RES_BUF_GAMMA + j (j < 3). */
enum { NN_ATTN_RES_BUF_NORM = 4, NN_ATTN_RES_BUF_GAMMA = 5 };
typedef struct {
    float eps;
} nn_attn_res_norm_args;
NN_ABI_SIZE(nn_attn_res_norm_args, 4);

/* ---- moe_w2_acc with NN_FC_MOE_SCONV --------------------------------------------------------------
 * m = moe_w2_acc's out feeds the MLP short conv: out = bf16(base + SConv(m)) (L10-L11, base = r;
 * out may alias base). The conv weight bf16 [D, 4] and state f32 [3, D] bind at these indices. */
enum { NN_MOE_BUF_CW = 7, NN_MOE_BUF_CSTATE = 8, NN_MOE_BUF_CBASE = 9 };

/* ---- attn_fused (L4 for one visit: A1-A8 up to the wo input, keys <= NN_AF_MAX_KEYS) ----------------
 * qr_post, kv_post and attn_dec_* in one launch, one threadgroup per kv head: the threadgroup writes
 * its head's cache rows of position t (and shifts the k and v conv states) before it reads keys
 * s0..t. Bindings, layouts and rounding as there; the relative bias of key s is computed per key,
 * bf16(r_h . proj[:, t - s]), the value qr_post tabulates. Buffers: NN_AF_BUF_*. Args: nn_af_args
 * (the nn_qr_args, nn_kv_args and nn_attn_args fields the launch needs).
 * Grid: G threadgroups of NN_AF_TG threads. d / 8 is a power of two, NN_ATTN_GROUP <= d / 8, d <= 256;
 * R <= 32. */
#define NN_AF_MAX_KEYS 1024
#define NN_AF_TG 512
enum {
    NN_AF_BUF_QIN = 0, /* f32 [q (H d) | gate (H d) | r (H R) | sink (H)] */
    NN_AF_BUF_QSCALE = 1,
    NN_AF_BUF_RSCALE = 2,
    NN_AF_BUF_PROJ = 3,
    NN_AF_BUF_XK = 4,
    NN_AF_BUF_XV = 5,
    NN_AF_BUF_WK = 6,
    NN_AF_BUF_WV = 7,
    NN_AF_BUF_DK = 8,
    NN_AF_BUF_DV = 9,
    NN_AF_BUF_SK = 10,
    NN_AF_BUF_SV = 11,
    NN_AF_BUF_K = 12,
    NN_AF_BUF_V = 13,
    NN_AF_BUF_OUT = 14,
    NN_AF_BUF_ARGS = 15,
    NN_AF_BUF_COOP_STATS = 16,
    NN_AF_BUF_COOP_PART = 17,
    NN_AF_BUF_COOP_DONE = 18,
    NN_AF_BUF_COOP_LOGITS = 19,
};
typedef struct {
    int32_t H, G, X, t, window, rows, row, global;
    float theta_qk, theta_rel, alpha, n_floor, eps, scale;
} nn_af_args;
NN_ABI_SIZE(nn_af_args, 56);

/* attn_coop: attn_fused's local path with each kv head's keys in nslices contiguous slices, one
 * threadgroup each. qk writes bf16 logits and slice statistics; pv normalizes with the merged
 * statistics, and the last threadgroup of a head merges the p.V partials. Grid: nslices * G. */
#define NN_AF_COOP_MAXS 3
#define NN_AF_COOP_MIN_KEYS 512
typedef struct {
    nn_af_args af;
    int32_t nslices;
} nn_afc_args;
NN_ABI_SIZE(nn_afc_args, 60);

/* ==== prefill: a chunk of T consecutive tokens per launch (docs/inkling2.md §3.6) ==============
 * Token-major operands: row t of a [T, n] activation sits at base + t * ld (elements). Values and
 * rounding points are the decode kernels'; only f32 summation order differs.
 * Names: a _T suffix marks the T-token form of a decode kernel (qr_post_T, kv_post_T, sconv_res_T,
 * attn_res_T, embed_gather_T) or of a decode MoE stage (route_T: router's selection; moe_w13_T,
 * moe_w2_T: moe_w13_act, moe_w2_acc without the weighted sum). Its args struct appends a t to the
 * stem of the kernel's own name (nn_qrt_args, nn_attn_rest_args, nn_routet_args, nn_moet_args).
 * Kernels with no decode counterpart have plain names (gemm_*, moe_group, moe_sum, attn_prefill,
 * kv_commit, msg_norm). lrel_T is the lrel table of qr_post for each token.
 * Function-constant indices 128.. belong here. */
enum nn_fc_prefill {
    NN_FC_PF_MUTATE = 128,    /* int: NN_PFM_*, the one prefill kernel that plants its bug */
    NN_FC_GEMM_ROUND = 129,   /* bool: as NN_FC_GEMV_ROUND */
    NN_FC_GEMM_SOFTCAP = 130, /* bool: as NN_FC_GEMV_SOFTCAP */
    NN_FC_PF_QFMT = 131,      /* int, required: NN_QFMT_*, the expert format of moe_w13_T / moe_w2_T */
    NN_FC_PF_EMBED_FMT = 132, /* int: NN_EMBED_* of embed_gather_T */
    NN_FC_APF_STORE = 133,    /* bool: attn_prefill keeps pass 1's logits in lgs for pass 2 */
};
enum {
    NN_PFM_NONE = 0,
    NN_PFM_GEMM = 1,
    NN_PFM_ROUTE = 2,
    NN_PFM_GROUP = 3,
    NN_PFM_W13 = 4,
    NN_PFM_W2 = 5,
    NN_PFM_MOE_SUM = 6,
    NN_PFM_QR = 7,
    NN_PFM_KV = 8,
    NN_PFM_ATTN = 9,
    NN_PFM_KV_COMMIT = 10,
    NN_PFM_SCONV = 11,
    NN_PFM_ATTN_RES = 12,
    NN_PFM_EMBED = 13,
    NN_PFM_MSG_NORM = 14,
    NN_PFM_MSG_OUT = 15,
    NN_PFM_LREL = 16,
};

/* ---- gemm_bf16, gemm_nvfp4, gemm_mxfp8 --------------------------------------------------------
 * Y[t, i] = epilogue(X[t, :] . W[row0 + i, :]) for t < T, i < N: the GEMV of the same format
 * (gemv_bf16, gemv_nvfp4, gemv_mxfp8) over T tokens, with its epilogue (times factor for NVFP4,
 * bf16 rounding, softcap). X f32 [T, K] at ld ldx holds bf16 values; Y f32 at ld ldy. W in the
 * layouts above (bf16 [*, K] is codes, S unread). Grid z is a batch of up to NN_GEMM_MAX_BATCH
 * independent problems of equal shape: entry b offsets X and Y by b * x_bs, b * y_bs elements, the
 * codes and scales by b * w_bs, b * s_bs bytes, and uses factor[b].
 * Split K: with ksplit > 1, grid z runs over batch x ksplit, threadgroup z = b ksplit + s summing the
 * K steps of split s (ceil(K / ksplit) rounded up to 32 per split) of a tile into PART f32
 * [batch * ksplit * tiles][NN_GEMM_BM * NN_GEMM_BN], tiles = ceil(T / NN_GEMM_BM) ceil(N / NN_GEMM_BN).
 * It then counts itself in CNT uint32 [batch * tiles], which must be zero at launch and is left zero;
 * the tile's last threadgroup adds its ksplit partials in split order and applies the epilogue.
 * batch * tiles * ksplit <= NN_GEMM_SPLIT_TGS. With ksplit 0 or 1 PART and CNT are unread.
 * K % 16 == 0 (K % 32 == 0 for MXFP8). Grid: (ceil(T / NN_GEMM_BM), ceil(N / NN_GEMM_BN),
 * batch max(ksplit, 1)) threadgroups of NN_GEMM_TG threads. */
enum {
    NN_GEMM_BUF_W = 0,
    NN_GEMM_BUF_S = 1,
    NN_GEMM_BUF_X = 2,
    NN_GEMM_BUF_Y = 3,
    NN_GEMM_BUF_ARGS = 4,
    NN_GEMM_BUF_PART = 5,
    NN_GEMM_BUF_CNT = 6
};
#define NN_GEMM_MAX_BATCH 4
typedef struct {
    int32_t T, N, K, row0, ldx, ldy, x_bs, y_bs;
    uint32_t w_bs, s_bs;
    float softcap;
    int32_t ksplit;
    float factor[NN_GEMM_MAX_BATCH];
} nn_gemm_args;
NN_ABI_SIZE(nn_gemm_args, 64);

#define NN_GEMM_BM 64
#define NN_GEMM_BN 64
#define NN_GEMM_TG 128
#define NN_GEMM_SPLIT_TGS 256

/* ---- route_T (M2-M3 over T tokens) -------------------------------------------------------------
 * z f32 [T, E] at ld ldz is the router logits (gemm_bf16 of y against mlp.gate.weight, unrounded).
 * Token t gets ids[t, :] ascending and weights w[t, :], as the router's nn_route: ids int32 [T, k],
 * w f32 [T, k]. Limits as the router. Grid: T threadgroups of NN_ROUTER_TG threads. */
enum {
    NN_ROUTET_BUF_Z = 0,
    NN_ROUTET_BUF_BIAS = 1,
    NN_ROUTET_BUF_IDS = 2,
    NN_ROUTET_BUF_W = 3,
    NN_ROUTET_BUF_ARGS = 4
};
typedef struct {
    int32_t E, k, ldz;
    float route_scale;
    int32_t keep_k; /* NN_FC_ROUTE_PRUNE: as nn_router_args; moe_group and moe_sum skip ids of -1 */
    float min_rel, min_abs, mass;
    int32_t renorm, pad[3];
} nn_routet_args;
NN_ABI_SIZE(nn_routet_args, 48);

/* ---- moe_group: the token lists of each expert --------------------------------------------------
 * Entry p = t k + j is slot j of token t. From ids [T, k]: off int32 [E + 1] (off[e] = entries routed
 * to experts < e), list int32 [T k] (list[off[e] .. off[e + 1]) = expert e's entries in token order),
 * tiles int4 [nn_moe_max_tiles] ({e, p0, n, 0}: list[p0 .. p0 + n) of expert e, n <= NN_MOET_BM, each
 * expert's run cut in order) and the header: the tile count, and indirect threadgroup counts for
 * moe_w13_T (ntiles, ncol13, 1) and moe_w2_T (ntiles, ncol2, 1).
 * E <= NN_ROUTER_MAX_E. Grid: one threadgroup of NN_MGRP_TG threads. */
enum {
    NN_MGRP_BUF_IDS = 0,
    NN_MGRP_BUF_HDR = 1,
    NN_MGRP_BUF_OFF = 2,
    NN_MGRP_BUF_LIST = 3,
    NN_MGRP_BUF_TILES = 4,
    NN_MGRP_BUF_ARGS = 5,
};
typedef struct {
    uint32_t ntiles, pad0[3];
    uint32_t grid13[3], pad1; /* MTLDispatchThreadgroupsIndirectArguments */
    uint32_t grid2[3], pad2;
} nn_moe_group_hdr;
NN_ABI_SIZE(nn_moe_group_hdr, 48);
typedef struct {
    int32_t T, k, E, ncol13, ncol2;
} nn_moe_group_args;
NN_ABI_SIZE(nn_moe_group_args, 20);

#define NN_MGRP_TG 1024
#define NN_MOET_BM 32
#define NN_MOET_BN 128
#define NN_MOET_TG 128

/* tiles bound: every expert's last tile may be partial */
static inline int32_t nn_moe_max_tiles(int32_t T, int32_t k, int32_t E) {
    const int32_t n = T * k, e = n < E ? n : E;
    return (n + NN_MOET_BM - 1) / NN_MOET_BM + e;
}

/* ---- moe_w13_T, moe_w2_T, moe_sum (M4-M5 over T tokens) -------------------------------------------
 * Experts as for moe_w13_act / moe_w2_acc (the launched matrix's codes and scales bound at
 * NN_MOET_BUF_W / NN_MOET_BUF_S, factor f32 [E]). Tile i = tiles[i] of moe_group; threadgroups past
 * hdr.ntiles return, so the grid may be the indirect one or (nn_moe_max_tiles, ncol, 1).
 * moe_w13_T: act[p, i] = bf16(softcap(g, 4) sigmoid(g) softcap(u, 25)) for the tile's entries p, g and
 *   u the bf16 W13 rows 2i, 2i + 1 . y[list[p] / k]. y f32 [T, D] at ld ldx; act bf16 bits [T k, I].
 *   Grid x: tile, y: ceil(2I / NN_MOET_BN).
 * moe_w2_T: dout[list[p], r] = bf16(W2 row r . act[p]), bf16 bits [T k, D]. Grid y: ceil(D / NN_MOET_BN).
 * moe_sum: out[t, c] = bf16(sum_j w[t, j] dout[t k + j, c]), summed in f32 in slot (ascending id)
 *   order as moe_w2_acc. out f32 [T, D] at ld ldo. Grid: (ceil(D / 4 / NN_MOE_SUM_TG), T) threadgroups
 *   of NN_MOE_SUM_TG threads.
 * D % 32 == 0, I % 32 == 0. */
enum {
    NN_MOET_BUF_W = 0,
    NN_MOET_BUF_S = 1,
    NN_MOET_BUF_FACTOR = 2,
    NN_MOET_BUF_LIST = 3,
    NN_MOET_BUF_TILES = 4,
    NN_MOET_BUF_HDR = 5,
    NN_MOET_BUF_X = 6,
    NN_MOET_BUF_OUT = 7,
    NN_MOET_BUF_ARGS = 8,
    NN_MOET_BUF_RW = 9,   /* moe_sum: the route weights */
    NN_MOET_BUF_IDS = 10, /* moe_sum with NN_FC_ROUTE_PRUNE: the route ids */
};
typedef struct {
    int32_t D, I, k, ldx, ldo;
    uint32_t w13_stride, w13_scale_stride;
    uint32_t w2_stride, w2_scale_stride;
} nn_moet_args;
NN_ABI_SIZE(nn_moet_args, 36);

#define NN_MOE_SUM_TG 128

/* ---- attention over a chunk (§3.3 A1-A8 for queries t0 .. t0 + T - 1) ------------------------------
 * The chunk's own keys and values go to a chunk buffer first (kc, vc: bf16 [G][crows][d], row i =
 * position t0 + i, crows >= T): a local ring of W rows cannot take T new rows while the chunk's
 * earlier queries still need the rows they replace. Dispatch order: qr_post_T, lrel_T, kv_post_T,
 * attn_prefill, then kv_commit copies the chunk into the visit's cache (layout as kv_post).
 * qr_post_T: qr_post per token without lrel: q [T, H d] at ld ldq and r [T, H R] at ld ldr, each from
 *   qin / rin at ld ldqin / ldrin (rows of the fused u_q projection), with tau(t0 + t).
 *   Grid: (H, T) threadgroups of d threads.
 * kv_post_T: kv_post per token: x [T, G d] at ld ldx, delta [T, G 4] at ld ldd (dynamic); the conv
 *   state seeds the first three tokens and ends holding the chunk's last three inputs. Writes rows
 *   0 .. T - 1 of kc, vc. Grid: (G, 2, ceil(T / NN_KVT_TOK)) threadgroups of d threads.
 * lrel_T: qr_post's lrel for each token: lb[t, h, x] = bf16(r_{t,h} . proj[:, x]) for x < nx, bf16
 *   bits [T][H][X], from r [T, H R] at ld ldr (qr_post_T's output), proj bf16 [R, X]. nx = min(X,
 *   t0 + T) covers every distance of the chunk. R <= 16, X and nx even.
 *   Grid: (ceil(nx / (2 NN_LRT_TG)), H, ceil(T / NN_LRT_TOK)) threadgroups of NN_LRT_TG threads.
 * attn_prefill: out [T, H d] at ld ldo, as attn_dec_* for each query: keys s0(t) .. t, those below t0
 *   from the cache (rows, window as nn_attn_args), the rest from the chunk; the relative bias of query
 *   t and key s is lb[t - t0, h, t - s] for t - s < X (lrel_T's table); sink f32 [T, H] at ld ldsink;
 *   gate f32 [T, H d] at ld ldgate. H == NN_ATTN_GROUP G, d in {32, 64, 128}. With NN_FC_APF_STORE,
 *   lgs bf16 [T][H][nlk] holds each query's logits between the passes, nlk = nn_apf_keys(window)
 *   (local visits only); otherwise lgs is unread.
 *   Grid: (ceil(T / NN_APF_QB), G) threadgroups of NN_APF_TG threads.
 * kv_commit: cache row of position s = chunk row s - t0, for the chunk's last min(T, rows) positions
 *   (a local ring keeps only W). Grid: (ceil(min(T, rows) d / 8 / NN_KVC_TG), G, 2) threadgroups of
 *   NN_KVC_TG threads. */
enum {
    NN_APF_BUF_Q = 0,
    NN_APF_BUF_LB = 1,
    NN_APF_BUF_SINK = 2,
    NN_APF_BUF_GATE = 3,
    NN_APF_BUF_K = 4, /* the visit's cache halves */
    NN_APF_BUF_V = 5,
    NN_APF_BUF_KC = 6, /* the chunk's */
    NN_APF_BUF_VC = 7,
    NN_APF_BUF_OUT = 8,
    NN_APF_BUF_ARGS = 9,
    NN_APF_BUF_LGS = 10,
};
typedef struct {
    int32_t d, H, X, T, t0, window, rows, crows, ldq, ldsink, ldgate, ldo, nlk;
    float scale; /* (float)(1 / sqrt(d)) */
} nn_apf_args;
NN_ABI_SIZE(nn_apf_args, 56);

enum { NN_LRT_BUF_R = 0, NN_LRT_BUF_PROJ = 1, NN_LRT_BUF_LB = 2, NN_LRT_BUF_ARGS = 3 };
typedef struct {
    int32_t H, R, X, nx, T, ldr;
} nn_lrelt_args;
NN_ABI_SIZE(nn_lrelt_args, 24);
#define NN_LRT_TG 256
#define NN_LRT_TOK 32

#define NN_APF_QB 16 /* queries per threadgroup: 2 x 8 rows for each of the NN_ATTN_GROUP heads */
#define NN_APF_TG (32 * 2 * NN_ATTN_GROUP)

/* keys one query block of a local visit runs over, in whole blocks of 32: its window plus the
 * block's other queries */
static inline int32_t nn_apf_keys(int32_t window) { return (window + NN_APF_QB - 1 + 31) / 32 * 32; }

typedef struct {
    int32_t d, R, t0, log_scale, ldqin, ldrin, ldq, ldr;
    float theta_qk, theta_rel, alpha, n_floor;
} nn_qrt_args;
NN_ABI_SIZE(nn_qrt_args, 48);
/* qr_post_T buffers: NN_QR_BUF_QIN, _RIN, _QSCALE, _RSCALE as qr_post, then: */
enum { NN_QRT_BUF_Q = 4, NN_QRT_BUF_R = 5, NN_QRT_BUF_ARGS = 6 };

typedef struct {
    int32_t G, d, T, crows, dynamic, ldx, ldd;
    float theta, eps;
} nn_kvt_args;
NN_ABI_SIZE(nn_kvt_args, 36);
/* kv_post_T buffers: as kv_post, with NN_KV_BUF_K / _V the chunk's kc / vc */
#define NN_KVT_TOK 16

enum { NN_KVC_BUF_KC = 0, NN_KVC_BUF_VC = 1, NN_KVC_BUF_K = 2, NN_KVC_BUF_V = 3, NN_KVC_BUF_ARGS = 4 };
typedef struct {
    int32_t d, T, t0, window, rows, crows;
} nn_kvc_args;
NN_ABI_SIZE(nn_kvc_args, 24);
#define NN_KVC_TG 256

/* ---- sconv_res_T: sconv_res over T tokens -------------------------------------------------------
 * Row t of x, base and out at ld ld. The conv state seeds the first three tokens and ends holding the
 * chunk's last three inputs. out may alias base. Buffers NN_SCONV_BUF_*.
 * Grid: (ceil(C / NN_SCONV_TG), ceil(T / NN_SCONVT_TOK)) threadgroups of NN_SCONV_TG threads. */
typedef struct {
    int32_t C, has_base, round, T, ld;
} nn_sconvt_args;
NN_ABI_SIZE(nn_sconvt_args, 20);
#define NN_SCONVT_TOK 16

/* ---- attn_res_T: attn_res for each of T tokens ----------------------------------------------------
 * Source i of token t at src + i src_stride + t D; out for query j and token t at out + j out_stride +
 * t D (query-major, so each query's outputs form a [T, D] operand). Buffers NN_ATTN_RES_BUF_*.
 * Grid: (nq, T) threadgroups of NN_ATTN_RES_TG threads. */
typedef struct {
    int32_t D, n, src_stride, out_stride;
    float eps;
} nn_attn_rest_args;
NN_ABI_SIZE(nn_attn_rest_args, 20);

/* ---- embed_gather_T: out[t] = embedding row ids[t] (embed_gather per token) ----------------------
 * NN_FC_PF_EMBED_FMT as NN_FC_EMBED_FMT; ids int32 [T]; out f32 [T, D].
 * Grid: (ceil(D / NN_EMBED_TG), T) threadgroups of NN_EMBED_TG threads. */
enum { NN_EMBEDT_BUF_W = 0, NN_EMBEDT_BUF_S = 1, NN_EMBEDT_BUF_OUT = 2, NN_EMBEDT_BUF_IDS = 3, NN_EMBEDT_BUF_ARGS = 4 };
typedef struct {
    int32_t D;
    float factor;
} nn_embedt_args;
NN_ABI_SIZE(nn_embedt_args, 8);

/* ---- msg_norm, msg_gate_out_T, msg_gate_out_q_T: P9 for ng gates over T tokens ------------------
 * Gate g of token t reads x + g x_gs + t x_ts (x_gs = 0 shares x) and m + g m_gs + t m_ts.
 * msg_norm: u f32 [ng][T][2D] = [bf16(rms(x)); bf16(rms(m))], msg_gate_down's input; z = gemm
 *   (rounded) of u against Down [R, 2D] follows as a batched GEMM.
 *   Grid: (T, ng) threadgroups of NN_MSG_TG threads.
 * msg_gate_out_T (bf16 F, Gn), msg_gate_out_q_T (NVFP4, factors ff[g], fg[g]): msg_gate_out per
 *   token, out + g o_gs + t o_ts = (1 - tanh(fz)) x + tanh(gz) m with fz = F_g z, gz = Gn_g z in f32
 *   (times the factor), z f32 [ng][T][R] at z + g z_gs. F_g, Gn_g [D, R] sit w_bs (codes) and s_bs
 *   (scales) bytes after gate g - 1's. A GEMM tile of NN_GEMM_BM tokens against NN_GEMM_BN / 2 rows of
 *   F and the same rows of Gn, so each lane holds both pre-activations of an output; its sums are those
 *   of gemm_* over the same tile. R % 16 == 0. Grid: (ceil(T / NN_GEMM_BM), ceil(2 D / NN_GEMM_BN),
 *   ng) threadgroups of NN_GEMM_TG threads. */
enum {
    NN_MSGT_BUF_X = 0,
    NN_MSGT_BUF_M = 1,
    NN_MSGT_BUF_U = 2,
    NN_MSGT_BUF_ARGS = 6,
};
typedef struct {
    int32_t D, T, x_gs, x_ts, m_gs, m_ts, o_gs, o_ts;
    float eps;
} nn_msgt_args;
NN_ABI_SIZE(nn_msgt_args, 36);

/* ==== multi-row decode (docs/multirow.md): R <= NN_ROWS_MAX rows, each a token of a context at that
 * context's next position, through one visit per launch. A context's rows form a run: consecutive in
 * the row list and in position. Row activations are token-major: row r of an [R, n] operand at
 * base + r n (elements). Attention, the router logits and expert tiles of up to 4 rows keep the decode
 * kernels' per-row summation order and give their bits; gemv_rows and larger expert tiles sum on
 * simdgroup matrices, equal to the decode GEMVs up to f32 summation order.
 * nn_row describes row r: its context's KV and conv buffers (GPU addresses; every context of a model
 * has the same layout, so per-visit byte offsets come as arguments), its position t and the index of
 * the first row of its run. The rows bind as an nn_row [R] array at the kernels' *_BUF_ROWS; the
 * encoder declares the context buffers with useResource.
 * Conv histories: row i of a run reads the inputs of rows i-3 .. i-1 of its run, the context's state
 * before the step for positions before the run; the run's last three inputs become the new state.
 * Function-constant indices 192.. belong here. */
enum nn_fc_rows {
    NN_FC_ROWS = 192,         /* int: R (a tile class bound for the experts), required by gemv_rows,
                                 router_rows, moe_w13_rows, moe_w2_rows, msg_gate_down_rows,
                                 msg_gate_out_rows */
    NN_FC_ROWS_MUTATE = 193,  /* bool, read by every kernel of this block */
    NN_FC_ROWS_FMT = 194,     /* int, required: NN_QFMT_* of gemv_rows (NVFP4, MXFP8 or BF16),
                                 moe_w13_rows and moe_w2_rows (NVFP4 or MXFP8) */
    NN_FC_ROWS_SCONV = 195,   /* bool: gemv_rows applies the attention conv (one segment) */
    NN_FC_ROWS_SOFTCAP = 196, /* bool: gemv_rows softcaps (after the bf16 rounding) */
    NN_FC_MSG_ROWS = 197,     /* bool: msg_gate_down_q, msg_gate_out_q take row grid.z (nn_msgr_args) */
};
#define NN_ROWS_MAX 16

typedef struct {
#ifdef __METAL_VERSION__
    device uchar *kv;
    device uchar *conv;
#else
    uint64_t kv, conv;
#endif
    int32_t t, run;
    int32_t pad[2];
} nn_row;
NN_ABI_SIZE(nn_row, 32);

/* ---- rows_pack: [R, K] f32 operands holding bf16 values -> bf16 row pairs (gemv_rows' input) ---------
 * Block b < nb, pair p < ceil(R / 2), k < K: XP[b ps + p K + k] (4-byte words) = the bf16 bits of
 * X[b xs + 2 p K + k] in the low half and of row 2 p + 1 in the high half, zero past row R - 1 (exact:
 * X holds bf16 values). K % 4 == 0; xs, ps in 4-byte units, multiples of 4.
 * Grid: (ceil(K / 4 / NN_PACKR_TG), ceil(R / 2), nb) threadgroups of NN_PACKR_TG threads. */
enum { NN_PACKR_BUF_X = 0, NN_PACKR_BUF_XP = 1, NN_PACKR_BUF_ARGS = 2 };
typedef struct {
    int32_t K, R;
    uint32_t xs, ps;
} nn_packr_args;
NN_ABI_SIZE(nn_packr_args, 16);

#define NN_PACKR_TG 64

/* ---- gemv_rows: up to NN_SEG_MAX NVFP4, MXFP8 or BF16 (NN_FC_ROWS_FMT) GEMVs of one K over R rows ---
 * Segment s, row r, i < N_s: Y[y_s + r N_s + i] = epilogue(W_s[i, :] . x_r), x_r row r of the bf16 row
 * pairs at X + x_s (4-byte words, rows_pack's layout); epilogue: times
 * f_s (NVFP4), bf16, softcap * tanh(y / softcap) with NN_FC_ROWS_SOFTCAP; the dot runs on simdgroup
 * matrices (mmr.h). W_s and its scales bind as for gemv_seg; BF16 rows are 2K bytes and the scales are
 * unread. With NN_FC_ROWS_SCONV (one segment, N = C) the epilogue is gemv_seg's conv epilogue per row,
 * the conv state of row r at rows[r].conv + conv_off, and out = [BASE[r C + i] +] SConv(y) to
 * Y[y_0 + r C + i] unrounded (r = h + a', L5-L6). K % 32 == 0.
 * Segment s owns threadgroups [tiles_{s-1}, tiles_s) of NN_GEMVR_ROWS_PER_TG rows.
 * Grid: tiles_{nseg-1} threadgroups of NN_GEMVR_TG threads. */
enum {
    NN_GEMVR_BUF_W = 0,
    NN_GEMVR_BUF_S = NN_GEMVR_BUF_W + NN_SEG_MAX,
    NN_GEMVR_BUF_X = NN_GEMVR_BUF_S + NN_SEG_MAX,
    NN_GEMVR_BUF_Y,
    NN_GEMVR_BUF_ARGS,
    NN_GEMVR_BUF_CW,
    NN_GEMVR_BUF_ROWS,
    NN_GEMVR_BUF_BASE,
    NN_GEMVR_BUF_CAP,
};
typedef struct {
    int32_t K, nseg, has_base;
    uint32_t conv_off;
    float softcap;
    int32_t cap, pad[2];
    nn_seg s[NN_SEG_MAX];
} nn_gemvr_args;
NN_ABI_SIZE(nn_gemvr_args, 32 + 32 * NN_SEG_MAX);

#define NN_GEMVR_TG 128
#define NN_GEMVR_ROWS_PER_TG 32

/* ---- router_rows: the router's logits for R rows ---------------------------------------------------
 * z[r E + e] = W[e, :] . y[r D ..], W bf16 [E, D], in the router's summation order; route_T selects.
 * D % 8 == 0. Grid: ceil(E / NN_ROUTER_ROWS_PER_TG) threadgroups of NN_ROUTER_TG threads. */
enum { NN_ROUTERR_BUF_W = 0, NN_ROUTERR_BUF_Y = 1, NN_ROUTERR_BUF_Z = 2, NN_ROUTERR_BUF_ARGS = 3 };
typedef struct {
    int32_t E, D;
} nn_routerr_args;
NN_ABI_SIZE(nn_routerr_args, 8);

/* ---- moe_group_rows, moe_w13_rows, moe_w2_rows, moe_sum_rows (M4-M5 and L10-L11 over R rows) -----
 * moe_group_rows: from ids [R, k] (route_T's), expert e's entries p = r k + j in row order at
 *   list[off_e ..] (off_e = entries of experts < e), and one tile {e, off_e, n, 0} per selected expert
 *   in the class of its entry count n: n <= 4, n <= 8 or n <= 16, tiles at tiles + c NN_ROUTER_MAX_E.
 *   The header gets each class's indirect grids, (ncol13, tiles, 1) and (ncol2, tiles, 1), weight rows
 *   first as in the decode grids. Grid: one threadgroup of NN_ROUTER_MAX_E threads.
 * moe_w13_rows, moe_w2_rows run one class: NN_FC_ROWS is its bound 2^(c+2). Experts as for moe_w13_act,
 * the launched matrix's codes and scales at NN_MOER_BUF_W / NN_MOER_BUF_S.
 *   Up to 4 entries a tile runs the decode kernels' lanes and order per entry (q_rows_dot), beyond it
 *   the simdgroup-matrix core (mmr.h).
 * moe_w13_rows: the activation as moe_w13_act of entry p = r k + j, the tile's entry t (at list
 *   position q = off_e + t), y f32 [R, D]. act holds bf16 row pairs by list position: entries 2 m and
 *   2 m + 1 of the tile in the low and high half of the 4-byte word (off_e + m) I + i.
 *   Grid: indirect, (2I / NN_MOE_W13_ROWS_PER_TG, tiles) threadgroups of NN_MOE_TG threads.
 * moe_w2_rows: dout[p, c] = bf16(f_e W2[c, :] . act of p) for c < D; f32 [R k, D]; NN_MOEW2R_ROWS_PER_TG
 *   rows per threadgroup.
 *   Grid: indirect, (D / NN_MOEW2R_ROWS_PER_TG, tiles) threadgroups of NN_MOE_TG threads.
 * moe_sum_rows: m = bf16(sum_j w[r, j] dout[r k + j]) in slot order over the slots whose id is not -1
 *   (pruned), then the MLP conv per row (state at
 *   rows[r].conv + conv_off) and h = bf16(base + SConv(m)) to OUT[r D ..] (may alias BASE).
 *   Grid: ceil(D / NN_MOESR_TG) threadgroups of NN_MOESR_TG threads.
 * D % 32 == 0, I % 32 == 0. */
#define NN_MOE_CLASSES 3
typedef struct {
    uint32_t grid13[NN_MOE_CLASSES][4]; /* MTLDispatchThreadgroupsIndirectArguments + pad */
    uint32_t grid2[NN_MOE_CLASSES][4];
} nn_moer_hdr;
NN_ABI_SIZE(nn_moer_hdr, 32 * NN_MOE_CLASSES);
enum {
    NN_MOER_BUF_W = 0,
    NN_MOER_BUF_S = 1,
    NN_MOER_BUF_FACTOR = 2,
    NN_MOER_BUF_LIST = 3,
    NN_MOER_BUF_TILES = 4,
    NN_MOER_BUF_X = 5,
    NN_MOER_BUF_OUT = 6,
    NN_MOER_BUF_ARGS = 7,
    NN_MOER_BUF_RW = 8,
    NN_MOER_BUF_CW = 9,
    NN_MOER_BUF_ROWS = 10,
    NN_MOER_BUF_IDS = 11,
    NN_MOER_BUF_HDR = 12,
    NN_MOER_BUF_CAP = 13,
    NN_MOER_BUF_XB = 14,
};
typedef struct {
    int32_t D, I, k;
    uint32_t w13_stride, w13_scale_stride;
    uint32_t w2_stride, w2_scale_stride, conv_off;
    int32_t R, E, ncol13, ncol2, cap;
} nn_moer_args;
NN_ABI_SIZE(nn_moer_args, 52);

#define NN_MOEW2R_ROWS_PER_TG 32
#define NN_MOESR_TG 256

/* ---- kv_rows, attn_rows, split rows, kv_commit_rows (§3.3 A1-A8 for R rows) -------------------------
 * The visit's region of row r's KV cache starts at rows[r].kv + kv_off: [K | V] halves of `v_off` bytes,
 * one element per byte with NN_FC_KV_FP8 (global visits) else bf16, [G][crows][d], position s in row
 * s mod window (local) or s (global, window 0). qg rows are the
 * fused u_q projection [q (H d) | gate (H d) | r (H R) | sink (H)] at ld nq.
 * kv_rows: for each run, threadgroup (g, k|v) runs rows run .. in order. Rows below tmax use
 *   attn_fused's conv (static or dynamic), clip and RMS; rows at t >= tmax use kv_post's reduction,
 *   writing the row to the cache (staged == 0) or to the staging rows ST[r] (bf16 [R][G][d],
 *   K then V at + R G d). Conv states of
 *   k and v at rows[r].conv + conv_off[0 or 1]. x f32 [R, G d]; delta f32 [R, G 4] (dynamic).
 *   Grid: (G, 2, R) threadgroups of d threads; only a run's first row's threadgroups work.
 * attn_rows: attn_fused's attention for row r with t < tmax: q and r prepared from qg (tau of t), keys
 *   s0 .. t, a key at s >= rows[run].t from the staging rows when staged, else from the cache.
 *   out f32 [R, H d]. Grid: (G, R) threadgroups of NN_AF_TG threads.
 * qr_rows and attn_dec_*_rows: qr_post and attn_dec_* for every row with t >= tmax, row r in grid z,
 *   row-major q, lrel, logits, stats, partial, gate, sink and out slices; a row's own nn_attn_split
 *   bounds its x threadgroups. Grids as attention_split dispatches them.
 * kv_commit_rows: staged rows into each row's cache ring, skipping a row a later row of its run
 *   replaces. Grid: (ceil(G d / 8 / NN_KVCR_TG), 2, R) threadgroups of NN_KVCR_TG threads.
 * d / 8 is a power of two, NN_ATTN_GROUP <= d / 8, d <= 256, R <= 32. */
enum {
    NN_KVR_BUF_XK = 0,
    NN_KVR_BUF_XV = 1,
    NN_KVR_BUF_WK = 2,
    NN_KVR_BUF_WV = 3,
    NN_KVR_BUF_DK = 4,
    NN_KVR_BUF_DV = 5,
    NN_KVR_BUF_ST = 6,
    NN_KVR_BUF_ARGS = 7,
    NN_KVR_BUF_ROWS = 8,
    NN_KVR_BUF_CAPK = 9,
    NN_KVR_BUF_CAPV = 10,
    NN_KVR_BUF_RING = 11,
};
enum {
    NN_AR_BUF_QIN = 0,
    NN_AR_BUF_QSCALE = 1,
    NN_AR_BUF_RSCALE = 2,
    NN_AR_BUF_PROJ = 3,
    NN_AR_BUF_ST = 4,
    NN_AR_BUF_OUT = 5,
    NN_AR_BUF_ARGS = 6,
    NN_AR_BUF_ROWS = 7,
};
typedef struct {
    int32_t R, H, G, X, window, crows, global, staged, tmax, nq;
    uint32_t kv_off, v_off, conv_off[2];
    float theta_qk, theta_rel, alpha, n_floor, eps, scale;
    int32_t cap, pad[3];
} nn_attnr_args;
NN_ABI_SIZE(nn_attnr_args, 96);

/* kv_ring_rows: rows first .. first + n - 1 between their ring rows and the snapshot rows at ST
 * (indexed by step row), copy cache -> snapshot or, with restore, snapshot -> cache. */
typedef struct {
    int32_t first, n, restore, pad;
} nn_ringr_args;
NN_ABI_SIZE(nn_ringr_args, 16);

#define NN_KVCR_TG 64

enum {
    NN_MSGOT_BUF_F = 0,
    NN_MSGOT_BUF_FS = 1,
    NN_MSGOT_BUF_G = 2,
    NN_MSGOT_BUF_GS = 3,
    NN_MSGOT_BUF_Z = 4,
    NN_MSGOT_BUF_X = 5,
    NN_MSGOT_BUF_M = 6,
    NN_MSGOT_BUF_OUT = 7,
    NN_MSGOT_BUF_ARGS = 8,
};
typedef struct {
    int32_t D, R, T, z_gs, x_gs, x_ts, m_gs, m_ts, o_gs, o_ts;
    uint32_t w_bs, s_bs;
    float ff[NN_GEMM_MAX_BATCH], fg[NN_GEMM_MAX_BATCH];
} nn_msgot_args;
NN_ABI_SIZE(nn_msgot_args, 80);

/* ---- unembed_proxy_x, unembed_proxy, unembed_topk, unembed_topk_merge, unembed_rerank -------------
 * The experimental greedy unembedding path. unembed_proxy_x rounds the final normed f32 state x [D]
 * to half. unembed_proxy multiplies it by the u2h proxy [N, K]: 32 elements per chunk in two u32
 * words, pair j of word k at bits 2j and 16+2j holding elements 16k+2j and 16k+2j+1, one e4m3
 * scale per 16. Products and 16-element accumulation are in half as in bench/probes/aluprobe's u2h;
 * the scaled chunk sums accumulate in f32. Grid: ceil(N / NN_UPROXY_ROWS_PER_TG) threadgroups of
 * NN_UPROXY_TG threads, 2 rows per simdgroup.
 * unembed_topk scans ceil(V / (NN_UTOPK_TG * NN_UTOPK_LOCAL)) contiguous slices, one threadgroup of
 * NN_UTOPK_TG per slice. Every thread keeps its up to NN_UTOPK_LOCAL best; a bitonic sort orders the
 * threadgroup and the best K are written at vals/ids + slice * NN_UTOPK_MAX_K, best first, ties to
 * the lower id. unembed_topk_merge pairwise merges those sorted lists in place in one threadgroup
 * and writes the final K. K <= NN_UTOPK_MAX_K; list rows stride NN_UTOPK_MAX_K.
 * unembed_rerank evaluates the exact NVFP4 rows of the K candidate ids with q_rows_dot in the same
 * lane, chunk and accumulation order as gemv_nvfp4, applies factor, bf16 rounding and softcap, and
 * writes the K exact logits plus the argmax (lowest id on ties) to ring + ring_slot and copies x
 * to snap for a possible later full unembedding. Grid: one threadgroup of NN_GEMVQ_TG threads. */
enum { NN_UPX_BUF_X = 0, NN_UPX_BUF_Y = 1, NN_UPX_BUF_ARGS = 2 };
typedef struct {
    int32_t D, pad[3];
} nn_upx_args;
NN_ABI_SIZE(nn_upx_args, 16);
#define NN_UPX_TG 256

enum {
    NN_UPROXY_BUF_CODES = 0,
    NN_UPROXY_BUF_SCALES = 1,
    NN_UPROXY_BUF_X = 2,
    NN_UPROXY_BUF_Y = 3,
    NN_UPROXY_BUF_ARGS = 4,
};
typedef struct {
    int32_t N, K, pad[2];
} nn_uproxy_args;
NN_ABI_SIZE(nn_uproxy_args, 16);
#define NN_UPROXY_TG 256
#define NN_UPROXY_ROWS_PER_TG 16

enum {
    NN_UTOPK_BUF_LOGITS = 0,
    NN_UTOPK_BUF_VALS = 1,
    NN_UTOPK_BUF_IDS = 2,
    NN_UTOPK_BUF_ARGS = 3,
    NN_UTOPK_BUF_OUTV = 4,
    NN_UTOPK_BUF_OUTI = 5,
};
typedef struct {
    int32_t V, K, nslices, pad;
} nn_utopk_args;
NN_ABI_SIZE(nn_utopk_args, 16);
#define NN_UTOPK_TG 256
#define NN_UTOPK_LOCAL 8
#define NN_UTOPK_MAX_K 64

enum {
    NN_URERANK_BUF_W = 0,
    NN_URERANK_BUF_S = 1,
    NN_URERANK_BUF_X = 2,
    NN_URERANK_BUF_CIDS = 3,
    NN_URERANK_BUF_EXACT = 4,
    NN_URERANK_BUF_RING = 5,
    NN_URERANK_BUF_SNAP = 6,
    NN_URERANK_BUF_ARGS = 7,
};
typedef struct {
    int32_t K, D, ring_slot, pad;
    float factor, softcap;
} nn_urerank_args;
NN_ABI_SIZE(nn_urerank_args, 24);

#endif /* NN_ABI_H */
