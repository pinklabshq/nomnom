/* ops — the static per-layer op list (Phase F0 interface freeze).
 *
 * The model config compiles ONCE at load into a flat op array (plan §2
 * "static op-list, not a graph compiler" — nomnom targets dense + MoE
 * decoder transformers; a per-architecture builder beats a dynamic
 * graph for our scope). Decode shape (plan §1.3):
 *
 *   rms, gemv{q,k,v}, bias, rope, kv_store, attn,
 *   gemv{o}+resid, rms, gemv{w1,w3}+act, gemv{w2}+resid,
 *   ... x L ... , final_rms, lm_head, argmax
 *
 * Two executors (exec_cpu.h / exec_gpu.h) walk the SAME list. Ops carry
 * explicit dependencies; independent ops (q|k|v, w1|w3) declare none
 * between them so the GPU encoder emits one barrier per dependency
 * epoch and the CPU pool runs them concurrently.
 */
#ifndef NN_ENGINE_OPS_H
#define NN_ENGINE_OPS_H

#include "tensor.h"
#include "nnq.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    NN_OP_EMBED_GATHER = 0, /* x = embed[token] (GPU: reads didx)       */
    NN_OP_RMS,              /* rmsnorm(x, gamma)                        */
    NN_OP_GEMV,             /* y = W*x  (decode) or y = W*X (prefill)   */
    NN_OP_GEMV3,            /* fused q|k|v: one dispatch, N = 3 planes  */
    NN_OP_GATE,             /* fused w1|w3 + act: hb = act(w1x)*(w3x)   */
    NN_OP_BIAS,             /* y += b (attention biases, where present) */
    NN_OP_ROPE,             /* rope(q, k, pos) — pos from device buffer */
    NN_OP_KV_STORE,         /* k/v rows into the KV slab at pos         */
    NN_OP_ATTN_DEC,         /* decode attention, split-key + reduce     */
    NN_OP_ATTN_PREFILL,     /* flash attention, 8 query rows/tg + skip  */
    NN_OP_RESID,            /* y += x                                   */
    NN_OP_SILU_MUL,         /* hb = silu(hb1)*hb2 (unfused fallback)    */
    NN_OP_ROUTER,           /* MoE: router logits + top-k               */
    NN_OP_MOE_EXPERTS,      /* MoE: expert GEMVs at runtime indices     */
    NN_OP_LM_HEAD,          /* logits = lm_head*x (logits_rows subset)  */
    NN_OP_ARGMAX,           /* didx = argmax(logits) — total order of
                                 nn_argmax: strict >, ties smallest idx  */
    NN_OP_COUNT
} nn_op_kind_t;

/* Fusion attributes (plan §1.3 "fusion hints"). */
typedef struct {
    uint8_t has_bias;      /* GEMV epilogue: y += bias                  */
    uint8_t has_resid;     /* GEMV epilogue: y += resid_src output      */
    uint8_t act;           /* 0 none, 1 silu (gate epilogue)            */
    uint8_t multi;         /* GEMV3 plane count / gate = 2 matrices     */
} nn_op_attr_t;

/* Placement is a per-op attribute, not a code fork (plan §1.3). */
typedef enum {
    NN_PLACE_AUTO = 0,     /* from the engine's executor choice         */
    NN_PLACE_CPU,
    NN_PLACE_GPU
} nn_place_t;

typedef struct {
    nn_op_kind_t kind;
    int32_t      input[3];     /* op indices producing inputs, -1 none   */
    int32_t      output;       /* op index of the output buffer          */
    const nn_tensor_t *tensor; /* weight (NULL for elementwise ops)      */
    nn_op_attr_t attr;
    nn_place_t   place;
    int32_t      ndeps;        /* dependency epochs (explicit)           */
    int32_t      deps[4];      /* op indices that must complete first    */
} nn_op_t;

/* Named activation buffers the ops read/write. Sized from the arena
 * plan; the oplist references them by index. */
typedef struct {
    const char *name;
    int         dtype;     /* NN_DTYPE_* below                           */
    size_t      nelems;
} nn_buf_t;

#define NN_DTYPE_F32 0
#define NN_DTYPE_F16 1
#define NN_DTYPE_BF16 2
#define NN_DTYPE_I32 3

typedef struct nn_oplist nn_oplist_t;

/* Model config the builder compiles from (parsed from the artifact's
 * refuse-to-guess JSON). */
typedef struct {
    int arch;              /* NN_ARCH_DENSE, NN_ARCH_MOE                */
    int n_layers, hidden, ffn, vocab;
    int n_heads, head_dim, kv_heads;
    int n_experts, top_k, ffn_matrices;
    int activation;        /* 0 relu, 1 silu, 2 gelu                    */
    int rope_on;           /* rope_theta > 0                            */
    double rope_theta;
    float eps;
    int max_ctx;
    int logits_rows;       /* prefill computes logits for these rows
                              only (last row for the harness/generate;
                              all rows for the gate binary)            */
} nn_model_cfg_t;

#define NN_ARCH_DENSE 0
#define NN_ARCH_MOE   1

/* Build the op list for the architecture in cfg using the artifact's
 * tensors. Refuses (returns -1) on architectures/roles the v1 builder
 * does not cover — never guesses. */
int  nn_oplist_build(nn_oplist_t **out, const nn_model_cfg_t *cfg,
                     const nnq_file_t *artifact);
int  nn_oplist_op_count(const nn_oplist_t *l);
const nn_op_t *nn_oplist_op(const nn_oplist_t *l, int idx);
int  nn_oplist_buf_count(const nn_oplist_t *l);
const nn_buf_t *nn_oplist_buf(const nn_oplist_t *l, int idx);
void nn_oplist_free(nn_oplist_t *l);

#ifdef __cplusplus
}
#endif
#endif /* NN_ENGINE_OPS_H */
