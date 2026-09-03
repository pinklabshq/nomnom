/* Oracle model runtime - M5 end-to-end decode.
 *
 * Synthetic decoder-only MoE transformer (see tools/gen_oracle.py):
 *   embedding -> L x (rmsnorm->causal attn->res, rmsnorm->top2 MoE->res)
 *   -> final rmsnorm -> lm_head -> GREEDY argmax only.
 *
 * Greedy argmax makes identical-output-across-budgets load-bearing: teacher
 * forcing, stepwise full recompute and incremental KV decoding MUST agree
 * bit-for-bit (argmax has no tolerance concept).
 */
#ifndef NN_MODEL_H
#define NN_MODEL_H

#include <stddef.h>
#include <stdint.h>

#include "ring.h"
#include "threadpool.h"
#include "pipeline.h"
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#ifndef NN_F16_T_DEFINED
#define NN_F16_T_DEFINED
typedef uint16_t nn_f16_t;
#endif

/* Architecture context cap (A3): the KV cache is sized from the caller's
 * max_ctx at load; out-of-range requests (<=0 or > NN_MAX_CTX) are a LOAD
 * ERROR listing the limit - never a silent clamp (contract #6 refuse-to-
 * guess). 2048 is the default cap (f32 KV @2048 = 118 MB @1.5B); embedders
 * can raise it by defining NN_MAX_CTX before including this header. */
#ifndef NN_MAX_CTX
#define NN_MAX_CTX 2048
#endif

typedef struct {
    uint16_t *q, *k, *v, *o;   /* [hidden*hidden] row-major */
    /* A6 fix: attention projection biases (bf16 in the oracle; b2f widen is
     * an EXACT shift = the f32 the llama.cpp anchor keeps, so both engines
     * apply the same values). Dropping them silently made real-model
     * oracles a DIFFERENT model than the llama.cpp anchor. NULL when the
     * checkpoint has none. */
    uint16_t *qb, *kb, *vb;    /* [hidden] / [kv_heads*head_dim] / same */
    uint16_t *router;          /* [n_experts*hidden] */
    uint16_t *w1;              /* [n_experts*ff*hidden] gate/SWiGLU-w1 */
    uint16_t *w3;              /* [n_experts*ff*hidden] SWiGLU up (ffn=3) or NULL */
    uint16_t *w2;              /* [n_experts*hidden*ff] */
    uint16_t *in_norm;         /* [hidden] learned RMS gamma or NULL */
    uint16_t *post_norm;       /* [hidden] learned RMS gamma or NULL */

    /* T1: pre-widened f32 copies (resident mode only) so decode never
     * re-widens per token (4-10x per microbench). NULL in streamed mode. */
    float *qf, *kf, *vf, *of, *router_f;
    float *w1f, *w3f, *w2f;
    /* NN_FP16: fp16-bit resident experts (halve the decode weight traffic
     * - the 0.5B wall is 1.25GB/token f32 reads); f32 stays the default */
    uint16_t *w1h, *w3h, *w2h;
    uint16_t *oh;             /* NN_FP16 tiled output-proj (attn_mix wall) */
    uint16_t *qh, *kh, *vh;  /* NN_FP16 tiled q/k/v projections */
    /* NN_Q8: q8_0 int8 + per-block scales (resident; spin-pool decoded) */
    int8_t *w1q, *w3q, *w2q;
    float  *w1s, *w3s, *w2s;
    /* tiled-q8 (NN_Q8 fast path): int8 4x64 tiles + block scales */
    int8_t *w1qt, *w3qt, *w2qt;
    float  *w1qs, *w3qs, *w2qs;
    /* G1: int8-class attention projections (q/k/v tiles; llama Q8_0
     * quantizes these too - the f32-cblas path was 4 B/w + a BLAS pool
     * handshake per call) */
    int8_t *qqt, *kqt, *vqt;
    float  *qqs, *kqs, *vqs;
    int8_t *oqt;              /* G1b: o-proj int8 tiles (class completion) */
    float  *oqs;
} oracle_layer_t;

typedef struct {
    int vocab, hidden, n_layers, n_experts, top_k, ff;
    /* real-model generalization (M2): identity defaults keep the oracle
     * exact (heads=1, head_dim=hidden, kv_heads=heads, rope off, relu,
     * 2-matrix FFN); real checkpoints MUST set these (adapter always does) */
    int n_heads, head_dim, kv_heads;
    int ffn_matrices;          /* 2 = ReLU w1/w2, 3 = SWiGLU w1/w3/w2 */
    int activation;            /* 0 relu, 1 silu, 2 gelu */
    float (*act_fn)(float);    /* per-model activation (never global) */
    int rope_on;               /* 1 when rope_theta > 0 */
    float rope_theta;
    /* W2: RoPE powval table (bit-identical: same pow() results in double,
     * same pos/table divide; the old code recomputed pow per head per i
     * per token per layer). [half] doubles, filled at load. */
    double *rope_powval;
    float eps;

    unsigned char *blob;      /* whole safetensors file in memory */
    size_t blob_len;

    uint16_t *embed;          /* [vocab][hidden] */
    uint16_t *final_norm;     /* [hidden] */
    uint16_t *lm_head;        /* [vocab][hidden] */
    float    *lm_head_f;      /* [vocab][hidden] T1 widen (resident only) */
    uint16_t *lm_head_h;      /* NN_FP16 resident lm_head (halved traffic) */
    int       fp16_on;        /* NN_FP16 engaged (resident fp16 experts+lmhead) */
    int       fp16_ok;        /* tiled bf16 path armed (NN_TILED) */
    int       f16mac;         /* NN_F16MAC opt-in: fp16-accumulate kernels */
    nn_f16_t *x16;            /* [max(H,FF)] fp16 activation (NN_F16MAC) */
    nn_f16_t *x162;           /* dual: second sequence's fp16 activation */
    int       q8ok;           /* NN_Q8 resident q8 experts armed */
    int       use_cached;     /* 1 when auto-tune picked Accelerate + Wf usable */
    int8_t   *lm_head_q8;     /* NN_Q8 opt-in: Q8_0 lm_head (int8 + f32 scale) */
    int8_t   *lm_head_qt;     /* tiled-q8 lm_head (fast path) */
    float    *lm_head_qs;     /* its block scales */
    float    *lm_head_ws;
    float    *logits_batch;   /* [T][vocab] prefill output (lazy, <= 512 T) */
    size_t    logits_batch_cap;

    oracle_layer_t *layers;   /* [n_layers] */

    int max_ctx;
    int kvd;                  /* kv_heads*head_dim: the PACKED KV row width
                                 (G2a: rows were hidden-wide with a stale
                                 tail - 6x stride waste at 1.5B GQA) */
    int    kv16;               /* NN_KV16: KV cache stored f16 (llama's default
                                 class; halves long-ctx KV traffic). Decode
                                 attention then uses the tolerance-class
                                 k_attn_decode_f16kv kernel (f32-acc dot). */
    int    gemm_i8;            /* W4: NN_GEMM_I8 (with NN_Q8) - prefill mats use
                                 the i8mm SMMLA GEMM on the resident q8 tiles
                                 instead of f32 Accelerate sgemm. Tolerance-
                                 class (same block math as the q8t gemv). */
    void  *k_cache;            /* [n_layers][max_ctx][kvd] (f16 or f32) */
    void  *v_cache;
    uint32_t *didx;             /* B4: GPU argmax result slot (page-aligned) */
    float *x, *xn, *q, *att, *hb, *hb2, *logits;
    /* continuous-decode (dual) second-sequence buffers */
    float *x2, *xn2, *q2, *att2, *attn_out2;
    float *hb2_2, *hb3_2, *hb2x, *logits2;
    float *teacher_out;       /* [<=teacher_cap][vocab] teacher-forcing logits,
                                 allocated lazily: big-vocab models must not pay
                                 max_ctx*vocab*4 bytes unless teacher mode is
                                 actually used (real-model generality) */
    size_t  teacher_cap;      /* allocated elems in teacher_out */

    /* per-model scratch (never shared statics: threading-safe + arbitrary
     * dims; the oracle used fixed buffers that capped hidden<=2048) */
    float   *attn_out;        /* [hidden] o_proj output */
    float   *moe_out;         /* [hidden] moe-block output */
    float   *scores;          /* [max_ctx] attention scores */
    float   *rlog;            /* [n_experts] router logits */
    float   *selw;            /* [top_k] selected-expert weights */
    int32_t *sel;             /* [top_k] selected-expert ids */
    float   *hb3;             /* [ff] SWiGLU up-activation scratch */
    float   *kvscratch;       /* [kvd] f32 k/v row build area (W1: f16 store
                                 needs f32 projection output first; f32-KV
                                 path points the projections straight into
                                 the cache, so this is kv16-only) */

    /* Streamed-expert f32 widen scratch: when g_use_cached, fetched bf16
     * experts are widened once per token so the f32 backend path can be
     * used for streamed MoE too (matches resident f32 numerics). */
    float   *sw1f, *sw2f, *sw3f;

    /* Streaming mode: experts are NOT resident; their bytes come off disk
     * through a ring at step time. Outputs MUST be bit-identical to the
     * resident mode - that is the whole point of the engine. */
    int            streamed;
    nn_ring_t     *ring;
    uint64_t      *w1_off;     /* [n_layers*n_experts] */
    uint64_t      *w2_off;
    uint64_t      *w3_off;     /* [n_layers*n_experts] (ffn=3) */
    size_t         w1_span;    /* bytes per expert w1 / w3 / w2 */
    size_t         w2_span;
    size_t         w3_span;
    nn_tp_t       *tp;           /* gap B: forward-pass thread pool (NULL=off) */
    int            tp_n;         /* worker count for parcel strides */
    nn_pw_t       *pw;           /* NN_Q8: spin pool for decoded q8 gemvs */
} oracle_t;

int oracle_load(oracle_t *m, const char *safetensors_path,
                const char *cfg_path, int max_ctx, char *err, size_t errsz);
int oracle_load_streamed(oracle_t *m, const char *safetensors_path,
                         const char *cfg_path, int max_ctx,
                         char *err, size_t errsz);
void oracle_free(oracle_t *m);
void oracle_reset(oracle_t *m);
void oracle_step(oracle_t *m, int32_t token, int pos);
void oracle_step_dual(oracle_t *m, int32_t ta, int posa,
                      int32_t tb, int posb);
void oracle_teacher_logits(oracle_t *m, const int32_t *tokens, size_t T);
/* Gap D: batched dense forward - `tokens` fed in ONE GEMM pass (T>1),
 * measured as prefill tok/s. Requires a dense-clamp model (n_experts=1 &&
 * top_k=1, no router) - MoE models fall back to per-token steps (the
 * fallback stays selectable). */
void oracle_prefill_dense(oracle_t *m, const int32_t *tokens, size_t T,
                        int start_pos);
/* G7-lite: the GEMM prefill runs on lazily-widened f32 copies; benchmarks
 * call this BEFORE their timer so the one-time widen (load-class work)
 * never pollutes a throughput number. Prefill itself calls it too. */
void oracle_prefill_warm(oracle_t *m);
int32_t nn_argmax(const float *logits, int vocab);
/* B4: argmax dispatch for decode loops: GPU nn_argmax_vec under the
 * NN_DECGPU opt-in (reads the same logits -> same id), else CPU. */
int32_t nn_argmax_dispatch(oracle_t *m);

#endif /* NN_MODEL_H */
