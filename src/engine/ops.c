/* ops.c - the static op-list builder (Phase F2; ops.h).
 *
 * Compiles the artifact config into the flat op array (plan SS1.3):
 *   embed, [rms, gemv{q,k,v}, bias, rope, kv_store, attn,
 *           gemv{o}+resid, rms, gate(w1|w3), gemv{w2}+resid] x L,
 *   rms, lm_head, argmax
 * with explicit dependencies: independent ops (q|k|v, the three biases,
 * w1|w3) declare none between them so the executor runs them
 * concurrently; dependent ops name their epoch.
 *
 * Buffers (arena-allocated, indexed):
 *   0 x [H]  1 xn [H]  2 q [H]  3 att [H]  4 attn_out [H]
 *   5 hb [FF]  6 hb3 [FF]  7 krow [kvd]  8 vrow [kvd]
 *   9 scores [nh*max_ctx]  10 logits [vocab]
 */
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#include "ops.h"

struct nn_oplist {
    nn_op_t *ops;
    int      n_ops;
    nn_buf_t *bufs;
    int      n_bufs;
    nn_model_cfg_t cfg;
    /* resolved weight tensors per role/layer (from the artifact) */
    const nn_tensor_t **t;   /* [n_layers * role-slot count] */
    int role_slots;
};

/* role slot layout per layer: in_norm, post_norm, q, k, v, o, qb, kb,
 * vb, w1, w2, w3 */
#define SLOT_IN_NORM  0
#define SLOT_POST_NORM 1
#define SLOT_Q 2
#define SLOT_K 3
#define SLOT_V 4
#define SLOT_O 5
#define SLOT_QB 6
#define SLOT_KB 7
#define SLOT_VB 8
#define SLOT_W1 9
#define SLOT_W2 10
#define SLOT_W3 11
#define SLOTS_PER_LAYER 12

int nn_oplist_build(nn_oplist_t **out, const nn_model_cfg_t *cfg,
                    const nnq_file_t *artifact) {
    if (!out || !cfg || !artifact) return -1;
    *out = NULL;
    if (cfg->arch != NN_ARCH_DENSE) return -1;   /* MoE: F2+ */
    nn_oplist_t *l = calloc(1, sizeof *l);
    if (!l) return -1;
    l->cfg = *cfg;
    l->role_slots = SLOTS_PER_LAYER;

    /* ---- resolve tensors by name (complete set checked by nnq_open) */
    char name[256];
    const int L = cfg->n_layers;
    l->t = calloc((size_t)L * SLOTS_PER_LAYER, sizeof(void *));
    if (!l->t) { free(l); return -1; }
    #define GET(dst_slot, layer, suffix) do { \
        snprintf(name, sizeof name, \
                 "model.layers.%d." suffix, layer); \
        (l->t)[(layer) * SLOTS_PER_LAYER + (dst_slot)] = \
            nnq_tensor(artifact, name); } while (0)
    for (int li = 0; li < L; li++) {
        GET(SLOT_IN_NORM, li, "input_norm.weight");
        GET(SLOT_POST_NORM, li, "post_norm.weight");
        GET(SLOT_Q, li, "attn.q_proj.weight");
        GET(SLOT_K, li, "attn.k_proj.weight");
        GET(SLOT_V, li, "attn.v_proj.weight");
        GET(SLOT_O, li, "attn.o_proj.weight");
        GET(SLOT_W1, li, "experts.0.w1");
        GET(SLOT_W2, li, "experts.0.w2");
        GET(SLOT_W3, li, "experts.0.w3");
        if (cfg->n_heads > 0) {
            /* attention biases are optional (attention_bias) - NULL ok */
            GET(SLOT_QB, li, "attn.q_proj.bias");
            GET(SLOT_KB, li, "attn.k_proj.bias");
            GET(SLOT_VB, li, "attn.v_proj.bias");
        }
    }
    #undef GET
    l->t[0 * 0] = NULL;   /* (embed/final_norm/lm_head via ctx) */

    /* ---- op array ----
     * dense decode shape; per layer 13 ops (qkv as 3 gemvs), plus
     * embed + final rms + lm_head + argmax.
     * ops carry deps as op indices (epoch = max dep + 1). */
    const int ops_per_layer = 13;
    const int n_ops = 1 + L * ops_per_layer + 3;
    l->ops = calloc((size_t)n_ops, sizeof(nn_op_t));
    if (!l->ops) { free(l->t); free(l); return -1; }
    l->n_ops = n_ops;

    int o = 0;
    #define OP(k_, out_b, dep_count) do { \
        l->ops[o].kind = (k_); \
        l->ops[o].output = (out_b); \
        l->ops[o].ndeps = (dep_count); \
    } while (0)
    #define DEP(i) l->ops[o].deps[l->ops[o].ndeps++] = (i)
    #define W(slot) (l->t)[(layer_i) * SLOTS_PER_LAYER + (slot)]

    /* op 0: embed (output buffer 0) */
    OP(NN_OP_EMBED_GATHER, 0, 0);
    o++;

    int prev_epoch_end = 0;   /* last op index of the previous epoch */
    for (int layer_i = 0; layer_i < L; layer_i++) {
        /* rms (in_norm) */
        OP(NN_OP_RMS, 1, 1); DEP(prev_epoch_end ? prev_epoch_end - 1 : 0);
        l->ops[o].tensor = W(SLOT_IN_NORM);
        o++;
        /* q, k, v gemvs: independent of each other, all depend on rms */
        const int rms_op = o - 1;
        for (int s = 0; s < 3; s++) {
            OP(NN_OP_GEMV, 2, 1); DEP(rms_op);
            l->ops[o].tensor = W(s == 0 ? SLOT_Q : s == 1 ? SLOT_K : SLOT_V);
            l->ops[o].attr.has_bias = 1;   /* bias fused in the executor */
            o++;
        }
        /* rope q,k + kv_store depend on all three gemvs */
        const int qkv_end = o - 1;
        OP(NN_OP_ROPE, 2, 3);
        for (int d = qkv_end - 2; d <= qkv_end; d++) DEP(d);
        o++;
        OP(NN_OP_KV_STORE, -1, 1); DEP(o - 1);   /* after rope */
        o++;
        OP(NN_OP_ATTN_DEC, 3, 1); DEP(o - 1);
        o++;
        OP(NN_OP_GEMV, 4, 1); DEP(o - 1);        /* o proj (att buf in) */
        l->ops[o].tensor = W(SLOT_O);
        l->ops[o].attr.has_resid = 1;
        o++;
        OP(NN_OP_RESID, 0, 1); DEP(o - 1);       /* x += attn_out */
        o++;
        OP(NN_OP_RMS, 1, 1); DEP(o - 1);         /* post norm */
        l->ops[o].tensor = W(SLOT_POST_NORM);
        o++;
        OP(NN_OP_GATE, 5, 1); DEP(o - 1);        /* hb = act(w1x)*w3x */
        l->ops[o].tensor = W(SLOT_W1);
        o++;
        OP(NN_OP_GEMV, 6, 1); DEP(o - 1);        /* w2 (hb in) */
        l->ops[o].tensor = W(SLOT_W2);
        l->ops[o].attr.has_resid = 1;
        o++;
        OP(NN_OP_RESID, 0, 1); DEP(o - 1);       /* x += hb3 */
        o++;
        prev_epoch_end = o;                       /* next epoch starts here */
    }
    /* final rms + lm_head + argmax */
    OP(NN_OP_RMS, 1, 1); DEP(prev_epoch_end - 1);
    l->ops[o].tensor = NULL;   /* final_norm via ctx */
    o++;
    OP(NN_OP_LM_HEAD, 10, 1); DEP(o - 1);
    /* tied embeddings read the lm_head from the embed tensor */
    l->ops[o].tensor = nnq_tensor(artifact, "model.lm_head.weight");
    if (!l->ops[o].tensor)
        l->ops[o].tensor = nnq_tensor(artifact, "model.embed_tokens.weight");
    o++;
    OP(NN_OP_ARGMAX, -1, 1); DEP(o - 1);
    o++;
    l->n_ops = o;

    /* ---- buffers ---- */
    l->n_bufs = 11;
    l->bufs = calloc((size_t)l->n_bufs, sizeof(nn_buf_t));
    if (!l->bufs) { free(l->ops); free(l->t); free(l); return -1; }
    const struct { const char *n; int dt; size_t ne; } B[] = {
        { "x", NN_DTYPE_F32, (size_t)cfg->hidden },
        { "xn", NN_DTYPE_F32, (size_t)cfg->hidden },
        { "q", NN_DTYPE_F32, (size_t)cfg->hidden },
        { "att", NN_DTYPE_F32, (size_t)cfg->hidden },
        { "attn_out", NN_DTYPE_F32, (size_t)cfg->hidden },
        { "hb", NN_DTYPE_F32, (size_t)cfg->ffn },
        { "hb3", NN_DTYPE_F32, (size_t)cfg->ffn },
        { "krow", NN_DTYPE_F32, (size_t)cfg->kv_heads * (cfg->head_dim ? cfg->head_dim : 1) },
        { "vrow", NN_DTYPE_F32, (size_t)cfg->kv_heads * (cfg->head_dim ? cfg->head_dim : 1) },
        { "scores", NN_DTYPE_F32, (size_t)cfg->n_heads * (size_t)cfg->max_ctx },
        { "logits", NN_DTYPE_F32, (size_t)cfg->vocab },
    };
    for (int i = 0; i < l->n_bufs; i++) {
        l->bufs[i].name = B[i].n;
        l->bufs[i].dtype = B[i].dt;
        l->bufs[i].nelems = B[i].ne;
    }
    *out = l;
    return 0;
}

int nn_oplist_op_count(const nn_oplist_t *l) { return l ? l->n_ops : 0; }
const nn_op_t *nn_oplist_op(const nn_oplist_t *l, int idx) {
    return (l && idx >= 0 && idx < l->n_ops) ? &l->ops[idx] : NULL;
}
int nn_oplist_buf_count(const nn_oplist_t *l) { return l ? l->n_bufs : 0; }
const nn_buf_t *nn_oplist_buf(const nn_oplist_t *l, int idx) {
    return (l && idx >= 0 && idx < l->n_bufs) ? &l->bufs[idx] : NULL;
}
void nn_oplist_free(nn_oplist_t *l) {
    if (!l) return;
    free(l->ops); free(l->bufs); free(l->t);
    free(l);
}
