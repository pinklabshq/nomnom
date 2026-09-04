/* ctx.h - private engine context (shared by engine.c, kernels.c,
 * exec_cpu.c). Not installed; the public surface is engine.h. */
#ifndef NN_ENGINE_CTX_H
#define NN_ENGINE_CTX_H

#include "engine.h"
#include "ops.h"

struct nn_ctx {
    nnq_file_t   *art;
    nn_model_cfg_t cfg;
    nn_oplist_t  *opl;

    /* class -> kernel tables actually armed (per artifact classes) */
    nn_cls_t      w_cls;      /* matrix class used for q/k/v/o/w1/w2/w3 */

    /* weights resolved from the artifact, in engine role order */
    const nn_tensor_t *t_embed, *t_final_norm, *t_lm_head;
    struct {
        const nn_tensor_t *in_norm, *post_norm;
        const nn_tensor_t *q, *k, *v, *o;
        const nn_tensor_t *qb, *kb, *vb;
        const nn_tensor_t *w1, *w2, *w3;
    } *layers;                /* [n_layers] */

    /* rope powval table (double, built at load - same pow() calls as
     * the old engine's table, bit-identical angles) */
    double *rope_powval;      /* [head_dim/2] */

    /* activations (arena-allocated) */
    float *x, *xn, *q, *att, *attn_out, *hb, *hb3, *logits;
    int8_t *x8;          /* quantized activation (per 32-block) */
    float *xsc;          /* activation scales [in/32] */
    int32_t didx;
    int32_t cur_token;
    int   cur_pos;
    float *k_cache, *v_cache;   /* via nn_kv_t, cached pointers */
    float *scores;              /* [nh * max_ctx] */
    const uint16_t *final_norm;
    int   lm_head_tied;         /* lm_head = embed */
    float *krow, *vrow;         /* kv projection scratch [kvd] each */
    int   cur_layer;            /* layer executing now (executor ctx) */

    /* kv + scratch */
    nn_kv_t   kv;
    nn_arena_t arena;

    /* pool (core pipeline spin pool - the seed of pool v2) */
    void *pw;
    int   n_threads;

    /* activation fn */
    int   activation;         /* 0 relu, 1 silu, 2 gelu */
    float eps;
    int   max_ctx;
    int   logits_rows;
};

#endif
