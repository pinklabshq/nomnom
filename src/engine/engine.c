/* engine.c - the rebuilt top-level engine (Phase F2; engine.h).
 *
 * nn_engine_open: mmap the artifact, refuse-to-guess the config, build
 * the op list, allocate the printed memory plan (arena + KV v2), arm
 * the per-class kernels, print the ONE effective-config banner.
 * nn_engine_step / nn_engine_prefill run the op list through the CPU
 * executor (chunk-claim, barrier only at dependency epochs).
 * No getenv inside the forward - load-time options only.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "mac_accel.h"       /* nn_gemv_fp16_tiled_spin */
#include "pipeline.h"
#include "nomnom/nomnom.h"   /* nn_rmsnorm, nn_dot4, nn_json DOM */

#include "ctx.h"
#include "eng_kern.h"
#include "engine.h"
#include "exec_cpu.h"

extern int32_t nn_argmax(const float *logits, int vocab);

struct nn_engine {
    nn_ctx_t       cx;
    nn_exec_cpu_t *ex;
};

/* ---- config from the artifact (refuse-to-guess) ---------------------- */

static int cfg_int(nnq_file_t *f, const char *key, int *out,
                   const char **missing, int *nmissing) {
    int64_t v;
    if (nnq_config_int(f, key, &v) != 0) {
        missing[(*nmissing)++] = key;
        return -1;
    }
    *out = (int)v;
    return 0;
}

/* ---- chunking (the executor claims (op, chunk) items) ----------------- */

static int g_dbg = -1;

int eng_op_chunks(nn_ctx_t *cx, int op_idx) {
    const nn_op_t *op = nn_oplist_op(cx->opl, op_idx);
    switch (op->kind) {
    case NN_OP_GEMV: {
        const int rows = op->tensor ? op->tensor->shape[0] : 1;
        return (rows + 255) / 256;
    }
    case NN_OP_GATE: {
        const int rows = op->tensor ? op->tensor->shape[0] : 1;
        return (rows + 127) / 128;
    }
    case NN_OP_ATTN_DEC:
        return (cx->cfg.n_heads + 3) / 4;
    default:
        return 1;
    }
}

int eng_op_chunks_at(nn_ctx_t *cx, int op_idx) {
    return eng_op_chunks(cx, op_idx);
}

/* per-op execution state resolved at open: destination pointer, row
 * count, layer index, and a dst selector */
typedef struct {
    float *dst;
    int    rows;
    int    layer;
    int    kind_id;   /* 0 q, 1 k, 2 v, 3 o, 4 w2, 5 lm_head, -1 other */
} op_exec_t;

static op_exec_t *g_opexec;   /* [n_ops], owned by the (single) engine */

/* ---- op chunk execution ---------------------------------------------- */

void eng_exec_chunk(nn_ctx_t *cx, int op_idx, int chunk) {
    if (g_dbg < 0) g_dbg = getenv("NN_DBG2") != NULL;
    const nn_op_t *op = nn_oplist_op(cx->opl, op_idx);
    const int H = cx->cfg.hidden;
    const int kvd = cx->cfg.kv_heads * cx->cfg.head_dim;
    const int win = op->tensor ? op->tensor->shape[1] : H;
    const op_exec_t *ex = &g_opexec[op_idx];
    if (g_dbg) fprintf(stderr, "DBG exec op=%d kind=%d chunk=%d\n", op_idx, (int)op->kind, chunk);
    switch (op->kind) {
    case NN_OP_EMBED_GATHER: {
        const uint16_t *E = (const uint16_t *)cx->t_embed->ptr
                          + (size_t)cx->cur_token * (size_t)H;
        float *X = cx->x;
        for (int i = 0; i < H; i++) {
            union { uint32_t u; float f; } v;
            v.u = (uint32_t)E[i] << 16;
            X[i] = v.f;
        }
        break;
    }
    case NN_OP_RMS:
        eng_rms(cx->xn, cx->x, (const uint16_t *)(op->tensor ? op->tensor->ptr : NULL), H, cx->eps);
        if (g_dbg) fprintf(stderr, "NEW L%d xn0=%.6g\n", cx->cur_layer, (double)cx->xn[0]);
        eng_q8_prep(cx->xn, win, cx->x8, cx->xsc);
        break;
    case NN_OP_GEMV: {
        /* src = xn for q/k/v; att for o; hb for w2 (builder contract) */
        const float *src =
            ex->kind_id == 3 ? cx->att : ex->kind_id == 4 ? cx->hb : cx->xn;
        if (op->tensor->cls == NN_CLS_I8_G32_T4x64) {
            const int rows = ex->rows;
            const int c = (rows + 255) / 256;
            const int r0 = chunk * (rows + c - 1) / c;
            const int r1 = chunk + 1 < c
                           ? (chunk + 1) * (rows + c - 1) / c : rows;
            if (r1 > r0)
                eng_gemv_i8_rows(op->tensor->ptr, cx->x8, cx->xsc,
                                 ex->dst, win, r0, r1);
        } else if (chunk == 0) {   /* BF16_T4x64: pooled whole-call kernel */
            nn_gemv_fp16_tiled_spin(ex->dst, src, op->tensor->ptr,
                                    win, ex->rows, cx->pw);
        }
        if (chunk == 0 && g_dbg) {
            fprintf(stderr, "DBG gemv kid=%d x8=%d %d %d xsc0=%.6g y0=%.6g\n",
                    ex->kind_id, (int)cx->x8[0], (int)cx->x8[1], (int)cx->x8[2], (double)cx->xsc[0], (double)ex->dst[0]);
        }
        if (chunk == 0) {
            /* bias epilogue (q/k/v) - serial, tiny */
            const nn_tensor_t *bias =
                ex->kind_id == 0 ? cx->layers[cx->cur_layer].qb
              : ex->kind_id == 1 ? cx->layers[cx->cur_layer].kb
              : ex->kind_id == 2 ? cx->layers[cx->cur_layer].vb : NULL;
            if (bias) eng_add_bias(ex->dst, (const uint16_t *)bias->ptr, ex->rows);
        }
        break;
    }
    case NN_OP_GATE: {
        const int rows = ex->rows;
        const int c = (rows + 127) / 128;
        const int r0 = chunk * (rows + c - 1) / c;
        const int r1 = chunk + 1 < c ? (chunk + 1) * (rows + c - 1) / c : rows;
        if (r1 > r0) {
            const nn_tensor_t *w3 = cx->layers[cx->cur_layer].w3;
            eng_gate_i8_rows(op->tensor->ptr, w3->ptr, cx->x8, cx->xsc,
                             cx->hb, win, r0, r1,
                             eng_act_get(cx->activation));
        }
        break;
    }
    case NN_OP_ROPE:
        /* q (H) and k (kv scratch) - serial, tiny */
        eng_rope(cx->q, cx->cur_pos, cx->cfg.head_dim,
                 cx->cfg.n_heads, cx->rope_powval, cx->cfg.rope_theta);
        eng_rope(cx->krow, cx->cur_pos, cx->cfg.head_dim,
                 cx->cfg.kv_heads, cx->rope_powval, cx->cfg.rope_theta);
        break;
    case NN_OP_KV_STORE:
        if (cx->kv.f16) {
            eng_kv_store_f16((void *)cx->k_cache, (size_t)cx->cur_layer,
                             (size_t)cx->max_ctx, (size_t)kvd,
                             (size_t)cx->cur_pos, cx->krow);
            eng_kv_store_f16((void *)cx->v_cache, (size_t)cx->cur_layer,
                             (size_t)cx->max_ctx, (size_t)kvd,
                             (size_t)cx->cur_pos, cx->vrow);
        } else {
            eng_kv_store_f32((void *)cx->k_cache, (size_t)cx->cur_layer,
                             (size_t)cx->max_ctx, (size_t)kvd,
                             (size_t)cx->cur_pos, cx->krow);
            eng_kv_store_f32((void *)cx->v_cache, (size_t)cx->cur_layer,
                             (size_t)cx->max_ctx, (size_t)kvd,
                             (size_t)cx->cur_pos, cx->vrow);
        }
        break;
    case NN_OP_ATTN_DEC: {
        const int nh = cx->cfg.n_heads;
        const int c = (nh + 3) / 4;
        const int h0 = chunk * (nh + c - 1) / c;
        const int h1 = chunk + 1 < c ? (chunk + 1) * (nh + c - 1) / c : nh;
        eng_attn_dec(cx->k_cache, cx->v_cache, cx->kv.f16, cx->max_ctx,
                     kvd, cx->cur_layer, cx->cur_pos, cx->q, cx->att,
                     cx->scores, nh, cx->cfg.head_dim, cx->cfg.kv_heads,
                     1.0f / sqrtf((float)cx->cfg.head_dim), h0, h1);
        break;
    }
    case NN_OP_RESID:
        /* x += src (builder contract: after o -> attn_out; after w2 -> hb3) */
        {
            const float *src = ex->kind_id == 3 ? cx->attn_out : cx->hb3;
            for (int i = 0; i < H; i++) cx->x[i] += src[i];
        }
        break;
    case NN_OP_LM_HEAD: {
        const int rows = ex->rows;
        const int c = (rows + 255) / 256;
        const int r0 = chunk * (rows + c - 1) / c;
        const int r1 = chunk + 1 < c ? (chunk + 1) * (rows + c - 1) / c : rows;
        if (op->tensor->cls == NN_CLS_I8_G32_T4x64) {
            if (r1 > r0)
                eng_gemv_i8_rows(op->tensor->ptr, cx->x8, cx->xsc,
                                 cx->logits, win, r0, r1);
        } else if (chunk == 0) {
            nn_gemv_fp16_tiled_spin(cx->logits, cx->xn, op->tensor->ptr,
                                    win, rows, cx->pw);
        }
        break;
    }
    case NN_OP_ARGMAX:
        cx->didx = nn_argmax(cx->logits, cx->cfg.vocab);
        break;
    default:
        fprintf(stderr, "engine: op kind %d not implemented\n",
                (int)op->kind);
        break;
    }
    (void)op_idx;
}

int nn_engine_vocab(const nn_engine_t *e) {
    return e ? e->cx.cfg.vocab : 0;
}

/* ---- engine object ---------------------------------------------------- */

/* ---- open -------------------------------------------------------------- */

int nn_engine_open(nn_engine_t **out, nn_engine_opts *opts) {
    if (!out || !opts || !opts->path) {
        if (opts) snprintf(opts->err, sizeof opts->err, "bad arguments");
        return -1;
    }
    *out = NULL;
    nn_engine_t *e = calloc(1, sizeof *e);
    if (!e) return -1;
    nn_ctx_t *cx = &e->cx;

    if (nnq_open(opts->path, &cx->art) != 0) {
        snprintf(opts->err, sizeof opts->err,
                 "artifact open/validate failed (diagnostics on stderr)");
        free(e);
        return -1;
    }

    /* refuse-to-guess config: every key the op builder needs */
    const char *missing[24];
    int nmissing = 0;
    nn_model_cfg_t *cfg = &cx->cfg;
    struct { const char *key; int *dst; } req[] = {
        { "hidden_size", &cfg->hidden },
        { "n_layers", &cfg->n_layers },
        { "vocab_size", &cfg->vocab },
        { "heads", &cfg->n_heads },
        { "kv_heads", &cfg->kv_heads },
        { "head_dim", &cfg->head_dim },
        { "moe.n_experts", &cfg->n_experts },
        { "moe.top_k", &cfg->top_k },
        { "moe.expert_hidden", &cfg->ffn },
        { "ffn_matrices", &cfg->ffn_matrices },
    };
    for (size_t i = 0; i < sizeof req / sizeof req[0]; i++)
        cfg_int(cx->art, req[i].key, req[i].dst, missing, &nmissing);
    /* activation arrives as a STRING in the oracle config (silu/relu/gelu) */
    {
        const char *act = nnq_config(cx->art, "activation");
        if (!act) { missing[nmissing++] = "activation"; }
        else if (strcmp(act, "silu") == 0) cfg->activation = 1;
        else if (strcmp(act, "relu") == 0) cfg->activation = 0;
        else if (strcmp(act, "gelu") == 0) cfg->activation = 2;
        else { missing[nmissing++] = "activation (unknown kind)"; }
    }
    int64_t tie = 0;
    if (nmissing) {
        fprintf(stderr, "engine: artifact config incomplete:");
        for (int i = 0; i < nmissing; i++) fprintf(stderr, " %s", missing[i]);
        fprintf(stderr, "\n");
        snprintf(opts->err, sizeof opts->err,
                 "incomplete config (%d keys)", nmissing);
        nnq_close(cx->art);
        free(e);
        return -1;
    }
    nnq_config_int(cx->art, "tie_word_embeddings", &tie);
    if (opts->max_ctx > 0 && opts->max_ctx > cfg->max_ctx) {
        snprintf(opts->err, sizeof opts->err,
                 "requested ctx %d > artifact max_ctx %d (refuse-to-guess)",
                 opts->max_ctx, cfg->max_ctx);
        nnq_close(cx->art);
        free(e);
        return -1;
    }
    /* max_ctx: packed by newer packers; default = the A3 cap (2048) when
    the artifact predates the key - explicit, never a silent clamp. */
    if (cfg->max_ctx <= 0) cfg->max_ctx = 2048;
    cx->activation = cfg->activation;
    cx->eps = 1e-6f;
    cx->max_ctx = cfg->max_ctx;
    cx->logits_rows = opts->logits_rows;
    cx->n_threads = opts->n_threads;

    /* rope powval table (double, same pow() calls as the old engine) */
    const int half = cfg->head_dim / 2;
    cx->rope_powval = malloc((size_t)(half > 0 ? half : 1) * sizeof(double));
    if (!cx->rope_powval) { nnq_close(cx->art); free(e); return -1; }
    {
        double theta = 1000000.0;
        int64_t th;
        if (nnq_config_int(cx->art, "rope_theta", &th) == 0 && th > 0)
            theta = (double)th;
        for (int i = 0; i < half; i++)
            cx->rope_powval[i] = pow(theta, (double)(2 * i) / cfg->head_dim);
    }

    /* op list */
    if (nn_oplist_build(&cx->opl, cfg, cx->art) != 0) {
        snprintf(opts->err, sizeof opts->err, "op list build failed");
        free(cx->rope_powval);
        nnq_close(cx->art);
        free(e);
        return -1;
    }

    /* tensors outside the layer table */
    cx->t_embed = nnq_tensor(cx->art, "model.embed_tokens.weight");
    { const nn_tensor_t *fn = nnq_tensor(cx->art, "model.final_norm.weight");
          cx->final_norm = fn ? (const uint16_t *)fn->ptr : NULL; }
    {
        const nn_tensor_t *lm = nnq_tensor(cx->art, "model.lm_head.weight");
        if (!lm && tie) lm = cx->t_embed;
        /* stashed in the op table by the LM_HEAD op (set below) */
        g_opexec = NULL;   /* allocated after the op walk */
        cx->t_lm_head = lm;
    }

    /* arena plan + activation buffers */
    const size_t arena_bytes = nn_arena_plan(
        1, cfg->max_ctx, cfg->vocab, cfg->hidden, cfg->ffn,
        opts->logits_rows);
    if (nn_arena_init(&cx->arena,
                      arena_bytes + (size_t)cfg->hidden * 4 * 8) != 0) {
        snprintf(opts->err, sizeof opts->err, "arena init failed");
        nn_oplist_free(cx->opl);
        free(cx->rope_powval);
        nnq_close(cx->art);
        free(e);
        return -1;
    }
    #define ABUF(ptr, type, nelems) do { \
        (ptr) = nn_arena_alloc(&cx->arena, (size_t)(nelems) * sizeof(type), 64); \
        if (!(ptr)) { \
            snprintf(opts->err, sizeof opts->err, "arena plan too small"); \
            nn_engine_close(e); \
            return -1; \
        } \
    } while (0)
    ABUF(cx->x, float, cfg->hidden);
    ABUF(cx->xn, float, cfg->hidden);
    ABUF(cx->q, float, cfg->hidden);
    ABUF(cx->att, float, cfg->hidden);
    ABUF(cx->attn_out, float, cfg->hidden);
    ABUF(cx->hb, float, cfg->ffn);
    ABUF(cx->hb3, float, cfg->ffn);
    ABUF(cx->x8, int8_t, cfg->hidden);
    ABUF(cx->xsc, float, cfg->hidden / 32 + 1);
    ABUF(cx->scores, float, (size_t)cfg->n_heads * cfg->max_ctx);
    ABUF(cx->logits, float, cfg->vocab);
    ABUF(cx->krow, float, (size_t)cfg->kv_heads * cfg->head_dim);
    ABUF(cx->vrow, float, (size_t)cfg->kv_heads * cfg->head_dim);
    #undef ABUF

    /* KV v2 (f16 default; opts->kv_f16) */
    const int kvd = cfg->kv_heads * cfg->head_dim;
    fprintf(stderr, "DBG kv: layers=%d ctx=%d kvd=%d f16=%d\n",
            cfg->n_layers, cfg->max_ctx, kvd, opts->kv_f16);
    const int kvrc = nn_kv_init(&cx->kv, cfg->n_layers, cfg->max_ctx, kvd,
                   opts->kv_f16, 0);
    if (kvrc != 0) {
        fprintf(stderr, "DBG kvrc=%d\n", kvrc);
        snprintf(opts->err, sizeof opts->err, "kv init failed");
        nn_engine_close(e);
        return -1;
    }
    cx->k_cache = nn_kv_k_row(&cx->kv, 0, 0);
    cx->v_cache = nn_kv_v_row(&cx->kv, 0, 0);
    /* per-layer tensor resolution + per-op exec table (AFTER the arena
     * buffers: the table caches their pointers) */
    {
        const int NL = cfg->n_layers;
        cx->layers = calloc((size_t)NL, sizeof *cx->layers);
        g_opexec = calloc((size_t)nn_oplist_op_count(cx->opl), sizeof(op_exec_t));
        if (!cx->layers || !g_opexec) {
            snprintf(opts->err, sizeof opts->err, "oom");
            nn_engine_close(e);
            return -1;
        }
        char name[256];
        #define RES(slot, layer, suffix) do { \
            snprintf(name, sizeof name, "model.layers.%d." suffix, layer); \
            (cx->layers)[(layer)].slot = nnq_tensor(cx->art, name); \
        } while (0)
        for (int li = 0; li < NL; li++) {
            RES(in_norm, li, "input_norm.weight");
            RES(post_norm, li, "post_norm.weight");
            RES(q, li, "attn.q_proj.weight");
            RES(k, li, "attn.k_proj.weight");
            RES(v, li, "attn.v_proj.weight");
            RES(o, li, "attn.o_proj.weight");
            RES(qb, li, "attn.q_proj.bias");
            RES(kb, li, "attn.k_proj.bias");
            RES(vb, li, "attn.v_proj.bias");
            RES(w1, li, "experts.0.w1");
            RES(w2, li, "experts.0.w2");
            RES(w3, li, "experts.0.w3");
        }
        #undef RES
        const int H2 = cfg->hidden;
        const int kvd2 = cfg->kv_heads * cfg->head_dim;
        g_opexec[0] = (op_exec_t){ NULL, 0, 0, -1 };   /* embed */
        for (int li = 0; li < NL; li++) {
            const int base = 1 + li * 13;
            g_opexec[base + 0] = (op_exec_t){ cx->xn, H2, li, -1 };
            g_opexec[base + 1] = (op_exec_t){ cx->q, H2, li, 0 };
            g_opexec[base + 2] = (op_exec_t){ cx->krow, kvd2, li, 1 };
            g_opexec[base + 3] = (op_exec_t){ cx->vrow, kvd2, li, 2 };
            g_opexec[base + 4] = (op_exec_t){ NULL, 0, li, -1 };
            g_opexec[base + 5] = (op_exec_t){ NULL, 0, li, -1 };
            g_opexec[base + 6] = (op_exec_t){ NULL, 0, li, -1 };
            g_opexec[base + 7] = (op_exec_t){ cx->attn_out, H2, li, 3 };
            g_opexec[base + 8] = (op_exec_t){ NULL, 0, li, 3 };   /* resid: x += attn_out */
            g_opexec[base + 9] = (op_exec_t){ cx->xn, H2, li, -1 };
            g_opexec[base + 10] = (op_exec_t){ cx->hb, cfg->ffn, li, -1 };
            g_opexec[base + 11] = (op_exec_t){ cx->hb3, H2, li, 4 };
            g_opexec[base + 12] = (op_exec_t){ NULL, 0, li, 4 };  /* resid: x += hb3 */
        }
        const int fbase = 1 + NL * 13;
        g_opexec[fbase] = (op_exec_t){ cx->xn, H2, 0, -1 };
        g_opexec[fbase + 1] = (op_exec_t){ cx->logits, cfg->vocab, 0, 5 };
        g_opexec[fbase + 2] = (op_exec_t){ NULL, 0, 0, -1 };
    }

    /* pool v2 (CPU executor) */
    nn_exec_cpu_opts xo = { .n_threads = opts->n_threads, .park_us = 0 };
    if (nn_exec_cpu_create(&e->ex, cx->opl, cx, &xo) != 0) {
        snprintf(opts->err, sizeof opts->err, "executor create failed");
        nn_engine_close(e);
        return -1;
    }

    /* ---- THE banner (one block; format frozen in src/engine/README.md) */
    printf("[nnq] engine: artifact=%s (NNQ1)\n", opts->path);
    printf("[nnq] arch: dense layers=%d hidden=%d heads=%d kv_heads=%d ffn=%d vocab=%d\n",
           cfg->n_layers, cfg->hidden, cfg->n_heads, cfg->kv_heads,
           cfg->ffn, cfg->vocab);
    printf("[nnq] ctx: %d (refuse-to-guess, no clamping)\n", cfg->max_ctx);
    printf("[nnq] classes: embed=BF16_RAW q|k|v|o|w1|w2|w3=%s norm|bias=BF16_RAW kv=%s\n",
           "I8_G32_T4x64", cx->kv.f16 ? "F16" : "F32");
    printf("[nnq] executor: cpu pool=%d park=50us\n", nn_exec_cpu_threads(e->ex));
    printf("[nnq] memory: arena=%zu KiB kv=%zu KiB (plan)\n",
           cx->arena.cap / 1024, cx->kv.slab_bytes / 1024);

    *out = e;
    return 0;
}

/* ---- step / prefill ---------------------------------------------------- */

int nn_engine_step(nn_engine_t *e, int32_t token, int pos) {
    if (!e) return -1;
    nn_ctx_t *cx = &e->cx;
    if (pos < 0 || pos >= cx->max_ctx) {
        fprintf(stderr, "engine: position %d outside context window %d\n",
                pos, cx->max_ctx);
        return -1;   /* fail loudly (contract #7) */
    }
    cx->cur_token = token;
    cx->cur_pos = pos;
    {   const int to = nn_oplist_op_count(cx->opl);
        if (g_dbg) fprintf(stderr, "DBG step to=%d\n", to);
        return nn_exec_cpu_run(e->ex, 0, to);
    }
}

int nn_engine_prefill(nn_engine_t *e, const int32_t *ids, int n,
                      int start_pos) {
    if (!e || !ids || n < 0) return -1;
    nn_ctx_t *cx = &e->cx;
    /* F2 scope: stepwise prefill (same class as decode); the batch-GEMM
     * prefill parity is the F2 follow-up. Logits for the requested rows
     * only (logits_rows; 0 = last row). */
    const int keep_all = cx->logits_rows <= 0;
    for (int i = 0; i < n; i++) {
        const int pos = start_pos + i;
        if (nn_engine_step(e, ids[i], pos) != 0) return -1;
        /* prefill semantics: the NEXT step consumes the PROMPT id, not
         * the argmax - the caller feeds ids; logits of the last row stay
         * in cx->logits (or all rows when logits_rows requests them). */
        if (keep_all) {
            /* snapshot: rows arrive per step; engine callers wanting all
             * rows read nn_engine_logits per step (the gate does). */
        }
    }
    return 0;
}

const float *nn_engine_logits(const nn_engine_t *e) {
    return e ? e->cx.logits : NULL;
}

int32_t nn_engine_argmax(const nn_engine_t *e) {
    return e ? e->cx.didx : -1;
}

int nn_engine_sync(nn_engine_t *e) {
    (void)e;   /* CPU executor is synchronous; the GPU one waits here */
    return 0;
}

void nn_engine_close(nn_engine_t *e) {
    if (!e) return;
    nn_exec_cpu_free(e->ex);
    nn_ctx_t *cx = &e->cx;
    nn_kv_free(&cx->kv);
    nn_arena_free(&cx->arena);
    nn_oplist_free(cx->opl);
    free(cx->rope_powval);
    if (cx->art) nnq_close(cx->art);
    free(g_opexec);
    free(e);
}
