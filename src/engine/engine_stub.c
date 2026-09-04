/* engine_stub — Phase F0 interface freeze.
 *
 * Compiling bodies for the src/engine/ interfaces: every unimplemented
 * function prints a one-line loud refusal to stderr and returns -1
 * (plan §3 F0: "compiling, unimplemented bodies return -1"). The class
 * table and the kernel registry below are REAL data — they are the
 * frozen design F1/C1/C2 fill in.
 *
 * Contract: -std=c99, warning-clean on Linux too (AGENTS.md §8.5);
 * platform kernels land behind stubs that refuse loudly (M6 pattern).
 */
#include <stdio.h>
#include <string.h>

#include "engine.h"
#include "nnq.h"
#include "ops.h"
#include "kernels.h"
#include "arena.h"
#include "kv.h"
#include "exec_cpu.h"
#include "exec_gpu.h"

#define NN_STUB(fn) do { \
    fprintf(stderr, "engine: %s not implemented (F0 interface freeze)\n", fn); \
    return -1; \
} while (0)

/* ---- class table (the frozen geometry; plan §5) --------------------- */
const nn_cls_info_t nn_cls_table[NN_CLS_COUNT] = {
    /* name             B/w   rows k   tile_B  group in% out% */
    { "BF16_RAW",       2.0,  0,  0,  0,      0,    0,  0   },
    { "BF16_T4x64",     2.0,  4,  64, 512,    0,    64, 4   },
    { "I8_G32_T4x64",   1.125, 4, 32, 144,    32,   32, 4   },
    { "Q4A_G64_T4x64",  0.5625, 4, 64, 144,   64,   64, 4   },
    { "F16_RAW",        2.0,  0,  0,  0,      0,    0,  0   },
};

size_t nn_cls_payload_bytes(const nn_cls_info_t *info, int64_t out, int64_t in)
{
    if (!info || out <= 0 || in <= 0) return 0;
    if (info->tile_rows == 0 || info->tile_k == 0)   /* raw row-major */
        return (size_t)out * (size_t)in * 2u;        /* bf16/f16      */
    int64_t row_blocks = (out + info->tile_rows - 1) / info->tile_rows;
    int64_t k_blocks   = (in + info->tile_k - 1) / info->tile_k;
    return (size_t)(row_blocks * k_blocks) * info->tile_bytes;
}

/* ---- kernel registry (real; filled by backends in F2/C1/C2) -------- */
static nn_kernels_t g_registry[NN_CLS_COUNT][NN_BE_COUNT];

const nn_kernels_t *nn_kernels_get(nn_cls_t cls, nn_be_t be)
{
    if ((int)cls < 0 || cls >= NN_CLS_COUNT || (int)be < 0 || be >= NN_BE_COUNT)
        return NULL;
    return &g_registry[cls][be];
}

int nn_kernels_register(nn_cls_t cls, nn_be_t be, const nn_kernels_t *k)
{
    if ((int)cls < 0 || cls >= NN_CLS_COUNT || (int)be < 0 || be >= NN_BE_COUNT || !k)
        return -1;
    g_registry[cls][be] = *k;
    return 0;
}

/* ---- nnq artifact (implemented in F1: nnq.c) ----------------------- */
int   nnq_open(const char *path, nnq_file_t **out)
{ (void)path; (void)out; NN_STUB("nnq_open"); }

const char *nnq_config(const nnq_file_t *f, const char *key)
{ (void)f; (void)key; return NULL; }

const nn_tensor_t *nnq_tensor(const nnq_file_t *f, const char *name)
{ (void)f; (void)name; return NULL; }

int   nnq_tensor_count(const nnq_file_t *f) { (void)f; return 0; }

const nn_tensor_t *nnq_tensor_at(const nnq_file_t *f, int idx)
{ (void)f; (void)idx; return NULL; }

int   nnq_verify(nnq_file_t *f) { (void)f; NN_STUB("nnq_verify"); }

int   nnq_madvise(nnq_file_t *f, int policy)
{ (void)f; (void)policy; NN_STUB("nnq_madvise"); }

void  nnq_close(nnq_file_t *f) { (void)f; }

int   nnq_write_begin(nnq_writer_t **out, const nnq_write_opts *opts)
{ (void)out; (void)opts; NN_STUB("nnq_write_begin"); }

int   nnq_write_tensor(nnq_writer_t *w, const nn_tensor_t *t)
{ (void)w; (void)t; NN_STUB("nnq_write_tensor"); }

int   nnq_write_end(nnq_writer_t *w) { (void)w; NN_STUB("nnq_write_end"); }

/* ---- op list (implemented in F2: ops.c) ---------------------------- */
int   nn_oplist_build(nn_oplist_t **out, const nn_model_cfg_t *cfg,
                      const nnq_file_t *artifact)
{ (void)out; (void)cfg; (void)artifact; NN_STUB("nn_oplist_build"); }

int   nn_oplist_op_count(const nn_oplist_t *l) { (void)l; return 0; }

const nn_op_t *nn_oplist_op(const nn_oplist_t *l, int idx)
{ (void)l; (void)idx; return NULL; }

int   nn_oplist_buf_count(const nn_oplist_t *l) { (void)l; return 0; }

const nn_buf_t *nn_oplist_buf(const nn_oplist_t *l, int idx)
{ (void)l; (void)idx; return NULL; }

void  nn_oplist_free(nn_oplist_t *l) { (void)l; }

/* ---- arena (init/alloc implemented in F2: arena.c) ----------------- */
/* The PLAN is frozen design, not a stub: deterministic bytes for
 * (T_max, ctx, vocab, hidden, ffn, logits_rows). Heads are folded into
 * an 8x safety factor on the score term until F2 carries n_heads in
 * the config; the load banner prints the config-exact plan. */
size_t nn_arena_plan(int T_max, int ctx, int vocab,
                     int hidden, int ffn, int logits_rows)
{
    if (T_max <= 0 || ctx <= 0 || vocab <= 0 || hidden <= 0 || ffn <= 0)
        return 0;
    size_t act  = (size_t)T_max * (size_t)hidden * 4u * 4u; /* x,xn,q,att */
    size_t fscr = (size_t)T_max * (size_t)ffn * 3u * 4u;    /* hb1,hb2,hb3 */
    size_t sc   = (size_t)T_max * (size_t)ctx * 4u * 8u;    /* scores x8  */
    size_t rows = logits_rows > 0 ? (size_t)logits_rows : 1u;
    size_t lg   = rows * (size_t)vocab * 4u;                /* logits     */
    return act + fscr + sc + lg;
}

int   nn_arena_init(nn_arena_t *a, size_t bytes)
{ (void)a; (void)bytes; NN_STUB("nn_arena_init"); }

void *nn_arena_alloc(nn_arena_t *a, size_t bytes, size_t align)
{ (void)a; (void)bytes; (void)align; return NULL; }

void  nn_arena_reset(nn_arena_t *a) { (void)a; }
void  nn_arena_free(nn_arena_t *a) { (void)a; }

/* ---- KV cache v2 (implemented in F2: kv.c) ------------------------- */
int   nn_kv_init(nn_kv_t *kv, int n_layers, int max_ctx, int kvd,
                 int use_f16, int page)
{ (void)kv; (void)n_layers; (void)max_ctx; (void)kvd; (void)use_f16;
  (void)page; NN_STUB("nn_kv_init"); }

void  nn_kv_store(nn_kv_t *kv, int layer, int pos,
                  const void *k_row, const void *v_row)
{ (void)kv; (void)layer; (void)pos; (void)k_row; (void)v_row; }

void *nn_kv_k_row(nn_kv_t *kv, int layer, int pos)
{ (void)kv; (void)layer; (void)pos; return NULL; }

void *nn_kv_v_row(nn_kv_t *kv, int layer, int pos)
{ (void)kv; (void)layer; (void)pos; return NULL; }

void  nn_kv_trim(nn_kv_t *kv, int new_pos) { (void)kv; (void)new_pos; }
void  nn_kv_free(nn_kv_t *kv) { (void)kv; }

/* ---- executors (F2: exec_cpu.c / F3: exec_gpu.m) -------------------- */
int   nn_exec_cpu_create(nn_exec_cpu_t **out, const nn_oplist_t *l,
                         nn_ctx_t *cx, const nn_exec_cpu_opts *opts)
{ (void)out; (void)l; (void)cx; (void)opts; NN_STUB("nn_exec_cpu_create"); }

int   nn_exec_cpu_run(nn_exec_cpu_t *e, int from_op, int to_op)
{ (void)e; (void)from_op; (void)to_op; NN_STUB("nn_exec_cpu_run"); }

int   nn_exec_cpu_barrier_count(nn_exec_cpu_t *e) { (void)e; return 0; }
void  nn_exec_cpu_free(nn_exec_cpu_t *e) { (void)e; }

int   nn_exec_gpu_create(nn_exec_gpu_t **out, const nn_oplist_t *l,
                         nn_ctx_t *cx, const nn_exec_gpu_opts *opts)
{ (void)out; (void)l; (void)cx; (void)opts; NN_STUB("nn_exec_gpu_create"); }

int   nn_exec_gpu_encode(nn_exec_gpu_t *e, int from_op, int to_op)
{ (void)e; (void)from_op; (void)to_op; NN_STUB("nn_exec_gpu_encode"); }

int   nn_exec_gpu_commit(nn_exec_gpu_t *e)
{ (void)e; NN_STUB("nn_exec_gpu_commit"); }

int   nn_exec_gpu_wait(nn_exec_gpu_t *e)
{ (void)e; NN_STUB("nn_exec_gpu_wait"); }

void  nn_exec_gpu_free(nn_exec_gpu_t *e) { (void)e; }

/* ---- engine top level (F2: engine.c) ------------------------------- */
int   nn_engine_open(nn_engine_t **out, nn_engine_opts *opts)
{
    (void)out;
    fprintf(stderr, "engine: nn_engine_open not implemented yet "
            "(F0 interface freeze; refused artifact '%s')\n",
            opts && opts->path ? opts->path : "(null)");
    if (opts) {
        snprintf(opts->err, sizeof opts->err,
                 "engine not implemented (F0 interface freeze)");
    }
    return -1;
}

int   nn_engine_step(nn_engine_t *e, int32_t token, int pos)
{ (void)e; (void)token; (void)pos; NN_STUB("nn_engine_step"); }

int   nn_engine_prefill(nn_engine_t *e, const int32_t *ids, int n,
                        int start_pos)
{ (void)e; (void)ids; (void)n; (void)start_pos; NN_STUB("nn_engine_prefill"); }

const float *nn_engine_logits(const nn_engine_t *e) { (void)e; return NULL; }

int32_t nn_engine_argmax(const nn_engine_t *e) { (void)e; return -1; }

int   nn_engine_sync(nn_engine_t *e) { (void)e; NN_STUB("nn_engine_sync"); }

void  nn_engine_close(nn_engine_t *e) { (void)e; }
