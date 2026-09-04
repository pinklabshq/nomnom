/* engine_stub.c - Phase F2 residue: the pieces of src/engine/ that do
 * not have real implementations yet.
 *
 * Real as of F2: class table (frozen geometry), kernel registry,
 * nn_arena_plan arithmetic. Implemented elsewhere (linked separately):
 * nnq.c (artifact), pack.c (packer), ops.c (op list), kernels.c (CPU
 * kernels), exec_cpu.c (scheduler), engine.c (top level), arena.c, kv.c.
 * Still stubbed (F3): the GPU executor - bodies refuse loudly and
 * return -1 (plan SS3 F0). Platform kernels land behind the same
 * refuse-loudly pattern (M6).
 */
#include <stdio.h>

#include "engine.h"
#include "ops.h"
#include "kernels.h"
#include "exec_gpu.h"

/* ---- class table (the frozen geometry; plan SS5) --------------------- */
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
    const int64_t row_blocks = (out + info->tile_rows - 1) / info->tile_rows;
    const int64_t k_blocks = (in + info->tile_k - 1) / info->tile_k;
    return (size_t)(row_blocks * k_blocks) * info->tile_bytes;
}

/* ---- kernel registry (real; filled by backends in F2/C1/C2) ---------- */
static nn_kernels_t g_registry[NN_CLS_COUNT][NN_BE_COUNT];

const nn_kernels_t *nn_kernels_get(nn_cls_t cls, nn_be_t be) {
    if ((int)cls < 0 || cls >= NN_CLS_COUNT || (int)be < 0 || be >= NN_BE_COUNT)
        return NULL;
    return &g_registry[cls][be];
}

int nn_kernels_register(nn_cls_t cls, nn_be_t be, const nn_kernels_t *k) {
    if ((int)cls < 0 || cls >= NN_CLS_COUNT || (int)be < 0 || be >= NN_BE_COUNT || !k)
        return -1;
    g_registry[cls][be] = *k;
    return 0;
}

/* ---- exec_gpu (F3: exec_gpu.m) ---------------------------------------- */
#define NN_GPU_STUB(fn) do { \
    fprintf(stderr, "engine: %s not implemented (F3 GPU executor)\n", fn); \
    return -1; \
} while (0)

int nn_exec_gpu_create(nn_exec_gpu_t **out, const nn_oplist_t *l,
                       nn_ctx_t *cx, const nn_exec_gpu_opts *opts)
{ (void)out; (void)l; (void)cx; (void)opts; NN_GPU_STUB("nn_exec_gpu_create"); }

int nn_exec_gpu_encode(nn_exec_gpu_t *e, int from_op, int to_op)
{ (void)e; (void)from_op; (void)to_op; NN_GPU_STUB("nn_exec_gpu_encode"); }

int nn_exec_gpu_commit(nn_exec_gpu_t *e)
{ (void)e; NN_GPU_STUB("nn_exec_gpu_commit"); }

int nn_exec_gpu_wait(nn_exec_gpu_t *e)
{ (void)e; NN_GPU_STUB("nn_exec_gpu_wait"); }

void nn_exec_gpu_free(nn_exec_gpu_t *e) { (void)e; }
