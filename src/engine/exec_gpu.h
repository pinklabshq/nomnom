/* exec_gpu — one-command-buffer executor over an op list (F0 freeze).
 *
 * Generalises nn_metal_seq_* (B2/B4): walks the op list and encodes
 * every op into ONE MTLCommandBuffer
 * (commandBufferWithUnretainedReferences) with ONE
 * computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent;
 * explicit deps drive memoryBarrierWithScope — one barrier per
 * dependency epoch, none between independent ops (q|k|v, w1|w3).
 * Mechanism refs: MLX device.cpp:391-418, needs_commit device.cpp:511;
 * llama ggml-metal-ops.cpp encode loop. Token t+1's CB is committed
 * before token t completes; the host waits only when ids are needed.
 */
#ifndef NN_ENGINE_EXEC_GPU_H
#define NN_ENGINE_EXEC_GPU_H

#include "ops.h"
#include "kernels.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nn_exec_gpu nn_exec_gpu_t;

typedef struct {
    int serial;         /* 1 = serial encoder (correctness baseline,
                           NN_GPU_SERIAL); 0 = concurrent            */
    int sync_every_tok; /* 1 = debug: wait per token (--sync mode)    */
} nn_exec_gpu_opts;

int  nn_exec_gpu_create(nn_exec_gpu_t **out, const nn_oplist_t *l,
                        nn_ctx_t *cx, const nn_exec_gpu_opts *opts);
/* Encode ops [from, to) into the current command buffer. */
int  nn_exec_gpu_encode(nn_exec_gpu_t *e, int from_op, int to_op);
/* Commit; returns before completion (pipelined). */
int  nn_exec_gpu_commit(nn_exec_gpu_t *e);
/* Block until all committed work completes (the only wait). */
int  nn_exec_gpu_wait(nn_exec_gpu_t *e);
void nn_exec_gpu_free(nn_exec_gpu_t *e);

#ifdef __cplusplus
}
#endif
#endif /* NN_ENGINE_EXEC_GPU_H */
