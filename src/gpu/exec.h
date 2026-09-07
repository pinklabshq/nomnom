/* exec - model open, per-slot contexts and the GPU executor: one command
 * buffer per decode token (concurrent encoder, dependency barriers), chunked
 * prefill, greedy two-in-flight pipelining and event-gated sampled decode. */
#ifndef NN_EXEC_H
#define NN_EXEC_H

#include <stddef.h>
#include <stdint.h>
#include "nomnom/nomnom.h"
#include "nnq/nnq.h"
#include "model/arch.h"
#include "tok/tokenizer.h"

/* the CPU side of one pipelined step: logits of the token just produced ->
 * the id to feed next (return < 0 to stop) */
typedef int32_t (*nn_exec_sample_fn)(void *user, float *logits, int64_t vocab);
/* called with every produced id; return nonzero to stop */
typedef int (*nn_exec_emit_fn)(void *user, int32_t id);

int  nn_exec_open(nn_model_t **out, const char *path, const nn_open_opts_t *opts, char *err, size_t errsz);
void nn_exec_close(nn_model_t *m);
const nn_arch_t *nn_exec_arch(const nn_model_t *m);
nn_tok_t *nn_exec_tok(nn_model_t *m);
double nn_exec_load_ms(const nn_model_t *m);
int  nn_exec_cpu_argmax(const nn_model_t *m);
int  nn_exec_prefill_is_gemm(const nn_model_t *m);

nn_ctx_t *nn_exec_ctx_new(nn_model_t *m, int slot, char *err, size_t errsz);
void nn_exec_ctx_free(nn_ctx_t *c);
int64_t nn_exec_pos(const nn_ctx_t *c);
int  nn_exec_trim(nn_ctx_t *c, int64_t n, char *err, size_t errsz);
void nn_exec_reset(nn_ctx_t *c);

/* prefill; on return logits of the last row (or all rows) are readable and
 * the greedy id of the last row is in ring slot 0 */
int  nn_exec_prefill(nn_ctx_t *c, const int32_t *ids, size_t n, int want_rows, char *err, size_t errsz);
int  nn_exec_decode_step(nn_ctx_t *c, int32_t id, char *err, size_t errsz);
const float *nn_exec_logits(nn_ctx_t *c);
const float *nn_exec_logits_row(nn_ctx_t *c, size_t row);
int32_t nn_exec_ring_id(nn_ctx_t *c, int slot);

/* pipelined generation after nn_exec_prefill: sample == NULL means GPU
 * argmax with two command buffers in flight; otherwise event-gated */
int  nn_exec_generate(nn_ctx_t *c, int32_t max_tokens, nn_exec_sample_fn sample,
                      nn_exec_emit_fn emit, void *user, char *err, size_t errsz);

const nn_stats_t *nn_exec_stats(nn_ctx_t *c);

/* per-kernel-type GPU µs accumulated over the tokens run so far; the caller
 * owns the array (NN_KERNEL_COUNT entries). Only meaningful after generate. */
enum {
    NN_K_EMBED, NN_K_GEMV_QKV, NN_K_ATTN_DEC, NN_K_ATTN_MERGE, NN_K_GEMV_O,
    NN_K_RMS_1, NN_K_GEMV_GATEUP, NN_K_GEMV_DOWN, NN_K_RMS_2,
    NN_K_LM_HEAD, NN_K_ARGMAX, NN_KERNEL_COUNT
};
const char *nn_kernel_name(int k);
void nn_exec_kernel_timeline(nn_ctx_t *c, double *out_us, int64_t *tokens);

#endif /* NN_EXEC_H */
