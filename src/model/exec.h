/* exec - the Inkling-2-Mini executor behind include/nomnom/nomnom.h: weights resident on the GPU,
 * per-context KV and conv state. Decode runs one command buffer per token (docs/inkling2.md §3.1);
 * prompts run in chunks of tokens through the batched prefill kernels (§3.6), one command buffer
 * per chunk, or token by token. Plain C. */
#ifndef NN_EXEC_H
#define NN_EXEC_H

#include <stddef.h>
#include <stdint.h>

#include "model/budget.h"
#include "nomnom/nomnom.h"

typedef struct nn_exec_model nn_exec_model_t;
typedef struct nn_exec_ctx nn_exec_ctx_t;

typedef struct {
    int64_t vocab;   /* logits per token (unpadded vocabulary) */
    int64_t n_embed; /* embedding rows; token ids must be below this */
    int64_t eos;
    int64_t hidden;
    int64_t weights_bytes; /* file bytes wrapped into GPU buffers */
    int precision;         /* NN_PRECISION_OFFICIAL or NN_PRECISION_COMPACT */
    double quant_s;        /* wall time the compact quantization took at open; 0 at official precision */
} nn_exec_info_t;

/* largest prefill chunk in Full mode: embed_gather_T's ids go in through setBytes, which takes at most 4 KB */
#define NN_CHUNK_MAX 512

/* largest prefill chunk in cache mode, where a chunk reads each streamed layer's missing experts once
 * and the ids come from a buffer: 744 MB of scratch against 189 MB at NN_CHUNK_MAX */
#define NN_CHUNK_MAX_CACHED 2048

/* token-by-token prompt command buffers allowed before the encoder waits for the oldest */
#define NN_INFLIGHT 8

/* Plans the checkpoint's memory use before any GPU buffer exists: its byte split, the device's working
 * set, the GPU memory other processes hold, the physical memory, the RAM held and the app memory now,
 * one context of ctx positions and the fixed scratch, through nn_budget_plan. NN_OK, or NN_E_* with err set. */
int nn_exec_model_plan(const char *path,
                       int64_t ctx,
                       const nn_budget_req_t *req,
                       int precision,
                       nn_budget_t *out,
                       char *err,
                       size_t errlen);

/* Opens the checkpoint directory path with ctx positions for each context; max_chunk bounds each
 * weight buffer (0 = the device limit). xcache is the expert-memory budget: 0 keeps every expert
 * resident, nonzero runs cache mode and splits it into whole resident layers and the streamed pool.
 * precision quantizes the compact set at open (NN_PRECISION_COMPACT), which takes seconds. Fails with
 * NN_E_UNSUPPORTED, before mapping any weights, when the weights (without the cached experts and paged embedding), the
 * pool and a context exceed the device's recommended working set (err names the sysctl that raises it). NN_OK, or
 * NN_E_* with err set. */
int nn_exec_model_open(nn_exec_model_t **out,
                       const char *path,
                       int64_t ctx,
                       size_t max_chunk,
                       uint64_t xcache,
                       int precision,
                       char *err,
                       size_t errlen);
void nn_exec_model_close(nn_exec_model_t *m);
const nn_exec_info_t *nn_exec_model_info(const nn_exec_model_t *m);
/* largest prefill chunk nn_exec_prefill takes: NN_CHUNK_MAX, or NN_CHUNK_MAX_CACHED when any expert
 * layer streams through the cache */
int nn_exec_model_chunk_max(const nn_exec_model_t *m);

typedef struct {
    uint64_t pool_bytes;
    uint64_t expert_bytes; /* every expert tensor byte in the checkpoint */
    int resident_layers;   /* expert layers held outside the pool */
    uint64_t hits, misses;
    uint64_t read_bytes;
    double read_ms; /* wall time reading expert bytes from SSD */
    double hop_ms;  /* wall time in cache-mode service thread work */
} nn_exec_xcache_stats_t;
/* model-wide expert-pool counters; zero in Full mode */
void nn_exec_model_xcache_stats(const nn_exec_model_t *m, nn_exec_xcache_stats_t *out);
/* A model holds any number of contexts, which share its prefill and multi-row scratch. The first
 * always fits (nn_exec_model_open checked it); each further one must fit the recommended working set
 * with the weights, the other contexts, a full chunk's prefill scratch and the multi-row scratch, or
 * NN_E_UNSUPPORTED says how many fit. */
int nn_exec_ctx_new(nn_exec_ctx_t **out, nn_exec_model_t *m, char *err, size_t errlen);
void nn_exec_ctx_free(nn_exec_ctx_t *c);
void nn_exec_ctx_reset(nn_exec_ctx_t *c);
/* Tests: leaves c as a command buffer that failed mid-kernel would, marked failed with every
 * last-threadgroup handoff counter of its arena counting. */
void nn_exec_ctx_fault(nn_exec_ctx_t *c);
/* waits for every greedy step in flight; NN_E_GPU when one fails */
int nn_exec_ctx_drain(nn_exec_ctx_t *c, char *err, size_t errlen);
int64_t nn_exec_ctx_pos(const nn_exec_ctx_t *c);
int64_t nn_exec_ctx_capacity(const nn_exec_ctx_t *c);
int64_t nn_exec_ctx_kv_bytes(const nn_exec_ctx_t *c); /* KV cache plus conv states */
/* Makes dst hold src's positions: KV caches, conv states, logits slots and position, copied on the
 * GPU. Both of one model, waits for any steps in flight. NN_E_GPU when src is invalid or the copy
 * fails, which leaves dst to be reset. */
int nn_exec_ctx_copy(nn_exec_ctx_t *dst, nn_exec_ctx_t *src, char *err, size_t errlen);
/* The ids of the positions the context holds, in order, after waiting for any greedy step in flight;
 * n is their count. NULL with err set when the context failed or its history is incomplete. The
 * pointer is the context's and stays valid until the next call that changes it. */
const int32_t *nn_exec_ctx_tokens(nn_exec_ctx_t *c, size_t *n, char *err, size_t errlen);
/* Captures the context's whole state and token history into host memory as a version 3 snapshot:
 * the KV rows in use, conv states, logits, position and ids. nn_exec_snap_write writes it to path
 * atomically without touching the GPU or the context. nn_exec_ctx_load reads it back after checking
 * the model file, context size and state sizes; with want_ids it also checks those are the
 * context's tokens. A load that fails before overwriting leaves the context exactly as it was; a
 * failure after overwriting starts resets it to position 0. */
int nn_exec_ctx_snapshot(nn_exec_ctx_t *c, nn_snap_t **out, char *err, size_t errlen);
int nn_exec_snap_write(const nn_snap_t *s, const char *path, char *err, size_t errlen);
uint64_t nn_exec_snap_bytes(const nn_snap_t *s);
void nn_exec_snap_free(nn_snap_t *s);
int nn_exec_ctx_load(
    nn_exec_ctx_t *c, const char *path, const int32_t *want_ids, size_t want_n, char *err, size_t errlen);

/* Runs ids[0..n) at the next positions. With rows, token i's logits are copied to rows + i * vocab
 * (each token then waits for the GPU); without, only the last token computes logits, readable
 * through nn_exec_logits. NN_E_CTX when the context cannot hold n more tokens, NN_E_ARG for an id
 * out of range (nothing runs in either case); NN_E_GPU when a command buffer fails, after which the
 * context needs a reset. */
int nn_exec_run(nn_exec_ctx_t *c, const int32_t *ids, size_t n, float *rows, char *err, size_t errlen);
const float *nn_exec_logits(const nn_exec_ctx_t *c); /* f32 [vocab] of the last token run */

/* nn_exec_run in chunks of up to `chunk` tokens (1..nn_exec_model_chunk_max), each chunk one pass of the
 * batched prefill kernels; chunk 1 or a single token runs token by token through nn_exec_run. The KV
 * caches, conv states and position end as token-by-token runs leave them; logits differ from those
 * by f32 summation order only. The first batched call allocates the prefill scratch, halving the
 * chunk while the weights, the context and the scratch would exceed the device's recommended
 * working set (down to token by token). With rows, every token's logits are copied out, which
 * waits for the GPU every 64 rows. Errors as nn_exec_run. */
int nn_exec_prefill(nn_exec_ctx_t *c, const int32_t *ids, size_t n, int chunk, float *rows, char *err, size_t errlen);

/* Greedy decoding with the next token picked on the GPU, so a decode loop can keep the next step in
 * flight while it handles the previous token. nn_exec_greedy_submit runs tok at the next position
 * without waiting; with tok < 0 the input is the token the step at the previous position picked. At
 * most two steps are in flight. nn_exec_greedy_wait waits for the oldest, makes its logits those of
 * nn_exec_logits and returns the token it picked. nn_exec_greedy_cancel undoes the one step in
 * flight, which must have been submitted while another was: the position, conv states and logits
 * return to before it (its KV rows lie past the position, where the next step overwrites them).
 * Errors as nn_exec_run; nn_exec_run and nn_exec_ctx_reset first wait for any step in flight. */
int nn_exec_greedy_submit(nn_exec_ctx_t *c, int32_t tok, char *err, size_t errlen);
int nn_exec_greedy_wait(nn_exec_ctx_t *c, int32_t *next, char *err, size_t errlen);
int nn_exec_greedy_cancel(nn_exec_ctx_t *c, char *err, size_t errlen);

/* One decode step over n rows (1 <= n <= NN_ROWS_MAX), each a token of a context of m at that context's
 * next position, in one pass over the weights (docs/multirow.md). A context may contribute several
 * rows, consecutive in rows[], which run at consecutive positions and attend to each other causally.
 * Each row's logits equal what nn_exec_run gives for the same context state up to f32 summation order
 * (docs/multirow.md §3); with logits they are copied to logits + i * vocab, and each context's last
 * row's are its nn_exec_logits. With pick, pick[i] is row i's argmax, found on the GPU (ties to the
 * lowest id). One row runs the decode graph. Waits for the GPU. NN_E_ARG for a bad row list or id,
 * NN_E_CTX when a context cannot hold its rows (nothing runs in either case), NN_E_UNSUPPORTED for a
 * model the multi-row kernels cannot run, NN_E_GPU as nn_exec_run. */
typedef struct {
    nn_exec_ctx_t *c;
    int32_t tok;
} nn_exec_row_t;
int nn_exec_step_rows(
    nn_exec_model_t *m, const nn_exec_row_t *rows, int n, float *logits, int32_t *pick, char *err, size_t errlen);
/* nn_exec_step_rows, and consecutive runs of two or more rows are captured for nn_exec_ctx_rollback.
 * Plain steps do no rollback capture. */
int nn_exec_step_rows_capture(
    nn_exec_model_t *m, const nn_exec_row_t *rows, int n, float *logits, int32_t *pick, char *err, size_t errlen);

/* row's logits of the latest successful multi-row step, f32 [vocab] in the model's multi-row scratch;
 * valid until the next multi-row step, NULL when there is none or row is outside it */
const float *nn_exec_rows_logits(nn_exec_model_t *m, int row);

/* nonzero when this file can run a multi-row step */
int nn_exec_model_rows_ok(nn_exec_model_t *m);

/* Restores the context to pos within the captured consecutive run of a multi-row step, [its first
 * position, its end]. The conv histories and accepted rows' KV are those the original k-row step
 * computed; rejected rows' local ring rows return, the position and logits slot return, and global
 * KV is bounded by the position. Because an expert's entry count selects its reduction width class
 * (up to 4, 5-8, and 9 or more entries), this is bit-identical to an independent j-row step only when
 * removing rows j..k-1 crosses none of those class boundaries. Every captured multi-row run of the
 * latest step can roll back; any later multi-row step or use of the context invalidates it.
 * Rolling back again to an earlier position of the same run is valid. NN_E_ARG when pos is outside
 * the run or there is nothing to roll back. */
int nn_exec_ctx_rollback(nn_exec_ctx_t *c, int64_t pos, char *err, size_t errlen);
/* longest consecutive run the context can roll back: its local KV ring rows */
int64_t nn_exec_ctx_rollback_max(const nn_exec_ctx_t *c);

/* Test hooks: the context's GPU buffers, the model's latest rollback capture and its expert pool,
 * all owned by their objects. */
struct nn_xcache *nn_exec_model_xcache(nn_exec_model_t *m);
const struct nn_ctx_bufs *nn_exec_ctx_bufs(const nn_exec_ctx_t *c);
const void *nn_exec_model_rb(const nn_exec_model_t *m, size_t *len);
/* Test hook: with trace on, every token records h after each visit, f32 [n_visits][hidden], and
 * the router output of each visit, nn_route [n_visits] (gpu/abi.h). */
int nn_exec_ctx_trace(nn_exec_ctx_t *c, int on);
const float *nn_exec_trace_h(const nn_exec_ctx_t *c);
const void *nn_exec_trace_route(const nn_exec_ctx_t *c);
/* the final normed state y (T7) of the last token that ran the head, f32 [hidden]; a greedy step in
 * flight overwrites it */
const float *nn_exec_trace_y(const nn_exec_ctx_t *c);
/* Batched prefill traces by position instead: h after each visit f32 [n_visits][capacity][hidden]
 * and each visit's expert ids int32 [n_visits][capacity][k]. */
const float *nn_exec_trace_ph(const nn_exec_ctx_t *c);
const int32_t *nn_exec_trace_pr(const nn_exec_ctx_t *c);

#endif /* NN_EXEC_H */
