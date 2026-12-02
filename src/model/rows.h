/* rows - encodes one multi-row decode step: R tokens, each of a context at that context's next
 * position, through the 48 visits in one command buffer (docs/multirow.md). A context's rows are
 * consecutive in the row list and run at consecutive positions, causal among themselves. Every row's
 * logits equal those of the decode graph for the same context state. ObjC (ARC). */
#ifndef NN_ROWS_H
#define NN_ROWS_H

#import <Metal/Metal.h>
#include <stddef.h>
#include <stdint.h>

#include "gpu/abi.h"
#include "gpu/device.h"
#include "model/ctx.h"
#include "model/graph.h"
#include "model/weights.h"

/* Byte offsets into the step scratch for R rows; activations token-major as in docs/multirow.md §4.
 * q, lrel, att_logits, att_stats and att_part are the long-attention row slices. amax, argmax_rows'
 * per-row slices, comes first at the same offset for every R: its counters must stay zero between steps. */
typedef struct {
    size_t amax, S, msgs, xa, xg, u, up, qg, k0, v0, dk, dv, kst, q, lrel, att_logits, att_stats, att_part;
    size_t o, op, x2, x2g, y, z, zr, rids, rw, hdr, list, tiles, act, dout, yb, yf, yfp, logits, pick;
    size_t total;
} nn_rows_layout_t;

nn_rows_layout_t nn_rows_layout(const nn_dims_t *m, int R, int64_t ctx_rows);

/* rollback capture: the bf16 conv inputs of every row, the first captured run's pre-step conv-state
 * buffer and logits, the pre-step ring rows a local visit's staged rows overwrite, then the state and
 * logits of the other captured runs. Conv slots are [row][C], ring rows [row][K | V][G][d]. */
#define NN_RB_MAX (NN_ROWS_MAX / 2)
typedef struct {
    size_t state, logits, ring, total;
} nn_rollback_layout_t;

nn_rollback_layout_t nn_rollback_layout(const nn_dims_t *m, int runs); /* runs <= NN_RB_MAX run snapshots */
size_t nn_rollback_conv_off(const nn_dims_t *m, int v, int slot);
size_t nn_rollback_ring_off(const nn_dims_t *m, int v);
size_t nn_rollback_state_off(const nn_dims_t *m, int slot);
size_t nn_rollback_logits_off(const nn_dims_t *m, int slot);

/* the kernels of the step specialized for one R */
typedef struct {
    id<MTLComputePipelineState> pack, router, group, ybf, sum, commit, ring;
    id<MTLComputePipelineState> proj[2], wo[2], head[2];      /* [bf16, nvfp4] */
    id<MTLComputePipelineState> kv[2], attn[2], qk[2], pv[2]; /* [local, global] */
    id<MTLComputePipelineState> qr, out;
    id<MTLComputePipelineState> w13[2][NN_MOE_CLASSES], w2[2][NN_MOE_CLASSES]; /* [NN_QFMT_*][tile class] */
    id<MTLComputePipelineState> attn_res_norm, msg_down, msg_out, msg_down_q, msg_out_q, argmax;
} nn_rows_pipes_t;

/* NN_OK, or NN_E_GPU naming the kernel that failed to build */
int nn_rows_pipes_init(nn_rows_pipes_t *p, nn_gpu_t *g, const nn_weights_t *w, int R, char *err, size_t errlen);

/* NULL when the step can run w, else why not: BF16 or NVFP4 dense weights, message gates and
 * unembedding; NVFP4 or MXFP8 experts */
const char *nn_rows_unsupported(const nn_weights_t *w);

/* Encodes ids[r] at the next position of c[r]'s run for r < R (2 <= R <= NN_ROWS_MAX; a context's
 * rows consecutive) and advances each context's position by its rows. Logits f32 [R, Vu] land in
 * the scratch's logits slot, and with pick each row's argmax in its pick slot, int32 [R]; each
 * context's last row's logits also go to its arena logits slot (position % 2), as a decode step
 * leaves them. Every context has room for its rows and all share one capacity. With xhop, the rows'
 * embedding rows are copied from the checkpoint into the stage's large slot 0 on the CPU and one
 * expert-cache hop follows every visit's grouping pass. */
void nn_rows_encode(id<MTLCommandBuffer> cb,
                    const nn_pipes_t *p,
                    const nn_rows_pipes_t *rp,
                    const nn_weights_t *w,
                    nn_ctx_bufs_t *const *c,
                    const int32_t *ids,
                    int R,
                    int pick,
                    id<MTLBuffer> scratch,
                    id<MTLBuffer> rollback,
                    int rb_first,
                    int rb_n,
                    nn_xhop_t *xhop);

/* Encodes the restore half of kv_ring_rows for rows first .. first + n - 1 of a step of R rows, from
 * the snapshot in rollback. rows[i] describes step row i (only those rows are read). */
void nn_rows_restore_encode(id<MTLCommandBuffer> cb,
                            const nn_rows_pipes_t *rp,
                            const nn_weights_t *w,
                            nn_ctx_bufs_t *c,
                            const nn_row *rows,
                            int R,
                            int first,
                            int n,
                            id<MTLBuffer> rollback);

#endif /* NN_ROWS_H */
