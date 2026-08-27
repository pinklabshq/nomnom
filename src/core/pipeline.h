/* nn_pw - persistent-worker decode pipeline (Card C follow-up design).
 *
 * One crew of workers stays attached to the model across the whole decode
 * loop. Each step bumps an epoch; workers then claim (gemv, row-slice)
 * parcels with atomic fetch_add and run the REFERENCE per-row kernel
 * (nn_matmul_bf16 semantics: full-K reduction per output row, scalar order)
 * so every output row is bit-identical to the serial path regardless of the
 * slice schedule (the M5 trio stays memcmp-equal). No condvar in the hot
 * loop: workers spin on the epoch and on slice claims; the driver waits on
 * node done-counters at layer boundaries.
 *
 * NN_PW=1 enables; NN_PW=0/NN_THREADS=0 keeps the serial fallback.
 */
#ifndef NN_PW_H
#define NN_PW_H

#include <stddef.h>
#include <stdint.h>
#include <pthread.h>

typedef struct nn_pw nn_pw_t;

/* kinds of slice work a node can carry */
enum { PW_GEMV_BF16 = 1, PW_GEMV_F32 = 2, PW_GEMV_Q8 = 3 };

typedef struct {
    int      kind;              /* PW_GEMV_* */
    const void *w;              /* bf16 u16* | f32* | q8 int8* */
    const float *ws;            /* q8 scales or NULL */
    const float *x;
    float    *y;
    int      in, out;           /* K and output rows */
} nn_pw_gemv_t;

typedef struct {
    nn_pw_gemv_t gv;            /* a gemv node (or zeroed = noop) */
    uint32_t in_mask;           /* bit i set => node i must be done first */
    int      n_slices;
    int      slice_rows;
    uint32_t claim, done;       /* atomics */
    int      active;            /* 1 while this step includes the node */
} nn_pw_node_t;

int  nn_pw_init(nn_pw_t **out, int n_workers);
void nn_pw_free(nn_pw_t *pw);
/* step: set active nodes + inputs, bump epoch; caller then runs driver-side
 * vector work between phases using nn_pw_wait_node() at boundaries. */
void nn_pw_begin(nn_pw_t *pw, uint32_t node_mask, int generation);
void nn_pw_wait_node(nn_pw_t *pw, uint32_t node_i, int generation);
int  nn_pw_threads(const nn_pw_t *pw);
/* run gemv node i over the pool (slices claimed by workers). */
void nn_pw_submit_gemv(nn_pw_t *pw, uint32_t node_i, const nn_pw_gemv_t *gv);
void nn_pw_sync(nn_pw_t *pw, int generation);

#endif /* NN_PW_H */
