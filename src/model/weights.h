/* weights - an .nnq file wrapped in no-copy Metal buffers, kept resident, with every tensor the
 * graph reads resolved to (buffer, offset) and validated once at load. ObjC (ARC). */
#ifndef NN_WEIGHTS_H
#define NN_WEIGHTS_H

#import <Metal/Metal.h>
#include <stddef.h>
#include <stdint.h>

#include "format/nnq.h"
#include "gpu/device.h"

/* the Inkling-2 layout the graph implements (docs/inkling2.md §1.2); the open rejects others */
#define NN_LAYERS 24
#define NN_VISITS 48
#define NN_BLOCK 6
#define NN_LOOP_START 6
#define NN_LOOP_END 18
#define NN_LOOP_LAYERS (NN_LOOP_END - NN_LOOP_START)
#define NN_MAX_CHUNKS 64

/* loop-layer index (0..NN_LOOP_LAYERS-1) of visit v in loop passes 2 and 3 (visits 18-41), -1 for
 * every other visit */
static inline int nn_visit_loop_index(int v) {
    if (v < NN_LOOP_END || v >= NN_VISITS - (NN_LAYERS - NN_LOOP_END)) return -1;
    return (v - NN_LOOP_END) % NN_LOOP_LAYERS;
}

/* layer of visit v in execution order (§1.2): 0-17 are layers 0-17 (loop pass 1 from 6), 18-41 loop
 * passes 2 and 3, 42-47 layers 18-23 */
static inline int nn_visit_layer(int v) {
    if (v < NN_LOOP_END) return v;
    const int j = nn_visit_loop_index(v);
    return j >= 0 ? NN_LOOP_START + j : v - (NN_VISITS - NN_LAYERS);
}

static inline int nn_layer_global(int l) { return (l + 1) % NN_BLOCK == 0; }

typedef struct {
    int64_t D, H, G, d, R, X, W, n0, E, k, I, V, Vu, rank, eos;
    float eps, th_qk, th_rel, alpha, route_scale, softcap;
    int32_t kv_esize; /* bytes per KV cache element: 2 (bf16), 1 with NOMNOM_EXP_KV_FP8; 0 reads as 2 */
} nn_dims_t;

/* One tensor: data (and scales) at byte offsets into chunk buffers. 1-D tensors have cols 1. */
typedef struct {
    __unsafe_unretained id<MTLBuffer> buf, sbuf;
    uint64_t off, soff;
    int fmt; /* NNQ_* */
    int64_t rows, cols;
    float factor;
} nn_wt_t;

typedef struct {
    int global, loop;
    nn_wt_t uq; /* [wq | gate_attn | wr | attn_sink] rows */
    nn_wt_t wk, wv, wo, rel_proj, rel_scale, q_scale;
    nn_wt_t k_conv, v_conv; /* local: *_sconv.weight [C, 1, 4]; global: *_sconv.static_w [4, C] */
    nn_wt_t k_dyn, v_dyn;   /* global: *_sconv.weight_proj */
    nn_wt_t in_norm[3];     /* q, k, v input norms; a local layer's attn_norm three times */
    nn_wt_t attn_query;     /* [1 or 3, D]; none for layer 0 (ambiguity 10) */
    nn_wt_t mlp_query, attn_sconv, mlp_norm, mlp_sconv, router_w, router_b;
    nn_wt_t ctl_down[4], ctl_forget[4], ctl_gain[4]; /* q (controllers.attn, ambiguity 12), k, v, mlp */
    /* bytes from one controller's data / scales to the next one's: [0] down, [1] forget and gain */
    uint32_t ctl_stride[2], ctl_sstride[2];
    int xfmt;                               /* NN_QFMT_* */
    __unsafe_unretained id<MTLBuffer> xbuf; /* expert e at xoff + e * stride */
    uint64_t xoff;
    nn_wt_t factors; /* NVFP4: f32 [2, E], row 0 w13, row 1 w2 */
    uint32_t stride, w13_off, w13_soff, w2_off, w2_soff;
} nn_layer_wt_t;

typedef struct nn_weights {
    nnq_file_t *f;
    nn_dims_t dm;
    id<MTLBuffer> chunk[NN_MAX_CHUNKS];
    uint64_t cstart[NN_MAX_CHUNKS], cend[NN_MAX_CHUNKS];
    int n_chunks;
    id<MTLBuffer> msgq; /* f32 [NN_LOOP_LAYERS][4][D]: q, k, v, mlp message queries (§2.1, ambiguity 11) */
    id residency;
    size_t bytes; /* wrapped file bytes */
    nn_wt_t embed, embed_norm, norm, unembed, out_query;
    nn_wt_t unembed_proxy;
    int has_unembed_proxy;
    nn_layer_wt_t layer[NN_LAYERS];
} nn_weights_t;

/* Maps path and wraps its regions in buffers of at most max_chunk bytes each (0 = the device limit;
 * a region larger than max_chunk gets a buffer of its own). NN_OK, or NN_E_* with err set. */
int nn_weights_open(nn_weights_t **out, nn_gpu_t *g, const char *path, size_t max_chunk, char *err, size_t errlen);
void nn_weights_free(nn_weights_t *w, nn_gpu_t *g);

#endif /* NN_WEIGHTS_H */
