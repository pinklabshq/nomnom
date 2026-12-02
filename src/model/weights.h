/* weights - a Hugging Face checkpoint directory wrapped in no-copy Metal buffers, kept resident, with
 * every tensor the graph reads resolved to (buffer, offset) and validated once at load. ObjC (ARC). */
#ifndef NN_WEIGHTS_H
#define NN_WEIGHTS_H

#import <Metal/Metal.h>
#include <stddef.h>
#include <stdint.h>

#include "format/hf.h"
#include "gpu/abi.h"
#include "gpu/device.h"
#include "model/budget.h"

/* the Inkling-2 layout the graph implements (docs/inkling2.md §1.2); the open rejects others */
#define NN_LAYERS 24
#define NN_VISITS 48
#define NN_BLOCK 6
#define NN_LOOP_START 6
#define NN_LOOP_END 18
#define NN_LOOP_LAYERS (NN_LOOP_END - NN_LOOP_START)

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
} nn_dims_t;

/* how a tensor's bytes are encoded in the checkpoint; abi.h has the kernels' view of the same formats */
enum { NN_FMT_BF16 = 1, NN_FMT_F32, NN_FMT_NVFP4 };

/* One tensor: data (and scales) at byte offsets into chunk buffers. 1-D tensors have cols 1. */
typedef struct {
    __unsafe_unretained id<MTLBuffer> buf, sbuf;
    uint64_t off, soff;
    int fmt; /* NN_FMT_* */
    int64_t rows, cols;
    float factor;
} nn_wt_t;

typedef struct {
    int shard;
    uint64_t off, raw; /* file offset of expert 0 and bytes per expert */
} nn_xsrc_t;

typedef struct {
    int shard;
    uint64_t off, row; /* file offset of row 0 and bytes per row */
} nn_embed_src_t;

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
    int xfmt;                  /* NN_QFMT_* */
    int xresident;             /* cache mode keeps every expert of this layer resident */
    nn_xsrc_t xsrc[NN_XPARTS]; /* checkpoint source of each expert part */
    nn_wt_t factors;           /* NVFP4: f32 [2, E], row 0 w13, row 1 w2 */
} nn_layer_wt_t;

typedef struct {
    int shard;
    uint64_t lo, hi; /* file byte range */
} nn_span_t;

typedef struct nn_weights {
    hf_model_t *hf;
    nn_dims_t dm;
    id<MTLBuffer> __strong *chunk;
    int *cshard;
    uint64_t *cstart, *cend; /* file byte range each chunk wraps, start page aligned */
    int n_chunks;
    nn_span_t *spans; /* file ranges read in place, sorted after the plan */
    int n_spans, cap_spans;
    uint64_t own_bytes, own_at;
    uint8_t *own_p;
    id<MTLBuffer> own;  /* tensors the checkpoint splits or misaligns, and the expert factors */
    id<MTLBuffer> xtab; /* u64 [NN_LAYERS][NN_XPARTS][E]: expert part GPU addresses */
    int binding;
    int xcached;              /* streamed experts stay out of the weight residency set for the pool */
    nn_budget_split_t xsplit; /* cache mode's resident/streamed expert split */
    uint64_t expert_bytes;    /* every expert tensor byte in the checkpoint */
    id<MTLBuffer> msgq;       /* f32 [NN_LOOP_LAYERS][4][D]: q, k, v, mlp message queries (§2.1, ambiguity 11) */
    id residency;
    size_t bytes;             /* resident weight bytes */
    uint64_t embed_bytes;     /* checkpoint bytes of the input embedding, resident or not */
    nn_embed_src_t embed_src; /* where cache mode reads one row */
    nn_wt_t embed, embed_norm, norm, unembed, out_query;
    nn_layer_wt_t layer[NN_LAYERS];
} nn_weights_t;

/* Opens the checkpoint directory dir and checks every tensor the graph reads; nothing touches the GPU
 * yet, and bytes is what nn_weights_load will keep resident. experts_cached nonzero is cache mode and
 * xcache_bytes is its whole expert-memory budget, split into resident layers and the streamed pool.
 * NN_OK, or NN_E_* with err set. */
int nn_weights_open(
    nn_weights_t **out, const char *dir, int experts_cached, uint64_t xcache_bytes, char *err, size_t errlen);
/* Wraps the tensors read in place in buffers of at most max_chunk bytes each (0 = the device limit; a
 * tensor larger than max_chunk gets a buffer of its own), fills the copied ones and makes all of it
 * resident. experts_cached must match the open; then streamed experts stay out of both and their xtab
 * entries stay zero for the pool, while resident layers bind exactly as in Full mode. */
int nn_weights_load(nn_weights_t *w, nn_gpu_t *g, size_t max_chunk, int experts_cached, char *err, size_t errlen);
/* the memory shape of every expert layer, for nn_budget_resident_layers */
void nn_weights_budget_layers(const nn_weights_t *w, nn_budget_layer_t layers[NN_LAYERS]);
void nn_weights_free(nn_weights_t *w, nn_gpu_t *g);

#endif /* NN_WEIGHTS_H */
