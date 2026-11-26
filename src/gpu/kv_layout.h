/* kv_layout - KV cache regions and attention scratch sizes (layout in gpu/abi.h), shared by the
 * executor and the tests. Plain C. */
#ifndef NN_KV_LAYOUT_H
#define NN_KV_LAYOUT_H

#include <stddef.h>
#include <stdint.h>

#include "gpu/abi.h"

/* rows per kv head: a local visit's ring of min(window, max_ctx) rows, a global visit's max_ctx */
static inline int64_t nn_kv_rows(int32_t window, int64_t max_ctx) {
    return window && window < max_ctx ? window : max_ctx;
}

/* cache row of position s; window = 0 for a global visit */
static inline int64_t nn_kv_row(int64_t s, int32_t window) { return window ? s % window : s; }

/* bytes of one half (K or V) of a visit region; V starts at this offset */
static inline size_t nn_kv_half_bytes(int32_t G, int32_t d, int64_t rows) {
    return (size_t)G * (size_t)rows * (size_t)d * 2;
}

static inline size_t nn_kv_visit_bytes(int32_t G, int32_t d, int64_t rows) { return 2 * nn_kv_half_bytes(G, d, rows); }

/* the same with esize bytes per element (2: bf16, 1: e4m3; 0 reads as 2) */
static inline size_t nn_kv_half_bytes_e(int32_t G, int32_t d, int64_t rows, int32_t esize) {
    return nn_kv_half_bytes(G, d, rows) / 2 * (size_t)(esize ? esize : 2);
}

static inline size_t nn_kv_visit_bytes_e(int32_t G, int32_t d, int64_t rows, int32_t esize) {
    return 2 * nn_kv_half_bytes_e(G, d, rows, esize);
}

/* byte offset of (head g, row) inside a half */
static inline size_t nn_kv_row_offset(int32_t g, int64_t row, int32_t d, int64_t rows) {
    return ((size_t)g * (size_t)rows + (size_t)row) * (size_t)d * 2;
}

/* first key the query at t attends: local keys are t-W+1..t (docs/inkling2.md §3.3 notes) */
static inline int32_t nn_attn_first_key(int32_t t, int32_t window) {
    return window && t >= window ? t - window + 1 : 0;
}

/* Splits nkeys >= 1 keys into nsplit chunks of `chunk` keys (the last may be short). Chunks of at
 * least NN_ATTN_MIN_CHUNK keys keep each threadgroup's fixed cost amortized; at most
 * NN_ATTN_MAX_SPLIT chunks bound the stats and partials scratch. */
static inline void nn_attn_split(int32_t nkeys, int32_t *chunk, int32_t *nsplit) {
    int32_t c = (nkeys + NN_ATTN_MAX_SPLIT - 1) / NN_ATTN_MAX_SPLIT;
    c = (c + NN_ATTN_MIN_CHUNK - 1) / NN_ATTN_MIN_CHUNK * NN_ATTN_MIN_CHUNK;
    *chunk = c;
    *nsplit = (nkeys + c - 1) / c;
}

/* scratch for attn_dec_*: logits bf16 [H][max_keys], stats f32 [NN_ATTN_MAX_SPLIT][H][2],
 * partials f32 [NN_ATTN_MAX_SPLIT][H][d] */
static inline size_t nn_attn_logits_bytes(int32_t H, int64_t max_keys) { return (size_t)H * (size_t)max_keys * 2; }
static inline size_t nn_attn_stats_bytes(int32_t H) { return (size_t)NN_ATTN_MAX_SPLIT * (size_t)H * 8; }
static inline size_t nn_attn_part_bytes(int32_t H, int32_t d) {
    return (size_t)NN_ATTN_MAX_SPLIT * (size_t)H * (size_t)d * 4;
}

/* attn_coop scratch: float2 stats [S][H], f32 partials [S][H][d], then one atomic counter per kv head;
 * each region starts 16-byte aligned inside the allocation. */
static inline void nn_attn_coop_layout(int32_t H,
                                       int32_t d,
                                       int32_t nslices,
                                       size_t *stats,
                                       size_t *part,
                                       size_t *done) {
    *stats = 0;
    *part = ((size_t)H * (size_t)nslices * 8 + 15) / 16 * 16;
    *done = (*part + (size_t)H * (size_t)nslices * (size_t)d * 4 + 15) / 16 * 16;
}

static inline size_t nn_attn_coop_bytes(int32_t H, int32_t d, int32_t G) {
    size_t stats, part, done;
    nn_attn_coop_layout(H, d, NN_AF_COOP_MAXS, &stats, &part, &done);
    return done + (size_t)G * 4;
}

#endif /* NN_KV_LAYOUT_H */
