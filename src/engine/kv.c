/* kv.c - KV cache v2: f16 default, page-aligned slabs (Phase F2; kv.h).
 * Layout: TWO halves - K rows then V rows - each
 * [n_layers][max_ctx][kvd] packed (G2a), matching the old engine's
 * separate k_cache/v_cache so the attention kernels read identical
 * addresses. Trim = offset decrement (mlx-lm cache.py): speculative
 * rewind is free later. f16 conversion happens in the projection
 * epilogue (f32_to_f16_rne, the tolerance-class element). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "kv.h"

static inline size_t kv_half_bytes(const nn_kv_t *kv) {
    return (size_t)kv->n_layers * (size_t)kv->max_ctx * (size_t)kv->kvd
           * (kv->f16 ? 2u : 4u);
}

int nn_kv_init(nn_kv_t *kv, int n_layers, int max_ctx, int kvd,
               int use_f16, int page) {
    if (!kv || n_layers <= 0 || max_ctx <= 0 || kvd <= 0) return -1;
    memset(kv, 0, sizeof *kv);
    kv->n_layers = n_layers;
    kv->max_ctx = max_ctx;
    kv->kvd = kvd;
    kv->f16 = use_f16;
    kv->page = page > 0 ? (size_t)page : (size_t)sysconf(_SC_PAGESIZE);
    kv->slab_bytes = kv_half_bytes(kv) * 2u;
    const size_t aligned =
        (kv->slab_bytes + kv->page - 1) / kv->page * kv->page;
    kv->slab = malloc(aligned);
    if (!kv->slab) return -1;
    memset(kv->slab, 0, aligned);   /* zero KV: all positions readable */
    return 0;
}

static inline void *k_row_ptr(nn_kv_t *kv, int layer, int pos) {
    const size_t elem = kv->f16 ? 2u : 4u;
    return kv->slab
         + ((size_t)layer * (size_t)kv->max_ctx + (size_t)pos)
           * (size_t)kv->kvd * elem;
}

static inline void *v_row_ptr(nn_kv_t *kv, int layer, int pos) {
    return (uint8_t *)kv->slab + kv_half_bytes(kv)
         + ((size_t)layer * (size_t)kv->max_ctx + (size_t)pos)
           * (size_t)kv->kvd * (kv->f16 ? 2u : 4u);
}

void nn_kv_store(nn_kv_t *kv, int layer, int pos,
                 const void *k_row, const void *v_row) {
    if (!kv || !k_row || !v_row) return;
    const size_t bytes = (size_t)kv->kvd * (kv->f16 ? 2u : 4u);
    memcpy(k_row_ptr(kv, layer, pos), k_row, bytes);
    memcpy(v_row_ptr(kv, layer, pos), v_row, bytes);
}

void *nn_kv_k_row(nn_kv_t *kv, int layer, int pos) {
    if (!kv) return NULL;
    return k_row_ptr(kv, layer, pos);
}

void *nn_kv_v_row(nn_kv_t *kv, int layer, int pos) {
    if (!kv) return NULL;
    return v_row_ptr(kv, layer, pos);
}

void nn_kv_trim(nn_kv_t *kv, int new_pos) {
    if (kv && new_pos >= 0 && new_pos <= kv->pos) kv->pos = new_pos;
}

void nn_kv_free(nn_kv_t *kv) {
    if (!kv) return;
    free(kv->slab);
    memset(kv, 0, sizeof *kv);
}
