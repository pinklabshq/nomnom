/* kv — KV cache v2: f16 by default, page-aligned per-layer slabs (F0).
 *
 * (plan §2b Memory: MLX cache.py offset-state cache; llama per-layer
 * 3-D rows). Layout: one packed row of kvd f16 (or f32) values per
 * position per layer, kvd-wide rows (G2a). Trim = offset decrement
 * (mlx-lm cache.py trim): this is what makes speculative rewind free
 * later. ctx comes from the artifact config with explicit refusal —
 * never silently clamped (A3 lesson).
 */
#ifndef NN_ENGINE_KV_H
#define NN_ENGINE_KV_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int      n_layers;
    int      max_ctx;    /* from config; out-of-range requests refused  */
    int      kvd;        /* kv_heads * head_dim (packed row width)      */
    int      f16;        /* default 1; f32 by explicit class request    */
    int      pos;        /* fill offset (the ONLY mutable state)        */
    uint8_t *slab;       /* [n_layers][max_ctx][kvd] page-aligned       */
    size_t   slab_bytes;
    size_t   page;
} nn_kv_t;

int  nn_kv_init(nn_kv_t *kv, int n_layers, int max_ctx, int kvd,
                int use_f16, int page);
/* Write the roped k/v rows for one position into the slab. GPU path
 * uses the kv_store shader on the same bytes. */
void nn_kv_store(nn_kv_t *kv, int layer, int pos,
                 const void *k_row, const void *v_row);
/* Pointers for attention: row for (layer, pos). */
void *nn_kv_k_row(nn_kv_t *kv, int layer, int pos);
void *nn_kv_v_row(nn_kv_t *kv, int layer, int pos);
/* Trim to new_pos (< pos): offset decrement, no data movement. */
void nn_kv_trim(nn_kv_t *kv, int new_pos);
void nn_kv_free(nn_kv_t *kv);

#ifdef __cplusplus
}
#endif
#endif /* NN_ENGINE_KV_H */
