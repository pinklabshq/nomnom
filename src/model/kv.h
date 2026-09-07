/* kv - head-major f16 KV slabs: per layer and slot, K[kv_heads][ctx][D] then
 * V[kv_heads][ctx][D], all in one page-aligned shared buffer sized once. */
#ifndef NN_KV_H
#define NN_KV_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int64_t layers, n_slots, kv_heads, ctx, D;
    int64_t half_bytes;      /* one K (or V) slab: kv_heads * ctx * D * 2 */
    int64_t slot_bytes;      /* K + V for one (layer, slot) */
    int64_t layer_bytes;     /* slot_bytes * n_slots */
    int64_t total_bytes;
    int64_t *pos;            /* per slot */
    int64_t *high;           /* per slot: highest position ever written + 1 */
} nn_kv_t;

int  nn_kv_init(nn_kv_t *kv, int64_t layers, int64_t n_slots, int64_t kv_heads, int64_t ctx, int64_t D);
void nn_kv_free(nn_kv_t *kv);
int64_t nn_kv_k_off(const nn_kv_t *kv, int64_t layer, int64_t slot);
int64_t nn_kv_v_off(const nn_kv_t *kv, int64_t layer, int64_t slot);
/* byte offset of K[layer][slot][head][pos][0] */
int64_t nn_kv_k_ptr_off(const nn_kv_t *kv, int64_t layer, int64_t slot, int64_t head, int64_t pos);
void nn_kv_reset(nn_kv_t *kv, int64_t slot);
int  nn_kv_trim(nn_kv_t *kv, int64_t slot, int64_t n);
void nn_kv_advance(nn_kv_t *kv, int64_t slot, int64_t n);
/* bytes of the buffer touched so far for a slot (pages written) */
int64_t nn_kv_touched_bytes(const nn_kv_t *kv, int64_t slot, int64_t page);

#endif /* NN_KV_H */
