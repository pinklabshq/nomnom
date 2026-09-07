#include "kv.h"

#include <stdlib.h>
#include <string.h>

int nn_kv_init(nn_kv_t *kv, int64_t layers, int64_t n_slots, int64_t kv_heads, int64_t ctx, int64_t D) {
    memset(kv, 0, sizeof *kv);
    if (layers <= 0 || n_slots <= 0 || kv_heads <= 0 || ctx <= 0 || D <= 0) return -1;
    kv->layers = layers; kv->n_slots = n_slots; kv->kv_heads = kv_heads; kv->ctx = ctx; kv->D = D;
    kv->half_bytes = kv_heads * ctx * D * 2;
    kv->slot_bytes = 2 * kv->half_bytes;
    kv->layer_bytes = kv->slot_bytes * n_slots;
    kv->total_bytes = kv->layer_bytes * layers;
    kv->pos = calloc((size_t)n_slots, sizeof *kv->pos);
    kv->high = calloc((size_t)n_slots, sizeof *kv->high);
    return kv->pos && kv->high ? 0 : -1;
}

void nn_kv_free(nn_kv_t *kv) {
    free(kv->pos); free(kv->high);
    kv->pos = kv->high = NULL;
}

int64_t nn_kv_k_off(const nn_kv_t *kv, int64_t layer, int64_t slot) {
    return layer * kv->layer_bytes + slot * kv->slot_bytes;
}

int64_t nn_kv_v_off(const nn_kv_t *kv, int64_t layer, int64_t slot) {
    return nn_kv_k_off(kv, layer, slot) + kv->half_bytes;
}

int64_t nn_kv_k_ptr_off(const nn_kv_t *kv, int64_t layer, int64_t slot, int64_t head, int64_t pos) {
    return nn_kv_k_off(kv, layer, slot) + (head * kv->ctx + pos) * kv->D * 2;
}

void nn_kv_reset(nn_kv_t *kv, int64_t slot) { kv->pos[slot] = 0; }

int nn_kv_trim(nn_kv_t *kv, int64_t slot, int64_t n) {
    if (n < 0 || n > kv->pos[slot]) return -1;
    kv->pos[slot] -= n;
    return 0;
}

void nn_kv_advance(nn_kv_t *kv, int64_t slot, int64_t n) {
    kv->pos[slot] += n;
    if (kv->pos[slot] > kv->high[slot]) kv->high[slot] = kv->pos[slot];
}

int64_t nn_kv_touched_bytes(const nn_kv_t *kv, int64_t slot, int64_t page) {
    const int64_t row_bytes = kv->high[slot] * kv->D * 2;
    const int64_t per_head = row_bytes ? ((row_bytes + page - 1) / page) * page : 0;
    return per_head * kv->kv_heads * 2 * kv->layers;
}
