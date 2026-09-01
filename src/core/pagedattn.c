#include "pagedattn.h"
#include <stdlib.h>
#include <string.h>

int nn_paged_kv_init(nn_paged_kv_t *pv, int block_len, int head_dim,
                     int kv_heads, int max_seqs, int max_pages,
                     void *(*alloc_fn)(size_t), void (*free_fn)(void *))
{
    (void)free_fn;
    if (!pv || block_len <= 0 || head_dim <= 0 || kv_heads <= 0 ||
        max_seqs <= 0 || max_pages <= 0)
        return -1;
    memset(pv, 0, sizeof(*pv));
    pv->block_len = block_len;
    pv->head_dim = head_dim;
    pv->kv_heads = kv_heads;
    pv->max_seqs = max_seqs;
    pv->max_pages = max_pages;

    size_t page_elems = (size_t)block_len * kv_heads * head_dim;
    pv->pages = alloc_fn((size_t)max_pages * page_elems * 2 * sizeof(float));
    pv->meta = alloc_fn((size_t)max_pages * sizeof(nn_page_block_t));
    pv->free_stack = alloc_fn((size_t)max_pages * sizeof(uint32_t));
    pv->seq_heads = alloc_fn((size_t)max_seqs * sizeof(int));
    pv->seq_tails = alloc_fn((size_t)max_seqs * sizeof(int));
    pv->seq_len = alloc_fn((size_t)max_seqs * sizeof(int));
    if (!pv->pages || !pv->meta || !pv->free_stack ||
        !pv->seq_heads || !pv->seq_tails || !pv->seq_len) {
        nn_paged_kv_free(pv, free_fn);
        return -1;
    }

    int i;
    for (i = 0; i < max_pages; i++) {
        pv->meta[i].seq_id = -1;
        pv->meta[i].page_idx = i;
        pv->meta[i].used = 0;
        pv->meta[i].next = UINT32_MAX;   /* end-of-list sentinel: page
                                             index 0 is a valid page */
        pv->meta[i].prev = UINT32_MAX;
        pv->free_stack[i] = (uint32_t)(max_pages - 1 - i);
    }
    pv->free_top = max_pages;

    for (i = 0; i < max_seqs; i++) {
        pv->seq_heads[i] = -1;
        pv->seq_tails[i] = -1;
        pv->seq_len[i] = 0;
    }
    return 0;
}

void nn_paged_kv_free(nn_paged_kv_t *pv, void (*free_fn)(void *))
{
    if (!pv) return;
    if (free_fn) {
        free_fn(pv->pages);
        free_fn(pv->meta);
        free_fn(pv->free_stack);
        free_fn(pv->seq_heads);
        free_fn(pv->seq_tails);
        free_fn(pv->seq_len);
    }
    memset(pv, 0, sizeof(*pv));
}

static int alloc_page(nn_paged_kv_t *pv, int seq_id)
{
    if (pv->free_top == 0) return -1;
    int p = (int)pv->free_stack[--pv->free_top];
    pv->meta[p].seq_id = seq_id;
    pv->meta[p].used = 0;
    pv->meta[p].next = UINT32_MAX;
    pv->meta[p].prev = UINT32_MAX;
    return p;
}

int nn_paged_kv_append(nn_paged_kv_t *pv, int seq_id,
                       const float *k, const float *v, int n_tokens)
{
    if (!pv || seq_id < 0 || seq_id >= pv->max_seqs || n_tokens <= 0)
        return -1;
    if (pv->seq_heads[seq_id] == -1) {
        int p = alloc_page(pv, seq_id);
        if (p < 0) return -1;
        pv->seq_heads[seq_id] = p;
        pv->seq_tails[seq_id] = p;
    }

    size_t page_elems = (size_t)pv->block_len * pv->kv_heads * pv->head_dim;
    int written = 0;
    while (written < n_tokens) {
        int tail = pv->seq_tails[seq_id];
        if (tail < 0 || pv->meta[tail].used >= pv->block_len) {
            int p = alloc_page(pv, seq_id);
            if (p < 0) return -1;
            pv->meta[tail].next = (uint32_t)p;
            pv->meta[p].prev = (uint32_t)tail;
            pv->seq_tails[seq_id] = p;
            tail = p;
        }
        int slot = pv->meta[tail].used;
        int room = pv->block_len - slot;
        int take = n_tokens - written;
        if (take > room) take = room;

        /* k block then v block per page: base = page * 2 * page_elems */
        float *pk = pv->pages + (size_t)tail * 2 * page_elems;
        float *pv_ = pk + page_elems;
        int tok;
        for (tok = 0; tok < take; tok++) {
            int dst = slot + tok;
            memcpy(pk + (size_t)dst * pv->kv_heads * pv->head_dim,
                   k + (size_t)(written + tok) * pv->kv_heads * pv->head_dim,
                   (size_t)pv->kv_heads * pv->head_dim * sizeof(float));
            memcpy(pv_ + (size_t)dst * pv->kv_heads * pv->head_dim,
                   v + (size_t)(written + tok) * pv->kv_heads * pv->head_dim,
                   (size_t)pv->kv_heads * pv->head_dim * sizeof(float));
        }
        pv->meta[tail].used += take;
        pv->seq_len[seq_id] += take;
        written += take;
    }
    return 0;
}

int nn_paged_kv_get_block(nn_paged_kv_t *pv, int seq_id, int block_no,
                          float **k_out, float **v_out)
{
    if (!pv || seq_id < 0 || seq_id >= pv->max_seqs || block_no < 0)
        return -1;
    size_t page_elems = (size_t)pv->block_len * pv->kv_heads * pv->head_dim;
    int p = pv->seq_heads[seq_id];
    int b;
    for (b = 0; b < block_no && p >= 0; b++)
        p = (int)pv->meta[p].next;
    if (p < 0) return -1;
    if (k_out) *k_out = pv->pages + (size_t)p * 2 * page_elems;
    if (v_out) *v_out = pv->pages + (size_t)p * 2 * page_elems + page_elems;
    return pv->meta[p].used;
}
