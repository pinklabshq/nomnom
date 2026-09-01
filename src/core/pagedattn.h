/* PagedAttention-style KV cache.
 *
 * The cache is split into fixed-size blocks (pages). Each sequence owns a
 * list of page indices. New tokens append to the current tail block; when it
 * fills, a new free page is allocated. This avoids per-sequence contiguous
 * pre-allocated buffers and enables continuous batching / prefix sharing.
 */
#ifndef NN_PAGEDATTN_H
#define NN_PAGEDATTN_H

#include <stddef.h>
#include <stdint.h>

typedef struct nn_page_block nn_page_block_t;
struct nn_page_block {
    int      seq_id;
    int      page_idx;
    int      used;       /* tokens currently stored in this page */
    uint32_t next;
    uint32_t prev;
};

typedef struct {
    int        block_len;  /* tokens per page */
    int        head_dim;
    int        kv_heads;
    int        max_seqs;
    int        max_pages;
    float     *pages;      /* [max_pages][block_len][kv_heads][head_dim] */
    nn_page_block_t *meta;
    uint32_t  *free_stack;
    int        free_top;
    int       *seq_heads;  /* first page index per sequence */
    int       *seq_tails;  /* current tail page index per sequence */
    int       *seq_len;    /* total cached tokens per sequence */
} nn_paged_kv_t;

int  nn_paged_kv_init(nn_paged_kv_t *pv, int block_len, int head_dim,
                      int kv_heads, int max_seqs, int max_pages,
                      void *(*alloc_fn)(size_t), void (*free_fn)(void *));
void nn_paged_kv_free(nn_paged_kv_t *pv, void (*free_fn)(void *));

int  nn_paged_kv_append(nn_paged_kv_t *pv, int seq_id,
                        const float *k, const float *v, int n_tokens);
int  nn_paged_kv_get_block(nn_paged_kv_t *pv, int seq_id, int block_no,
                           float **k_out, float **v_out);

#endif /* NN_PAGEDATTN_H */
