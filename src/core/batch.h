/* Continuous batching and prefix-caching structures.
 *
 * These are data structures only; the runtime loop in model.c still owns the
 * actual forward calls. The scheduler decides which requests share a prefix,
 * which are ready to decode, and maps them onto a paged KV cache.
 */
#ifndef NN_BATCH_H
#define NN_BATCH_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int      id;
    int      parent_id;    /* -1 for root; shared prefix clones from parent */
    int      seq_len;
    int      pos;        /* next token position to decode */
    int      page_head;
    int      page_tail;
    uint8_t  active;
    uint8_t  done;
} nn_batch_req_t;

typedef struct {
    nn_batch_req_t *reqs;
    size_t          cap;
    size_t          n;
    int             max_batch;
    int             max_seq_len;
    /* prefix cache: hash of token ids -> request id */
    void           *prefix_table;  /* opaque hash map */
    size_t          prefix_hits;
    size_t          prefix_misses;
} nn_batch_t;

int  nn_batch_init(nn_batch_t *b, size_t cap, int max_batch, int max_seq_len);
void nn_batch_free(nn_batch_t *b);

int  nn_batch_add(nn_batch_t *b, const int32_t *tokens, int len, int *req_id);
int  nn_batch_schedule(nn_batch_t *b, int32_t **out_tokens, int *n);
int  nn_batch_advance(nn_batch_t *b, int req_id, int next_token);

#endif /* NN_BATCH_H */
