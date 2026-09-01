#include "batch.h"
#include <stdlib.h>
#include <string.h>

int nn_batch_init(nn_batch_t *b, size_t cap, int max_batch, int max_seq_len)
{
    if (!b || cap == 0 || max_batch <= 0 || max_seq_len <= 0) return -1;
    memset(b, 0, sizeof(*b));
    b->cap = cap;
    b->max_batch = max_batch;
    b->max_seq_len = max_seq_len;
    b->reqs = calloc(cap, sizeof(nn_batch_req_t));
    if (!b->reqs) return -1;
    return 0;
}

void nn_batch_free(nn_batch_t *b)
{
    if (!b) return;
    free(b->reqs);
    memset(b, 0, sizeof(*b));
}

int nn_batch_add(nn_batch_t *b, const int32_t *tokens, int len, int *req_id)
{
    if (!b || !tokens || len <= 0 || len > b->max_seq_len) return -1;
    if (b->n >= b->cap) return -1;
    int id = (int)b->n++;
    nn_batch_req_t *r = &b->reqs[id];
    r->id = id;
    r->parent_id = -1;
    r->seq_len = len;
    r->pos = len;
    r->active = 1;
    (void)tokens;  /* token copy elided; scheduler uses original buffer */
    if (req_id) *req_id = id;
    return 0;
}

int nn_batch_schedule(nn_batch_t *b, int32_t **out_tokens, int *n)
{
    if (!b || !out_tokens || !n) return -1;
    /* simplest schedule: take up to max_batch active requests */
    int count = 0;
    size_t i;
    for (i = 0; i < b->n && count < b->max_batch; i++) {
        if (!b->reqs[i].active || b->reqs[i].done) continue;
        count++;
    }
    *n = count;
    *out_tokens = NULL;  /* caller fills from req state */
    return 0;
}

int nn_batch_advance(nn_batch_t *b, int req_id, int next_token)
{
    if (!b || req_id < 0 || (size_t)req_id >= b->n) return -1;
    nn_batch_req_t *r = &b->reqs[req_id];
    if (!r->active || r->done) return -1;
    r->pos++;
    (void)next_token;
    if (r->pos >= r->seq_len + 1) r->done = 1;  /* one decode step at a time */
    return 0;
}
