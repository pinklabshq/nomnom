/* ngram internal state, shared with the unit test */
#ifndef NN_NGRAM_INTERNAL_H
#define NN_NGRAM_INTERNAL_H

#include "sample/ngram.h"

#define NN_NGRAM_NO_POS UINT32_MAX
#define NN_NGRAM_NO_STATE UINT32_MAX
#define NN_NGRAM_NO_ENT UINT32_MAX
#define NN_NGRAM_NSTAT 12
#define NN_NGRAM_REFRESH 8 /* suffix-link ancestors refreshed per push */

typedef struct {
    uint32_t len;
    int32_t link;
    uint32_t pos;
    uint32_t prev;
    uint32_t out_head;
} nn_ngram_state_t;

typedef struct {
    uint32_t state;
    int32_t token;
    uint32_t to;
    uint32_t next_out;
} nn_ngram_trans_t;

struct nn_ngram {
    int min_n;
    int max_n;
    int32_t *hist;
    size_t len;
    size_t cap;
    nn_ngram_state_t *st;
    size_t nst;
    size_t st_cap;
    nn_ngram_trans_t *tab;
    size_t tab_cap;
    uint32_t last;
    uint32_t mstate;
    uint32_t mlen;
    uint32_t src;
    uint32_t src_prev;
    double acc_num[NN_NGRAM_NSTAT];
    double acc_den[NN_NGRAM_NSTAT];
    double acc_fail[NN_NGRAM_NSTAT];
};

#endif /* NN_NGRAM_INTERNAL_H */
