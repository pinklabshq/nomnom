/* ngram - CPU prompt-lookup (n-gram) drafter: token history, hash index, drafts and accept rates */
#ifndef NN_NGRAM_H
#define NN_NGRAM_H

#include <stddef.h>
#include <stdint.h>

typedef struct nn_ngram nn_ngram_t;

/* min_n defaults to 2 and max_n to 8 when non-positive; NULL when min_n > max_n or out of memory */
nn_ngram_t *nn_ngram_new(int min_n, int max_n);
void nn_ngram_free(nn_ngram_t *g);

/* drops the history and its index, leaves the acceptance statistics alone */
void nn_ngram_reset(nn_ngram_t *g);

/* appends `n` tokens and indexes every n-gram ending in them; 0, or -1 on allocation failure or past
 * 2^32 - 1 tokens. Push only verified tokens: truncate rebuilds the whole index. */
int nn_ngram_push(nn_ngram_t *g, const int32_t *ids, size_t n);

/* longest suffix (min_n..max_n) whose most recent earlier occurrence is copied for up to `max_draft`
 * tokens; returns the copy length and stores the matched suffix length in *match_len (0 when none) */
int nn_ngram_draft(const nn_ngram_t *g, int32_t *out, int max_draft, int *match_len);

/* drops history past length `n` and rebuilds the index from what remains */
void nn_ngram_truncate(nn_ngram_t *g, size_t n);

/* per match length: accepted/drafted with decay 0.9 per record, prior 0.5 before any data; a record
 * with accepted > drafted is ignored */
void nn_ngram_record(nn_ngram_t *g, int match_len, int drafted, int accepted);
double nn_ngram_accept_rate(const nn_ngram_t *g, int match_len);
/* the chance a draft is accepted given the drafts before it were: decayed accepted drafts over accepted
 * drafts plus verifies that rejected one (a geometric model's estimate), 0.5 before any data */
double nn_ngram_next_rate(const nn_ngram_t *g, int match_len);

#endif /* NN_NGRAM_H */
