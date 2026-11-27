/* ngram - CPU prompt-lookup drafter: token history, suffix automaton, drafts and accept rates */
#ifndef NN_NGRAM_H
#define NN_NGRAM_H

#include <stddef.h>
#include <stdint.h>

typedef struct nn_ngram nn_ngram_t;

/* min_n defaults to 2 when non-positive; max_n caps the length reported by nn_ngram_draft when
 * positive and leaves matches uncapped otherwise. NULL when min_n is above a positive max_n or out of memory */
nn_ngram_t *nn_ngram_new(int min_n, int max_n);
void nn_ngram_free(nn_ngram_t *g);

/* drops the history and its automaton, leaves the acceptance statistics alone */
void nn_ngram_reset(nn_ngram_t *g);

/* appends `n` tokens and extends the automaton; 0, or -1 on allocation failure or past 2^32 - 1
 * tokens. Push only verified tokens: truncate rebuilds the whole automaton. */
int nn_ngram_push(nn_ngram_t *g, const int32_t *ids, size_t n);

/* longest suffix of the history with an earlier occurrence; copies what followed the most recent
 * one for up to `max_draft` tokens, falling back to the previous occurrence when the recent one is
 * too close to the end. Returns the copy length and stores the matched suffix length in *match_len
 * (0 when below min_n), capped at max_n when max_n is positive. */
int nn_ngram_draft(const nn_ngram_t *g, int32_t *out, int max_draft, int *match_len);

/* drops history past length `n` and rebuilds the automaton from what remains */
void nn_ngram_truncate(nn_ngram_t *g, size_t n);

/* per match-length bucket: accepted/drafted with decay 0.9 per record; a record with accepted >
 * drafted or a negative match length is ignored. Lengths 0..8 are their own buckets, then 9..11,
 * 12..16 and 17+. */
void nn_ngram_record(nn_ngram_t *g, int match_len, int drafted, int accepted);
double nn_ngram_accept_rate(const nn_ngram_t *g, int match_len);
/* the chance a draft is accepted given the drafts before it were: decayed accepted drafts over accepted
 * drafts plus verifies that rejected one (a geometric model's estimate) */
double nn_ngram_next_rate(const nn_ngram_t *g, int match_len);
/* the gate declined a draft of match_len: that bucket's estimates relax toward its prior by the decay of
 * one record. The gate learns only from drafts it verifies, so without this an early run of misses
 * would shut a bucket for good. */
void nn_ngram_refuse(nn_ngram_t *g, int match_len);

#endif /* NN_NGRAM_H */
