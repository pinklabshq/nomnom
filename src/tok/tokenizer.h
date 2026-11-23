/* tok - the Inkling-2-Mini tokenizer (docs/inkling2.md §7).
 *
 * Encode: the raw text is split on special tokens (leftmost, longest), each
 * plain segment is cut by the o200k pre-tokenizer regex (hand-implemented in
 * pretok.c over Unicode 16.0 tables) and each piece goes through byte-level
 * BPE. A piece that is itself a regular token maps to it directly
 * (ignore_merges). Otherwise the merge applied next is the adjacent pair whose
 * concatenation has the lowest id, then the lowest id of its left half, then
 * the leftmost position. That reproduces the order of tokenizer.json's merges
 * list, which is every two-token split of every token sorted by (id of the
 * result, id of the left part, id of the right part), so the blob carries no
 * merge table. The ordering was checked once against the full merges list;
 * t_tok_model keeps checking encodes against HF tokenizers on a corpus.
 *
 * Blob, all integers u32 little-endian:
 *   0   magic "NNTK"
 *   4   version             NN_TOK_VERSION
 *   8   n_tokens            ids 0..n_tokens-1
 *   12  n_special
 *   16  n_eos
 *   20  arena_len
 *   24  offsets[n_tokens+1] token i is arena[offsets[i], offsets[i+1]);
 *                           offsets[0] = 0, nondecreasing, last = arena_len
 *       special[n_special]  strictly ascending ids; their bytes are the exact
 *                           text matched in raw input and they never take part
 *                           in BPE
 *       eos[n_eos]          ids that end generation
 *       arena[arena_len]
 * The blob is exactly that long. Every regular (non-special) token is non-empty
 * and unique, all 256 single bytes are regular tokens, and special tokens are
 * non-empty; nn_tok_open rejects anything else.
 *
 * All functions taking a const nn_tok_t are safe to call concurrently. */
#ifndef NN_TOK_H
#define NN_TOK_H

#include <stddef.h>
#include <stdint.h>

#define NN_TOK_MAGIC "NNTK"
#define NN_TOK_VERSION 1u
#define NN_TOK_HEADER 24u

typedef struct nn_tok nn_tok_t;

/* Serialize a blob in the format above. offsets has n_tokens+1 entries into
 * arena. *out is malloc'd. Returns 0, or -1 when out of memory. */
int nn_tok_blob_write(const uint8_t *arena,
                      const uint32_t *offsets,
                      uint32_t n_tokens,
                      const uint32_t *special,
                      uint32_t n_special,
                      const uint32_t *eos,
                      uint32_t n_eos,
                      uint8_t **out,
                      size_t *out_len);

/* Validates the whole blob (untrusted input). The tokenizer points into blob,
 * which must outlive it. NULL with err set on failure. */
nn_tok_t *nn_tok_open(const void *blob, size_t len, char *err, size_t errsz);
void nn_tok_close(nn_tok_t *t);

#define NN_TOK_ENOMEM (-2)

/* Encode UTF-8 text; *ids is malloc'd (also when *n is 0). Returns 0, -1 for
 * invalid UTF-8 or text of UINT32_MAX bytes or more, or NN_TOK_ENOMEM. */
int nn_tok_encode(const nn_tok_t *t, const char *text, size_t len, int32_t **ids, size_t *n, char *err, size_t errsz);

/* Concatenated token bytes (special tokens as their text); *out is malloc'd
 * and NUL-terminated. Returns 0, -1 for an out-of-range id, or NN_TOK_ENOMEM. */
int nn_tok_decode(
    const nn_tok_t *t, const int32_t *ids, size_t n, char **out, size_t *out_len, char *err, size_t errsz);

int32_t nn_tok_n_vocab(const nn_tok_t *t);
int nn_tok_is_special(const nn_tok_t *t, int32_t id);
int nn_tok_is_eos(const nn_tok_t *t, int32_t id);

/* End of the pre-tokenizer piece that starts at pos (pos < len, s valid UTF-8). */
size_t nn_pretok_next(const uint8_t *s, size_t len, size_t pos);

/* Streaming detokenizer: withholds bytes until they form complete UTF-8. */
typedef struct nn_detok nn_detok_t;
nn_detok_t *nn_detok_new(const nn_tok_t *t);
/* Off (default): special ids emit nothing. On: their text is emitted. */
void nn_detok_set_render_special(nn_detok_t *d, int on);
/* Sets *text to the newly completed bytes, NUL-terminated and owned by d
 * (valid until the next call), and *len to their length; *text is NULL and
 * *len 0 when nothing is complete yet or the id is out of range. Returns 0, or
 * NN_TOK_ENOMEM with nothing consumed. */
int nn_detok_push(nn_detok_t *d, int32_t id, const char **text, size_t *len);
/* End of stream: emits any withheld bytes as they are. Same contract. */
int nn_detok_flush(nn_detok_t *d, const char **text, size_t *len);
void nn_detok_free(nn_detok_t *d);

#endif /* NN_TOK_H */
