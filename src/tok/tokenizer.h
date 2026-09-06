/* tok - byte-level BPE tokenizer loaded from the artifact's TOK1 blob.
 *
 * Encode: added tokens matched longest-first on the raw text, then the
 * family pre-tokenizer (Qwen2's regex, hand-implemented over the generated
 * Unicode tables), then per-chunk byte-level BPE with rank merges.
 * Decode: per-id byte-unicode reverse mapping.
 * Streaming detokenizer withholds bytes until the UTF-8 sequence is complete.
 */
#ifndef NN_TOK_H
#define NN_TOK_H

#include <stddef.h>
#include <stdint.h>

typedef struct nn_tok nn_tok_t;

/* Load from a TOK1 blob (the artifact's tokenizer section). The blob memory
 * must stay alive for the lifetime of the tokenizer (it points into the
 * artifact's mmap). */
int  nn_tok_load(nn_tok_t **out, const void *blob, size_t len, char *err, size_t errsz);
void nn_tok_free(nn_tok_t *t);

/* Encode raw UTF-8 text. out_ids is malloc'd (caller frees). */
int  nn_tok_encode(const nn_tok_t *t, const char *text, size_t len,
                   int32_t **out_ids, size_t *out_n, char *err, size_t errsz);

/* Decode ids to raw bytes (malloc'd, caller frees). */
int  nn_tok_decode(const nn_tok_t *t, const int32_t *ids, size_t n,
                   unsigned char **out, size_t *out_len, char *err, size_t errsz);

/* Streaming detokenizer */
typedef struct nn_detok nn_detok_t;
nn_detok_t *nn_detok_new(const nn_tok_t *t);
/* Push one id; returns the newly completed bytes (valid until the next
 * push, length in *out_len when non-NULL) or NULL when nothing new is complete yet. */
const char *nn_detok_push(nn_detok_t *d, int32_t id, size_t *out_len);
/* Force-flush any withheld bytes (end of stream). */
const char *nn_detok_flush(nn_detok_t *d, size_t *out_len);
void nn_detok_free(nn_detok_t *d);

/* chatml: render a conversation; roles are "system"/"user"/"assistant" */
char *nn_chat_render_chatml(const char *system_prompt,
                            const char *const *roles, const char *const *contents,
                            size_t n);

/* specials */
int32_t nn_tok_bos(const nn_tok_t *t);
int32_t nn_tok_eos(const nn_tok_t *t);        /* first eos, -1 if none */
int      nn_tok_is_eos(const nn_tok_t *t, int32_t id);

#endif /* NN_TOK_H */
