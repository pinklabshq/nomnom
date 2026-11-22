/* tok - byte-level BPE tokenizer loaded from the artifact's TOK1 blob.
 *
 * Encode: the raw text is split on added tokens (leftmost-longest), each plain
 * segment is NFC-normalized, pre-tokenized (Qwen2 regex, hand-implemented over
 * generated Unicode tables) and byte-level BPE'd with HF's merge order.
 * Decode: per-id raw bytes through the GPT-2 byte<->unicode reverse map.
 * Streaming detokenizer withholds bytes until the UTF-8 sequence is complete.
 * All functions taking a const nn_tok_t are safe to call concurrently.
 */
#ifndef NN_TOK_H
#define NN_TOK_H

#include <stddef.h>
#include <stdint.h>

typedef struct nn_tok nn_tok_t;

/* TOK1 blob, little-endian, loadable with zero JSON parsing:
 *   u32  magic 'TOK1'
 *   u32  version = 1
 *   u32  kind            0 = byte-level BPE, 1 = SentencePiece BPE
 *   u32  pre_tokenizer   0 = QWEN2, 1 = GPT2_BYTELEVEL, 2 = LLAMA3,
 *                        3 = SPM_METASPACE
 *   u32  byte_level      1 = GPT-2 byte<->unicode byte-level decoding
 *   u32  chat_template   0 = chatml, 1 = llama3, 2 = llama2, 3 = gemma,
 *                        4 = phi3, 5 = mistral
 *   i32  bos_id          -1 = none
 *   u32  n_eos; i32 eos[n_eos]
 *   u32  n_vocab         base vocab entries (ids 0..n_vocab-1)
 *   u32  n_merges
 *   u32  n_added
 *   u32  template_len    chat template text bytes (0 = none)
 *   u32  merge_left[n_merges]; u32 merge_right[n_merges]
 *   u32  added[n_added]        (u32 id, u32 special, u32 arena_off, u32 len)
 *   u32  arena_len
 *   u8   template[template_len]
 *   u8   arena[arena_len]      n_vocab NUL-terminated strings in id order,
 *                              then added-token strings
 */

/* Load from a TOK1 blob (the artifact's tokenizer section). The blob memory
 * must stay alive for the lifetime of the tokenizer (it points into the
 * artifact's mmap). */
int  nn_tok_load(nn_tok_t **out, const void *blob, size_t len, char *err, size_t errsz);
void nn_tok_free(nn_tok_t *t);

/* Encode raw UTF-8 text like AutoTokenizer.encode(text, add_special_tokens=
 * add_special): add_special prepends bos when the family has one. out_ids is
 * malloc'd (caller frees). */
int  nn_tok_encode(const nn_tok_t *t, const char *text, size_t len, int add_special,
                   int32_t **out_ids, size_t *out_n, char *err, size_t errsz);

/* Decode ids to raw bytes (malloc'd, NUL-terminated, caller frees). Special
 * tokens render as their string. */
int  nn_tok_decode(const nn_tok_t *t, const int32_t *ids, size_t n,
                   unsigned char **out, size_t *out_len, char *err, size_t errsz);

/* id space: ids are valid in [0, n_vocab) (base vocab + added tokens). */
int32_t nn_tok_n_vocab(const nn_tok_t *t);
int     nn_tok_id_is_special(const nn_tok_t *t, int32_t id);
/* Raw bytes of one id (not NUL-terminated, may be a partial UTF-8 sequence);
 * NULL for ids out of range. */
const char *nn_tok_piece(const nn_tok_t *t, int32_t id, size_t *len);

int32_t  nn_tok_bos(const nn_tok_t *t);       /* -1 if none */
int32_t  nn_tok_eos(const nn_tok_t *t);       /* first eos, -1 if none */
int      nn_tok_is_eos(const nn_tok_t *t, int32_t id);
uint32_t nn_tok_chat_template(const nn_tok_t *t);   /* family default, nn_chat_template_t */

/* Streaming detokenizer */
typedef struct nn_detok nn_detok_t;
nn_detok_t *nn_detok_new(const nn_tok_t *t);
/* Off (default): special ids emit nothing. On: their string is emitted. */
void nn_detok_set_render_special(nn_detok_t *d, int on);
/* Push one id; returns the newly completed bytes as a NUL-terminated string
 * owned by the detokenizer (valid until the next push/flush; length in
 * *out_len when non-NULL) or NULL when nothing new is complete yet. */
const char *nn_detok_push(nn_detok_t *d, int32_t id, size_t *out_len);
/* Force-flush any withheld bytes (end of stream); same return contract. */
const char *nn_detok_flush(nn_detok_t *d, size_t *out_len);
void nn_detok_free(nn_detok_t *d);

#endif /* NN_TOK_H */
