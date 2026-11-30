/* tok_build - the tokenizer blob (src/tok/tokenizer.h) built from a Hugging
 * Face checkpoint directory. */
#ifndef NN_TOK_BUILD_H
#define NN_TOK_BUILD_H

#include <stddef.h>
#include <stdint.h>

/* Builds the blob from <dir>/tiktoken/tokenizer.model, tokenizer_config.json
 * (added special tokens) and generation_config.json (eos ids), and checks that
 * it opens. Returns 1 with *blob malloc'd, 0 when the directory has no
 * tiktoken/tokenizer.model, or -1 with err set. */
int nn_tok_build(const char *dir, uint8_t **blob, size_t *len, char *err, size_t errlen);

#endif /* NN_TOK_BUILD_H */
