#ifndef NN_CONVERT_TOK_H
#define NN_CONVERT_TOK_H

#include <stddef.h>
#include <stdint.h>

/* Builds the tokenizer blob (src/tok/tokenizer.h) from <dir>/tiktoken/tokenizer.model,
 * tokenizer_config.json and generation_config.json, and checks it opens. Returns 1 with
 * *blob malloc'd, 0 when the directory has no tiktoken/tokenizer.model, or -1 after
 * printing the reason. */
int convert_tok(const char *dir, uint8_t **blob, size_t *len);

#endif
