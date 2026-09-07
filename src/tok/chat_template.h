/* chat_template - built-in prompt templates (roles system/user/assistant). */
#ifndef NN_CHAT_TEMPLATE_H
#define NN_CHAT_TEMPLATE_H

#include <stddef.h>
#include "nomnom/nomnom.h"   /* nn_chat_msg_t */

/* ids match the TOK1 blob's chat_template field (nn_tok_chat_template) */
typedef enum {
    NN_CHAT_CHATML  = 0,
    NN_CHAT_LLAMA3  = 1,
    NN_CHAT_LLAMA2  = 2,
    NN_CHAT_GEMMA   = 3,
    NN_CHAT_PHI3    = 4,
    NN_CHAT_MISTRAL = 5,
} nn_chat_template_t;

/* Render like tokenizer.apply_chat_template(messages, tokenize=False,
 * add_generation_prompt=...). Returns a malloc'd string (caller frees) or
 * NULL with err set (unimplemented template, unsupported role). */
char *nn_chat_render_id(int tmpl, const nn_chat_msg_t *msgs, size_t n,
                        int add_generation_prompt, char *err, size_t errsz);

#endif /* NN_CHAT_TEMPLATE_H */
