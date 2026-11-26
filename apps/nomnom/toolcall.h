/* toolcall - turns a generated assistant reply into OpenAI tool calls. The
 * model writes each call as <|message_model|>name<|content_invoke_tool_json|>
 * {"name":...,"args":{...}}<|end_message|> (tokenizer_config.json's
 * response_template); text outside those blocks is the reply's content. A
 * malformed or truncated block falls back to plain content. */
#ifndef NN_TOOLCALL_H
#define NN_TOOLCALL_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    char *name, *arguments; /* arguments: the args object as compact JSON */
} nn_tool_call_t;

typedef struct {
    nn_tool_call_t *v;
    size_t n, cap;
} nn_tool_calls_t;

typedef struct {
    int32_t invoke, end_message, content_text, content_thinking, model_marker;
    int mode; /* 0 text, 1 a tool name after <|message_model|>, 2 arguments */
    char *buf;
    size_t len, cap;
    nn_tool_calls_t calls;
} nn_tool_parser_t;

typedef enum {
    NN_TOOL_PASS,     /* the token is ordinary text for the caller's content */
    NN_TOOL_CONSUMED, /* tool syntax: emit nothing */
    NN_TOOL_TEXT,     /* out and out_len hold text of a malformed block to emit as content */
    NN_TOOL_CALL      /* calls.v[calls.n - 1] is a complete call */
} nn_tool_action_t;

void nn_tool_parser_init(nn_tool_parser_t *p,
                         int32_t invoke,
                         int32_t end_message,
                         int32_t content_text,
                         int32_t content_thinking,
                         int32_t model_marker);

/* Consumes the token the callback got. On NN_TOOL_TEXT, *out points at the
 * parser's buffer until the next step. */
nn_tool_action_t
nn_tool_parser_step(nn_tool_parser_t *p, int32_t id, const char *text, size_t len, const char **out, size_t *out_len);

/* Flushes an unfinished block as plain content. */
nn_tool_action_t nn_tool_parser_finish(nn_tool_parser_t *p, const char **out, size_t *out_len);

void nn_tool_parser_free(nn_tool_parser_t *p);

#endif /* NN_TOOLCALL_H */
