/* chat_template - the text-only subset of Inkling-2-Mini's chat_template.jinja
 * (docs/inkling2.md §7), with tool definitions, assistant tool calls and tool
 * results. Image parts have no representation here; callers must reject them
 * before rendering. */
#ifndef NN_CHAT_TEMPLATE_H
#define NN_CHAT_TEMPLATE_H

#include <stddef.h>

#define NN_CHAT_EFFORT_DEFAULT 0.9

typedef struct {
    const char *id;        /* tool_calls[].id, matched by a tool message's tool_call_id */
    const char *name;      /* function.name */
    const char *arguments; /* function.arguments: a JSON object, canonicalized here */
} nn_chat_call_t;

typedef struct {
    const char *role;         /* system, user, assistant or tool */
    const char *content;      /* NULL renders no text part, like a None content */
    const char *const *parts; /* a non-empty content array: one text part each */
    size_t n_parts;
    const char *reasoning;       /* assistant only: a <|content_thinking|> part when non-empty */
    const char *name;            /* assistant and tool: appended to the role token when non-empty */
    const char *tool_call_id;    /* tool: resolves the call's name when name is empty */
    const nn_chat_call_t *calls; /* assistant only: tool calls, rendered after the content */
    size_t n_calls;
} nn_chat_turn_t;

typedef struct {
    const char *json; /* one tool definition object as received */
} nn_chat_tool_t;

/* Effort value of a named level (none, minimal, low, medium, high, xhigh,
 * max; surrounding whitespace ignored). 0, or -1 when the name is unknown. */
int nn_chat_effort(const char *level, double *out);

/* A named level or a number. 0, or -1 when s is neither. */
int nn_chat_effort_value(const char *s, double *out);

/* Render like apply_chat_template(messages, tools=tools,
 * reasoning_effort=effort). The template ignores add_generation_prompt, so
 * there is no such parameter. Returns a malloc'd string, or NULL with err set
 * (unknown role, effort outside [0, 0.99], no messages, a tool without a name,
 * arguments that are not a JSON object). */
char *nn_chat_format_ex(const nn_chat_turn_t *msgs,
                        size_t n,
                        double effort,
                        const nn_chat_tool_t *tools,
                        size_t n_tools,
                        char *err,
                        size_t errsz);

/* nn_chat_format_ex with no tools. */
char *nn_chat_format(const nn_chat_turn_t *msgs, size_t n, double effort, char *err, size_t errsz);

#endif /* NN_CHAT_TEMPLATE_H */
