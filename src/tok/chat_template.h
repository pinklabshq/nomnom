/* chat_template - the text-only subset of Inkling-2-Mini's chat_template.jinja
 * (docs/inkling2.md §7). Tool declarations, tool calls and image parts have
 * no representation here; callers must reject them before rendering. */
#ifndef NN_CHAT_TEMPLATE_H
#define NN_CHAT_TEMPLATE_H

#include <stddef.h>

#define NN_CHAT_EFFORT_DEFAULT 0.9

typedef struct {
    const char *role;      /* system, user, assistant or tool */
    const char *content;   /* NULL renders no text part, like a None content */
    const char *reasoning; /* assistant only: a <|content_thinking|> part when non-empty */
    const char *name;      /* assistant and tool: appended to the role token when non-empty */
} nn_chat_turn_t;

/* Effort value of a named level (none, minimal, low, medium, high, xhigh,
 * max; surrounding whitespace ignored). 0, or -1 when the name is unknown. */
int nn_chat_effort(const char *level, double *out);

/* Render like apply_chat_template(messages, reasoning_effort=effort). The
 * template ignores add_generation_prompt, so there is no such parameter.
 * Returns a malloc'd string, or NULL with err set (unknown role, effort
 * outside [0, 0.99], no messages). */
char *nn_chat_format(const nn_chat_turn_t *msgs, size_t n, double effort, char *err, size_t errsz);

#endif /* NN_CHAT_TEMPLATE_H */
