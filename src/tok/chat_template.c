#include "tok/chat_template.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/json_dom.h"

typedef struct {
    char *p;
    size_t len, cap;
    int oom;
} sbuf_t;

static void putn(sbuf_t *b, const char *s, size_t n) {
    if (b->oom) return;
    if (b->len + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 1024;
        while (b->len + n + 1 > cap) cap *= 2;
        char *p = realloc(b->p, cap);
        if (!p) {
            b->oom = 1;
            return;
        }
        b->p = p;
        b->cap = cap;
    }
    memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = 0;
}

static void put(sbuf_t *b, const char *s) { putn(b, s, strlen(s)); }

static const struct {
    const char *name;
    double value;
} levels[] = {{"none", 0.0}, {"minimal", 0.1}, {"low", 0.2}, {"medium", 0.7},
              {"high", 0.9}, {"xhigh", 0.99},  {"max", 0.99}};

int nn_chat_effort(const char *level, double *out) {
    while (isspace((unsigned char)*level)) level++;
    size_t n = strlen(level);
    while (n && isspace((unsigned char)level[n - 1])) n--;
    for (size_t i = 0; i < sizeof levels / sizeof levels[0]; i++)
        if (strlen(levels[i].name) == n && memcmp(levels[i].name, level, n) == 0) {
            *out = levels[i].value;
            return 0;
        }
    return -1;
}

int nn_chat_effort_value(const char *s, double *out) {
    if (!s || nn_chat_effort(s, out) == 0) return s ? 0 : -1;
    char *end;
    const double v = strtod(s, &end);
    if (end == s || *end) return -1;
    *out = v;
    return 0;
}

/* Jinja prints a float with Python's repr: the shortest digits that read back
 * to the same double. In [0, 0.99] that is C's %g at the shortest round-trip
 * precision, since both switch to an exponent below 1e-4 the same way. */
static void effort_text(double v, char *buf, size_t n) {
    if (v == 0.0) {
        snprintf(buf, n, "0");
        return;
    }
    for (int p = 1; p <= 17; p++) {
        snprintf(buf, n, "%.*g", p, v);
        if (strtod(buf, NULL) == v) return;
    }
}

static const char *role_token(const char *role) {
    static const char *const map[][2] = {{"user", "<|message_user|>"},
                                         {"assistant", "<|message_model|>"},
                                         {"system", "<|message_system|>"},
                                         {"tool", "<|message_tool|>"}};
    for (size_t i = 0; role && i < 4; i++)
        if (strcmp(role, map[i][0]) == 0) return map[i][1];
    return NULL;
}

static int tool_name_ok(const char *s, size_t n) {
    if (!n || n > 64) return 0;
    for (size_t i = 0; i < n; i++) {
        const unsigned char c = (unsigned char)s[i];
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' ||
              c == '.'))
            return 0;
    }
    return 1;
}

static void put_part(sbuf_t *b, const char *rtok, const char *name, const char *kind, const char *text) {
    put(b, rtok);
    put(b, name);
    put(b, kind);
    put(b, text);
    put(b, "<|end_message|>");
}

static int put_json(sbuf_t *b, const nn_jdom_t *v, int sort_keys, char *err, size_t errsz) {
    size_t n = 0;
    char *s = nn_jdom_dump(v, sort_keys, &n, err, errsz);
    if (!s) return -1;
    putn(b, s, n);
    free(s);
    return 0;
}

static int put_string(sbuf_t *b, const char *s, char *err, size_t errsz) {
    nn_jdom_t v = {.type = NN_JDOM_STR, .text = (char *)s, .text_len = strlen(s)};
    return put_json(b, &v, 0, err, errsz);
}

static int text_cmp(const char *a, size_t an, const char *b, size_t bn) {
    const size_t n = an < bn ? an : bn;
    const int c = memcmp(a, b, n);
    if (c) return c;
    return an < bn ? -1 : an > bn;
}

static int tool_spec(sbuf_t *b, const char *json, char *err, size_t errsz) {
    nn_jdom_t *tool = NULL;
    if (nn_jdom_parse(json, strlen(json), &tool, err, errsz) != 0) return -1;
    if (tool->type != NN_JDOM_OBJ) {
        nn_jdom_free(tool);
        snprintf(err, errsz, "a tool must be a JSON object");
        return -1;
    }
    const nn_jdom_t *fn = nn_jdom_get(tool, "function");
    if (!fn) fn = tool;
    if (fn->type != NN_JDOM_OBJ) {
        nn_jdom_free(tool);
        snprintf(err, errsz, "a tool's function must be an object");
        return -1;
    }
    const nn_jdom_t *name = nn_jdom_get(fn, "name");
    if (!name || name->type != NN_JDOM_STR) {
        nn_jdom_free(tool);
        snprintf(err, errsz, "a tool has no name");
        return -1;
    }
    if (!tool_name_ok(name->text, name->text_len)) {
        snprintf(err, errsz, "tool name '%s' must match [a-zA-Z0-9_.-]{1,64}", name->text);
        nn_jdom_free(tool);
        return -1;
    }
    const nn_jdom_t *description = nn_jdom_get(fn, "description");
    const nn_jdom_t *parameters = nn_jdom_get(fn, "parameters");
    const nn_jdom_t *type = nn_jdom_get(tool, "type");
    int rc = 0;
    put(b, "{\"description\":");
    if (description && nn_jdom_truthy(description)) rc = put_json(b, description, 1, err, errsz);
    else put(b, "\"\"");
    if (rc == 0) {
        put(b, ",\"name\":");
        rc = put_json(b, name, 1, err, errsz);
    }
    if (rc == 0) {
        put(b, ",\"parameters\":");
        if (parameters && nn_jdom_truthy(parameters)) rc = put_json(b, parameters, 1, err, errsz);
        else put(b, "{}");
    }
    if (rc == 0) {
        put(b, ",\"type\":");
        if (type && nn_jdom_truthy(type)) rc = put_json(b, type, 1, err, errsz);
        else put(b, "\"function\"");
    }
    if (rc == 0) put(b, "}");
    nn_jdom_free(tool);
    return rc;
}

static const char *tool_name_for_id(const nn_chat_turn_t *msgs, size_t n, const char *id) {
    const char *name = NULL;
    for (size_t i = 0; i < n; i++) {
        if (strcmp(msgs[i].role ? msgs[i].role : "", "assistant") != 0) continue;
        for (size_t k = 0; k < msgs[i].n_calls; k++) {
            const nn_chat_call_t *tc = &msgs[i].calls[k];
            if (tc->id && strcmp(tc->id, id) == 0 && tc->name) name = tc->name;
        }
    }
    return name;
}

static int put_call(sbuf_t *b, const nn_chat_call_t *c, char *err, size_t errsz) {
    if (!c->name) {
        snprintf(err, errsz, "a tool call has no function name");
        return -1;
    }
    if (!tool_name_ok(c->name, strlen(c->name))) {
        snprintf(err, errsz, "tool call name '%s' must match [a-zA-Z0-9_.-]{1,64}", c->name);
        return -1;
    }
    nn_jdom_t *args = NULL;
    const char *json = c->arguments && *c->arguments ? c->arguments : "{}";
    if (nn_jdom_parse(json, strlen(json), &args, err, errsz) != 0) return -1;
    if (args->type != NN_JDOM_OBJ) {
        nn_jdom_free(args);
        snprintf(err, errsz, "tool call arguments must be a JSON object");
        return -1;
    }
    int rc = 0;
    put(b, "<|message_model|>");
    put(b, c->name);
    put(b, "<|content_invoke_tool_json|>{\"name\":");
    if ((rc = put_string(b, c->name, err, errsz)) == 0) put(b, ",\"args\":{");
    if (rc == 0 && args->n) {
        size_t *order = malloc(args->n * sizeof *order);
        if (!order) {
            snprintf(err, errsz, "out of memory");
            rc = -1;
        } else {
            for (size_t i = 0; i < args->n; i++) order[i] = i;
            for (size_t i = 1; i < args->n; i++) {
                const size_t x = order[i];
                size_t j = i;
                while (j && text_cmp(args->keys[order[j - 1]], args->keylens[order[j - 1]], args->keys[x],
                                     args->keylens[x]) > 0) {
                    order[j] = order[j - 1];
                    j--;
                }
                order[j] = x;
            }
            for (size_t k = 0; k < args->n && rc == 0; k++) {
                const size_t i = order[k];
                if (k) put(b, ",");
                nn_jdom_t key = {.type = NN_JDOM_STR, .text = args->keys[i], .text_len = args->keylens[i]};
                if ((rc = put_json(b, &key, 0, err, errsz)) == 0) {
                    put(b, ":");
                    rc = put_json(b, args->items[i], 0, err, errsz);
                }
            }
            free(order);
        }
    }
    if (rc == 0) put(b, "}}<|end_message|>");
    nn_jdom_free(args);
    return rc;
}

char *nn_chat_format_ex(const nn_chat_turn_t *msgs,
                        size_t n,
                        double effort,
                        const nn_chat_tool_t *tools,
                        size_t n_tools,
                        char *err,
                        size_t errsz) {
    if (n == 0) {
        if (err && errsz) snprintf(err, errsz, "cannot render an empty conversation");
        return NULL;
    }
    if (!(effort >= 0.0 && effort <= 0.99)) {
        if (err && errsz) snprintf(err, errsz, "reasoning effort must be in [0.0, 0.99]");
        return NULL;
    }
    if (n_tools && !tools) {
        if (err && errsz) snprintf(err, errsz, "chat render: tools is NULL");
        return NULL;
    }
    char eff[40], effort_line[96];
    effort_text(effort, eff, sizeof eff);
    snprintf(effort_line, sizeof effort_line,
             "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>", eff);
    sbuf_t b = {0};
    put(&b, "");
    if (n_tools) {
        put(&b, "<|message_system|>tool_declare<|content_xml|>[");
        for (size_t i = 0; i < n_tools && !b.oom; i++) {
            if (i) put(&b, ",");
            if (tool_spec(&b, tools[i].json ? tools[i].json : "null", err, errsz) != 0) {
                free(b.p);
                return NULL;
            }
        }
        put(&b, "]<|end_message|>");
    }
    int effort_done = 0;
    for (size_t i = 0; i < n; i++) {
        const nn_chat_turn_t *m = &msgs[i];
        const char *rtok = role_token(m->role);
        if (!rtok) {
            free(b.p);
            if (err && errsz)
                snprintf(err, errsz, "unknown message role '%s' at message %zu", m->role ? m->role : "(null)", i);
            return NULL;
        }
        const int assistant = strcmp(m->role, "assistant") == 0;
        const int tool = strcmp(m->role, "tool") == 0;
        if (!effort_done && strcmp(m->role, "system") != 0) {
            put(&b, effort_line);
            effort_done = 1;
        }
        const char *name = "";
        if (tool && m->name && *m->name) name = m->name;
        else if (tool && m->tool_call_id && *m->tool_call_id) {
            const char *found = tool_name_for_id(msgs, n, m->tool_call_id);
            if (found) name = found;
        } else if (assistant && m->name && *m->name) name = m->name;
        const int thinking = assistant && m->reasoning && *m->reasoning;
        const int calls = assistant && m->n_calls > 0;
        if (thinking) put_part(&b, rtok, name, "<|content_thinking|>", m->reasoning);
        if (m->parts) {
            for (size_t k = 0; k < m->n_parts; k++) put_part(&b, rtok, name, "<|content_text|>", m->parts[k]);
        } else if (m->content && (*m->content || !(assistant && (calls || thinking)))) {
            put_part(&b, rtok, name, "<|content_text|>", m->content);
        }
        if (calls) {
            if (m->name && *m->name) {
                for (size_t k = 0; k < m->n_calls; k++)
                    if (!m->calls[k].name || strcmp(m->name, m->calls[k].name) != 0) {
                        free(b.p);
                        if (err && errsz)
                            snprintf(err, errsz, "assistant name '%s' does not match its tool call", m->name);
                        return NULL;
                    }
            }
            for (size_t k = 0; k < m->n_calls; k++)
                if (put_call(&b, &m->calls[k], err, errsz) != 0) {
                    free(b.p);
                    return NULL;
                }
        }
        if (assistant) put(&b, "<|content_model_end_sampling|>");
    }
    if (!effort_done) put(&b, effort_line);
    if (b.oom) {
        free(b.p);
        if (err && errsz) snprintf(err, errsz, "chat render: out of memory");
        return NULL;
    }
    return b.p;
}

char *nn_chat_format(const nn_chat_turn_t *msgs, size_t n, double effort, char *err, size_t errsz) {
    return nn_chat_format_ex(msgs, n, effort, NULL, 0, err, errsz);
}
