#include "tok/chat_template.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char *p;
    size_t len, cap;
    int oom;
} sbuf_t;

static void put(sbuf_t *b, const char *s) {
    const size_t n = strlen(s);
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
    memcpy(b->p + b->len, s, n + 1);
    b->len += n;
}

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

static void put_part(sbuf_t *b, const char *rtok, const char *name, const char *kind, const char *text) {
    put(b, rtok);
    put(b, name);
    put(b, kind);
    put(b, text);
    put(b, "<|end_message|>");
}

char *nn_chat_format(const nn_chat_turn_t *msgs, size_t n, double effort, char *err, size_t errsz) {
    if (n == 0) {
        if (err && errsz) snprintf(err, errsz, "cannot render an empty conversation");
        return NULL;
    }
    if (!(effort >= 0.0 && effort <= 0.99)) {
        if (err && errsz) snprintf(err, errsz, "reasoning effort must be in [0.0, 0.99]");
        return NULL;
    }
    char eff[40], effort_line[96];
    effort_text(effort, eff, sizeof eff);
    snprintf(effort_line, sizeof effort_line,
             "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>", eff);
    sbuf_t b = {0};
    put(&b, "");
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
        if (!effort_done && strcmp(m->role, "system") != 0) {
            put(&b, effort_line);
            effort_done = 1;
        }
        const char *name = (assistant || strcmp(m->role, "tool") == 0) && m->name ? m->name : "";
        const int thinking = assistant && m->reasoning && *m->reasoning;
        if (thinking) put_part(&b, rtok, name, "<|content_thinking|>", m->reasoning);
        if (m->content && (*m->content || !thinking)) put_part(&b, rtok, name, "<|content_text|>", m->content);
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
