#include "toolcall.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/json_dom.h"

static int append(nn_tool_parser_t *p, const char *s, size_t n) {
    if (p->len + n + 1 > p->cap) {
        size_t cap = p->cap ? p->cap : 256;
        while (p->len + n + 1 > cap) cap *= 2;
        char *q = realloc(p->buf, cap);
        if (!q) return -1;
        p->buf = q;
        p->cap = cap;
    }
    memcpy(p->buf + p->len, s, n);
    p->len += n;
    p->buf[p->len] = 0;
    return 0;
}

static int add_call(nn_tool_parser_t *p, const char *name, const char *args) {
    if (p->calls.n == p->calls.cap) {
        const size_t cap = p->calls.cap ? p->calls.cap * 2 : 4;
        nn_tool_call_t *v = realloc(p->calls.v, cap * sizeof *v);
        if (!v) return -1;
        p->calls.v = v;
        p->calls.cap = cap;
    }
    char *n = malloc(strlen(name) + 1), *a = malloc(strlen(args) + 1);
    if (!n || !a) {
        free(n);
        free(a);
        return -1;
    }
    strcpy(n, name);
    strcpy(a, args);
    p->calls.v[p->calls.n++] = (nn_tool_call_t){n, a};
    return 0;
}

/* Parses the buffered {"name":...,"args":{...}} block. 0 when it became a call. */
static int finish_call(nn_tool_parser_t *p) {
    nn_jdom_t *v = NULL;
    char err[128];
    int rc = -1;
    if (nn_jdom_parse(p->buf, p->len, &v, err, sizeof err) != 0) return -1;
    if (v->type != NN_JDOM_OBJ) goto out;
    const nn_jdom_t *name = nn_jdom_get(v, "name"), *args = nn_jdom_get(v, "args");
    if (!name || name->type != NN_JDOM_STR || !args || args->type != NN_JDOM_OBJ) goto out;
    size_t alen = 0;
    char *atext = nn_jdom_dump(args, 0, &alen, err, sizeof err);
    if (!atext) goto out;
    rc = add_call(p, name->text, atext);
    free(atext);
out:
    nn_jdom_free(v);
    return rc;
}

void nn_tool_parser_init(nn_tool_parser_t *p,
                         int32_t invoke,
                         int32_t end_message,
                         int32_t content_text,
                         int32_t content_thinking,
                         int32_t model_marker) {
    memset(p, 0, sizeof *p);
    p->invoke = invoke;
    p->end_message = end_message;
    p->content_text = content_text;
    p->content_thinking = content_thinking;
    p->model_marker = model_marker;
}

static nn_tool_action_t flush(nn_tool_parser_t *p, const char **out, size_t *out_len) {
    p->mode = 0;
    if (!p->len) return NN_TOOL_CONSUMED;
    *out = p->buf;
    *out_len = p->len;
    p->len = 0;
    return NN_TOOL_TEXT;
}

nn_tool_action_t
nn_tool_parser_step(nn_tool_parser_t *p, int32_t id, const char *text, size_t len, const char **out, size_t *out_len) {
    *out = NULL;
    *out_len = 0;
    const int marker = id == p->invoke || id == p->end_message || id == p->content_text || id == p->content_thinking ||
                       id == p->model_marker;
    if (marker && len && append(p, text, len) != 0) return NN_TOOL_CONSUMED;
    if (id == p->invoke) {
        const size_t n = p->mode == 1 ? 0 : p->len;
        p->mode = 2;
        p->len = 0;
        if (n) {
            *out = p->buf;
            *out_len = n;
            return NN_TOOL_TEXT;
        }
        return NN_TOOL_CONSUMED;
    }
    if (id == p->model_marker) {
        const size_t n = p->len;
        p->mode = 1;
        p->len = 0;
        if (n) {
            *out = p->buf;
            *out_len = n;
            return NN_TOOL_TEXT;
        }
        return NN_TOOL_CONSUMED;
    }
    if (p->mode == 2 && id == p->end_message) {
        const int rc = finish_call(p);
        if (rc == 0) {
            p->mode = 0;
            p->len = 0;
            return NN_TOOL_CALL;
        }
        return flush(p, out, out_len);
    }
    if (id == p->content_text || id == p->content_thinking) {
        if (p->mode != 0) return flush(p, out, out_len);
    }
    if (marker) {
        if (p->mode == 0) {
            const size_t n = p->len;
            p->len = 0;
            if (n) {
                *out = p->buf;
                *out_len = n;
                return NN_TOOL_TEXT;
            }
        }
        return NN_TOOL_CONSUMED;
    }
    if (p->mode != 0) {
        if (len && append(p, text, len) != 0) return NN_TOOL_CONSUMED;
        return NN_TOOL_CONSUMED;
    }
    return NN_TOOL_PASS;
}

nn_tool_action_t nn_tool_parser_finish(nn_tool_parser_t *p, const char **out, size_t *out_len) {
    *out = NULL;
    *out_len = 0;
    if (p->mode != 0) return flush(p, out, out_len);
    return NN_TOOL_CONSUMED;
}

void nn_tool_parser_free(nn_tool_parser_t *p) {
    for (size_t i = 0; i < p->calls.n; i++) {
        free(p->calls.v[i].name);
        free(p->calls.v[i].arguments);
    }
    free(p->calls.v);
    free(p->buf);
    memset(p, 0, sizeof *p);
}
