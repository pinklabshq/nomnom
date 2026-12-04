#include "http.h"

#include <arpa/inet.h>
#include <errno.h>
#include <math.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "util/json.h"
#include "util/json_dom.h"

size_t http_head_end(const char *buf, size_t n) {
    for (size_t i = 3; i < n; i++)
        if (buf[i] == '\n' && buf[i - 1] == '\r' && buf[i - 2] == '\n' && buf[i - 3] == '\r') return i + 1;
    return 0;
}

static int token_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           (c && strchr("!#$%&'*+-.^_`|~", c));
}

/* every line ends in CRLF, so the first "\r" from p starts the line end */
static const char *line_end(const char *p) { return strchr(p, '\r'); }

/* buf[0..n) must end in the blank line; parsed in a NUL-terminated copy so line scans stay in bounds */
int http_parse_head(const char *buf, size_t n, http_req_t *r) {
    memset(r, 0, sizeof *r);
    r->content_length = -1;
    if (n < 4 || n > HTTP_MAX_HEADER || memcmp(buf + n - 4, "\r\n\r\n", 4) != 0 || memchr(buf, 0, n)) return 400;
    for (size_t i = 0; i < n; i++)
        if ((buf[i] == '\r') != (i + 1 < n && buf[i + 1] == '\n') || (i == 0 && buf[0] == '\n')) return 400;
    char copy[HTTP_MAX_HEADER + 1];
    memcpy(copy, buf, n);
    copy[n] = 0;
    const char *p = copy, *end = copy + n - 2;
    const char *eol = line_end(p);
    const char *sp1 = memchr(p, ' ', (size_t)(eol - p));
    if (!sp1 || sp1 == p || sp1 - p >= (long)sizeof r->method) return 400;
    const char *sp2 = memchr(sp1 + 1, ' ', (size_t)(eol - sp1 - 1));
    if (!sp2 || sp2 - sp1 - 1 >= (long)sizeof r->path || sp1[1] != '/') return 400;
    if (eol - sp2 - 1 != 8 || (memcmp(sp2 + 1, "HTTP/1.1", 8) != 0 && memcmp(sp2 + 1, "HTTP/1.0", 8) != 0)) return 400;
    for (const char *q = p; q < sp1; q++)
        if (*q < 'A' || *q > 'Z') return 400;
    memcpy(r->method, p, (size_t)(sp1 - p));
    const char *path_end = memchr(sp1 + 1, '?', (size_t)(sp2 - sp1 - 1));
    if (!path_end) path_end = sp2;
    memcpy(r->path, sp1 + 1, (size_t)(path_end - sp1 - 1));
    for (p = eol + 2; p < end; p = eol + 2) {
        eol = line_end(p);
        const char *colon = memchr(p, ':', (size_t)(eol - p));
        if (!colon || colon == p) return 400;
        for (const char *q = p; q < colon; q++)
            if (!token_char(*q)) return 400;
        const size_t name_len = (size_t)(colon - p);
        const char *v = colon + 1, *ve = eol;
        while (v < ve && (*v == ' ' || *v == '\t')) v++;
        while (ve > v && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
        if (name_len == 17 && strncasecmp(p, "transfer-encoding", 17) == 0) return 501;
        if (name_len == 14 && strncasecmp(p, "content-length", 14) == 0) {
            if (v == ve || ve - v > 18) return 400;
            int64_t len = 0;
            for (const char *q = v; q < ve; q++) {
                if (*q < '0' || *q > '9') return 400;
                len = len * 10 + (*q - '0');
            }
            if (r->content_length >= 0 && r->content_length != len) return 400;
            r->content_length = len;
        }
        if (name_len == 13 && strncasecmp(p, "authorization", 13) == 0) {
            if (r->auth_seen) return 400;
            r->auth_seen = 1;
            const size_t vlen = (size_t)(ve - v);
            if (vlen >= sizeof r->auth) {
                r->auth_overflow = 1;
                r->auth[0] = 0;
            } else {
                memcpy(r->auth, v, vlen);
                r->auth[vlen] = 0;
            }
        }
    }
    return r->content_length > HTTP_MAX_BODY ? 413 : 0;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

/* recv into buf within the deadline: bytes read, 0 when the peer closed, -1 on error, -2 on timeout */
static ssize_t recv_by(int fd, char *buf, size_t n, double deadline) {
    for (;;) {
        const double left = deadline - now_ms();
        if (left <= 0) return -2;
        struct pollfd pf = {fd, POLLIN, 0};
        const int pr = poll(&pf, 1, (int)ceil(left));
        if (pr == 0) return -2;
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        const ssize_t got = recv(fd, buf, n, 0);
        if (got < 0 && (errno == EINTR || errno == EAGAIN)) continue;
        return got;
    }
}

int http_read_request(int fd, int header_ms, int body_ms, http_req_t *r) {
    memset(r, 0, sizeof *r);
    char *buf = malloc(HTTP_MAX_HEADER);
    if (!buf) return 500;
    size_t n = 0, head;
    double deadline = now_ms() + header_ms;
    while (!(head = http_head_end(buf, n))) {
        if (n == HTTP_MAX_HEADER) {
            free(buf);
            return 431;
        }
        const ssize_t got = recv_by(fd, buf + n, HTTP_MAX_HEADER - n, deadline);
        if (got <= 0) {
            free(buf);
            return got == -2 && n ? 408 : -1;
        }
        n += (size_t)got;
    }
    int rc = http_parse_head(buf, head, r);
    if (rc == 0 && r->content_length > 0) {
        const size_t want = (size_t)r->content_length;
        size_t have = n - head < want ? n - head : want;
        if (!(r->body = malloc(want + 1))) rc = 500;
        else memcpy(r->body, buf + head, have);
        deadline = now_ms() + body_ms;
        while (rc == 0 && have < want) {
            const ssize_t got = recv_by(fd, r->body + have, want - have, deadline);
            if (got <= 0) rc = got == -2 ? 408 : -1;
            else have += (size_t)got;
        }
        if (rc == 0) {
            r->body[want] = 0;
            r->body_len = want;
        } else {
            free(r->body);
            r->body = NULL;
        }
    }
    free(buf);
    return rc;
}

void http_put(http_buf_t *b, const char *s, size_t n) {
    if (b->oom) return;
    if (b->len + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 256;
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

void http_printf(http_buf_t *b, const char *fmt, ...) {
    char tmp[512];
    va_list ap;
    va_start(ap, fmt);
    const int n = vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= sizeof tmp) b->oom = 1;
    else http_put(b, tmp, (size_t)n);
}

/* length of the valid UTF-8 sequence at s, 0 if there is none */
static size_t utf8_seq(const unsigned char *s, size_t n) {
    const unsigned c = s[0];
    size_t len;
    unsigned lo = 0x80, hi = 0xBF;
    if (c < 0x80) return 1;
    if (c >= 0xC2 && c <= 0xDF) len = 2;
    else if (c >= 0xE0 && c <= 0xEF) {
        len = 3;
        if (c == 0xE0) lo = 0xA0;
        if (c == 0xED) hi = 0x9F;
    } else if (c >= 0xF0 && c <= 0xF4) {
        len = 4;
        if (c == 0xF0) lo = 0x90;
        if (c == 0xF4) hi = 0x8F;
    } else {
        return 0;
    }
    if (n < len || s[1] < lo || s[1] > hi) return 0;
    for (size_t i = 2; i < len; i++)
        if ((s[i] & 0xC0) != 0x80) return 0;
    return len;
}

void http_put_json_str(http_buf_t *b, const char *s, size_t n) {
    const unsigned char *u = (const unsigned char *)s;
    http_put(b, "\"", 1);
    size_t run = 0; /* bytes copied as they are, flushed lazily */
    for (size_t i = 0; i < n;) {
        const unsigned char c = u[i];
        const char *esc = c == '"'    ? "\\\""
                          : c == '\\' ? "\\\\"
                          : c == '\n' ? "\\n"
                          : c == '\r' ? "\\r"
                          : c == '\t' ? "\\t"
                          : c == '\b' ? "\\b"
                          : c == '\f' ? "\\f"
                                      : NULL;
        char hex[8];
        size_t len = 1;
        if (!esc && (c < 0x20 || c == 0x7F)) {
            snprintf(hex, sizeof hex, "\\u%04x", c);
            esc = hex;
        } else if (!esc && !(len = utf8_seq(u + i, n - i))) {
            esc = "\\ufffd";
            len = 1;
        }
        if (esc) {
            http_put(b, s + i - run, run);
            run = 0;
            http_put(b, esc, strlen(esc));
        } else {
            run += len;
        }
        i += len;
    }
    http_put(b, s + n - run, run);
    http_put(b, "\"", 1);
}

void http_put_usage_event(http_buf_t *b,
                          const char *id,
                          const char *object,
                          long long created,
                          const char *model,
                          int64_t prompt_tokens,
                          int64_t cached_tokens,
                          int64_t completion_tokens) {
    http_printf(b,
                "data: {\"id\":\"%s\",\"object\":\"%s\",\"created\":%lld,\"model\":\"%s\",\"choices\":[],"
                "\"usage\":{\"prompt_tokens\":%lld,\"completion_tokens\":%lld,\"total_tokens\":%lld,"
                "\"prompt_tokens_details\":{\"cached_tokens\":%lld}}}\n\n",
                id, object, created, model, (long long)prompt_tokens, (long long)completion_tokens,
                (long long)(prompt_tokens + completion_tokens), (long long)cached_tokens);
}

typedef struct {
    jl_cursor c;
    char *err;
    size_t errsz;
} jp_t;

static int bad(jp_t *j, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static int bad(jp_t *j, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(j->err, j->errsz, fmt, ap);
    va_end(ap);
    return -1;
}

static int lit(jp_t *j, const char *word) {
    const size_t n = strlen(word);
    if (jl_peek(&j->c) < 0 || (size_t)(j->c.end - j->c.p) < n || memcmp(j->c.p, word, n) != 0) return 0;
    j->c.p += n;
    return 1;
}

static int str(jp_t *j, const char *field, char **out) {
    free(*out);
    *out = NULL;
    if (lit(j, "null")) return 0;
    if (jl_peek(&j->c) != '"') return bad(j, "%s must be a string", field);
    const jl_cursor save = j->c;
    size_t n = 0;
    if (jl_parse_string(&j->c, NULL, 0, &n) != -2) return bad(j, "malformed string in %s", field);
    if (!(*out = malloc(n + 1))) return bad(j, "out of memory");
    j->c = save;
    if (jl_parse_string(&j->c, *out, n + 1, &n) != 0) return bad(j, "malformed string in %s", field);
    if (strlen(*out) != n) return bad(j, "%s contains a NUL character", field);
    return 0;
}

static int num(jp_t *j, const char *field, double *out, double lo, double hi) {
    if (lit(j, "null")) return 0;
    double d;
    if (jl_parse_num(&j->c, NULL, &d, NULL) != 0) return bad(j, "%s must be a number", field);
    if (!isfinite(d) || d < lo || d > hi) return bad(j, "%s must be in [%.10g, %.10g]", field, lo, hi);
    *out = d;
    return 0;
}

static int integer(jp_t *j, const char *field, int64_t *out, double lo, double hi) {
    double d = NAN;
    if (num(j, field, &d, lo, hi) != 0) return -1;
    if (isnan(d)) return 0;
    if (d != floor(d)) return bad(j, "%s must be an integer", field);
    *out = (int64_t)d;
    return 0;
}

static int boolean(jp_t *j, const char *field, int *out) {
    if (lit(j, "true")) *out = 1;
    else if (lit(j, "false")) *out = 0;
    else if (!lit(j, "null")) return bad(j, "%s must be a boolean", field);
    return 0;
}

/* 1 if the next value is null or an empty array (consumed), 0 if it is something else (not consumed) */
static int absent(jp_t *j) {
    if (lit(j, "null")) return 1;
    const jl_cursor save = j->c;
    if (jl_expect(&j->c, '[') == 0 && jl_expect(&j->c, ']') == 0) return 1;
    j->c = save;
    return 0;
}

/* calls field(j, key, ctx) for each member of an object; field consumes the value */
static int object(jp_t *j, const char *what, int (*field)(jp_t *, const char *, void *), void *ctx) {
    if (jl_expect(&j->c, '{') != 0) return bad(j, "%s must be an object", what);
    if (jl_peek(&j->c) == '}') return jl_expect(&j->c, '}');
    for (;;) {
        char *key = NULL;
        if (str(j, "a key", &key) != 0 || !key) {
            free(key);
            return bad(j, "malformed object in %s", what);
        }
        const int rc = jl_expect(&j->c, ':') != 0 ? bad(j, "malformed object in %s", what) : field(j, key, ctx);
        free(key);
        if (rc != 0) return -1;
        const int ch = jl_peek(&j->c);
        if (ch != '}' && ch != ',') return bad(j, "malformed object in %s", what);
        j->c.p++;
        if (ch == '}') return 0;
    }
}

/* calls item(j, ctx) for each element of an array */
static int array(jp_t *j, const char *what, int (*item)(jp_t *, void *), void *ctx) {
    if (jl_expect(&j->c, '[') != 0) return bad(j, "%s must be an array", what);
    if (jl_peek(&j->c) == ']') return jl_expect(&j->c, ']');
    for (;;) {
        if (item(j, ctx) != 0) return -1;
        const int ch = jl_peek(&j->c);
        if (ch != ']' && ch != ',') return bad(j, "malformed array in %s", what);
        j->c.p++;
        if (ch == ']') return 0;
    }
}

static int skip(jp_t *j) {
    if (jl_skip_value(&j->c) != 0) return bad(j, "malformed JSON");
    return 0;
}

/* Copies the next JSON value as text, validated by the JSON tree parser, which
 * rejects what jl_skip_value lets through inside objects. */
static int span(jp_t *j, const char *field, char **out, int object_only) {
    free(*out);
    *out = NULL;
    jl_skip_ws(&j->c);
    const char *start = j->c.p;
    if (jl_skip_value(&j->c) != 0) return bad(j, "%s must be a JSON value", field);
    const size_t n = (size_t)(j->c.p - start);
    nn_jdom_t *v = NULL;
    char err[128];
    if (nn_jdom_parse(start, n, &v, err, sizeof err) != 0) return bad(j, "%s: %s", field, err);
    const int ok = !object_only || v->type == NN_JDOM_OBJ;
    nn_jdom_free(v);
    if (!ok) return bad(j, "%s must be a JSON object", field);
    if (!(*out = malloc(n + 1))) return bad(j, "out of memory");
    memcpy(*out, start, n);
    (*out)[n] = 0;
    return 0;
}

typedef struct {
    char *type, *text;
} part_t;

static int part_field(jp_t *j, const char *key, void *ctx) {
    part_t *p = ctx;
    if (!strcmp(key, "type")) return str(j, "a content part's type", &p->type);
    if (!strcmp(key, "text")) return str(j, "a content part's text", &p->text);
    return skip(j);
}

static int content_part(jp_t *j, void *ctx) {
    http_msg_t *m = ctx;
    part_t p = {0};
    int rc = object(j, "a content part", part_field, &p);
    if (rc == 0 && (!p.type || strcmp(p.type, "text") != 0))
        rc = bad(j, "content part type '%s' is not supported; only text is", p.type ? p.type : "(missing)");
    if (rc == 0) {
        if (!p.text && !(p.text = strdup(""))) rc = bad(j, "out of memory");
        if (rc == 0) {
            char **parts = realloc(m->parts, (m->n_parts + 1) * sizeof *parts);
            if (!parts) rc = bad(j, "out of memory");
            else {
                m->parts = parts;
                m->parts[m->n_parts++] = p.text;
                p.text = NULL;
            }
        }
    }
    free(p.type);
    free(p.text);
    return rc;
}

static int call_function_field(jp_t *j, const char *key, void *ctx) {
    http_tool_call_t *c = ctx;
    if (!strcmp(key, "name")) return str(j, "function.name", &c->name);
    if (!strcmp(key, "arguments")) {
        if (absent(j)) {
            free(c->arguments);
            c->arguments = NULL;
            return 0;
        }
        if (jl_peek(&j->c) == '"') return str(j, "function.arguments", &c->arguments);
        return span(j, "function.arguments", &c->arguments, 1);
    }
    return skip(j);
}

static int call_field(jp_t *j, const char *key, void *ctx) {
    http_tool_call_t *c = ctx;
    if (!strcmp(key, "id")) return str(j, "tool_calls.id", &c->id);
    if (!strcmp(key, "type")) {
        char *type = NULL;
        if (str(j, "tool_calls.type", &type) != 0) return -1;
        const int rc = type && strcmp(type, "function") ? bad(j, "tool_calls.type '%s' is not supported", type) : 0;
        free(type);
        return rc;
    }
    if (!strcmp(key, "function")) return object(j, "tool_calls.function", call_function_field, c);
    return skip(j);
}

static int call_item(jp_t *j, void *ctx) {
    http_msg_t *m = ctx;
    http_tool_call_t *c = realloc(m->calls, (m->n_calls + 1) * sizeof *c);
    if (!c) return bad(j, "out of memory");
    m->calls = c;
    c = &m->calls[m->n_calls++];
    memset(c, 0, sizeof *c);
    return object(j, "a tool call", call_field, c);
}

static void free_parts(http_msg_t *m) {
    for (size_t i = 0; i < m->n_parts; i++) free(m->parts[i]);
    free(m->parts);
    m->parts = NULL;
    m->n_parts = 0;
}

static void free_calls(http_msg_t *m) {
    for (size_t i = 0; i < m->n_calls; i++) {
        free(m->calls[i].id);
        free(m->calls[i].name);
        free(m->calls[i].arguments);
    }
    free(m->calls);
    m->calls = NULL;
    m->n_calls = 0;
}

static int msg_field(jp_t *j, const char *key, void *ctx) {
    http_msg_t *m = ctx;
    if (!strcmp(key, "role")) return str(j, "role", &m->role);
    if (!strcmp(key, "content")) {
        free(m->content);
        m->content = NULL;
        free_parts(m);
        if (jl_peek(&j->c) != '[') return str(j, "content", &m->content);
        return array(j, "content", content_part, m);
    }
    if (!strcmp(key, "name")) return str(j, "name", &m->name);
    if (!strcmp(key, "tool_call_id")) return str(j, "tool_call_id", &m->tool_call_id);
    if (!strcmp(key, "reasoning_content")) return str(j, "reasoning_content", &m->reasoning);
    if (!strcmp(key, "tool_calls")) {
        free_calls(m);
        if (absent(j)) return 0;
        return array(j, "tool_calls", call_item, m);
    }
    if (!strcmp(key, "function_call") || !strcmp(key, "audio"))
        return absent(j) ? 0 : bad(j, "%s in messages is not supported", key);
    return skip(j);
}

static int message(jp_t *j, void *ctx) {
    http_gen_req_t *r = ctx;
    if (r->n_msgs % 16 == 0) {
        http_msg_t *m = realloc(r->msgs, (r->n_msgs + 16) * sizeof *m);
        if (!m) return bad(j, "out of memory");
        r->msgs = m;
    }
    http_msg_t *m = &r->msgs[r->n_msgs++];
    memset(m, 0, sizeof *m);
    if (object(j, "a message", msg_field, m) != 0) return -1;
    if (!m->role) return bad(j, "message %zu has no role", r->n_msgs - 1);
    if (strcmp(m->role, "system") && strcmp(m->role, "developer") && strcmp(m->role, "user") &&
        strcmp(m->role, "assistant") && strcmp(m->role, "tool"))
        return bad(j, "unknown role '%s'", m->role);
    if (m->n_calls && strcmp(m->role, "assistant")) return bad(j, "tool_calls are only valid on assistant messages");
    for (size_t k = 0; k < m->n_calls; k++)
        if (!m->calls[k].name) return bad(j, "tool call %zu has no function name", k);
    return 0;
}

static int stop_item(jp_t *j, void *ctx) {
    http_gen_req_t *r = ctx;
    if (r->n_stop == HTTP_MAX_STOP) return bad(j, "stop takes at most %d strings", HTTP_MAX_STOP);
    char *s = NULL;
    if (str(j, "stop", &s) != 0 || !s) {
        free(s);
        return s ? -1 : bad(j, "stop must hold strings");
    }
    r->stop[r->n_stop++] = s;
    return 0;
}

static int stream_opt(jp_t *j, const char *key, void *ctx) {
    http_gen_req_t *r = ctx;
    if (!strcmp(key, "include_usage")) return boolean(j, "stream_options.include_usage", &r->include_usage);
    return skip(j);
}

typedef struct {
    http_gen_req_t *r;
    int chat;
} top_t;

static void free_msgs(http_gen_req_t *r) {
    for (size_t i = 0; i < r->n_msgs; i++) {
        free(r->msgs[i].role);
        free(r->msgs[i].content);
        free(r->msgs[i].reasoning);
        free(r->msgs[i].name);
        free(r->msgs[i].tool_call_id);
        free_parts(&r->msgs[i]);
        free_calls(&r->msgs[i]);
    }
    free(r->msgs);
    r->msgs = NULL;
    r->n_msgs = 0;
}

static void free_tools(http_gen_req_t *r) {
    for (size_t i = 0; i < r->n_tools; i++) free(r->tools[i]);
    free(r->tools);
    r->tools = NULL;
    r->n_tools = 0;
}

static void free_stops(http_gen_req_t *r) {
    for (int i = 0; i < r->n_stop; i++) free(r->stop[i]);
    r->n_stop = 0;
}

static int tool_item(jp_t *j, void *ctx) {
    http_gen_req_t *r = ctx;
    char *s = NULL;
    if (span(j, "a tool", &s, 1) != 0) return -1;
    char **tools = realloc(r->tools, (r->n_tools + 1) * sizeof *tools);
    if (!tools) {
        free(s);
        return bad(j, "out of memory");
    }
    r->tools = tools;
    r->tools[r->n_tools++] = s;
    return 0;
}

static int tool_choice_value(jp_t *j, void *ctx) {
    http_gen_req_t *r = ctx;
    if (lit(j, "null")) return 0;
    if (jl_peek(&j->c) == '"') {
        char *s = NULL;
        if (str(j, "tool_choice", &s) != 0) return -1;
        int rc = 0;
        if (!strcmp(s, "auto")) r->tools_suppressed = 0;
        else if (!strcmp(s, "none")) r->tools_suppressed = 1;
        else if (!strcmp(s, "required"))
            rc = bad(j, "tool_choice 'required' is not supported; the chat template cannot force a tool call");
        else rc = bad(j, "unknown tool_choice '%s'", s);
        free(s);
        return rc;
    }
    if (jl_peek(&j->c) == '{')
        return bad(j, "a named tool_choice is not supported; the chat template cannot force a function");
    return bad(j, "tool_choice must be \"auto\", \"none\" or null");
}

static int top_field(jp_t *j, const char *key, void *ctx) {
    top_t *t = ctx;
    http_gen_req_t *r = t->r;
    if (t->chat && !strcmp(key, "messages")) {
        free_msgs(r);
        if (lit(j, "null")) return 0;
        return array(j, "messages", message, r);
    }
    if (!t->chat && !strcmp(key, "prompt")) return str(j, "prompt", &r->prompt);
    if (!strcmp(key, "stream")) return boolean(j, key, &r->stream);
    if (!strcmp(key, "stream_options")) return lit(j, "null") ? 0 : object(j, key, stream_opt, r);
    if (!strcmp(key, "max_tokens") || !strcmp(key, "max_completion_tokens"))
        return integer(j, key, &r->max_tokens, 1, 1 << 30);
    if (!strcmp(key, "temperature")) return num(j, key, &r->temperature, 0, 2);
    if (!strcmp(key, "top_p")) {
        if (num(j, key, &r->top_p, 0, 1) != 0) return -1;
        return r->top_p > 0 ? 0 : bad(j, "top_p must be in (0, 1]");
    }
    if (!strcmp(key, "min_p")) return num(j, key, &r->min_p, 0, 1);
    if (!strcmp(key, "top_k")) {
        if (integer(j, key, &r->top_k, -1, 1 << 30) != 0) return -1;
        if (r->top_k < 0) r->top_k = 0;
        return 0;
    }
    if (!strcmp(key, "frequency_penalty")) return num(j, key, &r->freq_penalty, -2, 2);
    if (!strcmp(key, "presence_penalty")) return num(j, key, &r->presence_penalty, -2, 2);
    if (!strcmp(key, "seed")) {
        int64_t s = (int64_t)r->seed;
        if (integer(j, key, &s, -9.2e18, 9.2e18) != 0) return -1;
        r->seed = (uint64_t)s;
        return 0;
    }
    if (!strcmp(key, "reasoning_effort")) return str(j, key, &r->effort);
    if (!strcmp(key, "stop")) {
        free_stops(r);
        if (lit(j, "null")) return 0;
        if (jl_peek(&j->c) == '[') return array(j, "stop", stop_item, r);
        return stop_item(j, r);
    }
    if (!strcmp(key, "n")) {
        int64_t n = 1;
        if (integer(j, key, &n, 1, 1 << 30) != 0) return -1;
        return n == 1 ? 0 : bad(j, "n must be 1");
    }
    if (!strcmp(key, "tools") || !strcmp(key, "functions")) {
        free_tools(r);
        r->has_tools = 0;
        if (absent(j)) return 0;
        if (array(j, key, tool_item, r) != 0) return -1;
        r->has_tools = r->n_tools > 0;
        return 0;
    }
    if (!strcmp(key, "tool_choice")) return tool_choice_value(j, r);
    if (!strcmp(key, "audio")) return absent(j) ? 0 : bad(j, "the audio field is not supported");
    return skip(j);
}

int http_parse_gen(const char *body, size_t len, int chat, http_gen_req_t *r, char *err, size_t errsz) {
    memset(r, 0, sizeof *r);
    r->top_p = 1;
    jp_t j = {{body, body + len}, err, errsz};
    top_t t = {r, chat};
    if (!body || !len) return bad(&j, "the request body is empty");
    if (object(&j, "the request body", top_field, &t) != 0) return -1;
    if (jl_skip_ws(&j.c)) return bad(&j, "trailing data after the JSON body");
    for (int i = 0; i < r->n_stop; i++)
        if (!*r->stop[i]) return bad(&j, "stop strings must not be empty");
    if (chat && !r->n_msgs) return bad(&j, "messages must be a non-empty array");
    if (!chat && !r->prompt) return bad(&j, "prompt is required");
    return 0;
}

void http_gen_req_free(http_gen_req_t *r) {
    free_msgs(r);
    free_stops(r);
    free_tools(r);
    free(r->prompt);
    free(r->effort);
    r->prompt = r->effort = NULL;
}

const char *http_reason(int code) {
    switch (code) {
    case 200: return "OK";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 413: return "Content Too Large";
    case 431: return "Request Header Fields Too Large";
    case 501: return "Not Implemented";
    case 503: return "Service Unavailable";
    default: return "Internal Server Error";
    }
}

int http_bearer_ok(const http_req_t *r, const char *api_key) {
    if (!api_key || !*api_key) return 1;
    if (!r || r->auth_overflow || strncasecmp(r->auth, "Bearer", 6) != 0) return 0;
    const char *got = r->auth + 6;
    if (*got != ' ' && *got != '\t') return 0;
    while (*got == ' ' || *got == '\t') got++;
    const size_t glen = strlen(got), klen = strlen(api_key);
    volatile unsigned char diff = glen != klen ? 1 : 0;
    for (size_t i = 0; i < klen; i++) {
        const unsigned char g = i < glen ? (unsigned char)got[i] : 0;
        diff |= g ^ (unsigned char)api_key[i];
    }
    return diff == 0;
}

int http_is_loopback(const struct sockaddr *sa) {
    if (!sa) return 0;
    if (sa->sa_family == AF_INET) {
        const uint32_t addr = ntohl(((const struct sockaddr_in *)sa)->sin_addr.s_addr);
        return (addr >> 24) == 127;
    }
    if (sa->sa_family == AF_INET6) {
        const struct in6_addr *a6 = &((const struct sockaddr_in6 *)sa)->sin6_addr;
        if (IN6_IS_ADDR_LOOPBACK(a6)) return 1;
        if (IN6_IS_ADDR_V4MAPPED(a6)) {
            uint32_t v4 = 0;
            memcpy(&v4, a6->s6_addr + 12, 4);
            return (ntohl(v4) >> 24) == 127;
        }
        return 0;
    }
    return 0;
}

static int resolve_host(const char *host, int port, struct addrinfo **out, char *err, size_t errsz) {
    *out = NULL;
    if (!host || !*host) {
        snprintf(err, errsz, "missing host");
        return -1;
    }
    if (port < 0 || port > 65535) {
        snprintf(err, errsz, "invalid port %d", port);
        return -1;
    }
    char pstr[16];
    snprintf(pstr, sizeof pstr, "%d", port);
    struct addrinfo hints = {.ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM, .ai_flags = AI_PASSIVE};
    const int rc = getaddrinfo(host, pstr, &hints, out);
    if (rc != 0 || !*out) {
        snprintf(err, errsz, "host %s: %s", host, rc ? gai_strerror(rc) : "no addresses");
        if (*out) {
            freeaddrinfo(*out);
            *out = NULL;
        }
        return -1;
    }
    return 0;
}

int http_host_valid(const char *host, int port, char *err, size_t errsz) {
    struct addrinfo *res = NULL;
    if (resolve_host(host, port, &res, err, errsz) != 0) return -1;
    freeaddrinfo(res);
    return 0;
}

int http_bind_listeners(const char *host, int port, int *fds, int max_fds, int *non_loopback, char *err, size_t errsz) {
    if (non_loopback) *non_loopback = 0;
    if (!fds || max_fds < 1) {
        snprintf(err, errsz, "invalid listener buffer");
        return -1;
    }
    struct addrinfo *res = NULL;
    if (resolve_host(host, port, &res, err, errsz) != 0) return -1;
    int has_v4 = 0, has_v6 = 0;
    for (const struct addrinfo *p = res; p; p = p->ai_next) {
        if (p->ai_family == AF_INET) has_v4 = 1;
        else if (p->ai_family == AF_INET6) has_v6 = 1;
    }
    int n = 0, last_err = 0, partial_err = 0;
    for (const struct addrinfo *p = res; p && n < max_fds; p = p->ai_next) {
        if (p->ai_family != AF_INET && p->ai_family != AF_INET6) continue;
        const int fd = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) {
            last_err = errno;
            partial_err = errno;
            continue;
        }
        const int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        /* When getaddrinfo returns both IPv6 and IPv4 (e.g. localhost), keep IPv6 v6-only so
         * both sockets bind without colliding on IPv4-mapped ports. */
        if (p->ai_family == AF_INET6 && has_v4 && has_v6) setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &one, sizeof one);
        if (bind(fd, p->ai_addr, p->ai_addrlen) != 0 || listen(fd, 64) != 0) {
            last_err = errno;
            close(fd);
            if (last_err == EADDRINUSE || last_err == EACCES) {
                for (int k = 0; k < n; k++) close(fds[k]);
                freeaddrinfo(res);
                snprintf(err, errsz, "listen on %s:%d: %s", host, port, strerror(last_err));
                return -1;
            }
            partial_err = last_err;
            continue;
        }
        if (non_loopback && !http_is_loopback(p->ai_addr)) *non_loopback = 1;
        fds[n++] = fd;
    }
    freeaddrinfo(res);
    if (!n) {
        snprintf(err, errsz, "listen on %s:%d: %s", host, port, strerror(last_err ? last_err : EADDRNOTAVAIL));
        return -1;
    }
    if (partial_err)
        fprintf(stderr, "nomnom serve: warning: partial bind on %s:%d (%s)\n", host, port, strerror(partial_err));
    return n;
}
