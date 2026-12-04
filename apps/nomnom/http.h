/* http - the OpenAI-compatible HTTP/1.1 server (serve.c) and its request
 * framing and parsing (http.c), which needs no model so tests/unit/t_http.c
 * can include it. */
#ifndef NN_HTTP_H
#define NN_HTTP_H

#include <stddef.h>
#include <stdint.h>

#define HTTP_MAX_HEADER 16384
#define HTTP_MAX_BODY (8 << 20)
#define HTTP_MAX_STOP 4
#define HTTP_MAX_LISTEN 4

struct sockaddr;

typedef struct {
    const char *artifact;
    const char *host;
    int port;
    int64_t ctx;
    const char *memory;
    int precision;    /* NN_PRECISION_OFFICIAL or NN_PRECISION_COMPACT */
    int parallel;     /* contexts, 1..NN_BATCH_MAX */
    int parallel_set; /* nonzero when --parallel was explicitly specified */
    int ignore_tools; /* accept requests with tool definitions and drop them */
    const char *prefix_cache;
    int64_t prefix_cache_gb;
    const char *api_key; /* NULL/empty = unauthenticated (or NOMNOM_API_KEY env) */
    int cors;            /* emit CORS headers and handle OPTIONS preflight */
} nn_serve_opts_t;

/* Serves until SIGINT or SIGTERM. 0, or -1 with err set. */
int nn_serve(const nn_serve_opts_t *o, char *err, size_t errsz);

typedef struct {
    char method[8], path[256]; /* path without the query string */
    int64_t content_length;    /* -1 when absent */
    char auth[1024];           /* Authorization header value, NUL-terminated */
    int auth_seen;
    int auth_overflow;
    char *body; /* malloc'd and NUL-terminated when content_length > 0 */
    size_t body_len;
} http_req_t;

/* Length of the header block (through the blank line) at the start of buf, 0
 * while it is incomplete. */
size_t http_head_end(const char *buf, size_t n);

/* Parses a complete header block. 0, or the HTTP status to answer with. */
int http_parse_head(const char *buf, size_t n, http_req_t *r);

/* Reads one request from fd: the header block within header_ms, the body
 * within body_ms more. 0, -1 when the peer went away (answer nothing), or the
 * HTTP status to answer with. */
int http_read_request(int fd, int header_ms, int body_ms, http_req_t *r);

typedef struct {
    char *id, *name, *arguments; /* arguments: a JSON object as text */
} http_tool_call_t;

typedef struct {
    char *role, *content, *reasoning;
    char **parts; /* a content array: each part's text */
    size_t n_parts;
    char *name, *tool_call_id; /* assistant/tool */
    http_tool_call_t *calls;   /* assistant */
    size_t n_calls;
} http_msg_t;

typedef struct {
    http_msg_t *msgs; /* chat */
    size_t n_msgs;
    char *prompt; /* completions */
    char *stop[HTTP_MAX_STOP];
    int n_stop;
    char *effort; /* reasoning_effort; NULL = the template default */
    int stream;
    int include_usage; /* stream_options.include_usage: a usage chunk ends the stream */
    int has_tools;     /* a non-empty tools or functions list */
    char **tools;      /* each definition object as received */
    size_t n_tools;
    int tools_suppressed; /* tool_choice "none": accept the request without them */
    int64_t max_tokens;   /* 0 = until EOS or the context end */
    double temperature, top_p, min_p, freq_penalty, presence_penalty;
    int64_t top_k;
    uint64_t seed;
} http_gen_req_t;

/* Parses a /v1/chat/completions (chat) or /v1/completions body. Unknown
 * fields are ignored; images, audio and the function_call fields are
 * rejected. tool_choice "required" and a named function are rejected, since
 * the chat template cannot express them. 0, or -1 with err set (answer 400). r
 * is always safe to pass to http_gen_req_free. */
int http_parse_gen(const char *body, size_t len, int chat, http_gen_req_t *r, char *err, size_t errsz);
void http_gen_req_free(http_gen_req_t *r);

const char *http_reason(int code); /* the status line's reason phrase */

/* Constant-time Bearer token check; 1 when api_key is NULL/empty or matches r->auth. */
int http_bearer_ok(const http_req_t *r, const char *api_key);

/* 1 when sa is an IPv4 127.0.0.0/8 or IPv6 ::1 loopback address. */
int http_is_loopback(const struct sockaddr *sa);

/* Validates that host resolves to at least one TCP stream address. 0, or -1 with err set. */
int http_host_valid(const char *host, int port, char *err, size_t errsz);

/* Resolves host:port with getaddrinfo and binds+listens up to max_fds sockets (supporting
 * IPv4, IPv6, and multi-address names like localhost). Returns bound fd count (> 0), or -1
 * with err set. Sets *non_loopback nonzero if any bound address is not loopback. */
int http_bind_listeners(const char *host, int port, int *fds, int max_fds, int *non_loopback, char *err, size_t errsz);

typedef struct {
    char *p;
    size_t len, cap;
    int oom;
} http_buf_t;

void http_put(http_buf_t *b, const char *s, size_t n);
void http_printf(http_buf_t *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
/* s[0..n) as a quoted JSON string; invalid UTF-8 becomes U+FFFD */
void http_put_json_str(http_buf_t *b, const char *s, size_t n);
/* The stream's usage event, "data: {...}\n\n" with no choices, for stream_options.include_usage;
 * cached_tokens of the prompt came from the server's prompt cache. */
void http_put_usage_event(http_buf_t *b,
                          const char *id,
                          const char *object,
                          long long created,
                          const char *model,
                          int64_t prompt_tokens,
                          int64_t cached_tokens,
                          int64_t completion_tokens);

#endif
