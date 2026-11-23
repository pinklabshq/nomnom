/* serve - OpenAI-compatible endpoint over one context, one connection at a
 * time; others wait in the listen backlog.
 *
 * POST /v1/chat/completions and /v1/completions (stream or not), GET
 * /v1/models and /health. Every request starts from an empty context and every
 * response closes the connection. Chat replies carry the model's reasoning in
 * reasoning_content, apart from content. */
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "cli.h"
#include "http.h"

#define HEADER_MS 10000
#define BODY_MS 30000
#define SEND_TIMEOUT_S 30

#define PUT(b, lit) http_put(b, lit, sizeof lit - 1)

static volatile sig_atomic_t g_quit;

static void on_signal(int sig) {
    (void)sig;
    g_quit = 1;
}

typedef struct {
    nn_model_t *m;
    nn_ctx_t *c;
    int64_t ctx;
    uint64_t n_req;
} server_t;

static int send_all(int fd, const char *p, size_t n) {
    while (n) {
        const ssize_t k = send(fd, p, n, 0);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return -1;
        p += k;
        n -= (size_t)k;
    }
    return 0;
}

static void respond(int fd, int code, const char *ctype, const char *body, size_t n) {
    char head[256];
    const int hl = snprintf(head, sizeof head,
                            "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
                            code, http_reason(code), ctype, n);
    if (send_all(fd, head, (size_t)hl) == 0) send_all(fd, body, n);
}

static void error_json(http_buf_t *b, int code, const char *msg) {
    PUT(b, "{\"error\":{\"message\":");
    http_put_json_str(b, msg, strlen(msg));
    http_printf(b, ",\"type\":\"%s\",\"code\":%d}}",
                code >= 500 && code != 501 ? "server_error" : "invalid_request_error", code);
}

static void respond_error(int fd, int code, const char *msg) {
    http_buf_t b = {0};
    error_json(&b, code, msg);
    if (b.oom) respond(fd, 500, "text/plain", "out of memory", sizeof "out of memory" - 1);
    else respond(fd, code, "application/json", b.p, b.len);
    free(b.p);
}

typedef struct {
    server_t *s;
    int fd, stream, chat;
    reply_parts_t parts;
    http_buf_t content, reasoning;
    char id[32];
    long long created;
    int64_t n_tokens; /* sampled, EOS excluded */
    int32_t last;
    int gone; /* the client stopped reading */
} gen_t;

/* "data: {...}\n\n" with the chunk fields shared by every event, then extra */
static int send_event(gen_t *g, const char *extra_fmt, const char *text, size_t len, const char *finish) {
    http_buf_t b = {0};
    http_printf(&b,
                "data: {\"id\":\"%s\",\"object\":\"%s\",\"created\":%lld,\"model\":\"%s\",\"choices\":[{\"index\":0,",
                g->id, g->chat ? "chat.completion.chunk" : "text_completion", g->created, nn_model_family(g->s->m));
    http_put(&b, extra_fmt, strlen(extra_fmt));
    if (text) {
        http_put_json_str(&b, text, len);
        if (g->chat) PUT(&b, "}");
    }
    if (finish) http_printf(&b, ",\"finish_reason\":\"%s\"}]}\n\n", finish);
    else PUT(&b, ",\"finish_reason\":null}]}\n\n");
    const int rc = b.oom || send_all(g->fd, b.p, b.len) != 0 ? -1 : 0;
    free(b.p);
    return rc;
}

static int on_token(void *user, int32_t id, const char *text, size_t len) {
    gen_t *g = user;
    if (id >= 0) {
        g->last = id;
        if (!nn_model_eos(g->s->m, id)) g->n_tokens++;
    }
    if (len) {
        const int thinking = g->chat && g->parts.thinking;
        if (!g->stream) {
            http_put(thinking ? &g->reasoning : &g->content, text, len);
        } else {
            const char *field = !g->chat   ? "\"text\":"
                                : thinking ? "\"delta\":{\"reasoning_content\":"
                                           : "\"delta\":{\"content\":";
            if (send_event(g, field, text, len, NULL) != 0) g->gone = 1;
        }
    }
    if (g->chat && id >= 0) reply_parts_step(&g->parts, id);
    return g->gone || g_quit || g->content.oom || g->reasoning.oom;
}

static void handle_gen(server_t *s, int fd, const http_req_t *rq, int chat) {
    http_gen_req_t r;
    char err[512];
    char *rendered = NULL;
    int32_t *ids = NULL;
    size_t n_ids = 0;
    gen_t g = {.s = s, .fd = fd, .chat = chat, .last = -1};
    if (http_parse_gen(rq->body, rq->body_len, chat, &r, err, sizeof err) != 0) {
        respond_error(fd, 400, err);
        goto done;
    }
    const char *text = r.prompt;
    if (chat) {
        nn_chat_msg_t *msgs = malloc(r.n_msgs * sizeof *msgs);
        if (!msgs) {
            respond_error(fd, 500, "out of memory");
            goto done;
        }
        for (size_t i = 0; i < r.n_msgs; i++) {
            msgs[i].role = strcmp(r.msgs[i].role, "developer") ? r.msgs[i].role : "system";
            msgs[i].content = r.msgs[i].content ? r.msgs[i].content : "";
        }
        text = rendered = nn_chat_render(s->m, msgs, r.n_msgs, r.effort);
        free(msgs);
        if (!text) {
            respond_error(fd, 400, nn_last_error());
            goto done;
        }
    }
    const int trc = nn_tokenize(s->m, text, strlen(text), 0, &ids, &n_ids);
    if (trc != NN_OK || !n_ids || (int64_t)n_ids >= s->ctx) {
        if (trc != NN_OK) snprintf(err, sizeof err, "%s", nn_last_error());
        else if (!n_ids) snprintf(err, sizeof err, "the prompt is empty");
        else snprintf(err, sizeof err, "the prompt has %zu tokens; the context holds %lld", n_ids, (long long)s->ctx);
        respond_error(fd, trc == NN_E_TOK || trc == NN_OK ? 400 : 500, err);
        goto done;
    }

    const int penalized = r.freq_penalty != 0 || r.presence_penalty != 0;
    const nn_gen_params_t gp = {
        .temp = (float)r.temperature,
        .top_k = (int32_t)r.top_k,
        .top_p = (float)r.top_p,
        .min_p = (float)r.min_p,
        .freq_penalty = (float)r.freq_penalty,
        .presence_penalty = (float)r.presence_penalty,
        .penalty_last_n = penalized ? 64 : 0,
        .seed = r.seed,
        .max_tokens = (int32_t)r.max_tokens,
        .stop = (const char *const *)r.stop,
        .n_stop = r.n_stop,
    };
    g.stream = r.stream;
    snprintf(g.id, sizeof g.id, "%s-%llu", chat ? "chatcmpl" : "cmpl", (unsigned long long)++s->n_req);
    g.created = (long long)time(NULL);
    if (chat) reply_parts_init(&g.parts, s->m);
    if (g.stream) {
        static const char head[] = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                                   "Connection: close\r\n\r\n";
        if (send_all(fd, head, sizeof head - 1) != 0 ||
            (chat && send_event(&g, "\"delta\":{\"role\":\"assistant\",\"content\":\"\"}", NULL, 0, NULL) != 0))
            goto done;
    }
    const double t0 = now_s();
    nn_ctx_reset(s->c);
    const int rc = nn_generate(s->c, ids, n_ids, &gp, on_token, &g);
    const char *finish = rc == NN_E_CTX || (gp.max_tokens && g.n_tokens >= gp.max_tokens && !nn_model_eos(s->m, g.last))
                             ? "length"
                             : "stop";
    fprintf(stderr, "%s %s: %zu prompt + %lld generated tokens in %.0f ms (%s)\n", rq->method, rq->path, n_ids,
            (long long)g.n_tokens, (now_s() - t0) * 1e3, rc == NN_OK || rc == NN_E_CTX ? finish : nn_last_error());
    if (g.gone) goto done;
    if (g.content.oom || g.reasoning.oom || (rc != NN_OK && rc != NN_E_CTX)) {
        const char *msg = rc != NN_OK && rc != NN_E_CTX ? nn_last_error() : "out of memory";
        if (!g.stream) {
            respond_error(fd, 500, msg);
        } else {
            http_buf_t b = {0};
            PUT(&b, "data: ");
            error_json(&b, 500, msg);
            PUT(&b, "\n\n");
            if (!b.oom) send_all(fd, b.p, b.len);
            free(b.p);
        }
        goto done;
    }
    if (g.stream) {
        if (send_event(&g, chat ? "\"delta\":{}" : "\"text\":\"\"", NULL, 0, finish) == 0)
            send_all(fd, "data: [DONE]\n\n", sizeof "data: [DONE]\n\n" - 1);
        goto done;
    }
    http_buf_t b = {0};
    http_printf(&b, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%lld,\"model\":\"%s\",\"choices\":[{\"index\":0,",
                g.id, chat ? "chat.completion" : "text_completion", g.created, nn_model_family(s->m));
    if (chat) {
        PUT(&b, "\"message\":{\"role\":\"assistant\",\"content\":");
        http_put_json_str(&b, g.content.p ? g.content.p : "", g.content.len);
        if (g.reasoning.len) {
            PUT(&b, ",\"reasoning_content\":");
            http_put_json_str(&b, g.reasoning.p, g.reasoning.len);
        }
        PUT(&b, "}");
    } else {
        PUT(&b, "\"text\":");
        http_put_json_str(&b, g.content.p ? g.content.p : "", g.content.len);
    }
    http_printf(&b,
                ",\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%lld,"
                "\"total_tokens\":%lld}}",
                finish, n_ids, (long long)g.n_tokens, (long long)n_ids + g.n_tokens);
    if (b.oom) respond_error(fd, 500, "out of memory");
    else respond(fd, 200, "application/json", b.p, b.len);
    free(b.p);
done:
    free(g.content.p);
    free(g.reasoning.p);
    free(ids);
    free(rendered);
    http_gen_req_free(&r);
}

static void handle_conn(server_t *s, int fd) {
    http_req_t rq;
    const int rc = http_read_request(fd, HEADER_MS, BODY_MS, &rq);
    if (rc < 0) return;
    if (rc > 0) {
        const char *msg = rc == 408   ? "the request did not arrive in time"
                          : rc == 413 ? "the request body is over 8 MiB"
                          : rc == 431 ? "the request headers are over 16 KiB"
                          : rc == 501 ? "Transfer-Encoding is not supported; send Content-Length"
                                      : "malformed request";
        respond_error(fd, rc, msg);
        return;
    }
    const int get = !strcmp(rq.method, "GET"), post = !strcmp(rq.method, "POST");
    const int chat = !strcmp(rq.path, "/v1/chat/completions"), compl = !strcmp(rq.path, "/v1/completions");
    if (get && !strcmp(rq.path, "/health")) {
        respond(fd, 200, "application/json", "{\"status\":\"ok\"}", sizeof "{\"status\":\"ok\"}" - 1);
    } else if (get && !strcmp(rq.path, "/v1/models")) {
        char body[256];
        const int n = snprintf(body, sizeof body,
                               "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":"
                               "\"nomnom\"}]}",
                               nn_model_family(s->m));
        respond(fd, 200, "application/json", body, (size_t)n);
    } else if (post && (chat || compl)) {
        if (rq.content_length <= 0) respond_error(fd, 400, "a JSON body with Content-Length is required");
        else handle_gen(s, fd, &rq, chat);
    } else if (chat || compl || !strcmp(rq.path, "/health") || !strcmp(rq.path, "/v1/models")) {
        respond_error(fd, 405, "method not allowed");
    } else {
        respond_error(fd, 404, "not found");
    }
    free(rq.body);
}

int nn_serve(const nn_serve_opts_t *o, char *err, size_t errsz) {
    server_t s = {.ctx = o->ctx};
    struct sockaddr_in addr = {.sin_family = AF_INET, .sin_port = htons((uint16_t)o->port)};
    if (inet_pton(AF_INET, o->host, &addr.sin_addr) != 1) {
        snprintf(err, errsz, "host %s is not an IPv4 address", o->host);
        return -1;
    }
    const nn_open_opts_t oo = {.ctx = o->ctx};
    if (nn_model_open(o->artifact, &oo, &s.m) != NN_OK) {
        snprintf(err, errsz, "%s", nn_last_error());
        return -1;
    }
    int32_t *probe = NULL;
    size_t n_probe = 0;
    int ret = -1, lfd = -1;
    if (nn_tokenize(s.m, "", 0, 0, &probe, &n_probe) != NN_OK) {
        snprintf(err, errsz, "%s", nn_last_error());
        goto done;
    }
    if (!(s.c = nn_ctx_new(s.m, 0))) {
        snprintf(err, errsz, "%s", nn_last_error());
        goto done;
    }
    const int one = 1;
    if ((lfd = socket(AF_INET, SOCK_STREAM, 0)) < 0 || setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one) ||
        bind(lfd, (struct sockaddr *)&addr, sizeof addr) != 0 || listen(lfd, 16) != 0) {
        snprintf(err, errsz, "listen on %s:%d: %s", o->host, o->port, strerror(errno));
        goto done;
    }
    struct sigaction sa = {.sa_handler = on_signal};
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    fprintf(stderr, "nomnom serve: %s (%s, ctx %lld) on http://%s:%d\n", o->artifact, nn_model_family(s.m),
            (long long)o->ctx, o->host, o->port);
    while (!g_quit) {
        /* the signal may land on a Metal thread instead of interrupting poll, so wake up to look */
        struct pollfd pf = {lfd, POLLIN, 0};
        if (poll(&pf, 1, 250) <= 0) continue;
        const int fd = accept(lfd, NULL, NULL);
        if (fd < 0) continue;
        const struct timeval tv = {SEND_TIMEOUT_S, 0};
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        handle_conn(&s, fd);
        close(fd);
    }
    fprintf(stderr, "nomnom serve: shutting down\n");
    ret = 0;
done:
    if (lfd >= 0) close(lfd);
    free(probe);
    nn_ctx_free(s.c);
    nn_model_close(s.m);
    return ret;
}
