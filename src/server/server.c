/* server - OpenAI-compatible HTTP/1.1 endpoint over one engine slot.
 *
 * Endpoints: POST /v1/chat/completions, POST /v1/completions (stream or not),
 * GET /v1/models, GET /health, GET /metrics.  Requests queue FIFO; the
 * running generation is never interrupted.  Body cap 8 MB -> 413.
 */
#include "http.h"
#include "nomnom/nomnom.h"
#include <arpa/inet.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>


#define MAX_BODY (8 * 1024 * 1024)
#define MAX_HDRS 16384
/* caps so one request can never demand unbounded work or memory */
#define JSON_MAX_DEPTH 64
#define MAX_GEN_TOKENS 8192
#define IO_TIMEOUT_S 30

typedef struct {
    nn_model_t *m;
    nn_ctx_t *ctx;
    pthread_mutex_t lock;
    const char *model_name;
    int64_t total_prompt_tokens, total_gen_tokens, requests;
    double decode_ewma;
    int64_t ctx_size;
} server_t;

static server_t S;

/* ---- minimal JSON DOM parser for OpenAI API bodies ------------------------ */

typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } jtype_t;

typedef struct jval jval_t;
struct jval {
    jtype_t t;
    double num;
    char *str;
    struct { jval_t *items; int64_t n; } arr;
    struct { char **keys; jval_t **vals; int64_t n; } obj;
};

static void jfree(jval_t *v);

static void jfree_fields(jval_t *v) {
    if (!v) return;
    free(v->str);
    for (int64_t i = 0; i < v->arr.n; i++) jfree_fields(&v->arr.items[i]);
    free(v->arr.items);
    for (int64_t i = 0; i < v->obj.n; i++) { free(v->obj.keys[i]); jfree(v->obj.vals[i]); }
free(v->obj.keys); free(v->obj.vals);
}

static void jfree(jval_t *v) {
    if (!v) return;
    jfree_fields(v);
    free(v);
}

static char *jp; /* cursor */
static void jskip(void) { while (*jp == ' ' || *jp == '\t' || *jp == '\n' || *jp == '\r') jp++; }

static jval_t *jparse_value(int depth);

static char *jparse_string(void) {
    jskip();
    if (*jp != '"') return NULL;
    jp++;
    size_t cap = 64, len = 0;
    char *s = malloc(cap);
    if (!s) return NULL;
    while (*jp && *jp != '"') {
        if (len + 1 >= cap) {
            cap *= 2;
            char *ns = realloc(s, cap);
            if (!ns) { free(s); return NULL; }
            s = ns;
        }
        char c;
        if (*jp == '\\') {
            jp++;
            c = *jp++;
            switch (c) {
            case 'n': c = '\n'; break; case 't': c = '\t'; break;
            case 'r': c = '\r'; break; case '"': case '\\': case '/': break;
            default: break;
            }
        } else {
            c = *jp++;
        }
        s[len++] = c;
    }
    if (*jp == '"') jp++;
    s[len] = 0;
    return s;
}

static jval_t *jnew(jtype_t t) { jval_t *v = calloc(1, sizeof *v); if (v) v->t = t; return v; }

static jval_t *jparse_value(int depth) {
    if (depth > JSON_MAX_DEPTH) return NULL; /* 8 MB of '[[[' must not blow the stack */
    jskip();
    if (*jp == '{') {
        jp++;
        jval_t *v = jnew(J_OBJ);
        int64_t cap = 8;
        if (!v) return NULL;
        v->obj.keys = malloc(cap * sizeof(char *));
        v->obj.vals = malloc(cap * sizeof(jval_t *));
        if (!v->obj.keys || !v->obj.vals) { free(v->obj.keys); free(v->obj.vals); free(v); return NULL; }
        jskip();
        if (*jp == '}') { jp++; return v; }
        for (;;) {
            jskip();
            char *key = jparse_string();
            if (!key) { jfree(v); return NULL; }
            jskip();
            if (*jp != ':') { free(key); jfree(v); return NULL; }
            jp++;
            jval_t *val = jparse_value(depth + 1);
            if (!val) { free(key); jfree(v); return NULL; }
            if (v->obj.n >= cap) { cap *= 2; v->obj.keys = realloc(v->obj.keys, cap * sizeof(char *)); v->obj.vals = realloc(v->obj.vals, cap * sizeof(jval_t *)); }
            v->obj.keys[v->obj.n] = key;
            v->obj.vals[v->obj.n] = val;
            v->obj.n++;
            jskip();
            if (*jp == ',') { jp++; continue; }
            if (*jp == '}') { jp++; return v; }
            jfree(v); return NULL;
        }
    }
    if (*jp == '[') {
        jp++;
        jval_t *v = jnew(J_ARR);
        int64_t cap = 8;
        if (!v) return NULL;
        v->arr.items = malloc(cap * sizeof(jval_t));
        if (!v->arr.items) { free(v); return NULL; }
        jskip();
        if (*jp == ']') { jp++; return v; }
        for (;;) {
            jval_t *item = jparse_value(depth + 1);
            if (!item) { jfree(v); return NULL; }
            if (v->arr.n >= cap) { cap *= 2; v->arr.items = realloc(v->arr.items, cap * sizeof(jval_t)); }
            v->arr.items[v->arr.n] = *item;
            v->arr.n++;
            free(item); /* fields were copied by value; drop the heap wrapper */
            jskip();
            if (*jp == ',') { jp++; continue; }
            if (*jp == ']') { jp++; return v; }
            jfree(v); return NULL;
        }
    }
    if (*jp == '"') { jval_t *v = jnew(J_STR); v->str = jparse_string(); return v; }
    if (strncmp(jp, "true", 4) == 0) { jp += 4; jval_t *v = jnew(J_BOOL); v->num = 1; return v; }
    if (strncmp(jp, "false", 5) == 0) { jp += 5; jval_t *v = jnew(J_BOOL); v->num = 0; return v; }
    if (strncmp(jp, "null", 4) == 0) { jp += 4; return jnew(J_NULL); }
    { char *end; double d = strtod(jp, &end); if (end == jp) return NULL; jp = end; jval_t *v = jnew(J_NUM); v->num = d; return v; }
}

static const jval_t *jget(const jval_t *v, const char *key) {
    if (!v || v->t != J_OBJ) return NULL;
    for (int64_t i = 0; i < v->obj.n; i++)
        if (strcmp(v->obj.keys[i], key) == 0) return v->obj.vals[i];
    return NULL;
}

static const char *jstr(const jval_t *v, const char *key) {
    const jval_t *f = jget(v, key);
    return f && f->t == J_STR ? f->str : NULL;
}

static double jnum(const jval_t *v, const char *key, double dflt) {
    const jval_t *f = jget(v, key);
    return f && f->t == J_NUM ? f->num : dflt;
}

static int jbool(const jval_t *v, const char *key) {
    const jval_t *f = jget(v, key);
    return f && f->t == J_BOOL && f->num != 0;
}

/* ---- HTTP helpers --------------------------------------------------------- */

typedef struct {
    int fd;
    char method[8], path[256];
    char *body;
    size_t body_len;
} http_req_t;

/* -1: connection error, -2: body too large, -3: headers too large */
static int read_request(int fd, http_req_t *r) {
    char hdr[MAX_HDRS];
    size_t hdr_len = 0;
    r->body = NULL; r->body_len = 0; r->fd = fd;
    int hdr_ok = 0;
    while (hdr_len < sizeof hdr - 1) {
        ssize_t n = read(fd, hdr + hdr_len, 1);
        if (n <= 0) return -1;
        hdr_len++;
        /* detect end of headers: \r\n\r\n */
        if (hdr_len >= 4 && memcmp(hdr + hdr_len - 4, "\r\n\r\n", 4) == 0) { hdr_ok = 1; break; }
    }
    if (!hdr_ok) return -3; /* header block never terminated within MAX_HDRS */
    hdr[hdr_len] = 0;
    if (sscanf(hdr, "%7s %255s", r->method, r->path) != 2) return -1;
    const char *cl = strcasestr(hdr, "content-length:");
    if (cl) {
        char *end;
        unsigned long long clv = strtoull(cl + 15, &end, 10);
        if (end == cl + 15) return -1;
        if (clv > MAX_BODY) return -2;
        size_t len = (size_t)clv;
        if (len > 0) {
            r->body = malloc(len + 1);
            if (!r->body) return -1;
            size_t got = 0;
            while (got < len) {
                ssize_t n = read(fd, r->body + got, len - got);
                if (n <= 0) { free(r->body); r->body = NULL; return -1; }
                got += (size_t)n;
            }
            r->body[got] = 0;
            r->body_len = got;
        }
    }
    return 0;
}

/* write exactly len bytes, retrying short writes; -1 if the peer went away */
static int write_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, buf + off, len - off);
        if (n <= 0) { if (n < 0 && errno == EINTR) continue; return -1; }
        off += (size_t)n;
    }
    return 0;
}

static void respond(int fd, int code, const char *ctype, const char *body, size_t len) {
    const char *status = code == 200 ? "OK" : code == 400 ? "Bad Request" :
                         code == 404 ? "Not Found" : code == 413 ? "Payload Too Large" :
                         code == 431 ? "Request Header Fields Too Large" :
                         code == 500 ? "Internal Server Error" : "Error";
    char hdr[256];
    int hl = snprintf(hdr, sizeof hdr,
                      "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: keep-alive\r\n\r\n",
                      code, status, ctype, len);
    if (write_all(fd, hdr, (size_t)hl) == 0 && len) write_all(fd, body, len);
}

static void respond_json(int fd, int code, const char *json) {
    respond(fd, code, "application/json", json, strlen(json));
}

/* ---- SSE streaming generation --------------------------------------------- */

typedef struct {
    int fd;
    int first;
    int64_t tokens;
} sse_t;

/* text collector for non-streaming */
typedef struct { char *buf; size_t len, cap; int64_t n; } collector_t;

static int collect_cb(void *user, int32_t id, const char *text, size_t len) {
    collector_t *c = user;
    (void)id;
    if (len > 0) {
        if (c->len + len + 1 > c->cap) {
            char *nb = realloc(c->buf, (c->len + len + 1) * 2);
            if (!nb) { free(c->buf); c->buf = NULL; return -1; }
            c->buf = nb;
            c->cap = (c->len + len + 1) * 2;
        }
        memcpy(c->buf + c->len, text, len);
        c->len += len;
        c->buf[c->len] = 0;
    }
    if (id >= 0) c->n++;
    return 0;
}

static int sse_cb(void *user, int32_t id, const char *text, size_t len) {
    sse_t *s = user;
    if (s->first) {
        const char *h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\n\r\n";
        write_all(s->fd, h, strlen(h));
        s->first = 0;
    }
    if (len > 0 || id >= 0) {
        char esc[4096];
        size_t ei = 0;
        for (size_t i = 0; i < len && ei < sizeof esc - 8; i++) {
            if (text[i] == '"' || text[i] == '\\') esc[ei++] = '\\';
            if (text[i] == '\n') { memcpy(esc + ei, "\\n", 2); ei += 2; }
            else if (text[i] == '\r') { memcpy(esc + ei, "\\r", 2); ei += 2; }
            else if (text[i] == '\t') { memcpy(esc + ei, "\\t", 2); ei += 2; }
            else esc[ei++] = text[i];
        }
        esc[ei] = 0;
        char chunk[4200];
        int cl = snprintf(chunk, sizeof chunk, "data: {\"id\":\"chatcmpl-nn\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}\n\n", esc);
        write_all(s->fd, chunk, (size_t)cl);
        s->tokens++;
    }
    return 0;
}

/* ---- request handling ------------------------------------------------------ */

static void handle_generate(int fd, const char *body, int chat) {
    jp = (char *)body; jval_t *root = jparse_value(0);
    if (!root || root->t != J_OBJ) {
        respond_json(fd, 400, "{\"error\":{\"message\":\"invalid JSON\"}}");
        return;
    }

    double temp = jnum(root, "temperature", 0);
    double top_p = jnum(root, "top_p", 1.0);
    int32_t max_tokens = (int32_t)jnum(root, "max_tokens", 256);
    const int stream = jbool(root, "stream");
    const int32_t top_k = (int32_t)jnum(root, "top_k", 0);
    /* NaN/Inf or out-of-range values fall back to defaults instead of
     * reaching the sampler; max_tokens is capped by the context. */
    if (!isfinite(temp) || temp < 0) temp = 0;
    if (temp > 2) temp = 2;
    if (!isfinite(top_p) || top_p <= 0 || top_p > 1) top_p = 1;
    if (max_tokens <= 0) max_tokens = 256;
    if (max_tokens > MAX_GEN_TOKENS) max_tokens = MAX_GEN_TOKENS;
    if (S.ctx_size > 0 && max_tokens > (int32_t)S.ctx_size) max_tokens = (int32_t)S.ctx_size;

    /* render prompt */
    char *prompt_text = NULL;
    if (chat) {
        const jval_t *msgs = jget(root, "messages");
        if (!msgs || msgs->t != J_ARR || msgs->arr.n == 0) {
            respond_json(fd, 400, "{\"error\":{\"message\":\"messages required\"}}");
            jfree(root);
            return;
        }
        nn_chat_msg_t *cm = calloc((size_t)msgs->arr.n, sizeof *cm);
        for (int64_t i = 0; i < msgs->arr.n; i++) {
            cm[i].role = jstr(&msgs->arr.items[i], "role") ? jstr(&msgs->arr.items[i], "role") : "user";
            cm[i].content = jstr(&msgs->arr.items[i], "content") ? jstr(&msgs->arr.items[i], "content") : "";
        }
        prompt_text = nn_chat_render(S.m, cm, (size_t)msgs->arr.n, 1);
        free(cm);
    } else {
        prompt_text = strdup(jstr(root, "prompt") ? jstr(root, "prompt") : "");
    }
    if (!prompt_text || !*prompt_text) {
        respond_json(fd, 400, "{\"error\":{\"message\":\"empty prompt\"}}");
        free(prompt_text);
        jfree(root);
        return;
    }

    int32_t *ids = NULL;
    size_t n_ids = 0;
    if (nn_tokenize(S.m, prompt_text, strlen(prompt_text), 0, &ids, &n_ids) != NN_OK) {
        respond_json(fd, 500, "{\"error\":{\"message\":\"tokenize failed\"}}");
        free(prompt_text);
        jfree(root);
        return;
    }
    free(prompt_text);

    nn_gen_params_t gp = { 0 };
    gp.temp = (float)temp;
    gp.top_p = (float)top_p;
    gp.top_k = top_k;
    gp.max_tokens = max_tokens > 0 ? max_tokens : 256;
    gp.ignore_eos = 0;
    double seed_d = jnum(root, "seed", 0);
    gp.seed = (isfinite(seed_d) && seed_d > 0) ? (uint64_t)seed_d : 0;

    pthread_mutex_lock(&S.lock);
    S.requests++;
    S.total_prompt_tokens += (int64_t)n_ids;

    if (stream) {
        sse_t sse = { fd, 1, 0 };
        nn_generate(S.ctx, ids, n_ids, &gp, sse_cb, &sse);
        const char *tail = "data: {\"id\":\"chatcmpl-nn\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        write_all(fd, tail, strlen(tail));
        S.total_gen_tokens += sse.tokens;
    } else {
        collector_t col = { NULL, 0, 0, 0 };
        nn_generate(S.ctx, ids, n_ids, &gp, collect_cb, &col);
        S.total_gen_tokens += col.n;
        char *esc = malloc(col.len * 2 + 16);
        if (!esc) { respond_json(fd, 500, "{\"error\":{\"message\":\"out of memory\"}}"); free(col.buf); jfree(root); return; }
        size_t ei = 0;
        for (size_t i = 0; i < col.len; i++) {
            if (col.buf[i] == '"' || col.buf[i] == '\\') esc[ei++] = '\\';
            if (col.buf[i] == '\n') { memcpy(esc + ei, "\\n", 2); ei += 2; }
            else if (col.buf[i] == '\r') { memcpy(esc + ei, "\\r", 2); ei += 2; }
            else if (col.buf[i] == '\t') { memcpy(esc + ei, "\\t", 2); ei += 2; }
            else esc[ei++] = col.buf[i];
        }
        esc[ei] = 0;
        char *resp = malloc(ei + 512);
        if (!resp) { respond_json(fd, 500, "{\"error\":{\"message\":\"out of memory\"}}"); free(esc); free(col.buf); jfree(root); return; }
        snprintf(resp, ei + 512,
            "{\"id\":\"chatcmpl-nn\",\"object\":\"%s\",\"model\":\"qwen\","
            "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},\"finish_reason\":\"stop\"}],"
            "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%lld,\"total_tokens\":%zu}}",
            chat ? "chat.completion" : "text_completion", esc, n_ids, (long long)col.n, n_ids + (size_t)col.n);
        respond_json(fd, 200, resp);
        free(resp);
        free(esc);
        free(col.buf);
    }

    pthread_mutex_unlock(&S.lock);
    free(ids);
    jfree(root);
}

static void handle_metrics(int fd) {
    char buf[1024];
    int n = snprintf(buf, sizeof buf,
        "# HELP nomnom_requests_total Total requests.\n"
        "# TYPE nomnom_requests_total counter\n"
        "nomnom_requests_total %lld\n"
        "# HELP nomnom_prompt_tokens_total Total prompt tokens.\n"
        "# TYPE nomnom_prompt_tokens_total counter\n"
        "nomnom_prompt_tokens_total %lld\n"
        "# HELP nomnom_generated_tokens_total Total generated tokens.\n"
        "# TYPE nomnom_generated_tokens_total counter\n"
        "nomnom_generated_tokens_total %lld\n"
        "# HELP nomnom_decode_tps_ewma Decode throughput EWMA.\n"
        "# TYPE nomnom_decode_tps_ewma gauge\n"
        "nomnom_decode_tps_ewma %.1f\n",
        (long long)S.requests, (long long)S.total_prompt_tokens,
        (long long)S.total_gen_tokens, S.decode_ewma);
    respond(fd, 200, "text/plain", buf, (size_t)n);
}

static void handle_request(int fd) {
    http_req_t req;
    int rc = read_request(fd, &req);
    if (rc == -2) { respond_json(fd, 413, "{\"error\":{\"message\":\"body too large\"}}"); return; }
    if (rc == -3) { respond_json(fd, 431, "{\"error\":{\"message\":\"request headers too large\"}}"); return; }
    if (rc != 0) return;

    if (strcmp(req.method, "GET") == 0) {
        if (strcmp(req.path, "/health") == 0) respond_json(fd, 200, "{\"status\":\"ok\"}");
        else if (strcmp(req.path, "/v1/models") == 0) {
            char buf[256];
            snprintf(buf, sizeof buf, "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"nomnom\"}]}", S.model_name);
            respond_json(fd, 200, buf);
        }
        else if (strcmp(req.path, "/metrics") == 0) handle_metrics(fd);
        else respond_json(fd, 404, "{\"error\":{\"message\":\"not found\"}}");
    } else if (strcmp(req.method, "POST") == 0) {
        if (strcmp(req.path, "/v1/chat/completions") == 0) handle_generate(fd, req.body, 1);
        else if (strcmp(req.path, "/v1/completions") == 0) handle_generate(fd, req.body, 0);
        else respond_json(fd, 404, "{\"error\":{\"message\":\"not found\"}}");
    } else {
        respond_json(fd, 400, "{\"error\":{\"message\":\"unsupported method\"}}");
    }
    free(req.body);
}

int nn_serve(const nn_serve_opts_t *o, char *err, size_t errsz) {
    (void)err; (void)errsz;
    signal(SIGPIPE, SIG_IGN);
    memset(&S, 0, sizeof S);
    pthread_mutex_init(&S.lock, NULL);

    nn_open_opts_t oo = { 0 };
    oo.ctx = o->ctx > 0 ? o->ctx : 4096;
    if (nn_model_open(o->artifact, &oo, &S.m) != 0) {
        snprintf(err, errsz, "model open: %s", nn_last_error());
        return -1;
    }
    S.ctx = nn_ctx_new(S.m, 0);
    S.model_name = o->artifact;
    S.ctx_size = oo.ctx;

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    int reuse = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof reuse);
    struct sockaddr_in addr = { 0 };
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)(o->port > 0 ? o->port : 8080));
    addr.sin_addr.s_addr = o->host && strcmp(o->host, "0.0.0.0") == 0 ? INADDR_ANY : inet_addr(o->host ? o->host : "127.0.0.1");
    if (bind(srv, (struct sockaddr *)&addr, sizeof addr) != 0) {
        snprintf(err, errsz, "bind port %d: %s", o->port, strerror(errno));
        return -1;
    }
    listen(srv, 16);
    fprintf(stderr, "nomnom serve: %s on %s:%d (ctx %lld)\n", o->artifact, o->host ? o->host : "127.0.0.1", o->port, (long long)oo.ctx);

    for (;;) {
        int cli = accept(srv, NULL, NULL);
        if (cli < 0) continue;
        /* single-threaded loop: bound how long one slow client can stall it.
         * a connection silent for IO_TIMEOUT_S is dropped (read -> EAGAIN). */
        struct timeval tv = { IO_TIMEOUT_S, 0 };
        setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        int nodelay = 1;
        setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof nodelay);
        handle_request(cli);
        close(cli);
    }
}
