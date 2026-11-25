/* serve - OpenAI-compatible endpoint that runs its requests together.
 *
 * POST /v1/chat/completions and /v1/completions (stream or not), GET
 * /v1/models and /health. A thread per connection reads the request and
 * writes the response. One scheduler thread owns the model and a pool of
 * contexts: it admits queued requests into contexts, prefills their prompts
 * up to PF_SLICE tokens at a time between decode steps, and steps every
 * generating request in one nn_step_batch call. Contexts without a request
 * keep copies of recent prompts as they stood before generation; a request
 * whose prompt extends one starts from a copy of it. Every response closes
 * the connection. Chat replies carry the model's reasoning in
 * reasoning_content, apart from content. */
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "api/gen.h"
#include "api/spec.h"
#include "cli.h"
#include "http.h"

#define HEADER_MS 10000
#define BODY_MS 30000
#define SEND_TIMEOUT_S 30
#define MAX_CONN 64
/* prompt tokens prefilled between two decode steps, over one or more prompts */
#define PF_SLICE 256
#define SYS_CACHE_MIN 512 /* tokens */

#define PUT(b, lit) http_put(b, lit, sizeof lit - 1)

static volatile sig_atomic_t g_quit;

static void on_signal(int sig) {
    (void)sig;
    g_quit = 1;
}

enum { JOB_QUEUED, JOB_RUNNING, JOB_DONE };

typedef struct server server_t;

typedef struct job {
    server_t *s;
    struct job *next; /* in the queue */
    http_gen_req_t r;
    int chat, stream;
    char id[32];
    long long created;
    double t0;
    uint64_t seq; /* admission order */
    int at;       /* its context in the pool, -1 before it has one */
    /* the scheduler's, until the job is done */
    nn_gen_params_t gp;
    nn_gen_t *g;
    nn_spec_t *spec;
    char *rendered;
    int32_t *ids;
    size_t n_ids, fed, cached; /* prompt tokens, those prefilled, those a cached prompt gave */
    size_t n_sys;              /* the system message's tokens when they are cached on the way, else 0 */
    int32_t tok;               /* runs at the next step */
    reply_parts_t parts;
    int64_t n_tokens; /* sampled, EOS excluded */
    int64_t spec_steps, spec_drafted, spec_accepted;
    int spec_on;
    int32_t last;
    http_buf_t content, reasoning;
    /* under s->mu */
    int state;
    int code; /* HTTP status of an error before generation ran */
    int rc;
    char err[512];
    const char *finish;
    http_buf_t out; /* stream events not yet sent */
    int gone;       /* the client stopped reading */
    pthread_cond_t cv;
} job_t;

struct server {
    nn_model_t *m;
    const char *family;
    int64_t ctx;
    int ignore_tools;
    reply_parts_t parts;
    nn_ctx_t *pool[NN_BATCH_MAX];
    job_t *slot[NN_BATCH_MAX];
    /* a context without a request may hold the prompt cached[i] (n_cached[i] tokens), used at clock
     * used[i] */
    int32_t *cached[NN_BATCH_MAX];
    size_t n_cached[NN_BATCH_MAX];
    uint64_t used[NN_BATCH_MAX], clock;
    int n_pool, batch; /* contexts per step: n_pool, or 1 when the file has no batched kernels */
    uint64_t n_req, n_admitted;
    pthread_mutex_t mu;
    pthread_cond_t work, idle;
    job_t *head, *tail;
    int closing, conns;
};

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

/* "data: {...}\n\n" with the chunk fields shared by every event, then extra */
static void put_event(http_buf_t *b, const job_t *j, const char *extra, const char *text, size_t len, const char *fin) {
    http_printf(b,
                "data: {\"id\":\"%s\",\"object\":\"%s\",\"created\":%lld,\"model\":\"%s\",\"choices\":[{\"index\":0,",
                j->id, j->chat ? "chat.completion.chunk" : "text_completion", j->created, j->s->family);
    http_put(b, extra, strlen(extra));
    if (text) {
        http_put_json_str(b, text, len);
        if (j->chat) PUT(b, "}");
    }
    if (fin) http_printf(b, ",\"finish_reason\":\"%s\"}]}\n\n", fin);
    else PUT(b, ",\"finish_reason\":null}]}\n\n");
}

/* the scheduler's token callback: text goes to the job's buffers, events to its connection thread */
static int on_token(void *user, int32_t id, const char *text, size_t len) {
    job_t *j = user;
    server_t *s = j->s;
    if (id >= 0) {
        j->last = id;
        if (!nn_model_eos(s->m, id)) j->n_tokens++;
    }
    const int thinking = j->chat && j->parts.thinking;
    if (len && !j->stream) http_put(thinking ? &j->reasoning : &j->content, text, len);
    http_buf_t ev = {0};
    if (len && j->stream) {
        const char *field = !j->chat   ? "\"text\":"
                            : thinking ? "\"delta\":{\"reasoning_content\":"
                                       : "\"delta\":{\"content\":";
        put_event(&ev, j, field, text, len, NULL);
    }
    if (j->chat && id >= 0) reply_parts_step(&j->parts, id);
    pthread_mutex_lock(&s->mu);
    if (ev.len || ev.oom) {
        if (ev.oom) j->out.oom = 1;
        else http_put(&j->out, ev.p, ev.len);
        pthread_cond_signal(&j->cv);
    }
    const int stop = j->gone || j->out.oom;
    pthread_mutex_unlock(&s->mu);
    free(ev.p);
    return stop || g_quit || j->content.oom || j->reasoning.oom;
}

/* hands job j over to its connection thread and frees its context; the scheduler does not touch j
 * afterwards */
static void finish(server_t *s, job_t *j, int code, int rc, const char *msg) {
    if (j->at >= 0) s->slot[j->at] = NULL;
    if (j->g) rc = nn_gen_end(j->g, rc);
    if (rc != NN_OK && rc != NN_E_CTX && !code && !msg) msg = nn_last_error();
    nn_gen_free(j->g);
    j->g = NULL;
    nn_spec_free(j->spec);
    j->spec = NULL;
    const int length =
        rc == NN_E_CTX || (j->gp.max_tokens && j->n_tokens >= j->gp.max_tokens && !nn_model_eos(s->m, j->last));
    pthread_mutex_lock(&s->mu);
    j->code = code;
    j->rc = rc;
    if (msg) snprintf(j->err, sizeof j->err, "%s", msg);
    j->finish = length ? "length" : "stop";
    j->state = JOB_DONE;
    pthread_cond_signal(&j->cv);
    pthread_mutex_unlock(&s->mu);
}

static void uncache(server_t *s, int i) {
    free(s->cached[i]);
    s->cached[i] = NULL;
    s->n_cached[i] = 0;
}

/* a context without a request: an empty one, else the least recently used cached prompt but avoid's */
static int spare(const server_t *s, int avoid) {
    int lru = -1;
    for (int i = 0; i < s->n_pool; i++) {
        if (s->slot[i] || i == avoid) continue;
        if (!s->n_cached[i]) return i;
        if (lru < 0 || s->used[i] < s->used[lru]) lru = i;
    }
    return lru;
}

/* Gives job j a context. A context that holds a cached prompt which is a proper prefix of j's lends
 * it its state: copied into a spare context, or taken over when there is none, so only the rest of
 * the prompt is prefilled. */
static void place(server_t *s, job_t *j) {
    int hit = -1;
    for (int i = 0; i < s->n_pool; i++)
        if (!s->slot[i] && s->n_cached[i] < j->n_ids && s->n_cached[i] > (hit < 0 ? 0 : s->n_cached[hit]) &&
            !memcmp(s->cached[i], j->ids, s->n_cached[i] * sizeof *j->ids))
            hit = i;
    int i = spare(s, hit);
    if (i < 0) i = hit;
    if (hit >= 0) s->used[hit] = ++s->clock;
    if (hit >= 0 && (i == hit || nn_ctx_copy(s->pool[i], s->pool[hit]) == NN_OK)) j->fed = s->n_cached[hit];
    else nn_ctx_reset(s->pool[i]);
    j->cached = j->fed;
    uncache(s, i);
    s->slot[i] = j;
    j->at = i;
}

/* keeps a copy of j's context after its first n prompt tokens, for later requests that extend them */
static void cache(server_t *s, job_t *j, size_t n) {
    for (int i = 0; i < s->n_pool; i++)
        if (!s->slot[i] && s->n_cached[i] == n && !memcmp(s->cached[i], j->ids, n * sizeof *j->ids)) {
            s->used[i] = ++s->clock;
            return;
        }
    const int i = spare(s, -1);
    if (i < 0) return;
    uncache(s, i);
    if (!(s->cached[i] = malloc(n * sizeof *j->ids))) return;
    if (nn_ctx_copy(s->pool[i], s->pool[j->at]) != NN_OK) {
        uncache(s, i);
        return;
    }
    memcpy(s->cached[i], j->ids, n * sizeof *j->ids);
    s->n_cached[i] = n;
    s->used[i] = ++s->clock;
}

/* Tokens of the rendered system message sys when job j's prompt starts with them and they are enough
 * to be worth a cache entry: agent clients send one long system message with every new conversation.
 * 0 otherwise. */
static size_t system_prefix(server_t *s, const job_t *j, const char *sys) {
    int32_t *ids = NULL;
    size_t n = 0;
    if (nn_tokenize(s->m, sys, strlen(sys), &ids, &n) != NN_OK || n < SYS_CACHE_MIN || n >= j->n_ids ||
        memcmp(ids, j->ids, n * sizeof *ids) != 0)
        n = 0;
    free(ids);
    return n;
}

/* renders and tokenizes job j's prompt and places it in a context; a request error finishes it */
static void start(server_t *s, job_t *j) {
    const http_gen_req_t *r = &j->r;
    char err[512];
    const char *text = r->prompt;
    char *sys = NULL;
    if (j->chat) {
        nn_chat_msg_t *msgs = malloc(r->n_msgs * sizeof *msgs);
        if (!msgs) {
            finish(s, j, 500, NN_E_IO, "out of memory");
            return;
        }
        for (size_t k = 0; k < r->n_msgs; k++) {
            msgs[k].role = strcmp(r->msgs[k].role, "developer") ? r->msgs[k].role : "system";
            msgs[k].content = r->msgs[k].content ? r->msgs[k].content : "";
        }
        text = j->rendered = nn_chat_render(s->m, msgs, r->n_msgs, r->effort);
        sys =
            text && r->n_msgs > 1 && !strcmp(msgs[0].role, "system") ? nn_chat_render(s->m, msgs, 1, r->effort) : NULL;
        free(msgs);
        if (!text) {
            free(sys);
            finish(s, j, 400, NN_E_ARG, nn_last_error());
            return;
        }
    }
    const int trc = nn_tokenize(s->m, text, strlen(text), &j->ids, &j->n_ids);
    if (sys && trc == NN_OK) j->n_sys = system_prefix(s, j, sys);
    free(sys);
    if (trc != NN_OK || !j->n_ids || (int64_t)j->n_ids >= s->ctx) {
        if (trc != NN_OK) snprintf(err, sizeof err, "%s", nn_last_error());
        else if (!j->n_ids) snprintf(err, sizeof err, "the prompt is empty");
        else
            snprintf(err, sizeof err, "the prompt has %zu tokens; the context holds %lld", j->n_ids, (long long)s->ctx);
        finish(s, j, trc == NN_E_TOK || trc == NN_OK ? 400 : 500, trc, err);
        return;
    }
    const int penalized = r->freq_penalty != 0 || r->presence_penalty != 0;
    j->gp = (nn_gen_params_t){
        .temp = (float)r->temperature,
        .top_k = (int32_t)r->top_k,
        .top_p = (float)r->top_p,
        .min_p = (float)r->min_p,
        .freq_penalty = (float)r->freq_penalty,
        .presence_penalty = (float)r->presence_penalty,
        .penalty_last_n = penalized ? 64 : 0,
        .seed = r->seed,
        .max_tokens = (int32_t)r->max_tokens,
        .stop = (const char *const *)r->stop,
        .n_stop = r->n_stop,
    };
    const int grc = nn_gen_new(&j->g, s->m, &j->gp, on_token, j);
    if (grc != NN_OK) {
        finish(s, j, grc == NN_E_IO ? 500 : 400, grc, nn_last_error());
        return;
    }
    if (!nn_gen_sampled(j->g)) {
        const int src = nn_spec_new(&j->spec, s->m, j->ids, j->n_ids);
        j->spec_on = j->spec != NULL;
        if (src != NN_OK) {
            finish(s, j, src == NN_E_IO ? 500 : 400, src, nn_last_error());
            return;
        }
    }
    j->parts = s->parts;
    place(s, j);
    pthread_mutex_lock(&s->mu);
    j->state = JOB_RUNNING;
    pthread_cond_signal(&j->cv);
    pthread_mutex_unlock(&s->mu);
}

/* takes id as job j's next token; the job finishes when generation ends at it or its context is full */
static void take(server_t *s, job_t *j, int32_t id) {
    int done = 0;
    const int rc = nn_gen_push(j->g, id, &done);
    if (rc != NN_OK || done) {
        finish(s, j, 0, rc, NULL);
        return;
    }
    if (nn_ctx_pos(s->pool[j->at]) >= s->ctx) {
        finish(s, j, 0, NN_E_CTX, NULL);
        return;
    }
    nn_spec_push(j->spec, id);
    j->tok = id;
}

/* Prompt tokens, earliest admitted prompts first: all of them while nothing is generating, else up
 * to PF_SLICE. A finished prompt is cached and gives its first token. */
static void prefill(server_t *s) {
    size_t budget = SIZE_MAX;
    for (int k = 0; k < s->n_pool; k++)
        if (s->slot[k] && s->slot[k]->fed == s->slot[k]->n_ids) budget = PF_SLICE;
    while (budget) {
        job_t *j = NULL;
        for (int k = 0; k < s->n_pool; k++) {
            job_t *x = s->slot[k];
            if (x && x->fed < x->n_ids && (!j || x->seq < j->seq)) j = x;
        }
        if (!j) return;
        const size_t end = j->fed < j->n_sys ? j->n_sys : j->n_ids;
        const size_t n = end - j->fed < budget ? end - j->fed : budget;
        nn_ctx_t *c = s->pool[j->at];
        const int rc = nn_prefill(c, j->ids + j->fed, n, 0);
        budget -= n;
        if (rc != NN_OK) {
            finish(s, j, 0, rc, NULL);
            continue;
        }
        j->fed += n;
        if (j->fed == j->n_sys) cache(s, j, j->n_sys);
        if (j->fed < j->n_ids) continue;
        const int32_t first = nn_gen_pick(j->g, nn_logits(c));
        cache(s, j, j->n_ids);
        take(s, j, first);
    }
}

/* one speculative or plain step for a job running alone */
static void step_spec(server_t *s, job_t *j) {
    nn_ctx_t *c = s->pool[j->at];
    int32_t next = j->tok;
    int done = 0;
    const nn_stats_t before = *nn_stats(c);
    const int rc = nn_spec_gen_step(j->spec, c, j->g, j->tok, &next, &done);
    const nn_stats_t after = *nn_stats(c);
    j->spec_steps += after.spec_steps - before.spec_steps;
    j->spec_drafted += after.spec_drafted - before.spec_drafted;
    j->spec_accepted += after.spec_accepted - before.spec_accepted;
    if (rc != NN_OK || done) {
        finish(s, j, 0, rc, NULL);
        return;
    }
    if (nn_ctx_pos(c) >= s->ctx) {
        finish(s, j, 0, NN_E_CTX, NULL);
        return;
    }
    j->tok = next;
}

/* one decode step for the n jobs in slots at[] */
static void step_some(server_t *s, const int *at, int n) {
    nn_ctx_t *ctxs[NN_BATCH_MAX];
    job_t *jobs[NN_BATCH_MAX];
    int32_t ids[NN_BATCH_MAX], next[NN_BATCH_MAX];
    for (int r = 0; r < n; r++) {
        ctxs[r] = s->pool[at[r]];
        jobs[r] = s->slot[at[r]];
        ids[r] = jobs[r]->tok;
    }
    if (n == 1 && jobs[0]->spec) {
        step_spec(s, jobs[0]);
        return;
    }
    const int rc = nn_step_batch(s->m, ctxs, ids, n, next);
    if (rc == NN_E_UNSUPPORTED && n > 1) {
        fprintf(stderr, "nomnom serve: %s; stepping one request at a time\n", nn_last_error());
        s->batch = 1;
        for (int r = 0; r < n; r++) step_some(s, at + r, 1);
        return;
    }
    for (int r = 0; r < n; r++) {
        job_t *j = jobs[r];
        if (rc != NN_OK) finish(s, j, 0, rc, NULL);
        else take(s, j, nn_gen_sampled(j->g) ? nn_gen_pick(j->g, nn_logits(ctxs[r])) : next[r]);
    }
}

static void step(server_t *s) {
    int at[NN_BATCH_MAX], n = 0;
    for (int i = 0; i < s->n_pool; i++) {
        const job_t *j = s->slot[i];
        if (j && j->fed == j->n_ids) at[n++] = i;
    }
    for (int k = 0; k < n; k += s->batch) step_some(s, at + k, n - k < s->batch ? n - k : s->batch);
}

static void *scheduler(void *arg) {
    server_t *s = arg;
    for (;;) {
        job_t *fresh[NN_BATCH_MAX];
        int n_fresh = 0, busy = 0;
        pthread_mutex_lock(&s->mu);
        for (;;) {
            busy = 0;
            for (int i = 0; i < s->n_pool; i++) busy += s->slot[i] != NULL;
            if (busy || s->head || s->closing) break;
            pthread_cond_wait(&s->work, &s->mu);
        }
        for (job_t *j; s->closing && (j = s->head);) {
            s->head = j->next;
            j->code = 503;
            snprintf(j->err, sizeof j->err, "the server is shutting down");
            j->state = JOB_DONE;
            pthread_cond_signal(&j->cv);
        }
        while (busy + n_fresh < s->n_pool && s->head) {
            job_t *j = s->head;
            s->head = j->next;
            j->seq = s->n_admitted++;
            fresh[n_fresh++] = j;
        }
        const int closing = s->closing;
        pthread_mutex_unlock(&s->mu);
        if (closing && !busy) break;
        for (int k = 0; k < n_fresh; k++) start(s, fresh[k]);
        for (int i = 0; closing && i < s->n_pool; i++) {
            job_t *j = s->slot[i];
            if (j && j->fed < j->n_ids) finish(s, j, 0, NN_OK, NULL);
        }
        prefill(s);
        step(s);
    }
    return NULL;
}

static void handle_gen(server_t *s, int fd, const http_req_t *rq, int chat) {
    job_t *j = calloc(1, sizeof *j);
    if (!j) {
        respond_error(fd, 500, "out of memory");
        return;
    }
    char err[512];
    *j = (job_t){.s = s, .chat = chat, .at = -1, .last = -1, .t0 = now_s(), .created = (long long)time(NULL)};
    pthread_cond_init(&j->cv, NULL);
    if (http_parse_gen(rq->body, rq->body_len, chat, &j->r, err, sizeof err) != 0) {
        respond_error(fd, 400, err);
        goto done;
    }
    if (j->r.has_tools && !s->ignore_tools) {
        respond_error(fd, 400,
                      "tool calling is not supported; start the server with --ignore-tools to drop tool definitions");
        goto done;
    }
    j->stream = j->r.stream;
    pthread_mutex_lock(&s->mu);
    if (s->closing) {
        pthread_mutex_unlock(&s->mu);
        respond_error(fd, 503, "the server is shutting down");
        goto done;
    }
    snprintf(j->id, sizeof j->id, "%s-%llu", chat ? "chatcmpl" : "cmpl", (unsigned long long)++s->n_req);
    if (s->tail && s->head) s->tail->next = j;
    else s->head = j;
    s->tail = j;
    pthread_cond_signal(&s->work);
    while (j->state == JOB_QUEUED) pthread_cond_wait(&j->cv, &s->mu);
    const int refused = j->state == JOB_DONE && j->code;
    pthread_mutex_unlock(&s->mu);
    if (refused) {
        respond_error(fd, j->code, j->err);
        goto done;
    }
    int gone = 0;
    if (j->stream) {
        static const char head[] = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                                   "Connection: close\r\n\r\n";
        http_buf_t b = {0};
        if (chat) put_event(&b, j, "\"delta\":{\"role\":\"assistant\",\"content\":\"\"}", NULL, 0, NULL);
        gone = b.oom || send_all(fd, head, sizeof head - 1) != 0 || send_all(fd, b.p, b.len) != 0;
        free(b.p);
    }
    for (int done = 0; !done;) {
        pthread_mutex_lock(&s->mu);
        j->gone |= gone;
        while (!j->out.len && j->state != JOB_DONE) pthread_cond_wait(&j->cv, &s->mu);
        http_buf_t out = j->out;
        j->out = (http_buf_t){.oom = out.oom};
        done = j->state == JOB_DONE;
        pthread_mutex_unlock(&s->mu);
        if (out.len && !gone) gone = send_all(fd, out.p, out.len) != 0;
        free(out.p);
    }
    const int rc = j->rc;
    char spec[96] = "";
    if (j->spec_on)
        snprintf(spec, sizeof spec, "; spec %lld steps, %lld/%lld accepted", (long long)j->spec_steps,
                 (long long)j->spec_accepted, (long long)j->spec_drafted);
    fprintf(stderr, "%s %s: %zu prompt (%zu cached) + %lld generated tokens in %.0f ms (%s)%s\n", rq->method, rq->path,
            j->n_ids, j->cached, (long long)j->n_tokens, (now_s() - j->t0) * 1e3,
            rc == NN_OK || rc == NN_E_CTX ? j->finish : j->err, spec);
    if (gone) goto done;
    if (j->content.oom || j->reasoning.oom || j->out.oom || (rc != NN_OK && rc != NN_E_CTX)) {
        const char *msg = rc != NN_OK && rc != NN_E_CTX ? j->err : "out of memory";
        if (!j->stream) {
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
    if (j->stream) {
        http_buf_t b = {0};
        put_event(&b, j, chat ? "\"delta\":{}" : "\"text\":\"\"", NULL, 0, j->finish);
        if (j->r.include_usage)
            http_put_usage_event(&b, j->id, chat ? "chat.completion.chunk" : "text_completion", j->created, s->family,
                                 (int64_t)j->n_ids, (int64_t)j->cached, j->n_tokens);
        PUT(&b, "data: [DONE]\n\n");
        if (!b.oom) send_all(fd, b.p, b.len);
        free(b.p);
        goto done;
    }
    http_buf_t b = {0};
    http_printf(&b, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%lld,\"model\":\"%s\",\"choices\":[{\"index\":0,",
                j->id, chat ? "chat.completion" : "text_completion", j->created, s->family);
    if (chat) {
        PUT(&b, "\"message\":{\"role\":\"assistant\",\"content\":");
        http_put_json_str(&b, j->content.p ? j->content.p : "", j->content.len);
        if (j->reasoning.len) {
            PUT(&b, ",\"reasoning_content\":");
            http_put_json_str(&b, j->reasoning.p, j->reasoning.len);
        }
        PUT(&b, "}");
    } else {
        PUT(&b, "\"text\":");
        http_put_json_str(&b, j->content.p ? j->content.p : "", j->content.len);
    }
    http_printf(&b,
                ",\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%lld,"
                "\"total_tokens\":%lld,\"prompt_tokens_details\":{\"cached_tokens\":%zu}}}",
                j->finish, j->n_ids, (long long)j->n_tokens, (long long)j->n_ids + j->n_tokens, j->cached);
    if (b.oom) respond_error(fd, 500, "out of memory");
    else respond(fd, 200, "application/json", b.p, b.len);
    free(b.p);
done:
    pthread_cond_destroy(&j->cv);
    free(j->content.p);
    free(j->reasoning.p);
    free(j->out.p);
    nn_spec_free(j->spec);
    free(j->ids);
    free(j->rendered);
    http_gen_req_free(&j->r);
    free(j);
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
                               s->family);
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

typedef struct {
    server_t *s;
    int fd;
} conn_t;

static void *connection(void *arg) {
    conn_t *c = arg;
    server_t *s = c->s;
    handle_conn(s, c->fd);
    close(c->fd);
    free(c);
    pthread_mutex_lock(&s->mu);
    s->conns--;
    pthread_cond_signal(&s->idle);
    pthread_mutex_unlock(&s->mu);
    return NULL;
}

/* waits on cv for up to ms; a signal may land on a Metal thread, so waiters wake to look at g_quit */
static void wait_ms(pthread_cond_t *cv, pthread_mutex_t *mu, int ms) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_nsec += (long)ms * 1000000L;
    ts.tv_sec += ts.tv_nsec / 1000000000L;
    ts.tv_nsec %= 1000000000L;
    pthread_cond_timedwait(cv, mu, &ts);
}

int nn_serve(const nn_serve_opts_t *o, char *err, size_t errsz) {
    server_t s = {.ctx = o->ctx, .ignore_tools = o->ignore_tools};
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
    s.family = nn_model_family(s.m);
    int32_t *probe = NULL;
    size_t n_probe = 0;
    int ret = -1, lfd = -1, sched = 0;
    pthread_t sched_thread;
    pthread_mutex_init(&s.mu, NULL);
    pthread_cond_init(&s.work, NULL);
    pthread_cond_init(&s.idle, NULL);
    if (nn_tokenize(s.m, "", 0, &probe, &n_probe) != NN_OK) {
        snprintf(err, errsz, "%s", nn_last_error());
        goto done;
    }
    reply_parts_init(&s.parts, s.m);
    while (s.n_pool < o->parallel && (s.pool[s.n_pool] = nn_ctx_new(s.m))) s.n_pool++;
    if (!s.n_pool) {
        snprintf(err, errsz, "%s", nn_last_error());
        goto done;
    }
    if (s.n_pool < o->parallel) fprintf(stderr, "nomnom serve: %s\n", nn_last_error());
    s.batch = s.n_pool;
    const int one = 1;
    if ((lfd = socket(AF_INET, SOCK_STREAM, 0)) < 0 || setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one) ||
        bind(lfd, (struct sockaddr *)&addr, sizeof addr) != 0 || listen(lfd, MAX_CONN) != 0) {
        snprintf(err, errsz, "listen on %s:%d: %s", o->host, o->port, strerror(errno));
        goto done;
    }
    if (pthread_create(&sched_thread, NULL, scheduler, &s) != 0) {
        snprintf(err, errsz, "could not start the scheduler thread");
        goto done;
    }
    sched = 1;
    struct sigaction sa = {.sa_handler = on_signal};
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    fprintf(stderr, "nomnom serve: %s (%s, ctx %lld, %d requests at a time) on http://%s:%d\n", o->artifact, s.family,
            (long long)o->ctx, s.n_pool, o->host, o->port);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    while (!g_quit) {
        pthread_mutex_lock(&s.mu);
        while (s.conns >= MAX_CONN && !g_quit) wait_ms(&s.idle, &s.mu, 250);
        pthread_mutex_unlock(&s.mu);
        struct pollfd pf = {lfd, POLLIN, 0};
        if (g_quit || poll(&pf, 1, 250) <= 0) continue;
        const int fd = accept(lfd, NULL, NULL);
        if (fd < 0) continue;
        const struct timeval tv = {SEND_TIMEOUT_S, 0};
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        conn_t *c = malloc(sizeof *c);
        pthread_t t;
        pthread_mutex_lock(&s.mu);
        if (c) *c = (conn_t){&s, fd};
        if (c && pthread_create(&t, &attr, connection, c) == 0) {
            s.conns++;
        } else {
            free(c);
            close(fd);
        }
        pthread_mutex_unlock(&s.mu);
    }
    pthread_attr_destroy(&attr);
    fprintf(stderr, "nomnom serve: shutting down\n");
    ret = 0;
done:
    if (lfd >= 0) close(lfd);
    pthread_mutex_lock(&s.mu);
    s.closing = 1;
    pthread_cond_signal(&s.work);
    pthread_mutex_unlock(&s.mu);
    if (sched) pthread_join(sched_thread, NULL);
    pthread_mutex_lock(&s.mu);
    while (s.conns > 0) wait_ms(&s.idle, &s.mu, 250);
    pthread_mutex_unlock(&s.mu);
    free(probe);
    for (int i = 0; i < s.n_pool; i++) {
        free(s.cached[i]);
        nn_ctx_free(s.pool[i]);
    }
    nn_model_close(s.m);
    pthread_cond_destroy(&s.idle);
    pthread_cond_destroy(&s.work);
    pthread_mutex_destroy(&s.mu);
    return ret;
}
