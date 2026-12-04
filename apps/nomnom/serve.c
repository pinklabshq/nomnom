/* serve - OpenAI-compatible endpoint that runs its requests together.
 *
 * POST /v1/chat/completions and /v1/completions (stream or not), GET
 * /v1/models and /health. A thread per connection reads the request and
 * writes the response. One scheduler thread owns the model and a pool of
 * contexts: it admits queued requests into contexts, prefills their prompts
 * up to PF_SLICE tokens at a time between decode steps, and steps every
 * generating request in one nn_step_batch or batched speculative verify call.
 * Contexts without a request keep copies of recent prompts as they stood before generation; a request
 * whose prompt extends one starts from a copy of it. Every response closes
 * the connection. Chat replies carry the model's reasoning in
 * reasoning_content, apart from content. */
#include <arpa/inet.h>
#include <dirent.h>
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
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>
#include <utime.h>

#include "api/gen.h"
#include "api/spec.h"
#include "cli.h"
#include "format/hf.h"
#include "format/sha256.h"
#include "http.h"
#include "tok/chat_template.h"
#include "toolcall.h"

#define HEADER_MS 10000
#define BODY_MS 30000
#define SEND_TIMEOUT_S 30
#define MAX_CONN 64
/* prompt tokens prefilled between two decode steps, over one or more prompts */
#define PF_SLICE 256
#define SYS_CACHE_MIN 512 /* tokens */
#define DISK_CACHE_STEP 512
#define DISK_WRITE_CAP (1ull << 30)

#define PUT(b, lit) http_put(b, lit, sizeof lit - 1)

static volatile sig_atomic_t g_quit;

static void on_signal(int sig) {
    (void)sig;
    g_quit = 1;
}

enum { JOB_QUEUED, JOB_RUNNING, JOB_DONE };

typedef struct server server_t;

typedef struct disk_write {
    struct disk_write *next;
    char *path;
    nn_snap_t *snap;
    uint64_t bytes;
} disk_write_t;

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
    int pipe;                  /* greedy steps in flight for a single-context job: 0, 1 or 2 */
    reply_parts_t parts;
    int64_t n_tokens; /* sampled, EOS excluded */
    int64_t spec_steps, spec_drafted, spec_accepted;
    int spec_on;
    int32_t last;
    http_buf_t content, reasoning;
    nn_tool_parser_t tool;
    int tools_on;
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
    const char *api_key;
    int cors;
    reply_parts_t parts;
    nn_ctx_t *pool[NN_BATCH_MAX];
    job_t *slot[NN_BATCH_MAX];
    /* a context without a request may hold the prompt cached[i] (n_cached[i] tokens), used at clock
     * used[i] */
    int32_t *cached[NN_BATCH_MAX];
    size_t n_cached[NN_BATCH_MAX];
    uint64_t used[NN_BATCH_MAX], clock;
    int n_pool, batch; /* contexts per step: n_pool, or 1 when the file has no batched kernels */
    int pf_cur;        /* round-robin cursor across prefilling slots */
    const char *prefix_dir;
    uint64_t prefix_budget;
    pthread_mutex_t diskq_mu;
    pthread_cond_t diskq_cv;
    disk_write_t *diskq_head, *diskq_tail, *diskq_cur;
    uint64_t diskq_bytes;
    int diskq_closing;
    uint8_t model_key[32];
    int precision; /* what the disk prefix key was built for */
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

#define CORS_HEADERS                                                                                                   \
    "Access-Control-Allow-Origin: *\r\n"                                                                               \
    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"                                                             \
    "Access-Control-Allow-Headers: Authorization, Content-Type, *\r\n"                                                 \
    "Access-Control-Max-Age: 86400\r\n"

static void respond_ex(int fd, int code, int cors, const char *extra, const char *ctype, const char *body, size_t n) {
    char head[768], clen[48] = "";
    if (code != 204) snprintf(clen, sizeof clen, "Content-Length: %zu\r\n", n);
    const int hl = snprintf(head, sizeof head, "HTTP/1.1 %d %s\r\n%s%s%s%s%s%sConnection: close\r\n\r\n", code,
                            http_reason(code), ctype ? "Content-Type: " : "", ctype ? ctype : "", ctype ? "\r\n" : "",
                            extra ? extra : "", clen, cors ? CORS_HEADERS : "");
    if (hl > 0 && (size_t)hl < sizeof head && send_all(fd, head, (size_t)hl) == 0 && n) send_all(fd, body, n);
}

static void error_json(http_buf_t *b, int code, const char *msg) {
    PUT(b, "{\"error\":{\"message\":");
    http_put_json_str(b, msg, strlen(msg));
    http_printf(b, ",\"type\":\"%s\",\"code\":%d}}",
                code >= 500 && code != 501 ? "server_error" : "invalid_request_error", code);
}

static void respond_error_ex(int fd, int code, int cors, const char *extra, const char *msg) {
    http_buf_t b = {0};
    error_json(&b, code, msg);
    if (b.oom) respond_ex(fd, 500, cors, NULL, "text/plain", "out of memory", sizeof "out of memory" - 1);
    else respond_ex(fd, code, cors, extra, "application/json", b.p, b.len);
    free(b.p);
}

static void respond_error(int fd, int code, int cors, const char *msg) { respond_error_ex(fd, code, cors, NULL, msg); }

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

/* queues ev on the job's stream under the lock; nonzero when the client stopped reading */
static int push_event(job_t *j, http_buf_t *ev) {
    server_t *s = j->s;
    if (!ev->len && !ev->oom) return 0;
    pthread_mutex_lock(&s->mu);
    if (ev->oom) j->out.oom = 1;
    else http_put(&j->out, ev->p, ev->len);
    pthread_cond_signal(&j->cv);
    const int stop = j->gone || j->out.oom;
    pthread_mutex_unlock(&s->mu);
    return stop;
}

static int emit_text(job_t *j, const char *text, size_t len, int thinking) {
    if (!len) return 0;
    if (!j->stream) http_put(thinking ? &j->reasoning : &j->content, text, len);
    http_buf_t ev = {0};
    if (j->stream) {
        const char *field = !j->chat   ? "\"text\":"
                            : thinking ? "\"delta\":{\"reasoning_content\":"
                                       : "\"delta\":{\"content\":";
        put_event(&ev, j, field, text, len, NULL);
    }
    const int stop = push_event(j, &ev);
    free(ev.p);
    return stop;
}

static int emit_tool_call(job_t *j, const nn_tool_call_t *c, size_t index) {
    if (!j->stream) return 0;
    http_buf_t ev = {0};
    http_printf(&ev,
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%zu,\"id\":\"call_%zu\","
                "\"type\":\"function\",\"function\":{\"name\":",
                j->id, j->created, j->s->family, index, index + 1);
    http_put_json_str(&ev, c->name, strlen(c->name));
    PUT(&ev, ",\"arguments\":");
    http_put_json_str(&ev, c->arguments, strlen(c->arguments));
    PUT(&ev, "}}]},\"finish_reason\":null}]}\n\n");
    const int stop = push_event(j, &ev);
    free(ev.p);
    return stop;
}

/* the scheduler's token callback: text goes to the job's buffers, events to its connection thread */
static int on_token(void *user, int32_t id, const char *text, size_t len) {
    job_t *j = user;
    server_t *s = j->s;
    if (id >= 0) {
        j->last = id;
        if (!nn_model_eos(s->m, id)) j->n_tokens++;
    }
    int stop = 0, passed = 1;
    if (j->tools_on) {
        const char *flush = NULL;
        size_t flen = 0;
        const nn_tool_action_t act = nn_tool_parser_step(&j->tool, id, text, len, &flush, &flen);
        if (act == NN_TOOL_TEXT) stop |= emit_text(j, flush, flen, 0);
        else if (act == NN_TOOL_CALL)
            stop |= emit_tool_call(j, &j->tool.calls.v[j->tool.calls.n - 1], j->tool.calls.n - 1);
        passed = act == NN_TOOL_PASS;
    }
    if (passed && len) stop |= emit_text(j, text, len, j->chat && j->parts.thinking);
    if (j->chat && id >= 0) reply_parts_step(&j->parts, id);
    return stop || g_quit || j->content.oom || j->reasoning.oom;
}

/* hands job j over to its connection thread and frees its context; the scheduler does not touch j
 * afterwards */
static void pipe_abort(server_t *s, job_t *j);

static void finish(server_t *s, job_t *j, int code, int rc, const char *msg) {
    if (j->pipe) pipe_abort(s, j);
    if (j->at >= 0) s->slot[j->at] = NULL;
    if (j->g) rc = nn_gen_end(j->g, rc);
    if (j->tools_on && (rc == NN_OK || rc == NN_E_CTX)) {
        const char *flush = NULL;
        size_t flen = 0;
        if (nn_tool_parser_finish(&j->tool, &flush, &flen) == NN_TOOL_TEXT) emit_text(j, flush, flen, 0);
    }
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
    j->finish = length ? "length" : j->tool.calls.n ? "tool_calls" : "stop";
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

/* The checkpoint identity covers config.json and the tensor tables, not the weights, so the size and
 * modification time of every shard go into the key too: a fine-tune with the same layout must not
 * reuse another model's cached contexts. */
static int name_cmp(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

static int model_key_read(const char *path, uint8_t out[32], char *err, size_t errsz) {
    hf_model_t *hf = NULL;
    if (hf_open(&hf, path, err, errsz) != NN_OK) return -1;
    nn_sha256_t h;
    nn_sha256_init(&h);
    nn_sha256_update(&h, hf->identity, 32);
    hf_close(hf);
    DIR *d = opendir(path);
    if (!d) return -1;
    char *names[256];
    int n = 0;
    struct dirent *e;
    while ((e = readdir(d)) && n < 256) {
        const size_t len = strlen(e->d_name);
        if (len > 12 && !strcmp(e->d_name + len - 12, ".safetensors") && (names[n] = strdup(e->d_name))) n++;
    }
    closedir(d);
    qsort(names, (size_t)n, sizeof *names, name_cmp);
    for (int i = 0; i < n; i++) {
        char p[2048];
        struct stat st;
        snprintf(p, sizeof p, "%s/%s", path, names[i]);
        nn_sha256_update(&h, names[i], strlen(names[i]) + 1);
        if (stat(p, &st) == 0) {
            const uint64_t v[3] = {(uint64_t)st.st_size, (uint64_t)st.st_mtimespec.tv_sec,
                                   (uint64_t)st.st_mtimespec.tv_nsec};
            nn_sha256_update(&h, v, sizeof v);
        }
        free(names[i]);
    }
    nn_sha256_final(&h, out);
    return 0;
}

static void hash_u64(nn_sha256_t *h, uint64_t x) {
    uint8_t b[8];
    for (int i = 0; i < 8; i++) b[i] = (uint8_t)(x >> (8 * i));
    nn_sha256_update(h, b, sizeof b);
}

static int disk_path(const server_t *s, const int32_t *ids, size_t n, char *out, size_t cap) {
    if (!s->prefix_dir) return 0;
    nn_sha256_t h;
    nn_sha256_init(&h);
    nn_sha256_update(&h, s->model_key, sizeof s->model_key);
    hash_u64(&h, (uint64_t)s->precision);
    hash_u64(&h, (uint64_t)s->ctx);
    hash_u64(&h, n);
    nn_sha256_update(&h, ids, n * sizeof *ids);
    uint8_t d[32];
    nn_sha256_final(&h, d);
    const int k = snprintf(out, cap, "%s/", s->prefix_dir);
    if (k < 0 || (size_t)k + 64 >= cap) return 0;
    for (int i = 0; i < 32; i++) snprintf(out + k + 2 * i, 3, "%02x", d[i]);
    return 1;
}

static int disk_write_pending_locked(const server_t *s, const char *path) {
    if (s->diskq_cur && !strcmp(s->diskq_cur->path, path)) return 1;
    for (const disk_write_t *w = s->diskq_head; w; w = w->next)
        if (!strcmp(w->path, path)) return 1;
    return 0;
}

static int disk_write_pending(server_t *s, const char *path) {
    pthread_mutex_lock(&s->diskq_mu);
    const int pending = disk_write_pending_locked(s, path);
    pthread_mutex_unlock(&s->diskq_mu);
    return pending;
}

/* the longest boundary on disk whose snapshot loads; *changed is nonzero when a failed probe changed the context */
static size_t disk_load(server_t *s, job_t *j, int at, size_t above, char *hit, size_t cap, int *changed) {
    *changed = 0;
    if (!s->prefix_dir) return 0;
    const int64_t before = nn_ctx_pos(s->pool[at]);
    char path[4096];
    for (size_t n = j->n_ids / DISK_CACHE_STEP * DISK_CACHE_STEP; n > above; n -= DISK_CACHE_STEP) {
        if (!disk_path(s, j->ids, n, path, sizeof path) || disk_write_pending(s, path) || access(path, F_OK) != 0)
            continue;
        const int rc = nn_ctx_load_prefix(s->pool[at], path, j->ids, n);
        if (rc == NN_OK) {
            snprintf(hit, cap, "%s", path);
            return n;
        }
        if (rc == NN_E_FORMAT || rc == NN_E_ARG) unlink(path);
    }
    *changed = nn_ctx_pos(s->pool[at]) != before;
    return 0;
}

typedef struct {
    char name[65];
    struct timespec at;
    uint64_t size;
} prefix_ent_t;

static int hex64(const char *s) {
    for (int i = 0; i < 64; i++)
        if (!((s[i] >= '0' && s[i] <= '9') || (s[i] >= 'a' && s[i] <= 'f'))) return 0;
    return s[64] == 0;
}

static int older(const void *aa, const void *bb) {
    const prefix_ent_t *a = aa, *b = bb;
    if (a->at.tv_sec != b->at.tv_sec) return (a->at.tv_sec > b->at.tv_sec) - (a->at.tv_sec < b->at.tv_sec);
    return (a->at.tv_nsec > b->at.tv_nsec) - (a->at.tv_nsec < b->at.tv_nsec);
}

static void disk_evict(server_t *s) {
    DIR *d = opendir(s->prefix_dir);
    if (!d) return;
    prefix_ent_t *ents = NULL;
    size_t n = 0, cap = 0, total = 0;
    char path[4096];
    for (;;) {
        struct dirent *de = readdir(d);
        if (!de) break;
        if (!hex64(de->d_name)) continue;
        if ((size_t)snprintf(path, sizeof path, "%s/%s", s->prefix_dir, de->d_name) >= sizeof path) continue;
        struct stat st;
        if (lstat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) continue;
        if (n == cap) {
            const size_t nc = cap ? cap * 2 : 32;
            prefix_ent_t *ne = realloc(ents, nc * sizeof *ne);
            if (!ne) break;
            ents = ne;
            cap = nc;
        }
        snprintf(ents[n].name, sizeof ents[n].name, "%s", de->d_name);
        ents[n].at = st.st_atimespec.tv_sec || st.st_atimespec.tv_nsec ? st.st_atimespec : st.st_mtimespec;
        ents[n].size = (uint64_t)st.st_size;
        total = UINT64_MAX - total < ents[n].size ? UINT64_MAX : total + ents[n].size;
        n++;
    }
    closedir(d);
    if (total <= s->prefix_budget) {
        free(ents);
        return;
    }
    qsort(ents, n, sizeof *ents, older);
    for (size_t i = 0; i < n && total > s->prefix_budget; i++) {
        if ((size_t)snprintf(path, sizeof path, "%s/%s", s->prefix_dir, ents[i].name) >= sizeof path) continue;
        if (unlink(path) == 0) total -= ents[i].size < total ? ents[i].size : total;
    }
    free(ents);
}

static void disk_touch(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) return;
    const struct utimbuf t = {time(NULL), st.st_mtime};
    utime(path, &t);
}

/* writes queued snapshots in order, including every one left when the server closes */
static void *disk_writer(void *arg) {
    server_t *s = arg;
    for (;;) {
        pthread_mutex_lock(&s->diskq_mu);
        while (!s->diskq_head && !s->diskq_closing) pthread_cond_wait(&s->diskq_cv, &s->diskq_mu);
        disk_write_t *w = s->diskq_head;
        if (!w) {
            pthread_mutex_unlock(&s->diskq_mu);
            break;
        }
        s->diskq_head = w->next;
        if (!s->diskq_head) s->diskq_tail = NULL;
        s->diskq_bytes -= w->bytes;
        s->diskq_cur = w;
        pthread_mutex_unlock(&s->diskq_mu);

        const int rc = nn_snap_write(w->snap, w->path);
        if (rc != NN_OK)
            fprintf(stderr, "nomnom serve: could not write prefix snapshot %s: %s\n", w->path, nn_last_error());
        disk_evict(s);
        nn_snap_free(w->snap);

        pthread_mutex_lock(&s->diskq_mu);
        s->diskq_cur = NULL;
        pthread_mutex_unlock(&s->diskq_mu);
        free(w->path);
        free(w);
    }
    return NULL;
}

static void disk_write_free(disk_write_t *w) {
    nn_snap_free(w->snap);
    free(w->path);
    free(w);
}

static void disk_save(server_t *s, job_t *j, size_t n) {
    if (!s->prefix_dir || !n || n % DISK_CACHE_STEP) return;
    char path[4096];
    if (!disk_path(s, j->ids, n, path, sizeof path) || disk_write_pending(s, path)) return;
    nn_snap_t *snap = NULL;
    if (nn_ctx_snapshot(s->pool[j->at], &snap) != NN_OK) return;
    disk_write_t *w = calloc(1, sizeof *w);
    if (w) w->path = malloc(strlen(path) + 1);
    if (!w || !w->path) {
        free(w);
        nn_snap_free(snap);
        return;
    }
    snprintf(w->path, strlen(path) + 1, "%s", path);
    w->snap = snap;
    w->bytes = nn_snap_bytes(snap);

    pthread_mutex_lock(&s->diskq_mu);
    const int duplicate = disk_write_pending_locked(s, path);
    const int over = w->bytes > DISK_WRITE_CAP || s->diskq_bytes > DISK_WRITE_CAP - w->bytes;
    const int closing = s->diskq_closing;
    const uint64_t queued = s->diskq_bytes;
    if (!closing && !duplicate && !over) {
        if (s->diskq_tail) s->diskq_tail->next = w;
        else s->diskq_head = w;
        s->diskq_tail = w;
        s->diskq_bytes += w->bytes;
        pthread_cond_signal(&s->diskq_cv);
    }
    pthread_mutex_unlock(&s->diskq_mu);
    if (closing || duplicate || over) {
        if (over && !duplicate && !closing)
            fprintf(stderr, "nomnom serve: prefix snapshot %s (%llu bytes) skipped; %llu bytes queued (cap %llu)\n",
                    path, (unsigned long long)w->bytes, (unsigned long long)queued, (unsigned long long)DISK_WRITE_CAP);
        disk_write_free(w);
    }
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
    const size_t mem_n = hit >= 0 ? s->n_cached[hit] : 0;
    char dpath[4096];
    int i = spare(s, hit);
    if (i < 0) i = hit;
    if (hit >= 0) s->used[hit] = ++s->clock;
    int disk_changed = 0;
    size_t disk_n = 0;
    if (i >= 0) disk_n = disk_load(s, j, i, mem_n, dpath, sizeof dpath, &disk_changed);
    if (disk_n) {
        j->fed = disk_n;
        disk_touch(dpath);
    } else {
        const int hit_intact = hit >= 0 && nn_ctx_pos(s->pool[hit]) == (int64_t)mem_n;
        if (hit_intact && i == hit && !disk_changed) j->fed = mem_n;
        else if (hit_intact && i != hit && nn_ctx_copy(s->pool[i], s->pool[hit]) == NN_OK) j->fed = mem_n;
        else if (i >= 0) nn_ctx_reset(s->pool[i]);
    }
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

static int32_t special_id(nn_model_t *m, const char *text) {
    int32_t *ids = NULL, id = -2;
    size_t n = 0;
    if (nn_tokenize(m, text, strlen(text), &ids, &n) == NN_OK && n == 1) id = ids[0];
    free(ids);
    return id;
}

static void take(server_t *s, job_t *j, int32_t id);

/* renders and tokenizes job j's prompt and places it in a context; a request error finishes it */
static void start(server_t *s, job_t *j) {
    const http_gen_req_t *r = &j->r;
    char err[512];
    const char *text = r->prompt;
    char *sys = NULL;
    if (j->chat) {
        const size_t n_tools = !s->ignore_tools && !r->tools_suppressed ? r->n_tools : 0;
        nn_chat_tool_t *tools = n_tools ? calloc(n_tools, sizeof *tools) : NULL;
        nn_chat_turn_t *msgs = calloc(r->n_msgs ? r->n_msgs : 1, sizeof *msgs);
        if (!msgs || (n_tools && !tools)) {
            free(tools);
            free(msgs);
            finish(s, j, 500, NN_E_IO, "out of memory");
            return;
        }
        for (size_t k = 0; k < n_tools; k++) tools[k].json = r->tools[k];
        for (size_t k = 0; k < r->n_msgs; k++) {
            const http_msg_t *m = &r->msgs[k];
            msgs[k].role = strcmp(m->role, "developer") ? m->role : "system";
            msgs[k].content = m->content;
            msgs[k].parts = (const char *const *)m->parts;
            msgs[k].n_parts = m->n_parts;
            msgs[k].reasoning = m->reasoning;
            msgs[k].name = m->name;
            msgs[k].tool_call_id = m->tool_call_id;
            msgs[k].n_calls = m->n_calls;
            if (m->n_calls) {
                nn_chat_call_t *calls = calloc(m->n_calls, sizeof *calls);
                if (!calls) {
                    for (size_t q = 0; q < k; q++) free((void *)msgs[q].calls);
                    free(msgs);
                    free(tools);
                    finish(s, j, 500, NN_E_IO, "out of memory");
                    return;
                }
                for (size_t q = 0; q < m->n_calls; q++) {
                    calls[q].id = m->calls[q].id;
                    calls[q].name = m->calls[q].name;
                    calls[q].arguments = m->calls[q].arguments;
                }
                msgs[k].calls = calls;
            }
        }
        double effort = NN_CHAT_EFFORT_DEFAULT;
        if (r->effort && nn_chat_effort_value(r->effort, &effort) != 0) {
            snprintf(err, sizeof err, "unknown reasoning effort '%s'", r->effort);
            text = NULL;
        } else {
            text = j->rendered = nn_chat_format_ex(msgs, r->n_msgs, effort, tools, n_tools, err, sizeof err);
            sys = text && r->n_msgs > 1 && !strcmp(msgs[0].role, "system")
                      ? nn_chat_format_ex(msgs, 1, effort, tools, n_tools, err, sizeof err)
                      : NULL;
        }
        for (size_t k = 0; k < r->n_msgs; k++) free((void *)msgs[k].calls);
        free(msgs);
        free(tools);
        if (!text) {
            free(sys);
            finish(s, j, 400, NN_E_ARG, err);
            return;
        }
        j->tools_on = n_tools > 0;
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
    const int src = nn_spec_new(&j->spec, s->m, j->ids, j->n_ids);
    j->spec_on = j->spec != NULL;
    if (src != NN_OK) {
        finish(s, j, src == NN_E_IO ? 500 : 400, src, nn_last_error());
        return;
    }
    j->parts = s->parts;
    if (j->tools_on)
        nn_tool_parser_init(&j->tool, special_id(s->m, "<|content_invoke_tool_json|>"),
                            special_id(s->m, "<|end_message|>"), special_id(s->m, "<|content_text|>"),
                            special_id(s->m, "<|content_thinking|>"), special_id(s->m, "<|message_model|>"));
    place(s, j);
    if (j->fed == j->n_ids) take(s, j, nn_gen_pick(j->g, nn_logits(s->pool[j->at])));
    pthread_mutex_lock(&s->mu);
    if (j->state != JOB_DONE) j->state = JOB_RUNNING;
    pthread_cond_signal(&j->cv);
    pthread_mutex_unlock(&s->mu);
}

/* pushes id as job j's next token; *done means generation ended at it */
static int take_push(server_t *s, job_t *j, int32_t id, int *done) {
    *done = 0;
    int d = 0;
    const int rc = nn_gen_push(j->g, id, &d);
    if (rc != NN_OK) return rc;
    if (d) {
        *done = 1;
        return NN_OK;
    }
    if (nn_ctx_pos(s->pool[j->at]) >= s->ctx) {
        *done = 1;
        return NN_E_CTX;
    }
    nn_spec_push(j->spec, id);
    j->tok = id;
    return NN_OK;
}

/* takes id as job j's next token; the job finishes when generation ends at it or its context is full */
static void take(server_t *s, job_t *j, int32_t id) {
    int done;
    const int rc = take_push(s, j, id, &done);
    if (rc != NN_OK || done) finish(s, j, 0, rc, NULL);
}

/* the prompt positions worth a disk snapshot: the system message's and the whole prompt's last
 * DISK_CACHE_STEP boundaries */
static int disk_point(const job_t *j, size_t at) {
    return at &&
           (at == j->n_ids / DISK_CACHE_STEP * DISK_CACHE_STEP || at == j->n_sys / DISK_CACHE_STEP * DISK_CACHE_STEP);
}

static size_t disk_next(const job_t *j) {
    const size_t sys = j->n_sys / DISK_CACHE_STEP * DISK_CACHE_STEP,
                 last = j->n_ids / DISK_CACHE_STEP * DISK_CACHE_STEP;
    if (sys > j->fed && sys < last) return sys;
    return last > j->fed ? last : 0;
}

/* Prompt tokens: one model prefill chunk when nothing is decoding (512 in Full mode, up to 2048 in
 * cache mode), or PF_SLICE while requests are decoding; round-robin across prefilling slots so
 * arriving prompts interleave within one chunk and client disconnects abort promptly. */
static void prefill(server_t *s) {
    int decoding = 0;
    for (int k = 0; k < s->n_pool; k++)
        if (s->slot[k] && s->slot[k]->fed == s->slot[k]->n_ids) {
            decoding = 1;
            break;
        }
    size_t budget = decoding ? PF_SLICE : (size_t)nn_model_chunk(s->m);
    if (!budget) budget = PF_SLICE;
    while (budget) {
        int picked = -1;
        for (int off = 0; off < s->n_pool; off++) {
            const int k = (s->pf_cur + off) % s->n_pool;
            job_t *x = s->slot[k];
            if (x && x->fed < x->n_ids) {
                picked = k;
                break;
            }
        }
        if (picked < 0) return;
        job_t *j = s->slot[picked];
        s->pf_cur = (picked + 1) % s->n_pool;
        pthread_mutex_lock(&s->mu);
        const int gone = j->gone || g_quit;
        pthread_mutex_unlock(&s->mu);
        if (gone) {
            finish(s, j, 0, NN_OK, NULL);
            continue;
        }
        size_t end = j->fed < j->n_sys ? j->n_sys : j->n_ids;
        const size_t point = s->prefix_dir ? disk_next(j) : 0;
        if (point && point < end) end = point;
        const size_t n = end - j->fed < budget ? end - j->fed : budget;
        nn_ctx_t *c = s->pool[j->at];
        const int rc = nn_prefill(c, j->ids + j->fed, n, 0);
        budget -= n;
        if (rc != NN_OK) {
            finish(s, j, 0, rc, NULL);
            continue;
        }
        j->fed += n;
        if (s->prefix_dir && disk_point(j, j->fed)) disk_save(s, j, j->fed);
        if (j->fed == j->n_sys) cache(s, j, j->n_sys);
        if (j->fed < j->n_ids) continue;
        pthread_mutex_lock(&s->mu);
        const int gone_after = j->gone || g_quit;
        pthread_mutex_unlock(&s->mu);
        if (gone_after) {
            finish(s, j, 0, NN_OK, NULL);
            continue;
        }
        const int32_t first = nn_gen_pick(j->g, nn_logits(c));
        cache(s, j, j->n_ids);
        take(s, j, first);
    }
}

/* a single greedy job may keep two steps in flight: one runs tok, the next runs the GPU's pick
 * (-1), so the CPU waits the oldest while the newer is already on the GPU */
static int pipe_lookahead(server_t *s, job_t *j) {
    if (j->gp.max_tokens && j->n_tokens + 2 > j->gp.max_tokens) return 0;
    return nn_ctx_pos(s->pool[j->at]) + 1 < s->ctx;
}

static void pipe_abort(server_t *s, job_t *j) {
    nn_ctx_t *c = j->at >= 0 ? s->pool[j->at] : NULL;
    if (!c) {
        j->pipe = 0;
        return;
    }
    while (j->pipe > 1) {
        int32_t t;
        if (nn_step_wait(c, &t) != NN_OK) {
            j->pipe = 0;
            return;
        }
        j->pipe--;
    }
    if (j->pipe == 1) (void)nn_step_cancel(c);
    j->pipe = 0;
}

static int pipe_start(server_t *s, job_t *j) {
    nn_ctx_t *c = s->pool[j->at];
    int rc = nn_step_submit(c, j->tok);
    if (rc != NN_OK) {
        finish(s, j, 0, rc, NULL);
        return 0;
    }
    j->pipe = 1;
    if (pipe_lookahead(s, j)) {
        rc = nn_step_submit(c, -1);
        if (rc == NN_OK) j->pipe = 2;
        else {
            (void)nn_step_cancel(c);
            j->pipe = 0;
            finish(s, j, 0, rc, NULL);
            return 0;
        }
    }
    return 1;
}

static void pipe_one(server_t *s, job_t *j) {
    if (!j->pipe) {
        (void)pipe_start(s, j);
        return;
    }
    nn_ctx_t *c = s->pool[j->at];
    int32_t next;
    int rc = nn_step_wait(c, &next);
    if (rc != NN_OK) {
        j->pipe = 0;
        finish(s, j, 0, rc, NULL);
        return;
    }
    j->pipe--;
    int done;
    rc = take_push(s, j, next, &done);
    if (rc != NN_OK || done) {
        if (j->pipe) {
            (void)nn_step_cancel(c);
            j->pipe = 0;
        }
        finish(s, j, 0, rc, NULL);
        return;
    }
    if (!j->pipe) {
        (void)pipe_start(s, j);
        return;
    }
    if (pipe_lookahead(s, j)) {
        rc = nn_step_submit(c, -1);
        if (rc == NN_OK) j->pipe = 2;
        else {
            (void)nn_step_cancel(c);
            j->pipe = 0;
            finish(s, j, 0, rc, NULL);
        }
    }
}

/* before a job joins a multi-job batch, emit the tokens it already has in flight and leave it ready
 * for a synchronous step; 0 when generation ended during the drain */
static int pipe_drain(server_t *s, job_t *j) {
    nn_ctx_t *c = s->pool[j->at];
    while (j->pipe) {
        int32_t next;
        const int rc = nn_step_wait(c, &next);
        j->pipe--;
        if (rc != NN_OK) {
            j->pipe = 0;
            finish(s, j, 0, rc, NULL);
            return 0;
        }
        int done;
        const int prc = take_push(s, j, next, &done);
        if (prc != NN_OK || done) {
            if (j->pipe) {
                (void)nn_step_cancel(c);
                j->pipe = 0;
            }
            finish(s, j, 0, prc, NULL);
            return 0;
        }
    }
    return 1;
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

static void step_some(server_t *s, const int *at, int n);

/* one speculative step for n jobs running together; jobs without a spec verify no drafts */
static void step_spec_batch(server_t *s, const int *at, int n) {
    nn_spec_t *sps[NN_BATCH_MAX];
    nn_ctx_t *ctxs[NN_BATCH_MAX];
    nn_gen_t *gs[NN_BATCH_MAX];
    job_t *jobs[NN_BATCH_MAX];
    nn_stats_t before[NN_BATCH_MAX];
    int32_t last[NN_BATCH_MAX], next[NN_BATCH_MAX];
    int done[NN_BATCH_MAX], rcs[NN_BATCH_MAX];
    for (int r = 0; r < n; r++) {
        jobs[r] = s->slot[at[r]];
        sps[r] = jobs[r]->spec;
        ctxs[r] = s->pool[at[r]];
        gs[r] = jobs[r]->g;
        last[r] = jobs[r]->tok;
        before[r] = *nn_stats(ctxs[r]);
    }
    const int rc = nn_spec_gen_step_batch(sps, ctxs, gs, last, next, done, rcs, n);
    if (rc == NN_E_UNSUPPORTED && n > 1) {
        fprintf(stderr, "nomnom serve: %s; stepping one request at a time\n", nn_last_error());
        s->batch = 1;
        for (int r = 0; r < n; r++) step_some(s, at + r, 1);
        return;
    }
    for (int r = 0; r < n; r++) {
        const nn_stats_t after = *nn_stats(ctxs[r]);
        jobs[r]->spec_steps += after.spec_steps - before[r].spec_steps;
        jobs[r]->spec_drafted += after.spec_drafted - before[r].spec_drafted;
        jobs[r]->spec_accepted += after.spec_accepted - before[r].spec_accepted;
        if (rc != NN_OK) finish(s, jobs[r], 0, rc, NULL);
        else if (rcs[r] != NN_OK || done[r]) finish(s, jobs[r], 0, rcs[r], NULL);
        else if (nn_ctx_pos(ctxs[r]) >= s->ctx) finish(s, jobs[r], 0, NN_E_CTX, NULL);
        else jobs[r]->tok = next[r];
    }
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
    int spec_any = 0;
    for (int r = 0; r < n; r++) spec_any |= jobs[r]->spec != NULL;
    if (n == 1 && jobs[0]->spec) {
        step_spec(s, jobs[0]);
        return;
    }
    if (spec_any) {
        step_spec_batch(s, at, n);
        return;
    }
    if (n == 1 && !nn_gen_sampled(jobs[0]->g)) {
        pipe_one(s, jobs[0]);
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
    /* a job that joins a shared step must not have greedy steps in flight */
    if (s->batch > 1 && n > 1) {
        int piped = 0;
        for (int k = 0; k < n; k++) piped |= s->slot[at[k]]->pipe != 0;
        if (piped) {
            for (int k = 0; k < n; k++) {
                job_t *j = s->slot[at[k]];
                if (j && j->pipe) (void)pipe_drain(s, j);
            }
            n = 0;
            for (int i = 0; i < s->n_pool; i++) {
                const job_t *j = s->slot[i];
                if (j && j->fed == j->n_ids) at[n++] = i;
            }
        }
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

/* waits on cv for up to ms; a signal may land on a Metal thread, so waiters wake to look at g_quit */
static void wait_ms(pthread_cond_t *cv, pthread_mutex_t *mu, int ms) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_nsec += (long)ms * 1000000L;
    ts.tv_sec += ts.tv_nsec / 1000000000L;
    ts.tv_nsec %= 1000000000L;
    pthread_cond_timedwait(cv, mu, &ts);
}

static int peer_gone(int fd) {
    struct pollfd pf = {fd, POLLIN, 0};
    if (poll(&pf, 1, 0) <= 0) return 0;
    if (pf.revents & (POLLERR | POLLNVAL)) return 1;
    if (pf.revents & (POLLIN | POLLHUP)) {
        char ch;
        const ssize_t r = recv(fd, &ch, 1, MSG_PEEK | MSG_DONTWAIT);
        if (r == 0) return 1;
        if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return 1;
    }
    return 0;
}

static void handle_gen(server_t *s, int fd, const http_req_t *rq, int chat) {
    job_t *j = calloc(1, sizeof *j);
    if (!j) {
        respond_error(fd, 500, s->cors, "out of memory");
        return;
    }
    char err[512];
    *j = (job_t){.s = s, .chat = chat, .at = -1, .last = -1, .t0 = now_s(), .created = (long long)time(NULL)};
    pthread_cond_init(&j->cv, NULL);
    if (http_parse_gen(rq->body, rq->body_len, chat, &j->r, err, sizeof err) != 0) {
        respond_error(fd, 400, s->cors, err);
        goto done;
    }
    j->stream = j->r.stream;
    pthread_mutex_lock(&s->mu);
    if (s->closing) {
        pthread_mutex_unlock(&s->mu);
        respond_error(fd, 503, s->cors, "the server is shutting down");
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
        respond_error(fd, j->code, s->cors, j->err);
        goto done;
    }
    int gone = 0;
    if (j->stream) {
        char head[512];
        const int hl = snprintf(head, sizeof head,
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                                "%sConnection: close\r\n\r\n",
                                s->cors ? CORS_HEADERS : "");
        http_buf_t b = {0};
        if (chat) put_event(&b, j, "\"delta\":{\"role\":\"assistant\",\"content\":\"\"}", NULL, 0, NULL);
        gone = b.oom || hl < 0 || (size_t)hl >= sizeof head || send_all(fd, head, (size_t)hl) != 0 ||
               send_all(fd, b.p, b.len) != 0;
        free(b.p);
    }
    for (int done = 0; !done;) {
        pthread_mutex_lock(&s->mu);
        j->gone |= gone;
        while (!j->out.len && j->state != JOB_DONE) {
            wait_ms(&j->cv, &s->mu, 100);
            if (!gone && j->state != JOB_DONE) {
                pthread_mutex_unlock(&s->mu);
                const int peer_bad = peer_gone(fd);
                pthread_mutex_lock(&s->mu);
                if (peer_bad) {
                    gone = 1;
                    j->gone = 1;
                }
            }
        }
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
            respond_error(fd, 500, s->cors, msg);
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
        const int calls = j->tool.calls.n > 0;
        PUT(&b, "\"message\":{\"role\":\"assistant\",\"content\":");
        if (calls && !j->content.len) PUT(&b, "null");
        else http_put_json_str(&b, j->content.p ? j->content.p : "", j->content.len);
        if (j->reasoning.len) {
            PUT(&b, ",\"reasoning_content\":");
            http_put_json_str(&b, j->reasoning.p, j->reasoning.len);
        }
        if (calls) {
            PUT(&b, ",\"tool_calls\":[");
            for (size_t k = 0; k < j->tool.calls.n; k++) {
                const nn_tool_call_t *c = &j->tool.calls.v[k];
                if (k) PUT(&b, ",");
                http_printf(&b, "{\"id\":\"call_%zu\",\"type\":\"function\",\"function\":{\"name\":", k + 1);
                http_put_json_str(&b, c->name, strlen(c->name));
                PUT(&b, ",\"arguments\":");
                http_put_json_str(&b, c->arguments, strlen(c->arguments));
                PUT(&b, "}}");
            }
            PUT(&b, "]");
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
    if (b.oom) respond_error(fd, 500, s->cors, "out of memory");
    else respond_ex(fd, 200, s->cors, NULL, "application/json", b.p, b.len);
    free(b.p);
done:
    pthread_cond_destroy(&j->cv);
    free(j->content.p);
    free(j->reasoning.p);
    free(j->out.p);
    nn_tool_parser_free(&j->tool);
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
        respond_error(fd, rc, s->cors, msg);
        return;
    }
    const int get = !strcmp(rq.method, "GET"), post = !strcmp(rq.method, "POST");
    const int chat = !strcmp(rq.path, "/v1/chat/completions"), compl = !strcmp(rq.path, "/v1/completions");
    if (s->cors && !strcmp(rq.method, "OPTIONS")) {
        respond_ex(fd, 204, s->cors, NULL, NULL, "", 0);
    } else if (get && !strcmp(rq.path, "/health")) {
        respond_ex(fd, 200, s->cors, NULL, "application/json", "{\"status\":\"ok\"}", sizeof "{\"status\":\"ok\"}" - 1);
    } else if (s->api_key && !http_bearer_ok(&rq, s->api_key)) {
        respond_error_ex(fd, 401, s->cors, "WWW-Authenticate: Bearer\r\n", "invalid or missing API key");
    } else if (get && !strcmp(rq.path, "/v1/models")) {
        char body[256];
        const int n = snprintf(body, sizeof body,
                               "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":"
                               "\"nomnom\"}]}",
                               s->family);
        respond_ex(fd, 200, s->cors, NULL, "application/json", body, (size_t)n);
    } else if (post && (chat || compl)) {
        if (rq.content_length <= 0) respond_error(fd, 400, s->cors, "a JSON body with Content-Length is required");
        else handle_gen(s, fd, &rq, chat);
    } else if (chat || compl || !strcmp(rq.path, "/health") || !strcmp(rq.path, "/v1/models")) {
        respond_error(fd, 405, s->cors, "method not allowed");
    } else {
        respond_error(fd, 404, s->cors, "not found");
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

int nn_serve(const nn_serve_opts_t *o, char *err, size_t errsz) {
    const char *api_key = o->api_key && *o->api_key ? o->api_key : getenv("NOMNOM_API_KEY");
    if (api_key && !*api_key) api_key = NULL;
    server_t s = {.ctx = o->ctx,
                  .ignore_tools = o->ignore_tools,
                  .api_key = api_key,
                  .cors = o->cors,
                  .prefix_dir = o->prefix_cache,
                  .precision = o->precision,
                  .prefix_budget = (uint64_t)(o->prefix_cache_gb ? o->prefix_cache_gb : 8) << 30};
    if (s.prefix_dir) {
        if (mkdir(s.prefix_dir, 0700) != 0 && errno != EEXIST) {
            snprintf(err, errsz, "%s: %s", s.prefix_dir, strerror(errno));
            return -1;
        }
        struct stat st;
        if (stat(s.prefix_dir, &st) != 0 || !S_ISDIR(st.st_mode)) {
            snprintf(err, errsz, "%s is not a directory", s.prefix_dir);
            return -1;
        }
        if (access(s.prefix_dir, W_OK) != 0) {
            snprintf(err, errsz, "%s is not writable: %s", s.prefix_dir, strerror(errno));
            return -1;
        }
    }
    if (http_host_valid(o->host, o->port, err, errsz) != 0) return -1;
    const nn_open_opts_t oo = {.ctx = o->ctx, .memory = o->memory, .precision = o->precision};
    if (cli_open_model(o->artifact, &oo, &s.m) != NN_OK) {
        snprintf(err, errsz, "%s", nn_last_error());
        return -1;
    }
    s.family = nn_model_family(s.m);
    int32_t *probe = NULL;
    size_t n_probe = 0;
    int lfds[HTTP_MAX_LISTEN];
    for (int i = 0; i < HTTP_MAX_LISTEN; i++) lfds[i] = -1;
    int ret = -1, n_listen = 0, non_loopback = 0, sched = 0, disk_thread_on = 0;
    pthread_t sched_thread, disk_thread;
    pthread_mutex_init(&s.mu, NULL);
    pthread_cond_init(&s.work, NULL);
    pthread_cond_init(&s.idle, NULL);
    pthread_mutex_init(&s.diskq_mu, NULL);
    pthread_cond_init(&s.diskq_cv, NULL);
    if (s.prefix_dir && model_key_read(o->artifact, s.model_key, err, errsz) != 0) goto done;
    if (nn_tokenize(s.m, "", 0, &probe, &n_probe) != NN_OK) {
        snprintf(err, errsz, "%s", nn_last_error());
        goto done;
    }
    reply_parts_init(&s.parts, s.m);
    int target_pool = o->parallel > 0 ? o->parallel : NN_BATCH_MAX;
    if (target_pool > NN_BATCH_MAX) target_pool = NN_BATCH_MAX;
    if (!o->parallel_set) {
        uint64_t mem_bytes = 0;
        size_t mem_len = sizeof mem_bytes;
        if (sysctlbyname("hw.memsize", &mem_bytes, &mem_len, NULL, 0) == 0 && mem_bytes > 0 &&
            mem_bytes <= (24ULL << 30) && target_pool > 4)
            target_pool = 4;
    }
    while (s.n_pool < target_pool && (s.pool[s.n_pool] = nn_ctx_new(s.m))) s.n_pool++;
    if (!s.n_pool) {
        snprintf(err, errsz, "%s", nn_last_error());
        goto done;
    }
    if (o->parallel_set && s.n_pool < target_pool) fprintf(stderr, "nomnom serve: %s\n", nn_last_error());
    s.batch = s.n_pool;
    n_listen = http_bind_listeners(o->host, o->port, lfds, HTTP_MAX_LISTEN, &non_loopback, err, errsz);
    if (n_listen <= 0) goto done;
    if (non_loopback && !s.api_key)
        fprintf(stderr,
                "nomnom serve: warning: listening on non-loopback address %s without --api-key (or NOMNOM_API_KEY); "
                "requests are unauthenticated\n",
                o->host);
    if (s.prefix_dir) {
        disk_evict(&s);
        if (pthread_create(&disk_thread, NULL, disk_writer, &s) != 0) {
            snprintf(err, errsz, "could not start the prefix cache writer thread");
            goto done;
        }
        disk_thread_on = 1;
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
    const int ipv6 = strchr(o->host, ':') != NULL;
    fprintf(stderr, "nomnom serve: %s (%s, ctx %lld, %d requests at a time) on http://%s%s%s:%d\n", o->artifact,
            s.family, (long long)o->ctx, s.n_pool, ipv6 ? "[" : "", o->host, ipv6 ? "]" : "", o->port);
    const int one = 1;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    while (!g_quit) {
        pthread_mutex_lock(&s.mu);
        while (s.conns >= MAX_CONN && !g_quit) wait_ms(&s.idle, &s.mu, 250);
        pthread_mutex_unlock(&s.mu);
        struct pollfd pf[HTTP_MAX_LISTEN];
        for (int i = 0; i < n_listen; i++) pf[i] = (struct pollfd){lfds[i], POLLIN, 0};
        if (g_quit || poll(pf, (nfds_t)n_listen, 250) <= 0) continue;
        for (int i = 0; i < n_listen && !g_quit; i++) {
            if (!(pf[i].revents & POLLIN)) continue;
            pthread_mutex_lock(&s.mu);
            const int full = s.conns >= MAX_CONN;
            pthread_mutex_unlock(&s.mu);
            if (full) break;
            const int fd = accept(lfds[i], NULL, NULL);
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
    }
    pthread_attr_destroy(&attr);
    fprintf(stderr, "nomnom serve: shutting down\n");
    ret = 0;
done:
    for (int i = 0; i < n_listen; i++)
        if (lfds[i] >= 0) close(lfds[i]);
    pthread_mutex_lock(&s.mu);
    s.closing = 1;
    pthread_cond_signal(&s.work);
    pthread_mutex_unlock(&s.mu);
    if (sched) pthread_join(sched_thread, NULL);
    if (disk_thread_on) {
        pthread_mutex_lock(&s.diskq_mu);
        s.diskq_closing = 1;
        pthread_cond_signal(&s.diskq_cv);
        pthread_mutex_unlock(&s.diskq_mu);
        pthread_join(disk_thread, NULL);
    }
    pthread_mutex_lock(&s.mu);
    while (s.conns > 0) wait_ms(&s.idle, &s.mu, 250);
    pthread_mutex_unlock(&s.mu);
    free(probe);
    for (int i = 0; i < s.n_pool; i++) {
        free(s.cached[i]);
        nn_ctx_free(s.pool[i]);
    }
    nn_model_close(s.m);
    pthread_cond_destroy(&s.diskq_cv);
    pthread_mutex_destroy(&s.diskq_mu);
    pthread_cond_destroy(&s.idle);
    pthread_cond_destroy(&s.work);
    pthread_mutex_destroy(&s.mu);
    return ret;
}
