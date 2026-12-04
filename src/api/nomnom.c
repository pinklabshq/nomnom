#include "nomnom/nomnom.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "api/gen.h"
#include "api/spec.h"
#include "api/test_hooks.h"
#include "gpu/abi.h"
#include "model/exec.h"
#include "sample/ngram.h"
#include "sample/spec.h"
#include "sample/sampler.h"
#include "tok/chat_template.h"
#include "tok/tok_build.h"
#include "tok/tokenizer.h"

#define NN_CTX_DEFAULT 4096
#define NN_CTX_MAX 32768

_Static_assert(NN_BATCH_MAX == NN_ROWS_MAX, "a batch is one multi-row step");
_Static_assert(NN_SPEC_MAX_ROWS == NN_ROWS_MAX, "a verify step emits at most its rows");

static _Thread_local char g_err[1024];

const char *nn_last_error(void) { return g_err; }

static int fail(int rc, const char *msg) {
    snprintf(g_err, sizeof g_err, "%s", msg);
    return rc;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

/* Inserts at the end of s's first line, where the plan's numbers live; drops the text when it does not fit. */
static void line_insert(char *s, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void line_insert(char *s, size_t n, const char *fmt, ...) {
    char add[192];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(add, sizeof add, fmt, ap);
    va_end(ap);
    char *nl = strchr(s, '\n');
    const size_t at = nl ? (size_t)(nl - s) : strlen(s), len = strlen(s), m = strlen(add);
    if (at + m + (len - at) + 1 > n) return;
    memmove(s + at + m, s + at, len - at + 1);
    memcpy(s + at, add, m);
}

/* Appends a new line to s; drops it when it does not fit. */
static void line_add(char *s, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void line_add(char *s, size_t n, const char *fmt, ...) {
    char add[192];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(add, sizeof add, fmt, ap);
    va_end(ap);
    const size_t len = strlen(s), m = strlen(add);
    if (len + m + 2 > n) return;
    snprintf(s + len, n - len, "\n%s", add);
}

/* The startup memory line: the quantization time a compact open paid, and, when an official open
 * leaves less room than Lite, what compact precision would give back. */
static void describe_open(nn_model_t *m, int precision);

struct nn_model {
    nn_exec_model_t *x;
    nn_tok_t *tok; /* NULL when the checkpoint has no tiktoken/tokenizer.model */
    uint8_t *tok_blob;
    int chunk;
    int precision;
    double load_ms;
    nn_budget_t memory;
    const char *memory_tier;
    char memory_desc[512];
};

struct nn_ctx {
    nn_model_t *m;
    nn_exec_ctx_t *x;
    nn_stats_t st;
    float *rows; /* every row of the last prefill that asked for them */
    size_t n_rows, rows_cap;
    int64_t last_row; /* prompt row whose logits nn_logits holds, -1 after a decode step */
    int have_logits;
};

static void describe_open(nn_model_t *m, int precision) {
    const nn_exec_info_t *info = nn_exec_model_info(m->x);
    if (info->quant_s > 0) line_insert(m->memory_desc, sizeof m->memory_desc, ", quantized in %.1f s", info->quant_s);
    const nn_budget_t *p = &m->memory;
    if (precision != NN_PRECISION_OFFICIAL || p->full || !p->experts || !p->compact_saving) return;
    if (p->cache >= p->experts * 45 / 100) return;
    line_add(m->memory_desc, sizeof m->memory_desc,
             "compact precision would save %.2f GB of dense and expert weights: --precision compact",
             (double)p->compact_saving / 1e9);
}

int nn_model_open(const char *path, const nn_open_opts_t *opts, nn_model_t **out) {
    if (!out) return fail(NN_E_ARG, "nn_model_open: out is NULL");
    *out = NULL;
    if (!path) return fail(NN_E_ARG, "nn_model_open: path is NULL");
    const int64_t ctx = opts && opts->ctx ? opts->ctx : NN_CTX_DEFAULT;
    if (ctx < 1 || ctx > NN_CTX_MAX) {
        snprintf(g_err, sizeof g_err, "context of %lld positions is outside [1, %d]", (long long)ctx, NN_CTX_MAX);
        return NN_E_ARG;
    }
    /* the model's chunk max is not known before it opens: validate the widest any model takes, then
     * recheck against the opened model's */
    if (opts && (opts->chunk < 0 || opts->chunk > NN_CHUNK_MAX_CACHED)) {
        snprintf(g_err, sizeof g_err, "prefill chunk of %d tokens is outside [1, %d]", opts->chunk,
                 NN_CHUNK_MAX_CACHED);
        return NN_E_ARG;
    }
    const int chunk = opts ? opts->chunk : 0;
    const double t0 = now_ms();
    const char *mem = opts && opts->memory ? opts->memory : "auto";
    const int precision = opts ? opts->precision : NN_PRECISION_OFFICIAL;
    if (precision != NN_PRECISION_OFFICIAL && precision != NN_PRECISION_COMPACT) {
        snprintf(g_err, sizeof g_err, "precision %d is not NN_PRECISION_OFFICIAL or NN_PRECISION_COMPACT", precision);
        return NN_E_ARG;
    }
    nn_budget_req_t req;
    if (nn_budget_parse(mem, &req) != 0) {
        snprintf(g_err, sizeof g_err,
                 "memory '%s' is not auto, full, balanced, lite, or a positive decimal number of GB", mem);
        return NN_E_ARG;
    }
    nn_model_t *m = calloc(1, sizeof *m);
    if (!m) return fail(NN_E_IO, "out of memory");
    nn_budget_t plan;
    int rc = nn_exec_model_plan(path, ctx, &req, precision, &plan, g_err, sizeof g_err);
    if (rc != NN_OK) {
        free(m);
        return rc;
    }
    /* an official plan below Lite names what compact would save, which only a compact plan's walk counts */
    if (precision == NN_PRECISION_OFFICIAL && !plan.full && plan.experts && plan.cache < plan.experts * 45 / 100) {
        nn_budget_t cp;
        char cerr[256];
        if (nn_exec_model_plan(path, ctx, &req, NN_PRECISION_COMPACT, &cp, cerr, sizeof cerr) == NN_OK)
            plan.compact_saving = cp.compact_saving;
    }
    rc = nn_exec_model_open(&m->x, path, ctx, 0, plan.full ? 0 : plan.cache, precision, g_err, sizeof g_err);
    if (rc != NN_OK) {
        free(m);
        return rc;
    }
    const int chunk_max = nn_exec_model_chunk_max(m->x);
    if (chunk > chunk_max) {
        snprintf(g_err, sizeof g_err, "prefill chunk of %d tokens is outside [1, %d]", chunk, chunk_max);
        nn_exec_model_close(m->x);
        free(m);
        return NN_E_ARG;
    }
    size_t tok_len = 0;
    char err[512];
    const int built = nn_tok_build(path, &m->tok_blob, &tok_len, err, sizeof err);
    if (built > 0) m->tok = nn_tok_open(m->tok_blob, tok_len, err, sizeof err);
    if (built < 0 || (built > 0 && !m->tok)) {
        snprintf(g_err, sizeof g_err, "%s: tokenizer: %s", path, err);
        nn_exec_model_close(m->x);
        free(m->tok_blob);
        free(m);
        return NN_E_FORMAT;
    }
    m->chunk = chunk ? chunk : chunk_max;
    m->precision = precision;
    m->load_ms = now_ms() - t0;
    m->memory = plan;
    m->memory_tier = nn_budget_tier_name(&plan);
    if (nn_budget_describe(&plan, m->memory_desc, sizeof m->memory_desc - 192) != 0)
        snprintf(m->memory_desc, sizeof m->memory_desc, "memory: %s", m->memory_tier);
    describe_open(m, precision);
    *out = m;
    return NN_OK;
}

void nn_model_close(nn_model_t *m) {
    if (!m) return;
    nn_tok_close(m->tok);
    free(m->tok_blob);
    nn_exec_model_close(m->x);
    free(m);
}

const char *nn_model_family(const nn_model_t *m) { return m ? "inkling-2-mini" : NULL; }
const char *nn_model_memory(const nn_model_t *m) { return m ? m->memory_desc : NULL; }
const char *nn_model_precision(const nn_model_t *m) {
    if (!m) return NULL;
    return m->precision == NN_PRECISION_COMPACT ? "compact" : "official";
}
int nn_model_chunk(const nn_model_t *m) { return m ? m->chunk : 0; }
int64_t nn_model_vocab(const nn_model_t *m) { return m ? nn_exec_model_info(m->x)->vocab : 0; }
int nn_model_eos(const nn_model_t *m, int32_t id) {
    return m && (id == nn_exec_model_info(m->x)->eos || (m->tok && nn_tok_is_eos(m->tok, id)));
}

nn_ctx_t *nn_ctx_new(nn_model_t *m) {
    if (!m) return fail(NN_E_ARG, "nn_ctx_new: model is NULL"), NULL;
    nn_ctx_t *c = calloc(1, sizeof *c);
    if (!c) return fail(NN_E_IO, "out of memory"), NULL;
    if (nn_exec_ctx_new(&c->x, m->x, g_err, sizeof g_err) != NN_OK) {
        free(c);
        return NULL;
    }
    c->m = m;
    c->last_row = -1;
    c->st.load_ms = m->load_ms;
    c->st.weights_bytes = nn_exec_model_info(m->x)->weights_bytes;
    c->st.kv_reserved_bytes = nn_exec_ctx_kv_bytes(c->x);
    c->st.xcache_tier = m->memory_tier;
    c->st.precision = nn_model_precision(m);
    if (!m->memory.full) {
        const uint64_t pool = m->memory.xsplit ? m->memory.x.pool_bytes : m->memory.cache;
        const uint64_t experts = m->memory.x.resident_bytes + m->memory.x.streamed_bytes;
        c->st.xcache_share = m->memory.xsplit && experts ? (double)pool / (double)experts : m->memory.share;
        c->st.xcache_bytes = (int64_t)pool;
        c->st.xcache_resident_layers = m->memory.xsplit ? m->memory.x.nresident : 0;
    }
    return c;
}

void nn_ctx_free(nn_ctx_t *c) {
    if (!c) return;
    nn_exec_ctx_free(c->x);
    free(c->rows);
    free(c);
}

nn_exec_model_t *nn_model_exec(nn_model_t *m) { return m->x; }

nn_exec_ctx_t *nn_ctx_exec(nn_ctx_t *c) { return c->x; }

int64_t nn_ctx_pos(const nn_ctx_t *c) { return c ? nn_exec_ctx_pos(c->x) : 0; }

static void drop_logits(nn_ctx_t *c) {
    c->have_logits = 0;
    c->n_rows = 0;
    c->last_row = -1;
}

void nn_ctx_reset(nn_ctx_t *c) {
    if (!c) return;
    nn_exec_ctx_reset(c->x);
    drop_logits(c);
}

int nn_ctx_copy(nn_ctx_t *dst, nn_ctx_t *src) {
    if (!dst || !src || dst == src || dst->m != src->m)
        return fail(NN_E_ARG, "nn_ctx_copy: two different contexts of one model are needed");
    drop_logits(dst);
    const int rc = nn_exec_ctx_copy(dst->x, src->x, g_err, sizeof g_err);
    if (rc != NN_OK) return rc;
    if (src->have_logits) {
        dst->have_logits = 1;
        dst->last_row = src->last_row;
    }
    return NN_OK;
}

const int32_t *nn_ctx_tokens(nn_ctx_t *c, size_t *n) {
    if (n) *n = 0;
    if (!c || !n) return fail(NN_E_ARG, "nn_ctx_tokens: NULL context or count"), NULL;
    return nn_exec_ctx_tokens(c->x, n, g_err, sizeof g_err);
}

int nn_ctx_snapshot(nn_ctx_t *c, nn_snap_t **out) {
    if (!c || !out) return fail(NN_E_ARG, "nn_ctx_snapshot: NULL context or snapshot");
    *out = NULL;
    const int drc = nn_exec_ctx_drain(c->x, g_err, sizeof g_err);
    if (drc != NN_OK) return drc;
    return nn_exec_ctx_snapshot(c->x, out, g_err, sizeof g_err);
}

int nn_snap_write(const nn_snap_t *s, const char *path) {
    if (!s || !path) return fail(NN_E_ARG, "nn_snap_write: NULL snapshot or path");
    return nn_exec_snap_write(s, path, g_err, sizeof g_err);
}

uint64_t nn_snap_bytes(const nn_snap_t *s) { return nn_exec_snap_bytes(s); }

void nn_snap_free(nn_snap_t *s) { nn_exec_snap_free(s); }

int nn_ctx_save(nn_ctx_t *c, const char *path) {
    if (!c || !path) return fail(NN_E_ARG, "nn_ctx_save: NULL context or path");
    nn_snap_t *s = NULL;
    const int rc = nn_ctx_snapshot(c, &s);
    if (rc != NN_OK) return rc;
    const int wrc = nn_snap_write(s, path);
    nn_snap_free(s);
    return wrc;
}

static int load_snapshot(nn_ctx_t *c, const char *path, const int32_t *ids, size_t n) {
    if (!c || !path || (!ids && n)) return fail(NN_E_ARG, "nn_ctx_load: NULL context, path or ids");
    const int rc = nn_exec_ctx_load(c->x, path, ids, n, g_err, sizeof g_err);
    if (rc != NN_OK) return rc;
    drop_logits(c);
    c->have_logits = nn_exec_ctx_pos(c->x) > 0;
    return NN_OK;
}

int nn_ctx_load(nn_ctx_t *c, const char *path) { return load_snapshot(c, path, NULL, 0); }

int nn_ctx_load_prefix(nn_ctx_t *c, const char *path, const int32_t *ids, size_t n) {
    return load_snapshot(c, path, ids, n);
}

static int need_tok(const nn_model_t *m, const char *fn) {
    if (!m) return fail(NN_E_ARG, "model is NULL");
    if (m->tok) return NN_OK;
    snprintf(g_err, sizeof g_err, "%s: the checkpoint has no tokenizer (tiktoken/tokenizer.model)", fn);
    return NN_E_UNSUPPORTED;
}

/* the tokenizer reports out of memory apart from bad input, so the API can return NN_E_IO for it */
static int tok_rc(int rc) { return rc == 0 ? NN_OK : rc == NN_TOK_ENOMEM ? NN_E_IO : NN_E_TOK; }

int nn_tokenize(nn_model_t *m, const char *text, size_t len, int32_t **ids, size_t *n) {
    if (!ids || !n || (!text && len)) return fail(NN_E_ARG, "nn_tokenize: NULL argument");
    const int rc = need_tok(m, "nn_tokenize");
    if (rc != NN_OK) return rc;
    return tok_rc(nn_tok_encode(m->tok, text ? text : "", len, ids, n, g_err, sizeof g_err));
}

int nn_detokenize(nn_model_t *m, const int32_t *ids, size_t n, char **text, size_t *len) {
    if (!text || !len || (!ids && n)) return fail(NN_E_ARG, "nn_detokenize: NULL argument");
    const int rc = need_tok(m, "nn_detokenize");
    if (rc != NN_OK) return rc;
    return tok_rc(nn_tok_decode(m->tok, ids, n, text, len, g_err, sizeof g_err));
}

char *nn_chat_render(nn_model_t *m, const nn_chat_msg_t *msgs, size_t n, const char *reasoning_effort) {
    if (!msgs && n) return fail(NN_E_ARG, "nn_chat_render: msgs is NULL"), NULL;
    if (need_tok(m, "nn_chat_render") != NN_OK) return NULL;
    double effort = NN_CHAT_EFFORT_DEFAULT;
    if (reasoning_effort && nn_chat_effort_value(reasoning_effort, &effort) != 0) {
        snprintf(g_err, sizeof g_err, "unknown reasoning effort '%s'", reasoning_effort);
        return NULL;
    }
    nn_chat_turn_t *t = calloc(n ? n : 1, sizeof *t);
    if (!t) return fail(NN_E_IO, "out of memory"), NULL;
    for (size_t i = 0; i < n; i++) {
        t[i].role = msgs[i].role;
        t[i].content = msgs[i].content;
    }
    char *s = nn_chat_format(t, n, effort, g_err, sizeof g_err);
    free(t);
    return s;
}

int nn_prefill(nn_ctx_t *c, const int32_t *ids, size_t n, int all_rows) {
    if (!c || (!ids && n)) return fail(NN_E_ARG, "nn_prefill: NULL context or ids");
    if (all_rows != 0 && all_rows != 1) return fail(NN_E_ARG, "nn_prefill: all_rows is 0 or 1");
    if (n == 0) return NN_OK;
    const int64_t pos = nn_exec_ctx_pos(c->x), cap = nn_exec_ctx_capacity(c->x);
    if (n > (uint64_t)(cap - pos)) {
        snprintf(g_err, sizeof g_err, "%zu tokens at position %lld exceed the %lld-position context", n, (long long)pos,
                 (long long)cap);
        return NN_E_CTX;
    }
    const size_t vocab = (size_t)nn_exec_model_info(c->m->x)->vocab;
    if (all_rows && n > c->rows_cap) {
        float *r = realloc(c->rows, n * vocab * sizeof *r);
        if (!r) return fail(NN_E_IO, "out of memory for prompt logits");
        c->rows = r;
        c->rows_cap = n;
    }
    drop_logits(c);
    const double t0 = now_ms();
    const int rc = nn_exec_prefill(c->x, ids, n, c->m->chunk, all_rows ? c->rows : NULL, g_err, sizeof g_err);
    if (rc != NN_OK) return rc;
    c->st.prefill_ms += now_ms() - t0;
    c->st.prompt_tokens += (int64_t)n;
    c->have_logits = 1;
    c->n_rows = all_rows ? n : 0;
    c->last_row = (int64_t)n - 1;
    return NN_OK;
}

static int step(nn_ctx_t *c, int32_t id) {
    drop_logits(c);
    const int rc = nn_exec_run(c->x, &id, 1, NULL, g_err, sizeof g_err);
    if (rc != NN_OK) return rc;
    c->st.gen_tokens++;
    c->have_logits = 1;
    return NN_OK;
}

int nn_decode_step(nn_ctx_t *c, int32_t id) {
    if (!c) return fail(NN_E_ARG, "nn_decode_step: context is NULL");
    const double t0 = now_ms();
    const int rc = step(c, id);
    if (rc == NN_OK) c->st.decode_ms += now_ms() - t0;
    return rc;
}

const float *nn_logits(nn_ctx_t *c) {
    if (!c || !c->have_logits) return NULL;
    return nn_exec_logits(c->x);
}

const float *nn_logits_row(nn_ctx_t *c, size_t row) {
    if (!c || !c->have_logits) return NULL;
    if (row < c->n_rows) return c->rows + row * (size_t)nn_exec_model_info(c->m->x)->vocab;
    return (int64_t)row == c->last_row ? nn_logits(c) : NULL;
}

const nn_stats_t *nn_stats(nn_ctx_t *c) {
    if (!c) return NULL;
    c->st.pos = nn_exec_ctx_pos(c->x);
    nn_exec_xcache_stats_t xs;
    nn_exec_model_xcache_stats(c->m->x, &xs);
    c->st.xcache_bytes = (int64_t)xs.pool_bytes;
    c->st.xcache_resident_layers = xs.resident_layers;
    if (xs.pool_bytes && xs.expert_bytes)
        c->st.xcache_share = xs.pool_bytes < xs.expert_bytes ? (double)xs.pool_bytes / (double)xs.expert_bytes : 1.0;
    c->st.xcache_hits = (int64_t)xs.hits;
    c->st.xcache_misses = (int64_t)xs.misses;
    c->st.xcache_read_bytes = (int64_t)xs.read_bytes;
    c->st.xcache_read_ms = xs.read_ms;
    c->st.xcache_hop_ms = xs.hop_ms;
    return &c->st;
}

int nn_step_batch(nn_model_t *m, nn_ctx_t *const *ctxs, const int32_t *ids, int n, int32_t *next) {
    if (!m || !ctxs || !ids) return fail(NN_E_ARG, "nn_step_batch: NULL model, contexts or ids");
    if (n < 1 || n > NN_BATCH_MAX) {
        snprintf(g_err, sizeof g_err, "nn_step_batch: %d contexts is outside [1, %d]", n, NN_BATCH_MAX);
        return NN_E_ARG;
    }
    nn_exec_row_t rows[NN_BATCH_MAX];
    for (int i = 0; i < n; i++) {
        if (!ctxs[i] || ctxs[i]->m != m) {
            snprintf(g_err, sizeof g_err, "nn_step_batch: context %d is NULL or of another model", i);
            return NN_E_ARG;
        }
        for (int j = 0; j < i; j++)
            if (ctxs[j] == ctxs[i]) {
                snprintf(g_err, sizeof g_err, "nn_step_batch: contexts %d and %d are the same", j, i);
                return NN_E_ARG;
            }
        rows[i] = (nn_exec_row_t){ctxs[i]->x, ids[i]};
    }
    const double t0 = now_ms();
    const int rc = nn_exec_step_rows(m->x, rows, n, NULL, next, g_err, sizeof g_err);
    if (rc != NN_OK && rc != NN_E_GPU) return rc;
    const double dt = now_ms() - t0;
    for (int i = 0; i < n; i++) {
        nn_ctx_t *c = ctxs[i];
        drop_logits(c);
        if (rc != NN_OK) continue;
        c->have_logits = 1;
        c->st.gen_tokens++;
        c->st.decode_ms += dt;
    }
    return rc;
}

int nn_step_submit(nn_ctx_t *c, int32_t tok) {
    if (!c) return fail(NN_E_ARG, "nn_step_submit: NULL context");
    drop_logits(c);
    const int rc = nn_exec_greedy_submit(c->x, tok, g_err, sizeof g_err);
    if (rc == NN_OK) { c->have_logits = 1; }
    return rc;
}

int nn_step_wait(nn_ctx_t *c, int32_t *next) {
    if (!c || !next) return fail(NN_E_ARG, "nn_step_wait: NULL context or output");
    const double t0 = now_ms();
    const int rc = nn_exec_greedy_wait(c->x, next, g_err, sizeof g_err);
    if (rc != NN_OK) return rc;
    c->st.gen_tokens++;
    c->st.decode_ms += now_ms() - t0;
    c->have_logits = 1;
    return NN_OK;
}

int nn_step_cancel(nn_ctx_t *c) {
    if (!c) return fail(NN_E_ARG, "nn_step_cancel: NULL context");
    const int rc = nn_exec_greedy_cancel(c->x, g_err, sizeof g_err);
    drop_logits(c);
    return rc;
}

struct nn_gen {
    nn_model_t *m;
    const nn_gen_params_t *p;
    nn_token_cb_t cb;
    void *user;
    nn_sampler_t *smp; /* NULL for greedy */
    float *scratch;
    int penalized;
    int32_t *recent; /* generated tokens, for the penalties */
    size_t n_recent, recent_cap;
    int32_t n;      /* tokens pushed */
    nn_detok_t *dt; /* NULL when the model has no tokenizer */
    int stopped;    /* a stop string matched */
    char *pend;     /* final text not yet passed to cb */
    size_t len, cap;
};

static int pend_add(nn_gen_t *g, const char *s, size_t n) {
    if (g->len + n + 1 > g->cap) {
        const size_t cap = (g->len + n + 1) * 2;
        char *p = realloc(g->pend, cap);
        if (!p) return fail(NN_E_IO, "out of memory");
        g->pend = p;
        g->cap = cap;
    }
    memcpy(g->pend + g->len, s, n);
    g->len += n;
    g->pend[g->len] = 0;
    return NN_OK;
}

/* longest suffix of pend that is a proper prefix of a stop string */
static size_t pend_hold(const nn_gen_t *g) {
    size_t hold = 0;
    for (int i = 0; i < g->p->n_stop; i++) {
        const char *s = g->p->stop[i];
        const size_t sl = s ? strlen(s) : 0;
        for (size_t k = hold + 1; k < sl && k <= g->len; k++)
            if (memcmp(g->pend + g->len - k, s, k) == 0) hold = k;
    }
    return hold;
}

/* cuts pend at the earliest stop string; 1 if one matched */
static int pend_stop(nn_gen_t *g) {
    const char *first = NULL;
    for (int i = 0; i < g->p->n_stop; i++) {
        const char *s = g->p->stop[i];
        if (!s || !*s) continue;
        const char *hit = memmem(g->pend, g->len, s, strlen(s));
        if (hit && (!first || hit < first)) first = hit;
    }
    if (!first) return 0;
    g->len = (size_t)(first - g->pend);
    return 1;
}

/* passes all but the last keep bytes of pend to the callback */
static int pend_emit(nn_gen_t *g, int32_t id, size_t keep) {
    const size_t n = g->len - keep;
    const int rc = g->cb ? g->cb(g->user, id, g->pend, n) : 0;
    memmove(g->pend, g->pend + n, keep);
    g->len = keep;
    g->pend[g->len] = 0;
    return rc;
}

static int check_params(const nn_gen_params_t *p) {
    const char *bad = NULL;
    if (!(p->temp >= 0) || !isfinite(p->temp)) bad = "temp must be finite and at least 0";
    else if (p->top_k < 0) bad = "top_k must be at least 0";
    else if (!(p->top_p >= 0 && p->top_p <= 1)) bad = "top_p must be in [0, 1]";
    else if (!(p->min_p >= 0 && p->min_p <= 1)) bad = "min_p must be in [0, 1]";
    else if (!(p->rep_penalty >= 0) || !isfinite(p->rep_penalty)) bad = "rep_penalty must be finite and at least 0";
    else if (!isfinite(p->freq_penalty) || !isfinite(p->presence_penalty))
        bad = "freq_penalty and presence_penalty must be finite";
    else if (p->penalty_last_n < 0) bad = "penalty_last_n must be at least 0";
    else if (p->max_tokens < 0) bad = "max_tokens must be at least 0";
    else if (p->n_stop < 0 || (p->n_stop && !p->stop))
        bad = "n_stop must be at least 0, and stop non-NULL when it is not";
    if (!bad) return NN_OK;
    snprintf(g_err, sizeof g_err, "nn_generate: %s", bad);
    return NN_E_ARG;
}

void nn_gen_free(nn_gen_t *g) {
    if (!g) return;
    nn_detok_free(g->dt);
    nn_sampler_free(g->smp);
    free(g->scratch);
    free(g->recent);
    free(g->pend);
    free(g);
}

int nn_gen_new(nn_gen_t **out, nn_model_t *m, const nn_gen_params_t *p, nn_token_cb_t cb, void *user) {
    static const nn_gen_params_t greedy;
    *out = NULL;
    if (!m) return fail(NN_E_ARG, "nn_generate: model is NULL");
    if (!p) p = &greedy;
    int rc = check_params(p);
    if (rc != NN_OK) return rc;
    if (p->n_stop && need_tok(m, "nn_generate with stop strings") != NN_OK) return NN_E_UNSUPPORTED;
    nn_gen_t *g = calloc(1, sizeof *g);
    if (!g) return fail(NN_E_IO, "out of memory");
    *g = (nn_gen_t){.m = m, .p = p, .cb = cb, .user = user};
    g->penalized = p->penalty_last_n > 0 &&
                   ((p->rep_penalty != 0 && p->rep_penalty != 1) || p->freq_penalty != 0 || p->presence_penalty != 0);
    const int64_t vocab = nn_exec_model_info(m->x)->vocab;
    const nn_sampler_params_t sp = {
        .temp = p->temp,
        .top_k = p->top_k,
        .top_p = p->top_p == 0 ? 1 : p->top_p,
        .min_p = p->min_p,
        .rep_penalty = p->rep_penalty == 0 ? 1 : p->rep_penalty,
        .freq_penalty = p->freq_penalty,
        .presence_penalty = p->presence_penalty,
        .penalty_last_n = p->penalty_last_n,
        .seed = p->seed,
    };
    rc = pend_add(g, "", 0);
    if (rc == NN_OK && (p->temp > 0 || g->penalized)) {
        g->smp = nn_sampler_new(&sp, vocab);
        g->scratch = malloc((size_t)vocab * sizeof *g->scratch);
        if (!g->smp || !g->scratch) rc = fail(NN_E_IO, "out of memory for the sampler");
    }
    if (rc == NN_OK && m->tok) {
        if (!(g->dt = nn_detok_new(m->tok))) rc = fail(NN_E_IO, "out of memory");
        else nn_detok_set_render_special(g->dt, p->render_special);
    }
    if (rc != NN_OK) {
        nn_gen_free(g);
        return rc;
    }
    *out = g;
    return NN_OK;
}

int nn_gen_sampled(const nn_gen_t *g) { return g->smp != NULL; }

int32_t nn_gen_pick(nn_gen_t *g, const float *logits) {
    const int64_t vocab = nn_exec_model_info(g->m->x)->vocab;
    if (!g->smp) return nn_argmax(logits, vocab);
    memcpy(g->scratch, logits, (size_t)vocab * sizeof *g->scratch);
    return nn_sample(g->smp, g->scratch, vocab, g->recent, g->n_recent);
}

int nn_gen_push(nn_gen_t *g, int32_t id, int *done) {
    const nn_gen_params_t *p = g->p;
    if (g->penalized) {
        if (g->n_recent == g->recent_cap) {
            const size_t cap = g->recent_cap ? g->recent_cap * 2 : 256;
            int32_t *r = realloc(g->recent, cap * sizeof *r);
            if (!r) return fail(NN_E_IO, "out of memory");
            g->recent = r;
            g->recent_cap = cap;
        }
        g->recent[g->n_recent++] = id;
    }
    g->n++;
    *done = (!p->ignore_eos && nn_model_eos(g->m, id)) || (p->max_tokens && g->n >= p->max_tokens);
    size_t keep = 0;
    if (g->dt) {
        const char *piece;
        size_t len;
        if (nn_detok_push(g->dt, id, &piece, &len) != 0) return fail(NN_E_IO, "out of memory");
        if (len) {
            const int rc = pend_add(g, piece, len);
            if (rc != NN_OK) return rc;
        }
        if (pend_stop(g)) *done = g->stopped = 1;
        else if (!*done && !(nn_tok_is_special(g->m->tok, id) && !p->render_special)) keep = pend_hold(g);
    }
    if (pend_emit(g, id, keep)) *done = 1;
    return NN_OK;
}

int nn_gen_end(nn_gen_t *g, int rc) {
    if ((rc == NN_OK || rc == NN_E_CTX) && g->dt && !g->stopped) {
        const char *tail;
        size_t len;
        int frc = nn_detok_flush(g->dt, &tail, &len) == 0 ? NN_OK : fail(NN_E_IO, "out of memory");
        if (frc == NN_OK && len && (frc = pend_add(g, tail, len)) == NN_OK) pend_stop(g);
        if (frc != NN_OK) rc = frc;
    }
    if (rc == NN_OK || rc == NN_E_CTX) pend_emit(g, -1, 0);
    return rc;
}

/* speculative verify is multi-row rollback capture's only user */
static int spec_rows_capture(nn_exec_model_t *xm, const nn_exec_row_t *rows, int n, int32_t *pick) {
    return nn_exec_step_rows_capture(xm, rows, n, NULL, pick, g_err, sizeof g_err);
}

static int spec_rows_rollback(nn_exec_ctx_t *x, int64_t pos) {
    return nn_exec_ctx_rollback(x, pos, g_err, sizeof g_err);
}

struct nn_spec {
    nn_ngram_t *gram;
    int width;
    float min_accepted;
    int32_t *seed;
    size_t n_seed;
    int32_t *held;
    size_t n_held, a_held;
    int seeded, off;
    int rows_off;
};

static void spec_seed(nn_spec_t *sp) {
    if (!sp || sp->seeded || sp->off) return;
    sp->seeded = 1;
    if (nn_ngram_push(sp->gram, sp->seed, sp->n_seed) != 0 ||
        (sp->n_held && nn_ngram_push(sp->gram, sp->held, sp->n_held) != 0))
        sp->off = 1;
    free(sp->held);
    sp->held = NULL;
    sp->n_held = sp->a_held = 0;
}

static int spec_on(nn_model_t *m) { return nn_exec_model_rows_ok(m->x); }

int nn_spec_new_cfg(nn_spec_t **out, nn_model_t *m, const int32_t *prompt, size_t n, int width, float min_accepted) {
    *out = NULL;
    if (!m || (!prompt && n)) return fail(NN_E_ARG, "nn_spec_new: NULL model or prompt");
    if (!spec_on(m)) return NN_OK;
    nn_spec_t *sp = calloc(1, sizeof *sp);
    if (!sp) return fail(NN_E_IO, "out of memory");
    sp->width = width;
    sp->min_accepted = min_accepted;
    sp->gram = nn_ngram_new(0, 0);
    if (!sp->gram) {
        free(sp);
        return fail(NN_E_IO, "out of memory");
    }
    if (n) {
        sp->seed = malloc(n * sizeof *sp->seed);
        if (!sp->seed) {
            nn_ngram_free(sp->gram);
            free(sp);
            return fail(NN_E_IO, "out of memory");
        }
        memcpy(sp->seed, prompt, n * sizeof *sp->seed);
        sp->n_seed = n;
    }
    *out = sp;
    return NN_OK;
}

int nn_spec_new(nn_spec_t **out, nn_model_t *m, const int32_t *prompt, size_t n) {
    return nn_spec_new_cfg(out, m, prompt, n, NN_SPEC_WIDTH, NN_SPEC_MIN_ACCEPTED);
}

void nn_spec_free(nn_spec_t *sp) {
    if (!sp) return;
    nn_ngram_free(sp->gram);
    free(sp->held);
    free(sp->seed);
    free(sp);
}

void nn_spec_push(nn_spec_t *sp, int32_t id) {
    if (!sp || sp->off) return;
    if (!sp->seeded) {
        if (sp->n_held == sp->a_held) {
            const size_t cap = sp->a_held ? sp->a_held * 2 : 64;
            int32_t *h = realloc(sp->held, cap * sizeof *h);
            if (!h) {
                sp->off = 1;
                return;
            }
            sp->held = h;
            sp->a_held = cap;
        }
        sp->held[sp->n_held++] = id;
        return;
    }
    if (nn_ngram_push(sp->gram, &id, 1) != 0) sp->off = 1;
}

/* the drafts stream sp can verify in c's next step, at most its rows allow, with *rate the chance each is
 * accepted given the ones before it were; a NULL spec has no drafts */
static int spec_drafts(nn_spec_t *sp, nn_ctx_t *c, int32_t *drafts, int *mlen, double *rate) {
    nn_exec_ctx_t *x = c->x;
    int64_t max_rows = sp ? sp->width : NN_SPEC_WIDTH;
    const int64_t rb_max = nn_exec_ctx_rollback_max(x), room = nn_exec_ctx_capacity(x) - nn_exec_ctx_pos(x);
    if (max_rows > rb_max) max_rows = rb_max;
    if (max_rows > room) max_rows = room;
    if (max_rows > NN_ROWS_MAX) max_rows = NN_ROWS_MAX;
    *mlen = 0;
    if (!sp) return 0;
    int avail = 0;
    if (!sp->off && !sp->rows_off && max_rows >= 2) avail = nn_ngram_draft(sp->gram, drafts, (int)max_rows - 1, mlen);
    if (avail) *rate = nn_ngram_next_rate(sp->gram, *mlen);
    return avail;
}

static void spec_account(nn_ctx_t *c, nn_spec_t *sp, const nn_spec_emit_t *out) {
    if (!out->plan.drafted) {
        c->st.spec_plain++;
        return;
    }
    c->st.spec_steps++;
    c->st.spec_drafted += out->plan.drafted;
    c->st.spec_accepted += out->plan.accepted;
    if (sp) nn_ngram_record(sp->gram, out->mlen, out->plan.drafted, out->plan.accepted);
}

/* Plans the streams' drafts and runs their rows. outs[i] keeps stream i's rows and drafts; pick holds the
 * GPU argmax of every row. A NULL spec is a stream with no drafts. With one stream and no drafts, greedy
 * uses the GPU-picked decode step and sampled the full-logit nn_exec_run. */
static int spec_exec_batch(nn_spec_t **sps,
                           nn_ctx_t **cs,
                           const int *sampled,
                           const int32_t *last,
                           nn_spec_emit_t *outs,
                           int32_t *pick,
                           int n) {
    if (!sps || !cs || !last || !outs || !pick) return fail(NN_E_ARG, "nn_spec_step_batch: NULL argument");
    if (n < 1 || n > NN_ROWS_MAX) {
        snprintf(g_err, sizeof g_err, "nn_spec_step_batch: %d streams is outside [1, %d]", n, NN_ROWS_MAX);
        return NN_E_ARG;
    }
    int64_t pos[NN_ROWS_MAX];
    for (int i = 0; i < n; i++) {
        if (!cs[i]) return fail(NN_E_ARG, "nn_spec_step_batch: NULL context");
        for (int j = 0; j < i; j++)
            if (cs[j] == cs[i]) return fail(NN_E_ARG, "nn_spec_step_batch: a context appears twice");
        if (cs[i]->m != cs[0]->m) return fail(NN_E_ARG, "nn_spec_step_batch: contexts of different models");
        pos[i] = nn_exec_ctx_pos(cs[i]->x);
        if (pos[i] >= nn_exec_ctx_capacity(cs[i]->x)) return fail(NN_E_CTX, "nn_spec_step_batch: a context is full");
    }
    nn_model_t *m = cs[0]->m;
    int32_t drafts[NN_ROWS_MAX][NN_ROWS_MAX - 1];
    int avail[NN_ROWS_MAX], nd[NN_ROWS_MAX], mlen[NN_ROWS_MAX];
    double rate[NN_ROWS_MAX];
    for (int i = 0; i < n; i++) {
        spec_seed(sps[i]);
        outs[i] = (nn_spec_emit_t){.start = pos[i]};
        rate[i] = 0.0;
        avail[i] = spec_drafts(sps[i], cs[i], drafts[i], &mlen[i], &rate[i]);
    }
    float spec_min = NN_SPEC_MIN_ACCEPTED;
    for (int i = 0; i < n; i++)
        if (sps[i]) {
            spec_min = sps[i]->min_accepted;
            break;
        }
    nn_spec_pick_batch(avail, rate, n, spec_min, nd);
    /* only a stream the single-stream gate also declines learns from the decline: the shared step can
     * also drop drafts for the row cap */
    for (int i = 0; i < n; i++)
        if (sps[i] && avail[i] && !nd[i] && !nn_spec_pick_drafts(avail[i], rate[i], sps[i]->min_accepted))
            nn_ngram_refuse(sps[i]->gram, mlen[i]);
    for (int i = 0; i < n; i++) {
        outs[i].mlen = mlen[i];
        outs[i].plan.drafted = nd[i];
        if (nd[i]) memcpy(outs[i].drafts, drafts[i], (size_t)nd[i] * sizeof *drafts[i]);
    }

    if (n == 1) {
        nn_ctx_t *c = cs[0];
        nn_exec_ctx_t *x = c->x;
        drop_logits(c);
        outs[0].row0 = 0;
        if (nd[0] > 0) {
            nn_exec_row_t rows[NN_ROWS_MAX];
            rows[0] = (nn_exec_row_t){x, last[0]};
            for (int i = 0; i < nd[0]; i++) rows[i + 1] = (nn_exec_row_t){x, drafts[0][i]};
            const int rc = spec_rows_capture(m->x, rows, nd[0] + 1, pick);
            if (rc == NN_OK) {
                outs[0].multirow = 1;
                return NN_OK;
            }
            if (rc != NN_E_UNSUPPORTED) return rc;
            if (sps[0]) sps[0]->rows_off = 1;
            nd[0] = 0;
            outs[0].plan.drafted = 0;
        }
        int rc;
        if (sampled && sampled[0]) {
            rc = nn_exec_run(x, &last[0], 1, NULL, g_err, sizeof g_err);
        } else {
            rc = nn_exec_greedy_submit(x, last[0], g_err, sizeof g_err);
            if (rc == NN_OK) rc = nn_exec_greedy_wait(x, pick, g_err, sizeof g_err);
        }
        if (rc != NN_OK) return rc;
        c->have_logits = 1;
        return NN_OK;
    }

    nn_exec_row_t rows[NN_ROWS_MAX];
    int nr = 0, verify = 0;
    for (int i = 0; i < n; i++) {
        outs[i].row0 = nr;
        rows[nr++] = (nn_exec_row_t){cs[i]->x, last[i]};
        for (int k = 0; k < nd[i]; k++) rows[nr++] = (nn_exec_row_t){cs[i]->x, drafts[i][k]};
        verify |= nd[i] > 0;
        outs[i].multirow = nd[i] > 0;
        drop_logits(cs[i]);
    }
    const int rc = verify ? spec_rows_capture(m->x, rows, nr, pick)
                          : nn_exec_step_rows(m->x, rows, nr, NULL, pick, g_err, sizeof g_err);
    if (rc == NN_E_UNSUPPORTED)
        return fail(NN_E_UNSUPPORTED,
                    "nn_spec_step_batch: multi-row steps unsupported though nn_spec_new admitted the model");
    return rc;
}

int nn_spec_step(nn_spec_t *sp, nn_ctx_t *c, int32_t last, nn_spec_emit_t *out) {
    if (!c || !out) return fail(NN_E_ARG, "nn_spec_step: NULL argument");
    nn_spec_t *sps[1] = {sp};
    nn_ctx_t *cs[1] = {c};
    int32_t lasts[1] = {last};
    nn_spec_emit_t one;
    const int rc = nn_spec_step_batch(sps, cs, lasts, &one, 1);
    if (rc == NN_OK) *out = one;
    return rc;
}

int nn_spec_step_batch(nn_spec_t **sps, nn_ctx_t **cs, const int32_t *last, nn_spec_emit_t *outs, int n) {
    int32_t pick[NN_ROWS_MAX];
    const int rc = spec_exec_batch(sps, cs, NULL, last, outs, pick, n);
    if (rc != NN_OK) return rc;
    for (int i = 0; i < n; i++) {
        nn_ctx_t *c = cs[i];
        if (outs[i].plan.drafted) {
            nn_spec_plan_greedy(&outs[i].plan, outs[i].drafts, outs[i].plan.drafted, pick + outs[i].row0);
        } else {
            outs[i].plan.tok[0] = pick[outs[i].row0];
            outs[i].plan.n = 1;
            c->have_logits = 1;
        }
        spec_account(c, sps[i], &outs[i]);
    }
    return NN_OK;
}

int nn_spec_finish(nn_ctx_t *c, const nn_spec_emit_t *out, int emitted) {
    if (!c || !out || emitted < 1 || emitted > out->plan.n)
        return fail(NN_E_ARG, "nn_spec_finish: emitted count outside the step");
    if (out->multirow) {
        const int rc = spec_rows_rollback(c->x, out->start + emitted);
        if (rc != NN_OK) return rc;
    }
    c->have_logits = 1;
    c->st.gen_tokens += emitted;
    return NN_OK;
}

typedef struct {
    nn_gen_t *g;
    nn_spec_t *sp;
    nn_exec_model_t *xm;
    int row0;
} spec_sampled_ctx_t;

/* Picks row's sampled token from the shared step's logits and pushes it before the next row is picked,
 * so penalties see the same window as plain sampled decoding. */
static int spec_sampled_pick(void *user, int row, int32_t *tok, int *done) {
    spec_sampled_ctx_t *x = user;
    const float *logits = nn_exec_rows_logits(x->xm, x->row0 + row);
    if (!logits) return fail(NN_E_ARG, "sampled speculative verify lost its row logits");
    const int32_t t = nn_gen_pick(x->g, logits);
    *tok = t;
    const int rc = nn_gen_push(x->g, t, done);
    if (rc == NN_OK) nn_spec_push(x->sp, t);
    return rc;
}

/* emits a plan already fixed by the target model's picks; *emitted counts a token even when pushing it
 * fails, because the rollback must cover it */
static int spec_emit_plan(nn_spec_t *sp, nn_gen_t *g, const nn_spec_plan_t *plan, int *emitted, int *stop) {
    int rc = NN_OK;
    while (*emitted < plan->n) {
        const int32_t id = plan->tok[(*emitted)++];
        int done = 0;
        const int grc = nn_gen_push(g, id, &done);
        if (grc == NN_OK) nn_spec_push(sp, id);
        else rc = grc;
        if (done) *stop = 1;
        if (grc != NN_OK || done) break;
    }
    return rc;
}

int nn_spec_gen_step(nn_spec_t *sp, nn_ctx_t *c, nn_gen_t *g, int32_t last, int32_t *next, int *done) {
    if (!c || !g || !next || !done) return fail(NN_E_ARG, "nn_spec_gen_step: NULL argument");
    nn_spec_t *sps[1] = {sp};
    nn_ctx_t *cs[1] = {c};
    nn_gen_t *gs[1] = {g};
    int32_t lasts[1] = {last}, nx[1] = {last};
    int dn[1] = {0}, rcs[1] = {NN_OK};
    const int rc = nn_spec_gen_step_batch(sps, cs, gs, lasts, nx, dn, rcs, 1);
    if (rc != NN_OK) return rc;
    *next = nx[0];
    *done = dn[0];
    return rcs[0];
}

int nn_spec_gen_step_batch(
    nn_spec_t **sps, nn_ctx_t **cs, nn_gen_t **gs, const int32_t *last, int32_t *next, int *done, int *rcs, int n) {
    if (!sps || !cs || !gs || !last || !next || !done || !rcs)
        return fail(NN_E_ARG, "nn_spec_gen_step_batch: NULL argument");
    if (n < 1 || n > NN_ROWS_MAX) {
        snprintf(g_err, sizeof g_err, "nn_spec_gen_step_batch: %d streams is outside [1, %d]", n, NN_ROWS_MAX);
        return NN_E_ARG;
    }
    int sampled[NN_ROWS_MAX];
    for (int i = 0; i < n; i++) {
        if (!gs[i]) return fail(NN_E_ARG, "nn_spec_gen_step_batch: NULL generation");
        sampled[i] = nn_gen_sampled(gs[i]);
        rcs[i] = NN_OK;
    }
    nn_spec_emit_t e[NN_ROWS_MAX];
    int32_t pick[NN_ROWS_MAX];
    const int rc = spec_exec_batch(sps, cs, sampled, last, e, pick, n);
    if (rc != NN_OK) {
        for (int i = 0; i < n; i++) rcs[i] = rc;
        return rc;
    }
    nn_model_t *m = cs[0]->m;
    int emitted[NN_ROWS_MAX] = {0}, stop[NN_ROWS_MAX] = {0};
    for (int i = 0; i < n; i++) {
        if (!sampled[i]) {
            if (e[i].plan.drafted) {
                nn_spec_plan_greedy(&e[i].plan, e[i].drafts, e[i].plan.drafted, pick + e[i].row0);
            } else {
                e[i].plan.tok[0] = pick[e[i].row0];
                e[i].plan.n = 1;
            }
            const int grc = spec_emit_plan(sps[i], gs[i], &e[i].plan, &emitted[i], &stop[i]);
            if (grc != NN_OK) rcs[i] = grc;
        } else if (e[i].plan.drafted) {
            spec_sampled_ctx_t x = {gs[i], sps[i], m->x, e[i].row0};
            const int grc =
                nn_spec_plan_sampled(&e[i].plan, e[i].drafts, e[i].plan.drafted, spec_sampled_pick, &x, &stop[i]);
            emitted[i] = e[i].plan.n;
            if (grc != NN_OK) rcs[i] = grc;
        } else {
            const float *logits = n == 1 ? nn_exec_logits(cs[i]->x) : nn_exec_rows_logits(m->x, e[i].row0);
            if (!logits) {
                rcs[i] = fail(NN_E_ARG, "sampled speculative step lost its row logits");
            } else {
                const int32_t id = nn_gen_pick(gs[i], logits);
                e[i].plan.tok[0] = id;
                e[i].plan.n = 1;
                emitted[i] = 1;
                const int grc = nn_gen_push(gs[i], id, &stop[i]);
                if (grc == NN_OK) nn_spec_push(sps[i], id);
                else rcs[i] = grc;
            }
        }
        spec_account(cs[i], sps[i], &e[i]);
    }
    for (int i = 0; i < n; i++) {
        if (!emitted[i]) {
            if (rcs[i] == NN_OK) rcs[i] = fail(NN_E_ARG, "nn_spec_gen_step_batch: no token emitted");
            continue;
        }
        const int frc = nn_spec_finish(cs[i], &e[i], emitted[i]);
        if (rcs[i] == NN_OK) rcs[i] = frc;
    }
    for (int i = 0; i < n; i++) {
        done[i] = stop[i];
        next[i] = emitted[i] ? e[i].plan.tok[emitted[i] - 1] : last[i];
    }
    return NN_OK;
}

static int generate_spec(nn_ctx_t *c, nn_gen_t *g, nn_spec_t *sp, double t0) {
    int32_t last = nn_gen_pick(g, nn_logits(c));
    c->st.ttft_ms = now_ms() - t0;
    int done = 0;
    int rc = nn_gen_push(g, last, &done);
    if (rc == NN_OK) nn_spec_push(sp, last);
    double td = -1;
    if (rc == NN_OK && !done) {
        td = now_ms();
        while (rc == NN_OK && !done) rc = nn_spec_gen_step(sp, c, g, last, &last, &done);
    }
    if (td >= 0) c->st.decode_ms += now_ms() - td;
    return rc;
}

/* Greedy runs pipelined: the GPU picks each next token itself. Token i (id) is already running when
 * a step is in flight; otherwise it is submitted here. Then the step after it is queued too, unless
 * generation ends at the token it would pick. */
static int greedy_next(nn_ctx_t *c, const nn_gen_params_t *p, int32_t i, int32_t id, int *inflight) {
    int rc = NN_OK;
    if (!*inflight) {
        if (nn_exec_ctx_pos(c->x) >= nn_exec_ctx_capacity(c->x))
            return fail(NN_E_CTX, "nn_generate: the context is full");
        drop_logits(c);
        if ((rc = nn_exec_greedy_submit(c->x, id, g_err, sizeof g_err)) != NN_OK) return rc;
        c->have_logits = 1;
        *inflight = 1;
    }
    if ((!p->max_tokens || i + 2 < p->max_tokens) && nn_exec_ctx_pos(c->x) < nn_exec_ctx_capacity(c->x)) {
        rc = nn_exec_greedy_submit(c->x, -1, g_err, sizeof g_err);
        if (rc == NN_OK) (*inflight)++;
    }
    return rc;
}

static int generate_impl(nn_ctx_t *c,
                         const int32_t *prompt,
                         size_t n,
                         const nn_gen_params_t *p,
                         nn_token_cb_t cb,
                         void *user,
                         int spec_width,
                         float spec_min) {
    if (!c || (!prompt && n)) return fail(NN_E_ARG, "nn_generate: NULL context or prompt");
    nn_gen_t *g = NULL;
    int rc = nn_gen_new(&g, c->m, p, cb, user);
    if (rc != NN_OK) return rc;
    p = g->p;
    const double t0 = now_ms();
    if (n) rc = nn_prefill(c, prompt, n, 0);
    else if (!c->have_logits) rc = fail(NN_E_ARG, "nn_generate: no prompt and no logits to continue from");
    if (rc != NN_OK) {
        nn_gen_free(g);
        return rc;
    }
    const int sampled = nn_gen_sampled(g);
    nn_spec_t *sp = NULL;
    {
        /* the drafter indexes everything the context holds, not only this call's prompt */
        size_t held = 0;
        const int32_t *ids = spec_on(c->m) ? nn_ctx_tokens(c, &held) : NULL;
        rc = spec_on(c->m) && !ids ? NN_E_GPU : nn_spec_new_cfg(&sp, c->m, ids, held, spec_width, spec_min);
        if (rc != NN_OK) {
            nn_gen_free(g);
            return rc;
        }
    }
    if (sp) {
        rc = generate_spec(c, g, sp, t0);
        nn_spec_free(sp);
        rc = nn_gen_end(g, rc);
        nn_gen_free(g);
        return rc;
    }
    /* with greedy steps in flight, a step queued past the token that ends generation is undone */
    int inflight = 0;
    double td = -1;
    for (int32_t i = 0; rc == NN_OK; i++) {
        int32_t id;
        if (!sampled && i > 0) {
            inflight--;
            if ((rc = nn_exec_greedy_wait(c->x, &id, g_err, sizeof g_err)) != NN_OK) break;
            c->st.gen_tokens++;
            c->st.spec_plain++;
        } else {
            id = nn_gen_pick(g, nn_logits(c));
        }
        if (i == 0) c->st.ttft_ms = now_ms() - t0;
        int done;
        if ((rc = nn_gen_push(g, id, &done)) != NN_OK) break;
        if (done) {
            if (inflight && (rc = nn_exec_greedy_cancel(c->x, g_err, sizeof g_err)) == NN_OK) inflight = 0;
            break;
        }
        if (td < 0) td = now_ms();
        if (!sampled) {
            rc = greedy_next(c, p, i, id, &inflight);
        } else if (nn_exec_ctx_pos(c->x) >= nn_exec_ctx_capacity(c->x)) {
            rc = fail(NN_E_CTX, "nn_generate: the context is full");
        } else if ((rc = step(c, id)) == NN_OK) {
            c->st.spec_plain++;
        }
    }
    if (td >= 0) c->st.decode_ms += now_ms() - td;
    rc = nn_gen_end(g, rc);
    nn_gen_free(g);
    return rc;
}

int nn_generate(nn_ctx_t *c, const int32_t *prompt, size_t n, const nn_gen_params_t *p, nn_token_cb_t cb, void *user) {
    return generate_impl(c, prompt, n, p, cb, user, NN_SPEC_WIDTH, NN_SPEC_MIN_ACCEPTED);
}

int nn_generate_spec_cfg(nn_ctx_t *c,
                         const int32_t *prompt,
                         size_t n,
                         const nn_gen_params_t *p,
                         nn_token_cb_t cb,
                         void *user,
                         int width,
                         float min_accepted) {
    return generate_impl(c, prompt, n, p, cb, user, width, min_accepted);
}
