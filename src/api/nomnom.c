#include "nomnom/nomnom.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "model/exec.h"
#include "sample/sampler.h"
#include "tok/chat_template.h"
#include "tok/tokenizer.h"

#define NN_CTX_DEFAULT 4096
#define NN_CTX_MAX 32768
#define NN_CHUNK_DEFAULT 512

static __thread char g_err[1024];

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

struct nn_model {
    nn_exec_model_t *x;
    nn_tok_t *tok; /* NULL when the file has no tokenizer region */
    int n_slots;
    int chunk;
    int slot_used[1];
    double load_ms;
};

struct nn_ctx {
    nn_model_t *m;
    nn_exec_ctx_t *x;
    int slot;
    nn_stats_t st;
    float *rows; /* every row of the last prefill that asked for them */
    size_t n_rows, rows_cap;
    int64_t last_row; /* prompt row whose logits nn_logits holds, -1 after a decode step */
    int have_logits;
};

int nn_model_open(const char *path, const nn_open_opts_t *opts, nn_model_t **out) {
    if (!out) return fail(NN_E_ARG, "nn_model_open: out is NULL");
    *out = NULL;
    if (!path) return fail(NN_E_ARG, "nn_model_open: path is NULL");
    const int64_t ctx = opts && opts->ctx ? opts->ctx : NN_CTX_DEFAULT;
    const int n_slots = opts && opts->n_slots ? opts->n_slots : 1;
    if (ctx < 1 || ctx > NN_CTX_MAX) {
        snprintf(g_err, sizeof g_err, "context of %lld positions is outside [1, %d]", (long long)ctx, NN_CTX_MAX);
        return NN_E_ARG;
    }
    const int chunk = opts && opts->chunk ? opts->chunk : NN_CHUNK_DEFAULT;
    if (chunk < 1 || chunk > NN_CHUNK_DEFAULT) {
        snprintf(g_err, sizeof g_err, "prefill chunk of %d tokens is outside [1, %d]", chunk, NN_CHUNK_DEFAULT);
        return NN_E_ARG;
    }
    if (n_slots != 1) return fail(NN_E_UNSUPPORTED, "only one context slot is supported");
    const double t0 = now_ms();
    nn_model_t *m = calloc(1, sizeof *m);
    if (!m) return fail(NN_E_IO, "out of memory");
    const int rc = nn_exec_model_open(&m->x, path, ctx, n_slots, 0, g_err, sizeof g_err);
    if (rc != NN_OK) {
        free(m);
        return rc;
    }
    size_t tok_len = 0;
    const void *blob = nn_exec_model_tok_blob(m->x, &tok_len);
    if (blob) {
        char err[512];
        m->tok = nn_tok_open(blob, tok_len, err, sizeof err);
        if (!m->tok) {
            snprintf(g_err, sizeof g_err, "%s: tokenizer region: %s", path, err);
            nn_exec_model_close(m->x);
            free(m);
            return NN_E_FORMAT;
        }
    }
    m->n_slots = n_slots;
    m->chunk = chunk;
    m->load_ms = now_ms() - t0;
    *out = m;
    return NN_OK;
}

void nn_model_close(nn_model_t *m) {
    if (!m) return;
    nn_tok_close(m->tok);
    nn_exec_model_close(m->x);
    free(m);
}

const char *nn_model_family(const nn_model_t *m) { return m ? "inkling-2-mini" : NULL; }
int64_t nn_model_vocab(const nn_model_t *m) { return m ? nn_exec_model_info(m->x)->vocab : 0; }
int nn_model_eos(const nn_model_t *m, int32_t id) {
    return m && (id == nn_exec_model_info(m->x)->eos || (m->tok && nn_tok_is_eos(m->tok, id)));
}

nn_ctx_t *nn_ctx_new(nn_model_t *m, int slot) {
    if (!m) return fail(NN_E_ARG, "nn_ctx_new: model is NULL"), NULL;
    if (slot < 0 || slot >= m->n_slots) {
        snprintf(g_err, sizeof g_err, "slot %d is outside [0, %d)", slot, m->n_slots);
        return NULL;
    }
    if (m->slot_used[slot]) {
        snprintf(g_err, sizeof g_err, "slot %d already has a context", slot);
        return NULL;
    }
    nn_ctx_t *c = calloc(1, sizeof *c);
    if (!c) return fail(NN_E_IO, "out of memory"), NULL;
    if (nn_exec_ctx_new(&c->x, m->x, g_err, sizeof g_err) != NN_OK) {
        free(c);
        return NULL;
    }
    c->m = m;
    c->slot = slot;
    c->last_row = -1;
    c->st.load_ms = m->load_ms;
    c->st.weights_bytes = nn_exec_model_info(m->x)->weights_bytes;
    c->st.kv_reserved_bytes = nn_exec_ctx_kv_bytes(c->x);
    m->slot_used[slot] = 1;
    return c;
}

void nn_ctx_free(nn_ctx_t *c) {
    if (!c) return;
    c->m->slot_used[c->slot] = 0;
    nn_exec_ctx_free(c->x);
    free(c->rows);
    free(c);
}

nn_exec_ctx_t *nn_ctx_exec(nn_ctx_t *c) { return c->x; }

int64_t nn_ctx_pos(const nn_ctx_t *c) { return c ? nn_exec_ctx_pos(c->x) : 0; }

int nn_ctx_trim(nn_ctx_t *c, int64_t n) {
    if (!c || n < 0 || n > nn_exec_ctx_pos(c->x)) return fail(NN_E_ARG, "nn_ctx_trim: n is outside [0, pos]");
    if (n == 0) return NN_OK;
    return fail(NN_E_UNSUPPORTED, "inkling-2-mini contexts cannot drop positions: the short-conv states hold only "
                                  "the latest inputs");
}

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

static int need_tok(const nn_model_t *m, const char *fn) {
    if (!m) return fail(NN_E_ARG, "model is NULL");
    if (m->tok) return NN_OK;
    snprintf(g_err, sizeof g_err,
             "%s: the model file has no tokenizer; convert it again from a checkpoint with "
             "tiktoken/tokenizer.model",
             fn);
    return NN_E_UNSUPPORTED;
}

int nn_tokenize(nn_model_t *m, const char *text, size_t len, int add_special, int32_t **ids, size_t *n) {
    (void)add_special;
    if (!ids || !n || (!text && len)) return fail(NN_E_ARG, "nn_tokenize: NULL argument");
    const int rc = need_tok(m, "nn_tokenize");
    if (rc != NN_OK) return rc;
    if (nn_tok_encode(m->tok, text ? text : "", len, ids, n, g_err, sizeof g_err) != 0) return NN_E_TOK;
    return NN_OK;
}

int nn_detokenize(nn_model_t *m, const int32_t *ids, size_t n, char **text, size_t *len) {
    if (!text || !len || (!ids && n)) return fail(NN_E_ARG, "nn_detokenize: NULL argument");
    const int rc = need_tok(m, "nn_detokenize");
    if (rc != NN_OK) return rc;
    if (nn_tok_decode(m->tok, ids, n, text, len, g_err, sizeof g_err) != 0) return NN_E_TOK;
    return NN_OK;
}

char *nn_chat_render(nn_model_t *m, const nn_chat_msg_t *msgs, size_t n, const char *reasoning_effort) {
    if (!msgs && n) return fail(NN_E_ARG, "nn_chat_render: msgs is NULL"), NULL;
    if (need_tok(m, "nn_chat_render") != NN_OK) return NULL;
    double effort = NN_CHAT_EFFORT_DEFAULT;
    if (reasoning_effort && nn_chat_effort(reasoning_effort, &effort) != 0) {
        char *end;
        effort = strtod(reasoning_effort, &end);
        if (end == reasoning_effort || *end) {
            snprintf(g_err, sizeof g_err, "unknown reasoning effort '%s'", reasoning_effort);
            return NULL;
        }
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

int nn_prefill(nn_ctx_t *c, const int32_t *ids, size_t n, int want_logits_rows) {
    if (!c || (!ids && n)) return fail(NN_E_ARG, "nn_prefill: NULL context or ids");
    if (want_logits_rows != 0 && want_logits_rows != -1)
        return fail(NN_E_ARG, "nn_prefill: want_logits_rows is 0 or -1");
    if (n == 0) return NN_OK;
    drop_logits(c);
    const size_t vocab = (size_t)nn_exec_model_info(c->m->x)->vocab;
    if (want_logits_rows == -1 && n > c->rows_cap) {
        float *r = realloc(c->rows, n * vocab * sizeof *r);
        if (!r) return fail(NN_E_IO, "out of memory for prompt logits");
        c->rows = r;
        c->rows_cap = n;
    }
    const double t0 = now_ms();
    const int rc =
        nn_exec_prefill(c->x, ids, n, c->m->chunk, want_logits_rows == -1 ? c->rows : NULL, g_err, sizeof g_err);
    if (rc != NN_OK) return rc;
    c->st.prefill_ms += now_ms() - t0;
    c->st.prompt_tokens += (int64_t)n;
    c->have_logits = 1;
    c->n_rows = want_logits_rows == -1 ? n : 0;
    c->last_row = (int64_t)n - 1;
    return NN_OK;
}

int nn_decode_step(nn_ctx_t *c, int32_t id) {
    if (!c) return fail(NN_E_ARG, "nn_decode_step: context is NULL");
    drop_logits(c);
    const double t0 = now_ms();
    const int rc = nn_exec_run(c->x, &id, 1, NULL, g_err, sizeof g_err);
    if (rc != NN_OK) return rc;
    c->st.decode_ms += now_ms() - t0;
    c->st.gen_tokens++;
    c->have_logits = 1;
    return NN_OK;
}

const float *nn_logits(nn_ctx_t *c) { return c && c->have_logits ? nn_exec_logits(c->x) : NULL; }

const float *nn_logits_row(nn_ctx_t *c, size_t row) {
    if (!c || !c->have_logits) return NULL;
    if (row < c->n_rows) return c->rows + row * (size_t)nn_exec_model_info(c->m->x)->vocab;
    return (int64_t)row == c->last_row ? nn_exec_logits(c->x) : NULL;
}

const nn_stats_t *nn_stats(nn_ctx_t *c) {
    if (!c) return NULL;
    c->st.pos = nn_exec_ctx_pos(c->x);
    return &c->st;
}

typedef struct {
    const nn_gen_params_t *p;
    nn_token_cb_t cb;
    void *user;
    char *pend; /* final text not yet passed to cb */
    size_t len, cap;
} gen_t;

static int pend_add(gen_t *g, const char *s, size_t n) {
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
static size_t pend_hold(const gen_t *g) {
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
static int pend_stop(gen_t *g) {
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
static int pend_emit(gen_t *g, int32_t id, size_t keep) {
    const size_t n = g->len - keep;
    const int rc = g->cb ? g->cb(g->user, id, g->pend, n) : 0;
    memmove(g->pend, g->pend + n, keep);
    g->len = keep;
    g->pend[g->len] = 0;
    return rc;
}

int nn_generate(nn_ctx_t *c, const int32_t *prompt, size_t n, const nn_gen_params_t *p, nn_token_cb_t cb, void *user) {
    static const nn_gen_params_t greedy;
    if (!c || (!prompt && n)) return fail(NN_E_ARG, "nn_generate: NULL context or prompt");
    if (!p) p = &greedy;
    if (p->max_tokens < 0 || p->n_stop < 0 || (p->n_stop && !p->stop))
        return fail(NN_E_ARG, "nn_generate: negative max_tokens or n_stop, or NULL stop");
    nn_model_t *m = c->m;
    if (p->n_stop && need_tok(m, "nn_generate with stop strings") != NN_OK) return NN_E_UNSUPPORTED;
    const double t0 = now_ms();
    if (n) {
        const int rc = nn_prefill(c, prompt, n, 0);
        if (rc != NN_OK) return rc;
    } else if (!c->have_logits) {
        return fail(NN_E_ARG, "nn_generate: no prompt and no logits to continue from");
    }

    const int64_t vocab = nn_exec_model_info(m->x)->vocab;
    const int penalized = p->penalty_last_n > 0 && ((p->rep_penalty != 0 && p->rep_penalty != 1) ||
                                                    p->freq_penalty != 0 || p->presence_penalty != 0);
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
    nn_sampler_t *smp = NULL;
    float *scratch = NULL;
    int32_t *recent = NULL;
    size_t n_recent = 0, recent_cap = 0;
    nn_detok_t *dt = NULL;
    gen_t g = {p, cb, user, NULL, 0, 0};
    int rc = pend_add(&g, "", 0);
    if (rc == NN_OK && (p->temp > 0 || penalized)) {
        smp = nn_sampler_new(&sp, vocab);
        scratch = malloc((size_t)vocab * sizeof *scratch);
        if (!smp || !scratch) rc = fail(NN_E_IO, "out of memory for the sampler");
    }
    if (rc == NN_OK && m->tok) {
        if (!(dt = nn_detok_new(m->tok))) rc = fail(NN_E_IO, "out of memory");
        else nn_detok_set_render_special(dt, p->render_special);
    }
    int stopped = 0;
    /* Greedy runs pipelined: the GPU picks each next token itself, and the step after the token being
     * handled is already submitted, then undone if that token ends generation. */
    int inflight = 0;
    double td = 0;
    for (int32_t i = 0; rc == NN_OK; i++) {
        int32_t id;
        if (!smp && i > 0) {
            inflight--;
            if ((rc = nn_exec_greedy_wait(c->x, &id, g_err, sizeof g_err)) != NN_OK) break;
            c->st.gen_tokens++;
        } else if (smp) {
            memcpy(scratch, nn_logits(c), (size_t)vocab * sizeof *scratch);
            id = nn_sample(smp, scratch, vocab, recent, n_recent);
        } else {
            id = nn_argmax(nn_logits(c), vocab);
        }
        if (i == 0) c->st.ttft_ms = now_ms() - t0;
        if (penalized) {
            if (n_recent == recent_cap) {
                recent_cap = recent_cap ? recent_cap * 2 : 256;
                int32_t *r = realloc(recent, recent_cap * sizeof *r);
                if (!r) {
                    rc = fail(NN_E_IO, "out of memory");
                    break;
                }
                recent = r;
            }
            recent[n_recent++] = id;
        }
        const int eos = !p->ignore_eos && nn_model_eos(m, id);
        int done = eos || (p->max_tokens && i + 1 >= p->max_tokens);
        size_t keep = 0;
        if (dt) {
            size_t len = 0;
            const char *piece = nn_detok_push(dt, id, &len);
            if (piece && len && (rc = pend_add(&g, piece, len)) != NN_OK) break;
            if (pend_stop(&g)) done = stopped = 1;
            else if (!done && !(nn_tok_is_special(m->tok, id) && !p->render_special)) keep = pend_hold(&g);
        }
        if (pend_emit(&g, id, keep)) done = 1;
        if (done) {
            if (inflight && (rc = nn_exec_greedy_cancel(c->x, g_err, sizeof g_err)) == NN_OK) inflight = 0;
            break;
        }
        if (!smp && inflight) {
            /* id is already running; queue the step after it unless generation ends at id + 1 */
            if ((!p->max_tokens || i + 2 < p->max_tokens) && nn_exec_ctx_pos(c->x) < nn_exec_ctx_capacity(c->x)) {
                rc = nn_exec_greedy_submit(c->x, -1, g_err, sizeof g_err);
                inflight += rc == NN_OK;
            }
            continue;
        }
        if (nn_exec_ctx_pos(c->x) >= nn_exec_ctx_capacity(c->x)) {
            rc = fail(NN_E_CTX, "nn_generate: the context is full");
            break;
        }
        if (smp) {
            rc = nn_decode_step(c, id);
            continue;
        }
        drop_logits(c);
        td = now_ms();
        if ((rc = nn_exec_greedy_submit(c->x, id, g_err, sizeof g_err)) != NN_OK) break;
        c->have_logits = 1;
        inflight = 1;
        if ((!p->max_tokens || i + 2 < p->max_tokens) && nn_exec_ctx_pos(c->x) < nn_exec_ctx_capacity(c->x)) {
            rc = nn_exec_greedy_submit(c->x, -1, g_err, sizeof g_err);
            inflight += rc == NN_OK;
        }
    }
    if (td > 0) c->st.decode_ms += now_ms() - td;
    if (rc == NN_OK || rc == NN_E_CTX) {
        if (dt && !stopped) {
            size_t len = 0;
            const char *tail = nn_detok_flush(dt, &len);
            if (tail && len && pend_add(&g, tail, len) == NN_OK) pend_stop(&g);
        }
        pend_emit(&g, -1, 0);
    }
    nn_detok_free(dt);
    nn_sampler_free(smp);
    free(scratch);
    free(recent);
    free(g.pend);
    return rc;
}
