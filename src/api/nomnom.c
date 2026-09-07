#include "nomnom/nomnom.h"
#include "gpu/exec.h"
#include "sample/sampler.h"
#include "tok/chat_template.h"
#include "tok/tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static __thread char g_err[1024];

const char *nn_last_error(void) { return g_err; }

static int fail(int code, const char *msg) {
    if (msg != g_err) snprintf(g_err, sizeof g_err, "%s", msg);
    return code;
}

int nn_model_open(const char *path, const nn_open_opts_t *opts, nn_model_t **out) {
    g_err[0] = 0;
    int rc = nn_exec_open(out, path, opts, g_err, sizeof g_err);
    return rc == NN_OK ? NN_OK : fail(rc, g_err);
}

void nn_model_close(nn_model_t *m) { nn_exec_close(m); }
const char *nn_model_family(const nn_model_t *m) { return nn_exec_arch(m)->family; }
int64_t nn_model_vocab(const nn_model_t *m) { return nn_exec_arch(m)->vocab; }
int nn_model_eos(const nn_model_t *m, int32_t id) { return nn_tok_is_eos(nn_exec_tok((nn_model_t *)m), id); }

nn_ctx_t *nn_ctx_new(nn_model_t *m, int slot) {
    g_err[0] = 0;
    return nn_exec_ctx_new(m, slot, g_err, sizeof g_err);
}

void nn_ctx_free(nn_ctx_t *c) { nn_exec_ctx_free(c); }
int64_t nn_ctx_pos(const nn_ctx_t *c) { return nn_exec_pos(c); }
int nn_ctx_trim(nn_ctx_t *c, int64_t n) { return nn_exec_trim(c, n, g_err, sizeof g_err); }
void nn_ctx_reset(nn_ctx_t *c) { nn_exec_reset(c); }

int nn_tokenize(nn_model_t *m, const char *text, size_t len, int add_special, int32_t **ids, size_t *n) {
    g_err[0] = 0;
    if (nn_tok_encode(nn_exec_tok(m), text, len, add_special, ids, n, g_err, sizeof g_err) != 0) return fail(NN_E_TOK, g_err);
    return NN_OK;
}

int nn_detokenize(nn_model_t *m, const int32_t *ids, size_t n, char **text, size_t *len) {
    g_err[0] = 0;
    unsigned char *out = NULL;
    if (nn_tok_decode(nn_exec_tok(m), ids, n, &out, len, g_err, sizeof g_err) != 0) return fail(NN_E_TOK, g_err);
    *text = (char *)out;
    return NN_OK;
}

char *nn_chat_render(nn_model_t *m, const nn_chat_msg_t *msgs, size_t n, int add_generation_prompt) {
    g_err[0] = 0;
    nn_chat_msg_t *copy = malloc((n ? n : 1) * sizeof *copy);
    for (size_t i = 0; i < n; i++) { copy[i].role = msgs[i].role; copy[i].content = msgs[i].content; }
    char *s = nn_chat_render_id((int)nn_tok_chat_template(nn_exec_tok(m)), copy, n, add_generation_prompt, g_err, sizeof g_err);
    free(copy);
    return s;
}

int nn_prefill(nn_ctx_t *c, const int32_t *ids, size_t n, int want_logits_rows) {
    g_err[0] = 0;
    int rc = nn_exec_prefill(c, ids, n, want_logits_rows, g_err, sizeof g_err);
    return rc == NN_OK ? NN_OK : fail(rc, g_err);
}

int nn_decode_step(nn_ctx_t *c, int32_t id) {
    g_err[0] = 0;
    int rc = nn_exec_decode_step(c, id, g_err, sizeof g_err);
    return rc == NN_OK ? NN_OK : fail(rc, g_err);
}

const float *nn_logits(nn_ctx_t *c) { return nn_exec_logits(c); }
const float *nn_logits_row(nn_ctx_t *c, size_t row) { return nn_exec_logits_row(c, row); }
const nn_stats_t *nn_stats(nn_ctx_t *c) { return nn_exec_stats(c); }

/* ---- generation ---------------------------------------------------------- */

typedef struct {
    nn_ctx_t *c;
    nn_model_t *m;
    nn_tok_t *tok;
    nn_sampler_t *smp;
    nn_detok_t *dt;
    const nn_gen_params_t *p;
    nn_token_cb_t cb;
    void *user;
    int32_t *recent;
    size_t n_recent, cap_recent;
    char *pend;
    size_t pend_len, pend_cap;
    int stopped;
} gen_t;

static void pend_append(gen_t *g, const char *s, size_t n) {
    if (g->pend_len + n + 1 > g->pend_cap) {
        g->pend_cap = (g->pend_len + n + 1) * 2;
        g->pend = realloc(g->pend, g->pend_cap);
    }
    memcpy(g->pend + g->pend_len, s, n);
    g->pend_len += n;
    g->pend[g->pend_len] = 0;
}

static int32_t gen_sample_cb(void *user, float *logits, int64_t vocab) {
    gen_t *g = user;
    size_t n = g->n_recent;
    if (g->p->penalty_last_n > 0 && n > (size_t)g->p->penalty_last_n) n = (size_t)g->p->penalty_last_n;
    return nn_sample(g->smp, logits, vocab, g->recent + (g->n_recent - n), n);
}

/* longest suffix of pend that is a proper prefix of some stop string */
static size_t pend_hold(const gen_t *g) {
    size_t hold = 0;
    for (int i = 0; i < g->p->n_stop; i++) {
        const char *s = g->p->stop[i];
        size_t sl = strlen(s);
        for (size_t k = 1; k < sl && k <= g->pend_len; k++)
            if (memcmp(g->pend + g->pend_len - k, s, k) == 0 && k > hold) hold = k;
    }
    return hold;
}

static int flush_text(gen_t *g, int32_t id, size_t keep) {
    size_t emit = g->pend_len - keep;
    int rc = 0;
    if (emit || id >= 0) rc = g->cb(g->user, id, g->pend, emit);
    memmove(g->pend, g->pend + emit, keep);
    g->pend_len = keep;
    g->pend[g->pend_len] = 0;
    return rc;
}

static int gen_emit(void *user, int32_t id) {
    gen_t *g = user;
    if (nn_tok_is_eos(g->tok, id) && !g->p->ignore_eos) {
        g->stopped = 1;
        flush_text(g, -1, 0);
        return 1;
    }
    if (g->n_recent == g->cap_recent) { g->cap_recent = g->cap_recent ? g->cap_recent * 2 : 256; g->recent = realloc(g->recent, g->cap_recent * sizeof *g->recent); }
    g->recent[g->n_recent++] = id;
    size_t len = 0;
    const char *piece = nn_detok_push(g->dt, id, &len);
    if (piece && len) pend_append(g, piece, len);
    for (int i = 0; i < g->p->n_stop; i++) {
        const char *hit = g->pend_len ? strstr(g->pend, g->p->stop[i]) : NULL;
        if (hit) {
            g->pend_len = (size_t)(hit - g->pend);
            g->pend[g->pend_len] = 0;
            g->stopped = 1;
            flush_text(g, id, 0);
            return 1;
        }
    }
    return flush_text(g, id, pend_hold(g)) ? 1 : 0;
}

int nn_generate(nn_ctx_t *c, const int32_t *prompt, size_t n, const nn_gen_params_t *p, nn_token_cb_t cb, void *user) {
    g_err[0] = 0;
    nn_gen_params_t defaults = { 0, 0, 1.0f, 0, 1.0f, 0, 0, 0, 0, 0, NULL, 0, 0, 0 };
    if (!p) p = &defaults;
    nn_model_t *m = *(nn_model_t **)c;
    gen_t g = { c, m, nn_exec_tok(m), NULL, NULL, p, cb, user, NULL, 0, 0, NULL, 0, 0, 0 };
    if (n > 0) {
        int rc = nn_exec_prefill(c, prompt, n, 0, g_err, sizeof g_err);
        if (rc != NN_OK) return fail(rc, g_err);
    }
    const int penalized = p->rep_penalty != 1.0f || p->freq_penalty != 0 || p->presence_penalty != 0;
    const int cpu_path = p->temp > 0 || penalized || nn_exec_cpu_argmax(m);
    nn_sampler_params_t sp = {
        .temp = p->temp, .top_k = p->top_k, .top_p = p->top_p, .min_p = p->min_p,
        .rep_penalty = p->rep_penalty, .freq_penalty = p->freq_penalty,
        .presence_penalty = p->presence_penalty, .penalty_last_n = p->penalty_last_n,
        .seed = p->seed,
    };
    g.smp = nn_sampler_new(&sp, nn_exec_arch(m)->vocab);
    g.dt = nn_detok_new(g.tok);
    nn_detok_set_render_special(g.dt, p->render_special);
    pend_append(&g, "", 0);
    int rc = nn_exec_generate(c, p->max_tokens, cpu_path ? gen_sample_cb : NULL, gen_emit, &g, g_err, sizeof g_err);
    if (!g.stopped) {
        size_t len = 0;
        const char *tail = nn_detok_flush(g.dt, &len);
        if (tail && len) pend_append(&g, tail, len);
        flush_text(&g, -1, 0);
    }
    nn_detok_free(g.dt);
    nn_sampler_free(g.smp);
    free(g.recent);
    free(g.pend);
    if (rc == NN_E_CTX) return NN_E_CTX;
    return rc == NN_OK ? NN_OK : fail(rc, g_err);
}
