#include "nomnom/nomnom.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "model/exec.h"

#define NN_CTX_DEFAULT 4096
#define NN_CTX_MAX 32768

static __thread char g_err[1024];

const char *nn_last_error(void) { return g_err; }

static int unsupported(void) {
    snprintf(g_err, sizeof g_err, "no supported model architecture in this build");
    return NN_E_UNSUPPORTED;
}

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
    int n_slots;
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
    if (n_slots != 1) return fail(NN_E_UNSUPPORTED, "only one context slot is supported");
    const double t0 = now_ms();
    nn_model_t *m = calloc(1, sizeof *m);
    if (!m) return fail(NN_E_IO, "out of memory");
    const int rc = nn_exec_model_open(&m->x, path, ctx, n_slots, 0, g_err, sizeof g_err);
    if (rc != NN_OK) {
        free(m);
        return rc;
    }
    m->n_slots = n_slots;
    m->load_ms = now_ms() - t0;
    *out = m;
    return NN_OK;
}

void nn_model_close(nn_model_t *m) {
    if (!m) return;
    nn_exec_model_close(m->x);
    free(m);
}

const char *nn_model_family(const nn_model_t *m) { return m ? "inkling-2-mini" : NULL; }
int64_t nn_model_vocab(const nn_model_t *m) { return m ? nn_exec_model_info(m->x)->vocab : 0; }
int nn_model_eos(const nn_model_t *m, int32_t id) { return m && id == nn_exec_model_info(m->x)->eos; }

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

int nn_tokenize(nn_model_t *m, const char *text, size_t len, int add_special, int32_t **ids, size_t *n) {
    (void)m;
    (void)text;
    (void)len;
    (void)add_special;
    (void)ids;
    (void)n;
    return unsupported();
}

int nn_detokenize(nn_model_t *m, const int32_t *ids, size_t n, char **text, size_t *len) {
    (void)m;
    (void)ids;
    (void)n;
    (void)text;
    (void)len;
    return unsupported();
}

char *nn_chat_render(nn_model_t *m, const nn_chat_msg_t *msgs, size_t n, int add_generation_prompt) {
    (void)m;
    (void)msgs;
    (void)n;
    (void)add_generation_prompt;
    unsupported();
    return NULL;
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
    const int rc = nn_exec_run(c->x, ids, n, want_logits_rows == -1 ? c->rows : NULL, g_err, sizeof g_err);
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

int nn_generate(nn_ctx_t *c, const int32_t *prompt, size_t n, const nn_gen_params_t *p, nn_token_cb_t cb, void *user) {
    (void)c;
    (void)prompt;
    (void)n;
    (void)p;
    (void)cb;
    (void)user;
    return unsupported();
}
