#include "nomnom/nomnom.h"

#include <stdio.h>

static __thread char g_err[1024];

const char *nn_last_error(void) { return g_err; }

static int unsupported(void) {
    snprintf(g_err, sizeof g_err, "no supported model architecture in this build");
    return NN_E_UNSUPPORTED;
}

int nn_model_open(const char *path, const nn_open_opts_t *opts, nn_model_t **out) {
    (void)path; (void)opts;
    if (out) *out = NULL;
    return unsupported();
}

void nn_model_close(nn_model_t *m) { (void)m; }
const char *nn_model_family(const nn_model_t *m) { (void)m; return NULL; }
int64_t nn_model_vocab(const nn_model_t *m) { (void)m; return 0; }
int nn_model_eos(const nn_model_t *m, int32_t id) { (void)m; (void)id; return 0; }

nn_ctx_t *nn_ctx_new(nn_model_t *m, int slot) {
    (void)m; (void)slot;
    unsupported();
    return NULL;
}

void nn_ctx_free(nn_ctx_t *c) { (void)c; }
int64_t nn_ctx_pos(const nn_ctx_t *c) { (void)c; return 0; }
int nn_ctx_trim(nn_ctx_t *c, int64_t n) { (void)c; (void)n; return unsupported(); }
void nn_ctx_reset(nn_ctx_t *c) { (void)c; }

int nn_tokenize(nn_model_t *m, const char *text, size_t len, int add_special, int32_t **ids, size_t *n) {
    (void)m; (void)text; (void)len; (void)add_special; (void)ids; (void)n;
    return unsupported();
}

int nn_detokenize(nn_model_t *m, const int32_t *ids, size_t n, char **text, size_t *len) {
    (void)m; (void)ids; (void)n; (void)text; (void)len;
    return unsupported();
}

char *nn_chat_render(nn_model_t *m, const nn_chat_msg_t *msgs, size_t n, int add_generation_prompt) {
    (void)m; (void)msgs; (void)n; (void)add_generation_prompt;
    unsupported();
    return NULL;
}

int nn_prefill(nn_ctx_t *c, const int32_t *ids, size_t n, int want_logits_rows) {
    (void)c; (void)ids; (void)n; (void)want_logits_rows;
    return unsupported();
}

int nn_decode_step(nn_ctx_t *c, int32_t id) { (void)c; (void)id; return unsupported(); }
const float *nn_logits(nn_ctx_t *c) { (void)c; return NULL; }
const float *nn_logits_row(nn_ctx_t *c, size_t row) { (void)c; (void)row; return NULL; }
const nn_stats_t *nn_stats(nn_ctx_t *c) { (void)c; return NULL; }

int nn_generate(nn_ctx_t *c, const int32_t *prompt, size_t n, const nn_gen_params_t *p, nn_token_cb_t cb, void *user) {
    (void)c; (void)prompt; (void)n; (void)p; (void)cb; (void)user;
    return unsupported();
}
