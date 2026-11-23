/* nomnom - Metal inference engine for Apple Silicon.
 *
 * Unless noted otherwise, functions return NN_OK or a negative NN_E_* code and
 * set a thread-local message readable through nn_last_error(). */
#ifndef NOMNOM_H
#define NOMNOM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NOMNOM_VERSION "0.2.0-dev"

enum {
    NN_OK = 0,
    NN_E_IO = -1,          /* file / mmap */
    NN_E_FORMAT = -2,      /* artifact or header problem */
    NN_E_GPU = -3,         /* Metal failure */
    NN_E_CTX = -4,         /* context window exhausted */
    NN_E_ARG = -5,         /* bad argument */
    NN_E_UNSUPPORTED = -6, /* family / feature not supported */
    NN_E_TOK = -7          /* tokenizer */
};

typedef struct nn_model nn_model_t;
typedef struct nn_ctx nn_ctx_t;

typedef struct {
    int64_t ctx;  /* positions per slot; 0 = 4096, at most 32768 */
    int n_slots;  /* independent contexts sharing the weights; 0 = 1 (the only value supported) */
    int chunk;    /* unused: prompts currently run one token per GPU pass */
} nn_open_opts_t;

typedef struct {
    float temp;             /* 0 = greedy */
    int32_t top_k;          /* 0 = off */
    float top_p;            /* 1 = off */
    float min_p;            /* 0 = off */
    float rep_penalty;      /* 1 = off */
    float freq_penalty;     /* logit -= freq_penalty * count in the window */
    float presence_penalty; /* logit -= presence_penalty if present in the window */
    int32_t penalty_last_n; /* penalty window over the most recent tokens; 0 = off */
    uint64_t seed;          /* same seed + same inputs = same tokens */
    int32_t max_tokens;     /* 0 = until EOS or context end */
    const char *const *stop; /* stop strings, may be NULL */
    int n_stop;
    int ignore_eos;         /* keep generating past EOS */
    int render_special;     /* emit special tokens' text */
} nn_gen_params_t;

/* Counters and times accumulate over the context's lifetime; nn_ctx_reset does
 * not clear them. Times are wall-clock milliseconds. */
typedef struct {
    int64_t prompt_tokens, gen_tokens;
    double load_ms;           /* nn_model_open */
    double prefill_ms, decode_ms;
    double ttft_ms;           /* last nn_generate call: start to first token */
    int64_t weights_bytes;    /* mapped artifact size */
    int64_t kv_reserved_bytes;
    int64_t pos;              /* same as nn_ctx_pos */
} nn_stats_t;

typedef struct {
    const char *role;
    const char *content;
} nn_chat_msg_t;

/* Called once per generated token with the text that became final; len is 0
 * while bytes are withheld (an incomplete UTF-8 sequence or a possible stop
 * string prefix). text is valid only during the call. id is -1 for the final
 * flush. Return nonzero to stop generation. */
typedef int (*nn_token_cb_t)(void *user, int32_t id, const char *text, size_t len);

/* opts may be NULL for defaults. The file stays mapped until nn_model_close. */
int  nn_model_open(const char *path, const nn_open_opts_t *opts, nn_model_t **out);
void nn_model_close(nn_model_t *m);
const char *nn_model_family(const nn_model_t *m); /* owned by the model */
int64_t nn_model_vocab(const nn_model_t *m);
int  nn_model_eos(const nn_model_t *m, int32_t id); /* nonzero if id ends generation */

/* slot in [0, n_slots); NULL on error. Free contexts before closing the model. */
nn_ctx_t *nn_ctx_new(nn_model_t *m, int slot);
void nn_ctx_free(nn_ctx_t *c);
int64_t nn_ctx_pos(const nn_ctx_t *c); /* tokens held in the KV cache */
/* drop the last n positions; inkling-2-mini supports only n == 0 (NN_E_UNSUPPORTED otherwise)
 * because its short-conv states hold just the latest inputs and cannot be rewound */
int  nn_ctx_trim(nn_ctx_t *c, int64_t n);
void nn_ctx_reset(nn_ctx_t *c);            /* drop every position */

/* ids/text are malloc'd; the caller frees. add_special prepends BOS when the
 * model has one. nn_chat_render returns NULL on error. */
int  nn_tokenize(nn_model_t *m, const char *text, size_t len, int add_special, int32_t **ids, size_t *n);
int  nn_detokenize(nn_model_t *m, const int32_t *ids, size_t n, char **text, size_t *len);
char *nn_chat_render(nn_model_t *m, const nn_chat_msg_t *msgs, size_t n, int add_generation_prompt);

/* Appends ids at the current position. want_logits_rows: 0 = the last row
 * only, -1 = every prompt row (read with nn_logits_row). */
int  nn_prefill(nn_ctx_t *c, const int32_t *ids, size_t n, int want_logits_rows);
int  nn_decode_step(nn_ctx_t *c, int32_t id);
/* vocab floats owned by the context, valid until its next prefill/decode;
 * NULL when unavailable. */
const float *nn_logits(nn_ctx_t *c);
const float *nn_logits_row(nn_ctx_t *c, size_t row);
/* ties resolve to the smallest index */
int32_t nn_argmax(const float *logits, int64_t vocab);

/* Prefills prompt (n may be 0 to continue from the current position), then
 * samples until EOS, a stop string, max_tokens, the context end, or the
 * callback asks to stop. p may be NULL for greedy defaults. Returns NN_E_CTX
 * when the context fills. */
int  nn_generate(nn_ctx_t *c, const int32_t *prompt, size_t n, const nn_gen_params_t *p,
                 nn_token_cb_t cb, void *user);

const nn_stats_t *nn_stats(nn_ctx_t *c); /* owned by the context */
const char *nn_last_error(void);         /* this thread's last error; never NULL */

#ifdef __cplusplus
}
#endif
#endif /* NOMNOM_H */
