/* nomnom - GPU-primary Metal inference engine for Apple Silicon.
 *
 * One mmap'd .nnq v2 artifact, one command buffer per decode token, the
 * CPU's only per-token work is sampling. */
#ifndef NOMNOM_H
#define NOMNOM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NOMNOM_VERSION "2.0.0"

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
    int64_t ctx;        /* positions per slot; 0 = 4096 */
    int n_slots;        /* 0 = 1 */
    int chunk;          /* prefill chunk; 0 = 512 */
    int gpu_serial;     /* serial encoder without barriers (debug) */
    int prefill_serial; /* prefill token by token through the decode path (debug) */
    int cpu_argmax;     /* greedy on the CPU instead of the argmax kernel */
    int verbose;        /* print the banner and memory plan to stderr */
    int prefetch;       /* madvise(MADV_WILLNEED) the weights on open */
} nn_open_opts_t;

typedef struct {
    float temp;             /* 0 = greedy */
    int32_t top_k;          /* 0 = off */
    float top_p;            /* 1 = off */
    float min_p;            /* 0 = off */
    float rep_penalty;      /* 1 = off */
    float freq_penalty;
    float presence_penalty;
    int32_t penalty_last_n;
    uint64_t seed;
    int32_t max_tokens;     /* 0 = until EOS or context end */
    const char *const *stop; /* stop strings, may be NULL */
    int n_stop;
    int ignore_eos;
    int render_special;     /* emit special tokens' text */
} nn_gen_params_t;

typedef struct {
    int64_t prompt_tokens, gen_tokens;
    double load_ms, prefill_ms, decode_ms, ttft_ms;
    double gpu_ms_per_token, gpu_idle_us_per_token;
    int dispatches_per_token, barriers_per_token, cb_per_token;
    int64_t weights_bytes, kv_reserved_bytes, kv_touched_bytes, arena_bytes;
    int64_t pos;
} nn_stats_t;

typedef struct {
    const char *role;
    const char *content;
} nn_chat_msg_t;

/* return nonzero from the callback to stop generation */
typedef int (*nn_token_cb_t)(void *user, int32_t id, const char *text, size_t len);

int  nn_model_open(const char *path, const nn_open_opts_t *opts, nn_model_t **out);
void nn_model_close(nn_model_t *m);
const char *nn_model_family(const nn_model_t *m);
int64_t nn_model_vocab(const nn_model_t *m);
int  nn_model_eos(const nn_model_t *m, int32_t id);

nn_ctx_t *nn_ctx_new(nn_model_t *m, int slot);
void nn_ctx_free(nn_ctx_t *c);
int64_t nn_ctx_pos(const nn_ctx_t *c);
int  nn_ctx_trim(nn_ctx_t *c, int64_t n);
void nn_ctx_reset(nn_ctx_t *c);

/* ids/text are malloc'd; the caller frees */
int  nn_tokenize(nn_model_t *m, const char *text, size_t len, int add_special, int32_t **ids, size_t *n);
int  nn_detokenize(nn_model_t *m, const int32_t *ids, size_t n, char **text, size_t *len);
char *nn_chat_render(nn_model_t *m, const nn_chat_msg_t *msgs, size_t n, int add_generation_prompt);

/* want_logits_rows: 0 = the last row only, -1 = every prompt row */
int  nn_prefill(nn_ctx_t *c, const int32_t *ids, size_t n, int want_logits_rows);
int  nn_decode_step(nn_ctx_t *c, int32_t id);
const float *nn_logits(nn_ctx_t *c);
const float *nn_logits_row(nn_ctx_t *c, size_t row);
int32_t nn_argmax(const float *logits, int64_t vocab);

int  nn_generate(nn_ctx_t *c, const int32_t *prompt, size_t n, const nn_gen_params_t *p,
                 nn_token_cb_t cb, void *user);

const nn_stats_t *nn_stats(nn_ctx_t *c);
const char *nn_last_error(void);

#ifdef __cplusplus
}
#endif
#endif /* NOMNOM_H */
