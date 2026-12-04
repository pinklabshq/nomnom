/* nomnom - Metal inference engine for Apple Silicon.
 *
 * Unless noted otherwise, functions return NN_OK or a negative NN_E_* code and
 * set a thread-local message readable through nn_last_error(). A model and its
 * contexts must be used from one thread at a time. */
#ifndef NOMNOM_H
#define NOMNOM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NOMNOM_VERSION "0.3.0"

#define NN_BATCH_MAX 16 /* contexts one nn_step_batch call runs */

enum {
    NN_OK = 0,
    NN_E_IO = -1,          /* file, mmap or out of memory */
    NN_E_FORMAT = -2,      /* checkpoint or config problem */
    NN_E_GPU = -3,         /* Metal failure */
    NN_E_CTX = -4,         /* context window exhausted */
    NN_E_ARG = -5,         /* bad argument */
    NN_E_UNSUPPORTED = -6, /* family / feature not supported */
    NN_E_TOK = -7          /* tokenizer */
};

typedef struct nn_model nn_model_t;
typedef struct nn_ctx nn_ctx_t;
typedef struct nn_snap nn_snap_t;

/* How much of the checkpoint the engine keeps as it stores it. Official uses the checkpoint's own
 * encodings; compact quantizes the dense GEMV weights, the embedding, the unembedding and the MXFP8
 * expert layers to NVFP4 on the CPU while the model opens. */
enum { NN_PRECISION_OFFICIAL = 0, NN_PRECISION_COMPACT = 1 };

typedef struct {
    int64_t ctx;        /* positions of each of the model's contexts; 0 = 4096, at most 32768 */
    int chunk;          /* prompt tokens per batched GPU pass, 1..the model's chunk max (512, or 2048 when
                           expert layers stream); 0 = that max. 1 runs prompts token by token
                           through the decode graph (bit-identical to decode steps; batched passes match them
                           up to f32 summation order) */
    const char *memory; /* NULL or "auto": Full when it fits, otherwise the largest expert cache memory
                           leaves. "full" keeps every expert resident, "balanced" about 65% and "lite"
                           about 45%; a decimal number names cache GB, 4 or more. */
    int precision;      /* NN_PRECISION_OFFICIAL (0) or NN_PRECISION_COMPACT */
} nn_open_opts_t;

/* A zero-initialized struct is valid: greedy decoding with every limit and
 * penalty off. Each field's 0 means off; rep_penalty and top_p also read 1 as
 * off. nn_generate rejects values outside the ranges below with NN_E_ARG. */
typedef struct {
    float temp;              /* >= 0; 0 = greedy (argmax) */
    int32_t top_k;           /* >= 0; 0 = off */
    float top_p;             /* [0, 1]; 0 or 1 = off */
    float min_p;             /* [0, 1]; 0 = off */
    float rep_penalty;       /* >= 0; 0 or 1 = off */
    float freq_penalty;      /* logit -= freq_penalty * count in the window */
    float presence_penalty;  /* logit -= presence_penalty if present in the window */
    int32_t penalty_last_n;  /* >= 0; window over the most recent generated tokens; 0 = no penalty applies */
    uint64_t seed;           /* same seed + same inputs = same tokens */
    int32_t max_tokens;      /* >= 0; 0 = until EOS or context end */
    const char *const *stop; /* stop strings, may be NULL; empty strings are ignored */
    int n_stop;
    int ignore_eos;     /* keep generating past EOS */
    int render_special; /* emit special tokens' text */
} nn_gen_params_t;

/* Counters and times accumulate over the context's lifetime; nn_ctx_reset does
 * not clear them. Times are wall-clock milliseconds. */
typedef struct {
    int64_t prompt_tokens;          /* tokens run by nn_prefill */
    int64_t gen_tokens;             /* tokens run by nn_decode_step and nn_step_batch; nn_generate runs all it samples
                                       but the last */
    double load_ms;                 /* nn_model_open */
    double prefill_ms;              /* time inside nn_prefill */
    double decode_ms;               /* time inside nn_decode_step and nn_step_batch, plus for each nn_generate the time
                                       from its first decode step to its return, callbacks and detokenization included */
    double ttft_ms;                 /* last nn_generate call: start to first token */
    int64_t weights_bytes;          /* weight bytes wrapped into GPU buffers */
    int64_t kv_reserved_bytes;      /* GPU memory the context holds for its KV caches and conv states */
    int64_t pos;                    /* same as nn_ctx_pos */
    int64_t spec_steps;             /* speculative verify steps run */
    int64_t spec_drafted;           /* draft tokens those steps verified */
    int64_t spec_accepted;          /* leading draft tokens the model picked */
    int64_t spec_plain;             /* plain decode steps taken instead */
    const char *xcache_tier;        /* memory tier the model opened with; a static string */
    int64_t xcache_bytes;           /* expert-pool bytes; 0 in Full mode or with every expert layer resident */
    int64_t xcache_resident_layers; /* cache-mode expert layers held outside the pool; 0 in Full mode */
    double xcache_share;            /* share of expert bytes the pool holds, 0..1; 0 in Full mode */
    int64_t xcache_hits;            /* unique requested experts already in the pool */
    int64_t xcache_misses;          /* unique requested experts read from the checkpoint */
    int64_t xcache_read_bytes;      /* expert bytes read from the checkpoint */
    double xcache_read_ms;          /* wall time reading expert bytes */
    double xcache_hop_ms;           /* wall time in expert-cache service thread work */
    const char *precision;          /* "official" or "compact"; a static string */
} nn_stats_t;

typedef struct {
    const char *role;
    const char *content;
} nn_chat_msg_t;

/* Called once per sampled token, EOS included, with the text that became
 * final; len is 0 while bytes are withheld (an incomplete UTF-8 sequence or a
 * possible stop string prefix). text is valid only during the call. Text never
 * belongs to a special token that is not rendered: the text passed with one
 * precedes it. When nn_generate returns NN_OK, or NN_E_CTX after its prompt
 * ran, one last call with id -1 passes whatever is still withheld (len may be
 * 0); other errors skip it. Return nonzero to stop generation. */
typedef int (*nn_token_cb_t)(void *user, int32_t id, const char *text, size_t len);

/* opts may be NULL for defaults; path is a checkpoint directory. Its shards stay mapped until
 * nn_model_close. */
int nn_model_open(const char *path, const nn_open_opts_t *opts, nn_model_t **out);
void nn_model_close(nn_model_t *m);
const char *nn_model_family(const nn_model_t *m);    /* a static string; NULL for a NULL model */
const char *nn_model_memory(const nn_model_t *m);    /* startup memory-plan description, owned by the model */
const char *nn_model_precision(const nn_model_t *m); /* "official" or "compact"; NULL for a NULL model */
int nn_model_chunk(const nn_model_t *m);             /* max prompt tokens per prefill chunk; 0 for NULL */
int64_t nn_model_vocab(const nn_model_t *m);         /* logits per row: the unpadded vocabulary */
int nn_model_eos(const nn_model_t *m, int32_t id);   /* nonzero if id ends generation */

/* NULL on error. A model holds as many live contexts as fit in the GPU's
 * working set: the first always fits (nn_model_open checked it); each further
 * one needs room beside the weights and the other contexts for itself, a full
 * chunk's prefill scratch and the scratch of nn_step_batch, which the contexts
 * share. When it does not fit, nn_last_error says how many do. Free the
 * contexts before closing the model. */
nn_ctx_t *nn_ctx_new(nn_model_t *m);
void nn_ctx_free(nn_ctx_t *c);
int64_t nn_ctx_pos(const nn_ctx_t *c); /* tokens held in the KV cache */
/* Drops every position. A context cannot drop only some: inkling-2-mini's
 * short-conv states hold just the latest inputs and cannot be rewound. */
void nn_ctx_reset(nn_ctx_t *c);
/* Makes dst, a context of the same model, hold what src holds: its KV caches,
 * conv states and position, copied on the GPU, so dst can continue from src's
 * tokens without running them again (a prompt-prefix cache). dst also takes
 * src's latest logits, so nn_logits(dst) and nn_generate(dst, NULL, 0, ...)
 * continue as src would; nn_logits_row of a prefill's earlier rows stays with
 * src. NN_E_ARG for NULL, equal or foreign contexts; NN_E_GPU when src needs a
 * reset or the copy fails, which leaves dst to be reset. */
int nn_ctx_copy(nn_ctx_t *dst, nn_ctx_t *src);
/* The ids of the positions the context holds, in order, after waiting for any
 * step in flight; *n gets their count. NULL with nn_last_error set when the
 * context failed or its history is incomplete. The pointer stays valid until
 * the next call that changes the context. */
const int32_t *nn_ctx_tokens(nn_ctx_t *c, size_t *n);
/* Saves the context's whole state to path atomically: the KV rows in use, conv states,
 * logits, position and the ids of the tokens run. nn_ctx_load reads it back into a context
 * of the same model and context size, validates the model file and state
 * sizes, and restores the logits; a mismatch is NN_E_FORMAT, except a context
 * size mismatch, which is NN_E_ARG. nn_ctx_load_prefix additionally requires the
 * stored ids to be ids[0..n). A load that fails before overwriting leaves the context
 * exactly as it was (position, logits and state); a failure after overwriting starts
 * resets it to position 0. IO errors are NN_E_IO and GPU errors NN_E_GPU. */
int nn_ctx_save(nn_ctx_t *c, const char *path);
int nn_ctx_load(nn_ctx_t *c, const char *path);
int nn_ctx_load_prefix(nn_ctx_t *c, const char *path, const int32_t *ids, size_t n);
/* Captures c's state into host memory: the KV rows in use, conv states, logits,
 * position and token ids.
 * One GPU blit; no file IO. NN_E_GPU and NN_E_ARG as nn_ctx_save. */
int nn_ctx_snapshot(nn_ctx_t *c, nn_snap_t **out);
/* Writes s to path atomically (temporary file, fsync, rename, fsync of the directory).
 * Touches no GPU state and no context, so it may run on another thread while the model's
 * contexts run; errors are reported through that thread's nn_last_error. NN_E_IO. */
int nn_snap_write(const nn_snap_t *s, const char *path);
uint64_t nn_snap_bytes(const nn_snap_t *s); /* file size the snapshot writes */
void nn_snap_free(nn_snap_t *s);

/* Text functions need the model file's tokenizer region and return
 * NN_E_UNSUPPORTED (NULL for nn_chat_render) without one. ids/text are
 * malloc'd; the caller frees. Special tokens written in the text (e.g.
 * "<|end_message|>") encode as themselves; nothing is added (inkling-2-mini
 * has no BOS). Invalid UTF-8 is NN_E_TOK. nn_detokenize writes special tokens
 * as their text. */
int nn_tokenize(nn_model_t *m, const char *text, size_t len, int32_t **ids, size_t *n);
int nn_detokenize(nn_model_t *m, const int32_t *ids, size_t n, char **text, size_t *len);
/* Renders a conversation with the model's chat template. Roles: system, user,
 * assistant, tool. reasoning_effort is a level name (none, minimal, low,
 * medium, high, xhigh, max) or a number in [0, 0.99]; NULL is the template's
 * default (high, 0.9). inkling-2-mini's template has no generation prompt: the
 * model opens its reply with <|message_model|> itself, then usually a
 * <|content_thinking|> part (its reasoning) and a <|content_text|> part (the
 * answer), and ends with EOS. Returns a malloc'd
 * string, or NULL on error. */
char *nn_chat_render(nn_model_t *m, const nn_chat_msg_t *msgs, size_t n, const char *reasoning_effort);

/* Runs ids at the next positions. all_rows 0 keeps the logits of the last row
 * only, 1 keeps every row's (read with nn_logits_row). NN_E_CTX when the
 * context cannot hold n more tokens and NN_E_ARG for an id the model cannot
 * embed; nothing runs in either case. NN_E_GPU leaves the context to be reset. */
int nn_prefill(nn_ctx_t *c, const int32_t *ids, size_t n, int all_rows);
/* Runs id at the next position and computes its logits. Errors as nn_prefill. */
int nn_decode_step(nn_ctx_t *c, int32_t id);
/* One decode step for n contexts of m at once (1 <= n <= NN_BATCH_MAX, no
 * context twice): ids[i] runs at the next position of ctxs[i], and the model's
 * weights are read once for all of them. Each context's logits are then its
 * nn_logits, equal to those of nn_decode_step up to f32 summation order (bit
 * for bit when n is 1). With next, next[i] is the argmax of ctxs[i]'s logits,
 * picked on the GPU (ties to the smallest index), so greedy rows need not read
 * their logits; next may be NULL. NN_E_ARG for a bad argument, a context of
 * another model or an id the model cannot embed, NN_E_CTX when a context is
 * full, NN_E_UNSUPPORTED for n > 1 on a model the batched kernels cannot run;
 * nothing runs in these cases. NN_E_GPU leaves every context
 * of the step to be reset. */
int nn_step_batch(nn_model_t *m, nn_ctx_t *const *ctxs, const int32_t *ids, int n, int32_t *next);
/* Greedy steps in flight for one context: submit queues tok as the next step's input (-1 uses the
 * previous step's GPU pick), wait returns the oldest queued step's pick, cancel rolls the newest
 * queued step back. Up to two steps may be in flight. */
int nn_step_submit(nn_ctx_t *c, int32_t tok);
int nn_step_wait(nn_ctx_t *c, int32_t *next);
int nn_step_cancel(nn_ctx_t *c);
/* nn_model_vocab floats owned by the context, valid until its next prefill,
 * decode step, batched step, generate or reset: the logits of the last token
 * run; NULL when there are none. */
const float *nn_logits(nn_ctx_t *c);
/* Row `row` of the last nn_prefill call: any row in [0, n) after all_rows 1,
 * only n - 1 after all_rows 0. NULL for other rows and after a decode step. */
const float *nn_logits_row(nn_ctx_t *c, size_t row);
/* Ties resolve to the smallest index; -1 when vocab <= 0. */
int32_t nn_argmax(const float *logits, int64_t vocab);

/* Prefills prompt (n may be 0 to continue from the logits of the last
 * prefill or decode step), then samples until EOS, a stop string, max_tokens,
 * the context end, or the callback asks to stop. The token that ends
 * generation is not run, so afterwards the context holds the prompt and every
 * generated token but the last, and nn_logits still give the distribution that
 * last token was drawn from. Output text stops just before a matched stop
 * string; stop strings never match across a special token that is not
 * rendered. p may be NULL for greedy defaults; cb may be NULL. Returns NN_OK
 * when generation ends normally; NN_E_CTX when the context fills (the prompt
 * did not fit, or tokens were generated up to the last position); NN_E_ARG for
 * parameters outside their ranges; otherwise the errors of nn_prefill and
 * nn_decode_step, or NN_E_IO when out of memory. */
int nn_generate(nn_ctx_t *c, const int32_t *prompt, size_t n, const nn_gen_params_t *p, nn_token_cb_t cb, void *user);

const nn_stats_t *nn_stats(nn_ctx_t *c); /* owned by the context */
const char *nn_last_error(void);         /* this thread's last error; never NULL */

#ifdef __cplusplus
}
#endif
#endif /* NOMNOM_H */
