#ifndef NN_CLI_H
#define NN_CLI_H

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "model.h"
#include "nomnom/nomnom.h"

typedef struct {
    const char *model, *prompt, *system, *effort;
    int chat, stats;
    nn_open_opts_t open;
    nn_gen_params_t gen;
    const char *stops[8];
} cli_t;

/* What a chat turn's prompt starts from in the live context. */
typedef enum {
    CHAT_START_RESET, /* prefill the whole prompt after a reset */
    CHAT_START_HELD,  /* the live context already holds a prefix */
    CHAT_START_SNAP,  /* copy the snapshot context, which holds a prefix */
} chat_start_t;

typedef struct {
    chat_start_t kind;
    size_t reused; /* prompt tokens the chosen start already holds */
} chat_start_choice_t;

/* Picks where a chat turn's prompt starts: of the live context's tokens and the snapshot context's,
 * the one that is a prefix of the prompt and holds more of it (the live one on a tie, which needs no
 * copy), else a reset. Either may hold the whole prompt: both keep the logits after their last token. */
static inline chat_start_choice_t chat_start_choice(
    const int32_t *held, size_t n_held, const int32_t *snap, size_t n_snap, const int32_t *ids, size_t n_ids) {
    const int live = held && n_held <= n_ids && (n_held == 0 || memcmp(held, ids, n_held * sizeof *held) == 0);
    const int copy = snap && n_snap && n_snap <= n_ids && memcmp(snap, ids, n_snap * sizeof *snap) == 0;
    if (copy && (!live || n_snap > n_held)) return (chat_start_choice_t){CHAT_START_SNAP, n_snap};
    if (live) return (chat_start_choice_t){CHAT_START_HELD, n_held};
    return (chat_start_choice_t){CHAT_START_RESET, 0};
}

/* Tells a chat reply's reasoning from its answer by the special tokens that
 * open each part (nn_chat_render). */
typedef struct {
    int32_t think, text;
    int thinking;
} reply_parts_t;

/* Prints generated text; in chat mode only the answer, with the reasoning
 * dimmed on a terminal and dropped otherwise, and collects the answer. */
typedef struct {
    FILE *out;
    int chat, tty;
    reply_parts_t parts;
    char *answer;
    size_t len, cap;
    double first; /* now_s() at the first generated token, 0 before it */
} printer_t;

double now_s(void);
double rss_mb(void);
/* Parse all of s as a value in [lo, hi] into *out. 0, or -1 after printing an
 * error that names opt. */
int cli_i32(const char *opt, const char *s, int32_t lo, int32_t hi, int32_t *out);
int cli_i64(const char *opt, const char *s, int64_t lo, int64_t hi, int64_t *out);
int cli_f32(const char *opt, const char *s, float lo, float hi, float *out);
int cli_u64(const char *opt, const char *s, uint64_t *out);
/* Parses NN_PRECISION_OFFICIAL ("official") or NN_PRECISION_COMPACT ("compact") into *out. 0, or -1
 * after printing an error. */
int cli_precision(const char *s, int *out);
/* The whole file, malloc'd with one spare byte past its *len bytes; NULL when it cannot be read. */
char *cli_read_file(const char *path, size_t *len);
/* Errors for an argument a command does not accept. */
void cli_bad_arg(const char *a);
/* Parses the options shared by run and chat into o; max_tokens is the default
 * for -n. Returns 0, or -1 after printing what is wrong. */
int parse_common(cli_t *o, int argc, char **argv, int32_t max_tokens);
void print_stats(const nn_stats_t *st);
void reply_parts_init(reply_parts_t *r, nn_model_t *m);
/* call after the text passed with id has been used */
void reply_parts_step(reply_parts_t *r, int32_t id);
void printer_init(printer_t *p, nn_model_t *m, int chat);
int print_token(void *user, int32_t id, const char *text, size_t len); /* nn_token_cb_t over a printer_t */

int cmd_run(int argc, char **argv);
int cmd_chat(int argc, char **argv);
int cmd_bench(int argc, char **argv);
int cmd_ppl(int argc, char **argv);
int cmd_serve(int argc, char **argv);
int cmd_pull(int argc, char **argv);
int cmd_list(int argc, char **argv);

/* Resolves a model spec to a checkpoint directory, printing the resolver's error on failure. */
int cli_resolve_model(const char *spec, char *out, size_t outsz);
/* nn_model_open plus the memory plan that run, chat and ppl print at open. */
int cli_open_model(const char *path, const nn_open_opts_t *opts, nn_model_t **out);

#endif
