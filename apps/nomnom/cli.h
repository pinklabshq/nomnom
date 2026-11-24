#ifndef NN_CLI_H
#define NN_CLI_H

#include <stdint.h>
#include <stdio.h>

#include "nomnom/nomnom.h"

typedef struct {
    const char *model, *prompt, *system, *effort;
    int chat, stats;
    nn_open_opts_t open;
    nn_gen_params_t gen;
    const char *stops[8];
} cli_t;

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
} printer_t;

double now_s(void);
double rss_mb(void);
/* Parse all of s as a value in [lo, hi] into *out. 0, or -1 after printing an
 * error that names opt. */
int cli_i32(const char *opt, const char *s, int32_t lo, int32_t hi, int32_t *out);
int cli_i64(const char *opt, const char *s, int64_t lo, int64_t hi, int64_t *out);
int cli_f32(const char *opt, const char *s, float lo, float hi, float *out);
int cli_u64(const char *opt, const char *s, uint64_t *out);
/* The whole file, malloc'd with one spare byte past its *len bytes; NULL when it cannot be read. */
char *cli_read_file(const char *path, size_t *len);
/* Prints the model's experimental knobs to stderr when any are set. */
void cli_print_knobs(const nn_model_t *m);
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

int cmd_convert(int argc, char **argv);
int cmd_verify(int argc, char **argv);
int cmd_run(int argc, char **argv);
int cmd_chat(int argc, char **argv);
int cmd_bench(int argc, char **argv);
int cmd_ppl(int argc, char **argv);
int cmd_serve(int argc, char **argv);

#endif
