#ifndef NN_CLI_H
#define NN_CLI_H

#include <stdint.h>
#include <stdio.h>

#include "nomnom/nomnom.h"

typedef struct {
    const char *artifact, *prompt, *prompt_file, *ids_file, *message, *system;
    int n_gen, show_ids, stats, json, chat;
    nn_open_opts_t open;
    nn_gen_params_t gen;
    const char *stops[8];
} cli_t;

typedef struct {
    FILE *out;
    int32_t ids[8192];
    int n_ids;
    char *text; size_t text_len, text_cap;
    int quiet;
} stream_t;

double now_s(void);
double rss_mb(void);
int parse_common(cli_t *o, int argc, char **argv);
void print_stats(const nn_stats_t *st);
int on_token(void *user, int32_t id, const char *text, size_t len);

int cmd_verify(int argc, char **argv);
int cmd_run(int argc, char **argv);
int cmd_chat(int argc, char **argv);
int cmd_bench(int argc, char **argv);
int cmd_serve(int argc, char **argv);

#endif
