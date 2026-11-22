#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "cli.h"

typedef struct { char *role; char *content; } turn_t;

int cmd_chat(int argc, char **argv) {
    cli_t o;
    if (parse_common(&o, argc, argv) != 0) {
        fprintf(stderr, "usage: nomnom chat <file.nnq> [--system <text>] [--message <text>] [-n N] [--temp T] ...\n");
        return 2;
    }
    if (o.n_gen == 16) o.n_gen = 512;
    o.gen.max_tokens = o.n_gen;
    nn_model_t *m = NULL;
    if (nn_model_open(o.artifact, &o.open, &m) != NN_OK) { fprintf(stderr, "model load failed: %s\n", nn_last_error()); return 1; }
    nn_ctx_t *c = nn_ctx_new(m, 0);
    if (!c) { fprintf(stderr, "context: %s\n", nn_last_error()); return 1; }

    turn_t turns[256];
    size_t n_turns = 0;
    if (o.system) { turns[n_turns].role = strdup("system"); turns[n_turns].content = strdup(o.system); n_turns++; }
    int32_t *cached = NULL; size_t n_cached = 0;
    const int interactive = !o.message && isatty(0);
    char line[16384];
    for (;;) {
        char *user_text = NULL;
        if (o.message) { user_text = strdup(o.message); }
        else {
            if (interactive) { fputs("> ", stdout); fflush(stdout); }
            if (!fgets(line, sizeof line, stdin)) break;
            size_t l = strlen(line);
            while (l && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = 0;
            if (!l) continue;
            if (strcmp(line, "/quit") == 0 || strcmp(line, "/exit") == 0) break;
            user_text = strdup(line);
        }
        if (n_turns + 2 > 256) { fprintf(stderr, "too many turns\n"); break; }
        turns[n_turns].role = strdup("user"); turns[n_turns].content = user_text; n_turns++;

        nn_chat_msg_t msgs[256];
        for (size_t i = 0; i < n_turns; i++) { msgs[i].role = turns[i].role; msgs[i].content = turns[i].content; }
        char *rendered = nn_chat_render(m, msgs, n_turns, 1);
        if (!rendered) { fprintf(stderr, "chat template: %s\n", nn_last_error()); return 1; }
        int32_t *ids = NULL; size_t n_ids = 0;
        if (nn_tokenize(m, rendered, strlen(rendered), 1, &ids, &n_ids) != NN_OK) { fprintf(stderr, "tokenize: %s\n", nn_last_error()); return 1; }
        free(rendered);

        size_t common = 0;
        while (common < n_cached && common < n_ids && common + 1 < n_ids && cached[common] == ids[common]) common++;
        if (common < (size_t)nn_ctx_pos(c)) nn_ctx_trim(c, nn_ctx_pos(c) - (int64_t)common);
        else common = (size_t)nn_ctx_pos(c);

        stream_t s = { stdout, {0}, 0, NULL, 0, 0, 0 };
        int rc = nn_generate(c, ids + common, n_ids - common, &o.gen, on_token, &s);
        fputc('\n', stdout); fflush(stdout);
        if (rc != NN_OK && rc != NN_E_CTX) { fprintf(stderr, "generate failed: %s\n", nn_last_error()); return 1; }
        if (o.stats) print_stats(nn_stats(c));

        const size_t n_all = n_ids + (size_t)s.n_ids;
        cached = realloc(cached, n_all * sizeof *cached);
        memcpy(cached, ids, n_ids * sizeof *ids);
        memcpy(cached + n_ids, s.ids, (size_t)s.n_ids * sizeof *ids);
        n_cached = (size_t)nn_ctx_pos(c) < n_all ? (size_t)nn_ctx_pos(c) : n_all;
        free(ids);

        turns[n_turns].role = strdup("assistant"); turns[n_turns].content = s.text ? s.text : strdup(""); n_turns++;
        if (o.message) break;
    }
    for (size_t i = 0; i < n_turns; i++) { free(turns[i].role); free(turns[i].content); }
    free(cached);
    nn_ctx_free(c);
    nn_model_close(m);
    return 0;
}
