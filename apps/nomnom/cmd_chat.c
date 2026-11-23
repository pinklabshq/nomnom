#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "cli.h"

typedef struct {
    nn_chat_msg_t *msgs;
    size_t n, cap;
} history_t;

static int push(history_t *h, const char *role, const char *content) {
    if (h->n == h->cap) {
        const size_t cap = h->cap ? h->cap * 2 : 16;
        nn_chat_msg_t *m = realloc(h->msgs, cap * sizeof *m);
        if (!m) return -1;
        h->msgs = m;
        h->cap = cap;
    }
    char *s = strdup(content);
    if (!s) return -1;
    h->msgs[h->n++] = (nn_chat_msg_t){role, s};
    return 0;
}

static void pop(history_t *h) { free((char *)h->msgs[--h->n].content); }

/* One reply per user turn. Contexts cannot drop positions (nn_ctx_trim), so
 * every turn resets the context and prefills the whole conversation again: the
 * prefill cost grows with the history. */
static int turn(nn_model_t *m, nn_ctx_t *c, history_t *h, const cli_t *o) {
    char *text = nn_chat_render(m, h->msgs, h->n, o->effort);
    if (!text) {
        fprintf(stderr, "chat template: %s\n", nn_last_error());
        return -1;
    }
    int32_t *ids = NULL;
    size_t n_ids = 0;
    int rc = nn_tokenize(m, text, strlen(text), 1, &ids, &n_ids);
    free(text);
    if (rc != NN_OK) {
        fprintf(stderr, "tokenize: %s\n", nn_last_error());
        return -1;
    }
    nn_ctx_reset(c);
    printer_t pr;
    printer_init(&pr, m, 1);
    rc = nn_generate(c, ids, n_ids, &o->gen, print_token, &pr);
    free(ids);
    fputc('\n', stdout);
    fflush(stdout);
    if (rc == NN_E_CTX && nn_ctx_pos(c) == 0) {
        fprintf(stderr, "the conversation (%zu tokens) no longer fits the context; start a new chat\n", n_ids);
        pop(h);
    } else if (rc != NN_OK && rc != NN_E_CTX) {
        fprintf(stderr, "generate failed: %s\n", nn_last_error());
        free(pr.answer);
        return -1;
    } else if (push(h, "assistant", pr.answer ? pr.answer : "") != 0) {
        fprintf(stderr, "out of memory\n");
        free(pr.answer);
        return -1;
    }
    free(pr.answer);
    if (o->stats) print_stats(nn_stats(c));
    return 0;
}

int cmd_chat(int argc, char **argv) {
    cli_t o;
    int bad = parse_common(&o, argc, argv, 0) != 0;
    if (!bad && (o.prompt || o.chat)) {
        fprintf(stderr, "chat reads user turns from standard input and takes neither --prompt nor --chat\n");
        bad = 1;
    }
    if (bad) {
        fprintf(stderr, "usage: nomnom chat <model.nnq> [--system <text>] [--effort <level>] [-n N (0 = until EOS)]\n"
                        "                   [--temp T] [--top-k K] [--top-p P] [--min-p M] [--seed S]\n"
                        "                   [--stop <text>]... [--ctx C] [--stats]\n"
                        "Reads one user turn per line; /quit or end of input leaves.\n");
        return 2;
    }
    nn_model_t *m = NULL;
    if (nn_model_open(o.model, &o.open, &m) != NN_OK) {
        fprintf(stderr, "model load failed: %s\n", nn_last_error());
        return 1;
    }
    nn_ctx_t *c = nn_ctx_new(m, 0);
    if (!c) {
        fprintf(stderr, "context: %s\n", nn_last_error());
        nn_model_close(m);
        return 1;
    }
    history_t h = {0};
    int ret = 0;
    if (o.system && push(&h, "system", o.system) != 0) ret = 1;
    const int tty = isatty(0);
    char *line = NULL;
    size_t line_cap = 0;
    while (ret == 0) {
        if (tty) {
            fputs("> ", stdout);
            fflush(stdout);
        }
        ssize_t len = getline(&line, &line_cap, stdin);
        if (len < 0) break;
        while (len && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
        if (!len) continue;
        if (!strcmp(line, "/quit") || !strcmp(line, "/exit")) break;
        if (push(&h, "user", line) != 0 || turn(m, c, &h, &o) != 0) ret = 1;
    }
    free(line);
    while (h.n) pop(&h);
    free(h.msgs);
    nn_ctx_free(c);
    nn_model_close(m);
    return ret;
}
