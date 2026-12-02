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

/* One reply per user turn. The rendered prompt is the whole conversation, but
 * only its tail is prefilled when the live context's tokens are a prefix of
 * it, or when the snapshot taken after the previous turn's prompt is; only a
 * context that matches neither is reset and prefilled whole. The snapshot is
 * refreshed with this turn's prompt before generation, since the template can
 * render the previous answer without the reasoning the model generated. */
static int turn(nn_model_t *m, nn_ctx_t *c, nn_ctx_t **snap_p, history_t *h, const cli_t *o) {
    char *text = nn_chat_render(m, h->msgs, h->n, o->effort);
    if (!text) {
        fprintf(stderr, "chat template: %s\n", nn_last_error());
        return -1;
    }
    int32_t *ids = NULL;
    size_t n_ids = 0;
    int rc = nn_tokenize(m, text, strlen(text), &ids, &n_ids);
    free(text);
    if (rc != NN_OK) {
        fprintf(stderr, "tokenize: %s\n", nn_last_error());
        return -1;
    }
    const double t0 = now_s();
    double first = 0;
    size_t n_held = 0, n_snap = 0;
    const int32_t *held = nn_ctx_tokens(c, &n_held);
    nn_ctx_t *snap = *snap_p;
    const int32_t *snap_ids = snap ? nn_ctx_tokens(snap, &n_snap) : NULL;
    const chat_start_choice_t start = chat_start_choice(held, n_held, snap_ids, n_snap, ids, n_ids);
    size_t reused = start.reused;
    if (start.kind == CHAT_START_SNAP) {
        if (nn_ctx_copy(c, snap) != NN_OK) {
            if (o->stats)
                fprintf(stderr, "chat: snapshot copy failed, prefilling the whole prompt: %s\n", nn_last_error());
            nn_ctx_reset(c);
            reused = 0;
            nn_ctx_free(snap);
            *snap_p = NULL;
        }
    } else if (start.kind == CHAT_START_RESET) {
        nn_ctx_reset(c);
    }
    rc = n_ids > reused ? nn_prefill(c, ids + reused, n_ids - reused, 0) : NN_OK;
    if (rc == NN_E_CTX) {
        fprintf(stderr, "the conversation (%zu tokens) no longer fits the context; start a new chat\n", n_ids);
        pop(h);
    } else if (rc != NN_OK) {
        fprintf(stderr, "prefill failed: %s\n", nn_last_error());
        free(ids);
        return -1;
    } else {
        const int snap_holds = start.kind == CHAT_START_SNAP && reused == n_ids;
        if (*snap_p && !snap_holds && nn_ctx_copy(*snap_p, c) != NN_OK) {
            if (o->stats) fprintf(stderr, "chat: prompt snapshot refresh failed, dropping it: %s\n", nn_last_error());
            nn_ctx_free(*snap_p);
            *snap_p = NULL;
        }
        printer_t pr;
        printer_init(&pr, m, 1);
        rc = nn_generate(c, NULL, 0, &o->gen, print_token, &pr);
        first = pr.first;
        fputc('\n', stdout);
        fflush(stdout);
        if (rc != NN_OK && rc != NN_E_CTX) {
            fprintf(stderr, "generate failed: %s\n", nn_last_error());
            free(pr.answer);
            free(ids);
            return -1;
        }
        if (push(h, "assistant", pr.answer ? pr.answer : "") != 0) {
            fprintf(stderr, "out of memory\n");
            free(pr.answer);
            free(ids);
            return -1;
        }
        free(pr.answer);
    }
    free(ids);
    if (o->stats) {
        fprintf(stderr, "chat: reused %zu of %zu prompt tokens, first token after %.1f ms\n", reused, n_ids,
                first > 0 ? (first - t0) * 1e3 : 0.0);
        print_stats(nn_stats(c));
    }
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
        fprintf(stderr, "usage: nomnom chat (--model <model> | <checkpoint-dir>) [--system <text>] [--effort <level>]\n"
                        "                   [-n N (0 = until EOS)] [--temp T] [--top-k K] [--top-p P] [--min-p M]\n"
                        "                   [--seed S] [--stop <text>]... [--ctx C] [--memory M] [--precision P] [--stats]\n"
                        "model: inkling-2-mini, an org/repo id, or a checkpoint directory.\n"
                        "memory: auto (default), full, balanced, lite, or cache GB.\n"
                        "precision: official (default) or compact (NVFP4 at load).\n"
                        "Reads one user turn per line; /quit or end of input leaves.\n");
        return 2;
    }
    char model_path[NN_MODEL_PATH_MAX];
    if (cli_resolve_model(o.model, model_path, sizeof model_path) != 0) return 1;
    o.model = model_path;
    nn_model_t *m = NULL;
    if (cli_open_model(o.model, &o.open, &m) != NN_OK) {
        fprintf(stderr, "model load failed: %s\n", nn_last_error());
        return 1;
    }
    nn_ctx_t *c = nn_ctx_new(m);
    if (!c) {
        fprintf(stderr, "context: %s\n", nn_last_error());
        nn_model_close(m);
        return 1;
    }
    nn_ctx_t *snap = nn_ctx_new(m);
    if (!snap && o.stats)
        fprintf(stderr, "chat: no context for a prompt snapshot, so a turn starts from the live context only: %s\n",
                nn_last_error());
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
        if (push(&h, "user", line) != 0 || turn(m, c, &snap, &h, &o) != 0) ret = 1;
    }
    free(line);
    while (h.n) pop(&h);
    free(h.msgs);
    nn_ctx_free(snap);
    nn_ctx_free(c);
    nn_model_close(m);
    return ret;
}
