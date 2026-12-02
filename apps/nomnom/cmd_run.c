#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cli.h"

static void usage(void) {
    fprintf(stderr, "usage: nomnom run (--model <model> | <checkpoint-dir>) --prompt <text>\n"
                    "                  [--chat [--system <text>] [--effort <level>]]\n"
                    "                  [-n N (256; 0 = until EOS)] [--temp T] [--top-k K] [--top-p P] [--min-p M]\n"
                    "                  [--seed S] [--stop <text>]... [--ctx C] [--memory M] [--precision P] [--stats]\n"
                    "model: inkling-2-mini, an org/repo id, or a checkpoint directory.\n"
                    "memory: auto (default), full, balanced, lite, or cache GB.\n"
                    "precision: official (default) keeps the checkpoint's encodings; compact quantizes the dense\n"
                    "weights and the MXFP8 expert layers to NVFP4 at load, which takes seconds.\n"
                    "--chat renders the prompt as one user turn and prints only the answer; on a terminal the\n"
                    "reasoning is shown dimmed.\n");
}

int cmd_run(int argc, char **argv) {
    cli_t o;
    const int rc_args = parse_common(&o, argc, argv, 256);
    if (rc_args == 0 && !o.prompt) fprintf(stderr, "missing --prompt\n");
    if (rc_args != 0 || !o.prompt) {
        usage();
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
    char *rendered = NULL;
    int32_t *ids = NULL;
    size_t n_ids = 0;
    int ret = 1;
    if (!c) {
        fprintf(stderr, "context: %s\n", nn_last_error());
        goto done;
    }
    const char *text = o.prompt;
    if (o.chat) {
        nn_chat_msg_t msgs[2];
        size_t k = 0;
        if (o.system) msgs[k++] = (nn_chat_msg_t){"system", o.system};
        msgs[k++] = (nn_chat_msg_t){"user", o.prompt};
        if (!(text = rendered = nn_chat_render(m, msgs, k, o.effort))) {
            fprintf(stderr, "chat template: %s\n", nn_last_error());
            goto done;
        }
    }
    if (nn_tokenize(m, text, strlen(text), &ids, &n_ids) != NN_OK) {
        fprintf(stderr, "tokenize: %s\n", nn_last_error());
        goto done;
    }
    printer_t pr;
    printer_init(&pr, m, o.chat);
    const int rc = nn_generate(c, ids, n_ids, &o.gen, print_token, &pr);
    fputc('\n', stdout);
    fflush(stdout);
    free(pr.answer);
    if (rc != NN_OK && rc != NN_E_CTX) {
        fprintf(stderr, "generate failed: %s\n", nn_last_error());
        goto done;
    }
    if (rc == NN_E_CTX) fprintf(stderr, "[%s]\n", nn_last_error());
    const nn_stats_t *st = nn_stats(c);
    if (o.stats) print_stats(st);
    else
        fprintf(stderr, "[%zu prompt tokens, prefill %.1f tok/s, ttft %.0f ms, decode %.1f tok/s]\n", n_ids,
                st->prefill_ms > 0 ? st->prompt_tokens / (st->prefill_ms / 1e3) : 0.0, st->ttft_ms,
                st->decode_ms > 0 ? st->gen_tokens / (st->decode_ms / 1e3) : 0.0);
    ret = 0;
done:
    free(ids);
    free(rendered);
    nn_ctx_free(c);
    nn_model_close(m);
    return ret;
}
