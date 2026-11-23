#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#include "cli.h"

double now_s(void) { return (double)clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) * 1e-9; }

double rss_mb(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (double)ru.ru_maxrss / 1e6;
}

int parse_common(cli_t *o, int argc, char **argv, int32_t max_tokens) {
    memset(o, 0, sizeof *o);
    o->gen.max_tokens = max_tokens;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
#define OPT(name) (strcmp(a, name) == 0 && v && ++i)
        if (OPT("--prompt")) o->prompt = v;
        else if (OPT("--system")) o->system = v;
        else if (OPT("--effort")) o->effort = v;
        else if (OPT("-n") || OPT("--max-tokens")) o->gen.max_tokens = atoi(v);
        else if (OPT("--temp")) o->gen.temp = (float)atof(v);
        else if (OPT("--top-k")) o->gen.top_k = atoi(v);
        else if (OPT("--top-p")) o->gen.top_p = (float)atof(v);
        else if (OPT("--min-p")) o->gen.min_p = (float)atof(v);
        else if (OPT("--seed")) o->gen.seed = (uint64_t)strtoull(v, NULL, 10);
        else if (OPT("--ctx")) o->open.ctx = atoll(v);
        else if (OPT("--stop")) {
            if (o->gen.n_stop == 8) {
                fprintf(stderr, "at most 8 --stop strings\n");
                return -1;
            }
            o->stops[o->gen.n_stop++] = v;
        } else if (strcmp(a, "--chat") == 0) o->chat = 1;
        else if (strcmp(a, "--stats") == 0) o->stats = 1;
        else if (a[0] == '-') {
            fprintf(stderr, "unknown option or missing value: %s\n", a);
            return -1;
        } else if (!o->model) o->model = a;
        else {
            fprintf(stderr, "unexpected argument %s\n", a);
            return -1;
        }
#undef OPT
    }
    o->gen.stop = o->stops;
    if (o->gen.max_tokens < 0) {
        fprintf(stderr, "-n must be >= 0\n");
        return -1;
    }
    return o->model ? 0 : -1;
}

void print_stats(const nn_stats_t *st) {
    const double pf = st->prefill_ms > 0 ? st->prompt_tokens / (st->prefill_ms / 1e3) : 0;
    const double de = st->decode_ms > 0 ? st->gen_tokens / (st->decode_ms / 1e3) : 0;
    fprintf(stderr,
            "prefill: %lld tok in %.1f ms (%.1f tok/s) | decode: %lld tok in %.1f ms (%.1f tok/s) | ttft %.1f ms | "
            "kv %.1f MB | weights %.1f MB | load %.1f ms | rss %.0f MB\n",
            (long long)st->prompt_tokens, st->prefill_ms, pf, (long long)st->gen_tokens, st->decode_ms, de, st->ttft_ms,
            st->kv_reserved_bytes / 1e6, st->weights_bytes / 1e6, st->load_ms, rss_mb());
}

static int32_t special_id(nn_model_t *m, const char *text) {
    int32_t *ids = NULL, id = -2;
    size_t n = 0;
    if (nn_tokenize(m, text, strlen(text), 0, &ids, &n) == NN_OK && n == 1) id = ids[0];
    free(ids);
    return id;
}

void reply_parts_init(reply_parts_t *r, nn_model_t *m) {
    r->think = special_id(m, "<|content_thinking|>");
    r->text = special_id(m, "<|content_text|>");
    r->thinking = 0;
}

void reply_parts_step(reply_parts_t *r, int32_t id) {
    if (id == r->think) r->thinking = 1;
    else if (id == r->text) r->thinking = 0;
}

void printer_init(printer_t *p, nn_model_t *m, int chat) {
    memset(p, 0, sizeof *p);
    p->out = stdout;
    p->chat = chat;
    p->tty = isatty(fileno(stdout));
    if (chat) reply_parts_init(&p->parts, m);
}

int print_token(void *user, int32_t id, const char *text, size_t len) {
    printer_t *p = user;
    if (len && p->chat && p->parts.thinking) {
        if (p->tty) fprintf(p->out, "\033[2m%.*s\033[0m", (int)len, text);
    } else if (len) {
        fwrite(text, 1, len, p->out);
        if (p->chat) {
            if (p->len + len + 1 > p->cap) {
                const size_t cap = (p->len + len + 1) * 2;
                char *a = realloc(p->answer, cap);
                if (!a) return 1;
                p->answer = a;
                p->cap = cap;
            }
            memcpy(p->answer + p->len, text, len);
            p->len += len;
            p->answer[p->len] = 0;
        }
    }
    fflush(p->out);
    if (p->chat && id >= 0) reply_parts_step(&p->parts, id);
    return 0;
}
