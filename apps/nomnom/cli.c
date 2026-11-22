#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#include "cli.h"

double now_s(void) { return (double)clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) * 1e-9; }

double rss_mb(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (double)ru.ru_maxrss / 1e6;
}

int parse_common(cli_t *o, int argc, char **argv) {
    memset(o, 0, sizeof *o);
    o->n_gen = 16;
    o->gen.top_p = 1.0f; o->gen.rep_penalty = 1.0f; o->gen.penalty_last_n = 64;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
#define OPT(name) (strcmp(a, name) == 0 && v && ++i)
        if (OPT("--prompt")) o->prompt = v;
        else if (OPT("--prompt-file")) o->prompt_file = v;
        else if (OPT("--ids-file")) o->ids_file = v;
        else if (OPT("--message")) o->message = v;
        else if (OPT("--system")) o->system = v;
        else if (OPT("-n") || OPT("--max-tokens")) o->n_gen = atoi(v);
        else if (OPT("--temp")) o->gen.temp = (float)atof(v);
        else if (OPT("--top-k")) o->gen.top_k = atoi(v);
        else if (OPT("--top-p")) o->gen.top_p = (float)atof(v);
        else if (OPT("--min-p")) o->gen.min_p = (float)atof(v);
        else if (OPT("--rep-penalty")) o->gen.rep_penalty = (float)atof(v);
        else if (OPT("--seed")) o->gen.seed = (uint64_t)strtoull(v, NULL, 10);
        else if (OPT("--ctx")) o->open.ctx = atoll(v);
        else if (OPT("--chunk")) o->open.chunk = atoi(v);
        else if (OPT("--slots")) o->open.n_slots = atoi(v);
        else if (OPT("--stop")) { if (o->gen.n_stop < 8) o->stops[o->gen.n_stop++] = v; }
        else if (strcmp(a, "--show-ids") == 0) o->show_ids = 1;
        else if (strcmp(a, "--stats") == 0) o->stats = 1;
        else if (strcmp(a, "--json") == 0) o->json = 1;
        else if (strcmp(a, "--chat") == 0) o->chat = 1;
        else if (strcmp(a, "--ignore-eos") == 0) o->gen.ignore_eos = 1;
        else if (strcmp(a, "--special") == 0) o->gen.render_special = 1;
        else if (a[0] == '-') { fprintf(stderr, "unknown option %s\n", a); return -1; }
        else if (!o->artifact) o->artifact = a;
        else { fprintf(stderr, "unexpected argument %s\n", a); return -1; }
#undef OPT
    }
    o->gen.stop = o->stops;
    o->gen.max_tokens = o->n_gen;
    return o->artifact ? 0 : -1;
}

void print_stats(const nn_stats_t *st) {
    double pf_tps = st->prefill_ms > 0 ? st->prompt_tokens / (st->prefill_ms / 1e3) : 0;
    double de_tps = st->decode_ms > 0 && st->gen_tokens > 1 ? (st->gen_tokens - 1) / (st->decode_ms / 1e3) : 0;
    fprintf(stderr, "prefill: %lld tok in %.1f ms (%.1f tok/s) | decode: %lld tok in %.1f ms (%.1f tok/s) | ttft %.1f ms | "
            "kv %.1f MB | weights %.1f MB | load %.1f ms | rss %.0f MB\n",
            (long long)st->prompt_tokens, st->prefill_ms, pf_tps, (long long)st->gen_tokens, st->decode_ms, de_tps,
            st->ttft_ms, st->kv_reserved_bytes / 1e6, st->weights_bytes / 1e6, st->load_ms, rss_mb());
}

int on_token(void *user, int32_t id, const char *text, size_t len) {
    stream_t *s = user;
    if (id >= 0 && s->n_ids < 8192) s->ids[s->n_ids++] = id;
    if (len) {
        if (!s->quiet) { fwrite(text, 1, len, s->out); fflush(s->out); }
        if (s->text_len + len + 1 > s->text_cap) { s->text_cap = (s->text_len + len + 1) * 2; s->text = realloc(s->text, s->text_cap); }
        memcpy(s->text + s->text_len, text, len);
        s->text_len += len;
        s->text[s->text_len] = 0;
    }
    return 0;
}
