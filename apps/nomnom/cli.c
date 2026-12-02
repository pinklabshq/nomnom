#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#include "cli.h"
#include "model.h"

double now_s(void) { return (double)clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) * 1e-9; }

double rss_mb(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (double)ru.ru_maxrss / 1e6;
}

static int parse_ll(const char *opt, const char *s, long long lo, long long hi, long long *out) {
    char *end;
    errno = 0;
    const long long v = strtoll(s, &end, 10);
    if (end == s || *end || errno == ERANGE || v < lo || v > hi) {
        fprintf(stderr, "%s expects an integer in [%lld, %lld], got '%s'\n", opt, lo, hi, s);
        return -1;
    }
    *out = v;
    return 0;
}

int cli_i32(const char *opt, const char *s, int32_t lo, int32_t hi, int32_t *out) {
    long long v;
    if (parse_ll(opt, s, lo, hi, &v) != 0) return -1;
    *out = (int32_t)v;
    return 0;
}

int cli_i64(const char *opt, const char *s, int64_t lo, int64_t hi, int64_t *out) {
    long long v;
    if (parse_ll(opt, s, lo, hi, &v) != 0) return -1;
    *out = v;
    return 0;
}

int cli_f32(const char *opt, const char *s, float lo, float hi, float *out) {
    char *end;
    errno = 0;
    const float v = strtof(s, &end);
    if (end == s || *end || errno == ERANGE || !isfinite(v) || v < lo || v > hi) {
        if (isinf(hi)) fprintf(stderr, "%s expects a number >= %g, got '%s'\n", opt, lo, s);
        else fprintf(stderr, "%s expects a number in [%g, %g], got '%s'\n", opt, lo, hi, s);
        return -1;
    }
    *out = v;
    return 0;
}

int cli_u64(const char *opt, const char *s, uint64_t *out) {
    char *end;
    errno = 0;
    const unsigned long long v = strtoull(s, &end, 10);
    if (*s < '0' || *s > '9' || *end || errno == ERANGE) {
        fprintf(stderr, "%s expects an unsigned integer, got '%s'\n", opt, s);
        return -1;
    }
    *out = v;
    return 0;
}

int cli_precision(const char *s, int *out) {
    if (!strcmp(s, "official")) {
        *out = NN_PRECISION_OFFICIAL;
        return 0;
    }
    if (!strcmp(s, "compact")) {
        *out = NN_PRECISION_COMPACT;
        return 0;
    }
    fprintf(stderr, "--precision expects official or compact, got '%s'\n", s);
    return -1;
}

char *cli_read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char *buf = NULL;
    if (fseek(f, 0, SEEK_END) == 0) {
        const long n = ftell(f);
        if (n >= 0 && fseek(f, 0, SEEK_SET) == 0 && (buf = malloc((size_t)n + 1))) {
            *len = fread(buf, 1, (size_t)n, f);
            if (*len != (size_t)n) {
                free(buf);
                buf = NULL;
            }
        }
    }
    fclose(f);
    return buf;
}

void cli_bad_arg(const char *a) {
    if (a[0] == '-') fprintf(stderr, "unknown option or missing value: %s\n", a);
    else fprintf(stderr, "unexpected argument %s\n", a);
}

int parse_common(cli_t *o, int argc, char **argv, int32_t max_tokens) {
    memset(o, 0, sizeof *o);
    o->gen.max_tokens = max_tokens;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        int rc = 0;
#define OPT(name) (strcmp(a, name) == 0 && v && ++i)
        if (OPT("--prompt")) o->prompt = v;
        else if (OPT("--system")) o->system = v;
        else if (OPT("--effort")) o->effort = v;
        else if (OPT("--model")) {
            if (o->model) {
                fprintf(stderr, "--model given twice\n");
                return -1;
            }
            o->model = v;
        } else if (OPT("-n") || OPT("--max-tokens")) rc = cli_i32(a, v, 0, INT32_MAX, &o->gen.max_tokens);
        else if (OPT("--temp")) rc = cli_f32(a, v, 0, INFINITY, &o->gen.temp);
        else if (OPT("--top-k")) rc = cli_i32(a, v, 0, INT32_MAX, &o->gen.top_k);
        else if (OPT("--top-p")) rc = cli_f32(a, v, 0, 1, &o->gen.top_p);
        else if (OPT("--min-p")) rc = cli_f32(a, v, 0, 1, &o->gen.min_p);
        else if (OPT("--seed")) rc = cli_u64(a, v, &o->gen.seed);
        else if (OPT("--ctx")) rc = cli_i64(a, v, 1, INT64_MAX, &o->open.ctx);
        else if (OPT("--memory")) o->open.memory = v;
        else if (OPT("--precision")) rc = cli_precision(v, &o->open.precision);
        else if (OPT("--stop")) {
            if (o->gen.n_stop == 8) {
                fprintf(stderr, "at most 8 --stop strings\n");
                return -1;
            }
            o->stops[o->gen.n_stop++] = v;
        } else if (strcmp(a, "--chat") == 0) o->chat = 1;
        else if (strcmp(a, "--stats") == 0) o->stats = 1;
        else if (a[0] != '-' && !o->model) o->model = a;
        else {
            cli_bad_arg(a);
            return -1;
        }
#undef OPT
        if (rc != 0) return -1;
    }
    o->gen.stop = o->stops;
    if (!o->model) {
        fprintf(stderr, "missing model: pass --model <alias|org/repo|directory>\n");
        return -1;
    }
    return 0;
}

int cli_resolve_model(const char *spec, char *out, size_t outsz) {
    char err[NN_MODEL_ERR_MAX];
    if (nn_model_resolve(spec, out, outsz, err, sizeof err) != 0) {
        fprintf(stderr, "model: %s\n", err);
        return -1;
    }
    return 0;
}

int cli_open_model(const char *path, const nn_open_opts_t *opts, nn_model_t **out) {
    const int rc = nn_model_open(path, opts, out);
    if (rc == NN_OK) fprintf(stderr, "%s\n", nn_model_memory(*out));
    return rc;
}

void print_stats(const nn_stats_t *st) {
    const double pf = st->prefill_ms > 0 ? st->prompt_tokens / (st->prefill_ms / 1e3) : 0;
    const double de = st->decode_ms > 0 ? st->gen_tokens / (st->decode_ms / 1e3) : 0;
    fprintf(stderr,
            "prefill: %lld tok in %.1f ms (%.1f tok/s) | decode: %lld tok in %.1f ms (%.1f tok/s) | ttft %.1f ms | "
            "kv %.1f MB | weights %.1f MB | precision %s | load %.1f ms | rss %.0f MB\n",
            (long long)st->prompt_tokens, st->prefill_ms, pf, (long long)st->gen_tokens, st->decode_ms, de, st->ttft_ms,
            st->kv_reserved_bytes / 1e6, st->weights_bytes / 1e6, st->precision ? st->precision : "official",
            st->load_ms, rss_mb());
    if (st->xcache_bytes || st->xcache_resident_layers)
        fprintf(stderr,
                "xcache: %s, %.2f GB pool (%.0f%% of experts), %lld layers resident | hits %lld | misses %lld | ssd "
                "%.2f GB in %.1f ms | "
                "hops %.1f ms\n",
                st->xcache_tier, st->xcache_bytes / 1e9, st->xcache_share * 100.0,
                (long long)st->xcache_resident_layers, (long long)st->xcache_hits, (long long)st->xcache_misses,
                st->xcache_read_bytes / 1e9, st->xcache_read_ms, st->xcache_hop_ms);
    if (st->spec_steps || st->spec_plain) {
        const double acc = st->spec_drafted ? 100.0 * st->spec_accepted / st->spec_drafted : 0;
        fprintf(stderr, "spec: %lld verify steps, %lld/%lld drafts accepted (%.1f%%), %lld plain steps\n",
                (long long)st->spec_steps, (long long)st->spec_accepted, (long long)st->spec_drafted, acc,
                (long long)st->spec_plain);
    }
}

static int32_t special_id(nn_model_t *m, const char *text) {
    int32_t *ids = NULL, id = -2;
    size_t n = 0;
    if (nn_tokenize(m, text, strlen(text), &ids, &n) == NN_OK && n == 1) id = ids[0];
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
    if (id >= 0 && !p->first) p->first = now_s();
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
