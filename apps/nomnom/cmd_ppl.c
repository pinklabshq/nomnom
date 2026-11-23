#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cli.h"

static void usage(void) {
    fprintf(stderr,
            "usage: nomnom ppl <model.nnq> [<text-file>] [--ctx N (2048)] [--chunk N (512)] [--ref-fixtures DIR] "
            "[--json]\n"
            "Perplexity of the text over non-overlapping windows of N tokens, each from an empty context: every row "
            "of a window predicts the next token of that window. --chunk sets the tokens per nn_prefill call. "
            "--ref-fixtures compares the logits of a tools/ref fixture (ids.i32, logits.f32, meta.txt) with the "
            "engine's: top-1 agreement and |dlogit|.\n");
}

static char *read_file(const char *path, size_t *len) {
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

typedef struct {
    double nll;
    int top1;
} row_score_t;

/* -log softmax(x)[target] in double, and whether target is the argmax (ties to the lowest id) */
static row_score_t score_row(const float *x, int64_t V, int32_t target) {
    double mx = -INFINITY;
    for (int64_t i = 0; i < V; i++) mx = x[i] > mx ? x[i] : mx;
    double sum = 0;
    for (int64_t i = 0; i < V; i++) sum += exp((double)x[i] - mx);
    return (row_score_t){log(sum) + mx - (double)x[target], nn_argmax(x, V) == target};
}

typedef struct {
    double nll, secs;
    int64_t n, top1, windows, tokens;
} ppl_t;

static int run_ppl(nn_ctx_t *c, int64_t V, const int32_t *ids, int64_t n, int ctx, int chunk, ppl_t *r) {
    row_score_t *rs = malloc((size_t)chunk * sizeof *rs);
    if (!rs) {
        fprintf(stderr, "ppl: out of memory\n");
        return 1;
    }
    const double t0 = now_s();
    for (int64_t w0 = 0; w0 + 1 < n; w0 += ctx) {
        const int64_t len = n - w0 < ctx ? n - w0 : ctx;
        nn_ctx_reset(c);
        for (int64_t p = 0; p < len; p += chunk) {
            const int64_t m = len - p < chunk ? len - p : chunk;
            if (nn_prefill(c, ids + w0 + p, (size_t)m, 1) != NN_OK) {
                fprintf(stderr, "ppl: %s\n", nn_last_error());
                free(rs);
                return 1;
            }
            /* the last row of the window has nothing left to predict */
            const int64_t scored = p + m < len ? m : m - 1;
            const int32_t *next = ids + w0 + p + 1;
            /* rows are contiguous; reading them takes no call into the context from the worker threads */
            const float *rows = nn_logits_row(c, 0);
            dispatch_apply((size_t)scored, DISPATCH_APPLY_AUTO,
                           ^(size_t i) { rs[i] = score_row(rows + i * (size_t)V, V, next[i]); });
            for (int64_t i = 0; i < scored; i++) {
                r->nll += rs[i].nll;
                r->top1 += rs[i].top1;
            }
            r->n += scored;
        }
        r->windows++;
    }
    r->secs = now_s() - t0;
    r->tokens = n;
    free(rs);
    return 0;
}

typedef struct {
    int64_t T, agree;
    double mean_abs, max_abs;
} ref_t;

static int meta_i64(const char *meta, const char *key, int64_t *out) {
    const size_t kl = strlen(key);
    for (const char *s = meta; s && *s; s = strchr(s, '\n'), s = s ? s + 1 : NULL)
        if (!strncmp(s, key, kl) && s[kl] == ' ') return sscanf(s + kl + 1, "%lld", (long long *)out) == 1 ? 0 : -1;
    return -1;
}

static char *read_fixture(const char *dir, const char *name, size_t *len) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    char *b = read_file(path, len);
    if (!b) fprintf(stderr, "ppl: cannot read %s\n", path);
    else b[*len] = 0;
    return b;
}

static int run_ref(nn_ctx_t *c, int64_t V, const char *dir, ref_t *r) {
    size_t ml = 0, il = 0, ll = 0;
    char *meta = read_fixture(dir, "meta.txt", &ml);
    int32_t *ids = (int32_t *)read_fixture(dir, "ids.i32", &il);
    float *want = (float *)read_fixture(dir, "logits.f32", &ll);
    int64_t T = 0, Vu = 0;
    int rc = 1;
    if (!meta || !ids || !want) goto out;
    if (meta_i64(meta, "T", &T) || meta_i64(meta, "Vu", &Vu) || T < 1 || il != (size_t)T * 4 ||
        ll != (size_t)(T * Vu) * 4 || Vu != V) {
        fprintf(stderr, "ppl: fixture %s does not match its meta.txt or this model's %lld logits\n", dir, (long long)V);
        goto out;
    }
    nn_ctx_reset(c);
    if (nn_prefill(c, ids, (size_t)T, 1) != NN_OK) {
        fprintf(stderr, "ppl: %s\n", nn_last_error());
        goto out;
    }
    double sum = 0;
    for (int64_t t = 0; t < T; t++) {
        const float *got = nn_logits_row(c, (size_t)t), *w = want + t * V;
        r->agree += nn_argmax(got, V) == nn_argmax(w, V);
        for (int64_t i = 0; i < V; i++) {
            const double d = fabs((double)got[i] - (double)w[i]);
            sum += d;
            r->max_abs = d > r->max_abs ? d : r->max_abs;
        }
    }
    r->T = T;
    r->mean_abs = sum / (double)(T * V);
    rc = 0;
out:
    free(meta);
    free(ids);
    free(want);
    return rc;
}

int cmd_ppl(int argc, char **argv) {
    const char *path = NULL, *text = NULL, *ref = NULL;
    int ctx = 2048, chunk = 512, json = 0, bad = 0;
    for (int i = 0; i < argc && !bad; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--ctx") && v) bad = cli_i32(a, argv[++i], 2, 32768, &ctx);
        else if (!strcmp(a, "--chunk") && v) bad = cli_i32(a, argv[++i], 1, 512, &chunk);
        else if (!strcmp(a, "--ref-fixtures") && v) ref = argv[++i];
        else if (!strcmp(a, "--json")) json = 1;
        else if (a[0] != '-' && !path) path = a;
        else if (a[0] != '-' && !text) text = a;
        else {
            cli_bad_arg(a);
            bad = 1;
        }
    }
    if (!bad && (!path || (!text && !ref))) fprintf(stderr, "missing <model.nnq> and a text file or --ref-fixtures\n");
    if (bad || !path || (!text && !ref)) {
        usage();
        return 2;
    }

    size_t tlen = 0;
    char *buf = text ? read_file(text, &tlen) : NULL;
    if (text && !buf) {
        fprintf(stderr, "ppl: cannot read %s\n", text);
        return 1;
    }
    /* a fixture runs as one prefill, so the context must hold it */
    int64_t open_ctx = ctx;
    if (ref) {
        size_t ml = 0;
        char *meta = read_fixture(ref, "meta.txt", &ml);
        int64_t T = 0;
        if (meta && !meta_i64(meta, "T", &T) && T > open_ctx) open_ctx = T;
        free(meta);
    }
    const nn_open_opts_t oo = {.ctx = open_ctx, .chunk = chunk};
    nn_model_t *m = NULL;
    if (nn_model_open(path, &oo, &m) != NN_OK) {
        fprintf(stderr, "model load failed: %s\n", nn_last_error());
        free(buf);
        return 1;
    }
    const int64_t V = nn_model_vocab(m);
    nn_ctx_t *c = nn_ctx_new(m);
    int32_t *ids = NULL;
    size_t n = 0;
    int ret = c ? 0 : 1;
    if (!c) fprintf(stderr, "context: %s\n", nn_last_error());
    if (!ret && buf && nn_tokenize(m, buf, tlen, &ids, &n) != NN_OK) {
        fprintf(stderr, "ppl: %s\n", nn_last_error());
        ret = 1;
    }
    if (!ret && buf && n < 2) {
        fprintf(stderr, "ppl: %s has fewer than 2 tokens\n", text);
        ret = 1;
    }
    ppl_t p = {0};
    ref_t r = {0};
    if (!ret && buf) ret = run_ppl(c, V, ids, (int64_t)n, ctx, chunk, &p);
    if (!ret && ref) ret = run_ref(c, V, ref, &r);
    if (!ret) {
        const double mean = p.n ? p.nll / (double)p.n : 0, acc = p.n ? (double)p.top1 / (double)p.n : 0;
        if (json) {
            printf("{\"model\":\"%s\",\"ctx\":%d,\"chunk\":%d", nn_model_family(m), ctx, chunk);
            if (buf)
                printf(",\"text\":\"%s\",\"tokens\":%lld,\"windows\":%lld,\"evaluated\":%lld,\"mean_nll\":%.6f,"
                       "\"ppl\":%.6f,\"top1\":%.6f,\"seconds\":%.2f",
                       text, (long long)p.tokens, (long long)p.windows, (long long)p.n, mean, exp(mean), acc, p.secs);
            if (ref)
                printf(",\"ref_positions\":%lld,\"ref_top1_agree\":%.6f,\"ref_mean_abs\":%.6f,\"ref_max_abs\":%.6f",
                       (long long)r.T, (double)r.agree / (double)r.T, r.mean_abs, r.max_abs);
            printf("}\n");
        } else {
            if (buf)
                printf("%s: %lld tokens, %lld windows of %d, %lld predicted | ppl %.4f | mean nll %.5f nats | top-1 "
                       "%.2f%% | %.1f s\n",
                       text, (long long)p.tokens, (long long)p.windows, ctx, (long long)p.n, exp(mean), mean, 100 * acc,
                       p.secs);
            if (ref)
                printf("%s: %lld positions | top-1 agreement %lld/%lld | mean |dlogit| %.4f | max |dlogit| %.4f\n", ref,
                       (long long)r.T, (long long)r.agree, (long long)r.T, r.mean_abs, r.max_abs);
        }
    }
    free(ids);
    free(buf);
    nn_ctx_free(c);
    nn_model_close(m);
    return ret;
}
