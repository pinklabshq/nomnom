#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "cli.h"
#include "kl.h"
#include "model/exec.h"

static void usage(void) {
    fprintf(stderr,
            "usage: nomnom ppl (--model <model> | <checkpoint-dir>) [<text-file>] [--ctx N (2048)] [--chunk N (512)] "
            "[--memory M] [--precision P] [--ref-fixtures DIR] [--save-ref DIR [--topk K (64)] | --kl DIR] [--json]\n"
            "model: inkling-2-mini, an org/repo id, or a checkpoint directory.\n"
            "memory: auto (default), full, balanced, lite, or cache GB.\n"
            "precision: official (default) or compact (NVFP4 at load).\n"
            "Perplexity of the text over non-overlapping windows of N tokens, each from an empty context: every row "
            "of a window predicts the next token of that window. --chunk sets the tokens per nn_prefill call. "
            "--ref-fixtures compares the logits of a tools/ref fixture (ids.i32, logits.f32, meta.txt) with the "
            "engine's: top-1 agreement and |dlogit|. --save-ref writes the text's token ids and each scored row's "
            "log-sum-exp, NLL and top-K logits to DIR; --kl compares this run's rows with such a reference: "
            "KL(ref || new) over the reference's top-K plus the tail, top-1 agreement and the change in NLL.\n");
}

typedef struct {
    double nll, lse;
    int32_t arg;
    int top1;
} row_score_t;

/* -log softmax(x)[target] in double, the log-sum-exp, the argmax (ties to the lowest id) and whether
 * it is the target */
static row_score_t score_row(const float *x, int64_t V, int32_t target) {
    const double lse = kl_lse(x, V);
    const int32_t arg = nn_argmax(x, V);
    return (row_score_t){lse - (double)x[target], lse, arg, arg == target};
}

/* Per scored row j of a run: the position of the token that predicts, its NLL, log-sum-exp and argmax.
 * Saving a reference also keeps the row's top-k; comparing with one computes the KL from it. */
typedef struct {
    int k;
    int64_t *pos;
    double *nll, *lse;
    int32_t *arg;
    int32_t *top_ids; /* save: [rows][k] */
    float *top_vals;
    const double *ref_lse; /* compare: the reference's arrays */
    const int32_t *ref_ids;
    const float *ref_vals;
    double *kl, *p_tail;
} dist_t;

static void dist_row(const dist_t *d, int64_t j, int64_t pos, const float *x, int64_t V, row_score_t s) {
    d->pos[j] = pos;
    d->nll[j] = s.nll;
    d->lse[j] = s.lse;
    d->arg[j] = s.arg;
    const size_t o = (size_t)j * (size_t)d->k;
    if (d->top_ids) kl_topk(x, V, d->k, d->top_ids + o, d->top_vals + o);
    if (d->kl) d->kl[j] = kl_div(d->ref_ids + o, d->ref_vals + o, d->k, d->ref_lse[j], x, s.lse, &d->p_tail[j]);
}

/* scored rows of n tokens in windows of ctx: each window of len tokens scores len - 1 */
static int64_t scored_rows(int64_t n, int ctx) {
    int64_t rows = 0;
    for (int64_t w0 = 0; w0 + 1 < n; w0 += ctx) rows += (n - w0 < ctx ? n - w0 : ctx) - 1;
    return rows;
}

typedef struct {
    double nll, secs;
    int64_t n, top1, windows, tokens;
} ppl_t;

static int
run_ppl(nn_ctx_t *c, int64_t V, const int32_t *ids, int64_t n, int ctx, int chunk, const dist_t *d, ppl_t *r) {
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
            const int64_t j0 = r->n, pos0 = w0 + p;
            dispatch_apply((size_t)scored, DISPATCH_APPLY_AUTO, ^(size_t i) {
                const float *x = rows + i * (size_t)V;
                rs[i] = score_row(x, V, next[i]);
                if (d) dist_row(d, j0 + (int64_t)i, pos0 + (int64_t)i, x, V, rs[i]);
            });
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
    char *b = cli_read_file(path, len);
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

/* --save-ref and --kl: a reference directory holds ids.i32 (the text's token ids), lse.f64 and nll.f64
 * (per scored row), topk_ids.i32 and topk_logits.f32 ([rows][k], descending) and meta.json. */
static int write_part(const char *dir, const char *name, const void *p, size_t bytes) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    const int ok = f && fwrite(p, 1, bytes, f) == bytes;
    if (f && fclose(f) != 0) return fprintf(stderr, "ppl: cannot write %s\n", path), 1;
    if (!ok) fprintf(stderr, "ppl: cannot write %s\n", path);
    return !ok;
}

static void json_str(FILE *f, const char *s) {
    fputc('"', f);
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') fprintf(f, "\\%c", *s);
        else if ((unsigned char)*s < 0x20) fprintf(f, "\\u%04x", (unsigned char)*s);
        else fputc(*s, f);
    }
    fputc('"', f);
}

static int save_ref(const char *dir,
                    const char *model,
                    const char *text,
                    const int32_t *ids,
                    int64_t n,
                    int ctx,
                    int chunk,
                    const dist_t *d,
                    int64_t rows) {
    if (mkdir(dir, 0755) != 0) {
        struct stat st;
        if (stat(dir, &st) != 0 || !S_ISDIR(st.st_mode)) return fprintf(stderr, "ppl: cannot create %s\n", dir), 1;
    }
    const size_t rk = (size_t)rows * (size_t)d->k;
    if (write_part(dir, "ids.i32", ids, (size_t)n * 4) || write_part(dir, "lse.f64", d->lse, (size_t)rows * 8) ||
        write_part(dir, "nll.f64", d->nll, (size_t)rows * 8) || write_part(dir, "topk_ids.i32", d->top_ids, rk * 4) ||
        write_part(dir, "topk_logits.f32", d->top_vals, rk * 4))
        return 1;
    char path[4096];
    snprintf(path, sizeof path, "%s/meta.json", dir);
    FILE *f = fopen(path, "w");
    if (!f) return fprintf(stderr, "ppl: cannot write %s\n", path), 1;
    fprintf(f, "{\"model\":");
    json_str(f, model);
    fprintf(f, ",\"text\":");
    json_str(f, text);
    fprintf(f, ",\"tokens\":%lld,\"rows\":%lld,\"ctx\":%d,\"chunk\":%d,\"topk\":%d}\n", (long long)n, (long long)rows,
            ctx, chunk, d->k);
    return fclose(f) != 0 ? fprintf(stderr, "ppl: cannot write %s\n", path), 1 : 0;
}

static int json_i64(const char *json, const char *key, int64_t *out) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\":", key);
    const char *s = strstr(json, pat);
    return s && sscanf(s + strlen(pat), "%lld", (long long *)out) == 1 ? 0 : -1;
}

typedef struct {
    int64_t tokens, rows, ctx;
    int k;
    int32_t *ids, *top_ids;
    double *lse, *nll;
    float *top_vals;
} ref_dist_t;

static void ref_dist_free(ref_dist_t *r) {
    free(r->ids);
    free(r->top_ids);
    free(r->lse);
    free(r->nll);
    free(r->top_vals);
}

static int load_ref(const char *dir, ref_dist_t *r) {
    size_t ml = 0, il = 0, sl = 0, nl = 0, tl = 0, vl = 0;
    char *meta = read_fixture(dir, "meta.json", &ml);
    int64_t k = 0;
    if (!meta || json_i64(meta, "tokens", &r->tokens) || json_i64(meta, "rows", &r->rows) ||
        json_i64(meta, "ctx", &r->ctx) || json_i64(meta, "topk", &k) || k < 1 || k > 1024 || r->rows < 1) {
        if (meta) fprintf(stderr, "ppl: %s/meta.json lacks tokens, rows, ctx or topk\n", dir);
        free(meta);
        return 1;
    }
    free(meta);
    r->k = (int)k;
    r->ids = (int32_t *)read_fixture(dir, "ids.i32", &il);
    r->lse = (double *)read_fixture(dir, "lse.f64", &sl);
    r->nll = (double *)read_fixture(dir, "nll.f64", &nl);
    r->top_ids = (int32_t *)read_fixture(dir, "topk_ids.i32", &tl);
    r->top_vals = (float *)read_fixture(dir, "topk_logits.f32", &vl);
    const size_t rk = (size_t)r->rows * (size_t)k;
    if (!r->ids || !r->lse || !r->nll || !r->top_ids || !r->top_vals) return 1;
    if (il != (size_t)r->tokens * 4 || sl != (size_t)r->rows * 8 || nl != (size_t)r->rows * 8 || tl != rk * 4 ||
        vl != rk * 4) {
        fprintf(stderr, "ppl: the files of %s do not match its meta.json\n", dir);
        return 1;
    }
    return 0;
}

typedef struct {
    int64_t rows;
    double mean, median, p90, p99, p999, max, same_top1, p_tail, ref_nll, new_nll, ref_top1, new_top1;
    int64_t worst[10];
    int nworst;
} kl_sum_t;

static int kl_summary(const dist_t *d, const ref_dist_t *r, const int32_t *ids, kl_sum_t *o) {
    const int64_t R = r->rows;
    double *v = malloc((size_t)R * sizeof *v);
    if (!v) return fprintf(stderr, "ppl: out of memory\n"), 1;
    *o = (kl_sum_t){.rows = R};
    int64_t same = 0, rtop = 0, ntop = 0;
    for (int64_t j = 0; j < R; j++) {
        const int32_t target = ids[d->pos[j] + 1], rarg = r->top_ids[(size_t)j * (size_t)r->k];
        v[j] = d->kl[j];
        o->mean += d->kl[j];
        o->p_tail += d->p_tail[j];
        o->ref_nll += r->nll[j];
        o->new_nll += d->nll[j];
        same += d->arg[j] == rarg;
        rtop += rarg == target;
        ntop += d->arg[j] == target;
    }
    o->mean /= (double)R;
    o->p_tail /= (double)R;
    o->ref_nll /= (double)R;
    o->new_nll /= (double)R;
    o->same_top1 = (double)same / (double)R;
    o->ref_top1 = (double)rtop / (double)R;
    o->new_top1 = (double)ntop / (double)R;
    o->median = kl_quantile(v, R, 0.5);
    o->p90 = kl_quantile(v, R, 0.9);
    o->p99 = kl_quantile(v, R, 0.99);
    o->p999 = kl_quantile(v, R, 0.999);
    o->max = v[R - 1];
    free(v);
    for (o->nworst = 0; o->nworst < 10 && o->nworst < R; o->nworst++) {
        int64_t best = -1;
        for (int64_t j = 0; j < R; j++) {
            int taken = 0;
            for (int w = 0; w < o->nworst; w++) taken |= o->worst[w] == j;
            if (!taken && (best < 0 || d->kl[j] > d->kl[best])) best = j;
        }
        o->worst[o->nworst] = best;
    }
    return 0;
}

static void
print_kl(const kl_sum_t *o, const dist_t *d, const ref_dist_t *r, const int32_t *ids, const char *dir, int json) {
    const double dnll = o->new_nll - o->ref_nll, dpct = 100 * dnll / o->ref_nll;
    const double rppl = exp(o->ref_nll), nppl = exp(o->new_nll);
    if (json) {
        printf(",\"kl\":{\"ref\":\"%s\",\"rows\":%lld,\"mean\":%.6g,\"median\":%.6g,\"p90\":%.6g,\"p99\":%.6g,"
               "\"p999\":%.6g,\"max\":%.6g,\"same_top1\":%.6f,\"mean_p_tail\":%.6g,\"ref_nll\":%.6f,\"new_nll\":%.6f,"
               "\"dnll\":%.6f,\"dnll_pct\":%.4f,\"ref_ppl\":%.6f,\"new_ppl\":%.6f,\"ref_top1\":%.6f,\"new_top1\":%.6f,"
               "\"worst\":[",
               dir, (long long)o->rows, o->mean, o->median, o->p90, o->p99, o->p999, o->max, o->same_top1, o->p_tail,
               o->ref_nll, o->new_nll, dnll, dpct, rppl, nppl, o->ref_top1, o->new_top1);
        for (int w = 0; w < o->nworst; w++) {
            const int64_t j = o->worst[w];
            printf("%s{\"pos\":%lld,\"target\":%d,\"ref_top1\":%d,\"new_top1\":%d,\"kl\":%.6g}", w ? "," : "",
                   (long long)d->pos[j], ids[d->pos[j] + 1], r->top_ids[(size_t)j * (size_t)r->k], d->arg[j], d->kl[j]);
        }
        printf("]}");
        return;
    }
    printf("kl vs %s: %lld rows | mean %.6f | median %.6f | p90 %.6f | p99 %.6f | p99.9 %.6f | max %.6f | same top-1 "
           "%.2f%% | mean tail mass %.3g\n",
           dir, (long long)o->rows, o->mean, o->median, o->p90, o->p99, o->p999, o->max, 100 * o->same_top1, o->p_tail);
    printf("nll ref %.5f new %.5f (%+.5f nats, %+.3f%%) | ppl ref %.4f new %.4f (%+.3f%%) | top-1 ref %.2f%% new "
           "%.2f%%\n",
           o->ref_nll, o->new_nll, dnll, dpct, rppl, nppl, 100 * (nppl / rppl - 1), 100 * o->ref_top1,
           100 * o->new_top1);
    printf("worst rows: position target ref-top-1 new-top-1 kl\n");
    for (int w = 0; w < o->nworst; w++) {
        const int64_t j = o->worst[w];
        printf("  %lld %d %d %d %.6f\n", (long long)d->pos[j], ids[d->pos[j] + 1], r->top_ids[(size_t)j * (size_t)r->k],
               d->arg[j], d->kl[j]);
    }
}

int cmd_ppl(int argc, char **argv) {
    const char *path = NULL, *model = NULL, *text = NULL, *ref = NULL, *save_dir = NULL, *kl_dir = NULL, *memory = NULL;
    int ctx = 2048, chunk = 512, topk = 64, json = 0, bad = 0, precision = NN_PRECISION_OFFICIAL;
    for (int i = 0; i < argc && !bad; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--ctx") && v) bad = cli_i32(a, argv[++i], 2, 32768, &ctx);
        else if (!strcmp(a, "--chunk") && v) bad = cli_i32(a, argv[++i], 1, NN_CHUNK_MAX_CACHED, &chunk);
        else if (!strcmp(a, "--ref-fixtures") && v) ref = argv[++i];
        else if (!strcmp(a, "--save-ref") && v) save_dir = argv[++i];
        else if (!strcmp(a, "--kl") && v) kl_dir = argv[++i];
        else if (!strcmp(a, "--topk") && v) bad = cli_i32(a, argv[++i], 1, 1024, &topk);
        else if (!strcmp(a, "--json")) json = 1;
        else if (!strcmp(a, "--memory") && v) memory = argv[++i];
        else if (!strcmp(a, "--precision") && v) bad = cli_precision(argv[++i], &precision);
        else if (!strcmp(a, "--model") && v) model = argv[++i];
        else if (a[0] != '-' && !path && !model) path = a;
        else if (a[0] != '-' && !text) text = a;
        else {
            cli_bad_arg(a);
            bad = 1;
        }
    }
    if (model && path) {
        fprintf(stderr, "give the model once (--model or a positional path)\n");
        bad = 1;
    }
    if (!path) path = model;
    if (!bad && (!path || (!text && !ref))) fprintf(stderr, "missing model, and a text file or --ref-fixtures\n");
    const int dist_bad = (save_dir || kl_dir) && (!text || (save_dir && kl_dir));
    if (!bad && path && (text || ref) && dist_bad) fprintf(stderr, "--save-ref or --kl (not both) needs a text file\n");
    if (bad || !path || (!text && !ref) || dist_bad) {
        usage();
        return 2;
    }
    char model_path[NN_MODEL_PATH_MAX];
    if (cli_resolve_model(path, model_path, sizeof model_path) != 0) return 1;
    path = model_path;

    size_t tlen = 0;
    char *buf = text ? cli_read_file(text, &tlen) : NULL;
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
    const nn_open_opts_t oo = {.ctx = open_ctx, .chunk = chunk, .memory = memory, .precision = precision};
    nn_model_t *m = NULL;
    if (cli_open_model(path, &oo, &m) != NN_OK) {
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
    ref_dist_t rd = {0};
    if (!ret && kl_dir) {
        ret = load_ref(kl_dir, &rd);
        if (!ret && (rd.tokens != (int64_t)n || memcmp(rd.ids, ids, n * sizeof *ids) || rd.ctx != ctx)) {
            fprintf(stderr, "ppl: %s holds %lld tokens in windows of %lld, not this text's %zu in windows of %d\n",
                    kl_dir, (long long)rd.tokens, (long long)rd.ctx, n, ctx);
            ret = 1;
        }
    }
    const int64_t rows = !ret && buf ? scored_rows((int64_t)n, ctx) : 0;
    dist_t d = {.k = kl_dir ? rd.k : topk};
    if (!ret && (save_dir || kl_dir)) {
        const size_t rk = (size_t)rows * (size_t)d.k;
        d.pos = malloc((size_t)rows * sizeof *d.pos);
        d.nll = malloc((size_t)rows * sizeof *d.nll);
        d.lse = malloc((size_t)rows * sizeof *d.lse);
        d.arg = malloc((size_t)rows * sizeof *d.arg);
        if (save_dir) {
            d.top_ids = malloc(rk * sizeof *d.top_ids);
            d.top_vals = malloc(rk * sizeof *d.top_vals);
        } else {
            d.ref_lse = rd.lse, d.ref_ids = rd.top_ids, d.ref_vals = rd.top_vals;
            d.kl = malloc((size_t)rows * sizeof *d.kl);
            d.p_tail = malloc((size_t)rows * sizeof *d.p_tail);
        }
        if (!d.pos || !d.nll || !d.lse || !d.arg || (save_dir && (!d.top_ids || !d.top_vals)) ||
            (kl_dir && (!d.kl || !d.p_tail))) {
            fprintf(stderr, "ppl: out of memory\n");
            ret = 1;
        }
    }
    ppl_t p = {0};
    ref_t r = {0};
    kl_sum_t ks = {0};
    if (!ret && buf) ret = run_ppl(c, V, ids, (int64_t)n, ctx, chunk, save_dir || kl_dir ? &d : NULL, &p);
    if (!ret && save_dir) ret = save_ref(save_dir, path, text, ids, (int64_t)n, ctx, chunk, &d, rows);
    if (!ret && kl_dir) ret = kl_summary(&d, &rd, ids, &ks);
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
            if (kl_dir) print_kl(&ks, &d, &rd, ids, kl_dir, 1);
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
            if (kl_dir) print_kl(&ks, &d, &rd, ids, kl_dir, 0);
        }
    }
    free(d.pos);
    free(d.nll);
    free(d.lse);
    free(d.arg);
    free(d.top_ids);
    free(d.top_vals);
    free(d.kl);
    free(d.p_tail);
    ref_dist_free(&rd);
    free(ids);
    free(buf);
    nn_ctx_free(c);
    nn_model_close(m);
    return ret;
}
