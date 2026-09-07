#include <math.h>
#include <mach/mach.h>
#include <mach/task_info.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "nomnom/nomnom.h"
#include "gpu/exec.h"
#include "server/http.h"
#include "nnq/pack.h"

static double now_s(void) { return (double)clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) * 1e-9; }

static double rss_mb(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (double)ru.ru_maxrss / 1e6;
}

static double footprint_mb(void) {
#ifdef __APPLE__
    task_vm_info_data_t vm;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &count) == KERN_SUCCESS)
        return (double)vm.phys_footprint / 1e6;
#endif
    return rss_mb();
}

static char *read_file(const char *path, size_t *len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long n = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char *buf = malloc((size_t)n + 1);
    if (fread(buf, 1, (size_t)n, fp) != (size_t)n) { fclose(fp); free(buf); return NULL; }
    fclose(fp);
    buf[n] = 0;
    if (len) *len = (size_t)n;
    return buf;
}

static void json_str(FILE *fp, const char *s, size_t n) {
    fputc('"', fp);
    for (size_t i = 0; i < n; i++) {
        unsigned char ch = (unsigned char)s[i];
        if (ch == '"' || ch == '\\') { fputc('\\', fp); fputc(ch, fp); }
        else if (ch == '\n') fputs("\\n", fp);
        else if (ch == '\r') fputs("\\r", fp);
        else if (ch == '\t') fputs("\\t", fp);
        else if (ch < 0x20) fprintf(fp, "\\u%04x", ch);
        else fputc(ch, fp);
    }
    fputc('"', fp);
}

/* ---- shared options ------------------------------------------------------ */

typedef struct {
    const char *artifact, *prompt, *prompt_file, *ids_file, *message, *system;
    int n_gen, show_ids, stats, json, raw, chat;
    nn_open_opts_t open;
    nn_gen_params_t gen;
    const char *stops[8];
} cli_t;

static int parse_common(cli_t *o, int argc, char **argv) {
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
        else if (strcmp(a, "--gpu-serial") == 0) o->open.gpu_serial = 1;
        else if (strcmp(a, "--prefill-serial") == 0) o->open.prefill_serial = 1;
        else if (strcmp(a, "--cpu-argmax") == 0) o->open.cpu_argmax = 1;
        else if (strcmp(a, "--prefetch") == 0) o->open.prefetch = 1;
        else if (strcmp(a, "--show-ids") == 0) o->show_ids = 1;
        else if (strcmp(a, "--stats") == 0) o->stats = 1;
        else if (strcmp(a, "--json") == 0) o->json = 1;
        else if (strcmp(a, "--raw") == 0) o->raw = 1;
        else if (strcmp(a, "--chat") == 0) o->chat = 1;
        else if (strcmp(a, "--ignore-eos") == 0) o->gen.ignore_eos = 1;
        else if (strcmp(a, "--special") == 0) o->gen.render_special = 1;
        else if (strcmp(a, "--verbose") == 0 || strcmp(a, "-v") == 0) o->open.verbose = 1;
        else if (a[0] == '-') { fprintf(stderr, "unknown option %s\n", a); return -1; }
        else if (!o->artifact) o->artifact = a;
        else { fprintf(stderr, "unexpected argument %s\n", a); return -1; }
#undef OPT
    }
    o->gen.stop = o->stops;
    o->gen.max_tokens = o->n_gen;
    return o->artifact ? 0 : -1;
}

static int load_prompt_ids(nn_model_t *m, cli_t *o, int32_t **ids, size_t *n) {
    char *text = NULL;
    size_t len = 0;
    if (o->ids_file) {
        char *s = read_file(o->ids_file, &len);
        if (!s) { fprintf(stderr, "cannot read %s\n", o->ids_file); return -1; }
        size_t cap = 256, k = 0;
        int32_t *out = malloc(cap * sizeof *out);
        for (char *tok = strtok(s, " ,\n\r\t"); tok; tok = strtok(NULL, " ,\n\r\t")) {
            if (k == cap) { cap *= 2; out = realloc(out, cap * sizeof *out); }
            out[k++] = (int32_t)atoi(tok);
        }
        free(s);
        *ids = out; *n = k;
        return 0;
    }
    if (o->prompt_file) {
        text = read_file(o->prompt_file, &len);
        if (!text) { fprintf(stderr, "cannot read %s\n", o->prompt_file); return -1; }
    } else {
        text = strdup(o->prompt ? o->prompt : "The capital of France is");
        len = strlen(text);
    }
    if (o->chat) {
        nn_chat_msg_t msgs[2];
        size_t k = 0;
        if (o->system) { msgs[k].role = "system"; msgs[k].content = o->system; k++; }
        msgs[k].role = "user"; msgs[k].content = text; k++;
        char *rendered = nn_chat_render(m, msgs, k, 1);
        if (!rendered) { fprintf(stderr, "chat template: %s\n", nn_last_error()); free(text); return -1; }
        free(text);
        text = rendered; len = strlen(text);
    }
    int rc = nn_tokenize(m, text, len, 1, ids, n);
    free(text);
    if (rc != NN_OK) { fprintf(stderr, "tokenize failed: %s\n", nn_last_error()); return -1; }
    return 0;
}

static void print_stats(const nn_stats_t *st, const char *prefix) {
    double pf_tps = st->prefill_ms > 0 ? st->prompt_tokens / (st->prefill_ms / 1e3) : 0;
    double de_tps = st->decode_ms > 0 && st->gen_tokens > 1 ? (st->gen_tokens - 1) / (st->decode_ms / 1e3) : 0;
    fprintf(stderr, "%sprefill: %lld tok in %.1f ms (%.1f tok/s) | decode: %lld tok in %.1f ms (%.1f tok/s) | ttft %.1f ms | "
            "dispatches/token %d | barriers/token %d | gpu %.2f ms/token | gpu_idle/token %.0f us | kv %.1f/%.1f MB | arena %.1f MB | load %.1f ms | rss %.0f MB\n",
            prefix, (long long)st->prompt_tokens, st->prefill_ms, pf_tps, (long long)st->gen_tokens, st->decode_ms, de_tps,
            st->ttft_ms, st->dispatches_per_token, st->barriers_per_token, st->gpu_ms_per_token, st->gpu_idle_us_per_token,
            st->kv_touched_bytes / 1e6, st->kv_reserved_bytes / 1e6, st->arena_bytes / 1e6, st->load_ms, rss_mb());
}

/* ---- pack / verify --------------------------------------------------------- */

static int cmd_pack(int argc, char **argv) {
    const char *dir = NULL, *out = NULL;
    int bits = 4, embed_bits = 0;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--bits") == 0 && i + 1 < argc) bits = atoi(argv[++i]);
        else if (strcmp(argv[i], "--embed-bits") == 0 && i + 1 < argc) embed_bits = atoi(argv[++i]);
        else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) out = argv[++i];
        else if (!dir) dir = argv[i];
    }
    if (!dir || !out) {
        fprintf(stderr, "usage: nomnom pack <ckpt_dir> [--bits {4,8}] [--embed-bits {4,8,16}] -o out.nnq\n");
        return 2;
    }
    char err[4096] = {0};
    nn_pack_stats_t stats;
    if (nn_pack_hf(dir, bits, embed_bits, out, err, sizeof err, &stats) != 0) {
        fprintf(stderr, "pack failed: %s\n", err);
        return 1;
    }
    printf("packed %s: %u tensors, %.1f MB\n", out, stats.n_tensors, stats.total_bytes / 1e6);
    return 0;
}

static int cmd_verify(int argc, char **argv) {
    if (argc < 1) { fprintf(stderr, "usage: nomnom verify <file.nnq>\n"); return 2; }
    char err[4096] = {0};
    if (nn_pack_verify(argv[0], err, sizeof err) != 0) { fprintf(stderr, "verify FAILED: %s\n", err); return 1; }
    return 0;
}

/* ---- run --------------------------------------------------------------------- */

typedef struct {
    FILE *out;
    int32_t ids[8192];
    int n_ids;
    char *text; size_t text_len, text_cap;
    double t_first;
    int quiet;
} stream_t;

static int on_token(void *user, int32_t id, const char *text, size_t len) {
    stream_t *s = user;
    if (s->t_first == 0) s->t_first = now_s();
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

static int cmd_run(int argc, char **argv) {
    cli_t o;
    if (parse_common(&o, argc, argv) != 0) {
        fprintf(stderr, "usage: nomnom run <file.nnq> --prompt <text>|--prompt-file <f>|--ids-file <f> [-n N] [--temp T] [--top-k K] "
                        "[--top-p P] [--min-p M] [--seed S] [--ctx C] [--chunk 512] [--chat] [--stats] [--json] [--gpu-serial] [--cpu-argmax]\n");
        return 2;
    }
    nn_model_t *m = NULL;
    if (nn_model_open(o.artifact, &o.open, &m) != NN_OK) { fprintf(stderr, "model load failed: %s\n", nn_last_error()); return 1; }
    nn_ctx_t *c = nn_ctx_new(m, 0);
    if (!c) { fprintf(stderr, "context: %s\n", nn_last_error()); return 1; }

    int32_t *ids = NULL; size_t n_ids = 0;
    if (load_prompt_ids(m, &o, &ids, &n_ids) != 0) return 1;

    stream_t s = { stdout, {0}, 0, NULL, 0, 0, 0, o.json };
    const double t0 = now_s();
    int rc = nn_generate(c, ids, n_ids, &o.gen, on_token, &s);
    const double t1 = now_s();
    if (rc != NN_OK && rc != NN_E_CTX) { fprintf(stderr, "\ngenerate failed: %s\n", nn_last_error()); return 1; }
    if (!o.json) { fputc('\n', stdout); fflush(stdout); }
    const nn_stats_t *st = nn_stats(c);
    if (o.json) {
        printf("{\"prompt_tokens\":%zu,\"gen_tokens\":%d,\"text\":", n_ids, s.n_ids);
        json_str(stdout, s.text ? s.text : "", s.text_len);
        printf(",\"ids\":[");
        for (int i = 0; i < s.n_ids; i++) printf("%s%d", i ? "," : "", s.ids[i]);
        printf("],\"prefill_ms\":%.3f,\"decode_ms\":%.3f,\"ttft_ms\":%.3f,\"wall_ms\":%.3f,\"decode_tps\":%.2f,"
               "\"dispatches_per_token\":%d,\"barriers_per_token\":%d,\"gpu_ms_per_token\":%.4f,\"gpu_idle_us\":%.1f,"
               "\"kv_touched_mb\":%.2f,\"kv_reserved_mb\":%.2f,\"arena_mb\":%.2f,\"load_ms\":%.1f,\"rss_mb\":%.1f}\n",
               st->prefill_ms, st->decode_ms, st->ttft_ms, (t1 - t0) * 1e3,
               st->gen_tokens > 1 ? (st->gen_tokens - 1) / (st->decode_ms / 1e3) : 0.0,
               st->dispatches_per_token, st->barriers_per_token, st->gpu_ms_per_token, st->gpu_idle_us_per_token,
               st->kv_touched_bytes / 1e6, st->kv_reserved_bytes / 1e6, st->arena_bytes / 1e6, st->load_ms, rss_mb());
    }
    if (o.stats || !o.json) {
        if (o.stats) print_stats(st, "");
        else fprintf(stderr, "[%.1f tok/s decode, %lld tokens, prefill %.0f ms, ttft %.0f ms]\n",
                     st->gen_tokens > 1 ? (st->gen_tokens - 1) / (st->decode_ms / 1e3) : 0.0,
                     (long long)st->gen_tokens, st->prefill_ms, st->ttft_ms);
    }
    if (o.show_ids) {
        fprintf(stderr, "[ids:");
        for (int i = 0; i < s.n_ids; i++) fprintf(stderr, " %d", s.ids[i]);
        fprintf(stderr, "]\n");
    }
    free(s.text); free(ids);
    nn_ctx_free(c);
    nn_model_close(m);
    return rc == NN_E_CTX ? 0 : 0;
}

/* ---- chat ---------------------------------------------------------------------- */

typedef struct { char *role; char *content; } turn_t;

static int cmd_chat(int argc, char **argv) {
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

        stream_t s = { stdout, {0}, 0, NULL, 0, 0, 0, 0 };
        int rc = nn_generate(c, ids + common, n_ids - common, &o.gen, on_token, &s);
        fputc('\n', stdout); fflush(stdout);
        if (rc != NN_OK && rc != NN_E_CTX) { fprintf(stderr, "generate failed: %s\n", nn_last_error()); return 1; }
        if (o.stats) print_stats(nn_stats(c), "");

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

/* ---- probe: logits and greedy ids for the correctness gate and parity ---------- */

static uint64_t fnv64(const void *p, size_t n) {
    const unsigned char *b = p;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

static void print_row(nn_model_t *m, const float *row, int64_t r) {
    const int64_t V = nn_model_vocab(m);
    int32_t top[8];
    for (int k = 0; k < 8; k++) {
        int32_t best = -1;
        for (int64_t i = 0; i < V; i++) {
            int taken = 0;
            for (int q = 0; q < k; q++) if (top[q] == i) taken = 1;
            if (taken) continue;
            if (best < 0 || row[i] > row[best]) best = (int32_t)i;
        }
        top[k] = best;
    }
    double mx = row[nn_argmax(row, V)], lse = 0;
    for (int64_t i = 0; i < V; i++) lse += exp((double)row[i] - mx);
    lse = log(lse) + mx;
    printf("{\"row\":%lld,\"fnv\":\"%016llx\",\"argmax\":%d,\"logsumexp\":%.5f,\"top\":[", (long long)r, (unsigned long long)fnv64(row, (size_t)V * 4), top[0], lse);
    for (int k = 0; k < 8; k++) printf("%s[%d,%.4f]", k ? "," : "", top[k], (double)row[top[k]]);
    printf("]}");
}

static int cmd_probe(int argc, char **argv) {
    cli_t o;
    const char *rows_arg = NULL, *logits_out = NULL;
    int argc2 = 0; char *argv2[64];
    for (int i = 0; i < argc && argc2 < 64; i++) {
        if (strcmp(argv[i], "--rows") == 0 && i + 1 < argc) rows_arg = argv[++i];
        else if (strcmp(argv[i], "--logits-out") == 0 && i + 1 < argc) logits_out = argv[++i];
        else argv2[argc2++] = argv[i];
    }
    if (parse_common(&o, argc2, argv2) != 0) {
        fprintf(stderr, "usage: nomnom probe <file.nnq> --prompt|--prompt-file|--ids-file ... [--rows 0,16,31|all] [-n 32] [--logits-out f.f32] [--gpu-serial] [--cpu-argmax]\n");
        return 2;
    }
    nn_model_t *m = NULL;
    if (nn_model_open(o.artifact, &o.open, &m) != NN_OK) { fprintf(stderr, "model load failed: %s\n", nn_last_error()); return 1; }
    nn_ctx_t *c = nn_ctx_new(m, 0);
    if (!c) { fprintf(stderr, "context: %s\n", nn_last_error()); return 1; }
    int32_t *ids = NULL; size_t n_ids = 0;
    if (load_prompt_ids(m, &o, &ids, &n_ids) != 0) return 1;
    const int64_t V = nn_model_vocab(m);

    const int want_all = rows_arg && (strcmp(rows_arg, "all") == 0 || logits_out);
    if (nn_prefill(c, ids, n_ids, want_all ? -1 : 0) != NN_OK) { fprintf(stderr, "prefill: %s\n", nn_last_error()); return 1; }
    printf("{\"prompt_tokens\":%zu,\"rows\":[", n_ids);
    if (want_all) {
        FILE *fo = logits_out ? fopen(logits_out, "wb") : NULL;
        for (size_t r = 0; r < n_ids; r++) {
            const float *row = nn_logits_row(c, r);
            if (fo) fwrite(row, 4, (size_t)V, fo);
        }
        if (fo) fclose(fo);
    }
    int first = 1;
    if (rows_arg && strcmp(rows_arg, "all") != 0) {
        char *spec = strdup(rows_arg);
        for (char *tok = strtok(spec, ","); tok; tok = strtok(NULL, ",")) {
            int64_t r = atoll(tok);
            if (r < 0 || (size_t)r >= n_ids) continue;
            const float *row = want_all ? nn_logits_row(c, (size_t)r) : (r + 1 == (int64_t)n_ids ? nn_logits(c) : NULL);
            if (!row) continue;
            if (!first) printf(",");
            print_row(m, row, r);
            first = 0;
        }
        free(spec);
    } else {
        print_row(m, nn_logits(c), (int64_t)n_ids - 1);
    }
    printf("],\"greedy\":[");
    stream_t s = { stdout, {0}, 0, NULL, 0, 0, 0, 1 };
    nn_gen_params_t gp = o.gen;
    gp.temp = 0; gp.ignore_eos = 1; gp.max_tokens = o.n_gen;
    if (nn_generate(c, NULL, 0, &gp, on_token, &s) != NN_OK) { fprintf(stderr, "generate: %s\n", nn_last_error()); return 1; }
    for (int i = 0; i < s.n_ids; i++) printf("%s%d", i ? "," : "", s.ids[i]);
    printf("],\"text\":");
    json_str(stdout, s.text ? s.text : "", s.text_len);
    printf("}\n");
    free(s.text); free(ids);
    nn_ctx_free(c);
    nn_model_close(m);
    return 0;
}

/* ---- bench ----------------------------------------------------------------------- */

static double median(double *v, int n) {
    for (int i = 1; i < n; i++) for (int j = i; j > 0 && v[j - 1] > v[j]; j--) { double t = v[j]; v[j] = v[j - 1]; v[j - 1] = t; }
    return n ? (n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2])) : 0;
}

static void synth_ids(int32_t *ids, int n, int64_t vocab) {
    uint64_t x = 0x243F6A8885A308D3ull;
    for (int i = 0; i < n; i++) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        ids[i] = (int32_t)(1000 + (x >> 33) % (uint64_t)(vocab > 60000 ? 50000 : vocab - 1000));
    }
}

static int bench_quiet(void *user, int32_t id, const char *text, size_t len) {
    (void)user; (void)id; (void)text; (void)len;
    return 0;
}

static int cmd_bench(int argc, char **argv) {
    cli_t o;
    int n_dec = 128, n_pf = 512, depth = 1800, reps = 3;
    int timeline = 0;
    int argc2 = 0; char *argv2[64];
    for (int i = 0; i < argc && argc2 < 64; i++) {
        if (strcmp(argv[i], "--decode") == 0 && i + 1 < argc) n_dec = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prefill") == 0 && i + 1 < argc) n_pf = atoi(argv[++i]);
        else if (strcmp(argv[i], "--depth") == 0 && i + 1 < argc) depth = atoi(argv[++i]);
        else if (strcmp(argv[i], "--reps") == 0 && i + 1 < argc) reps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--timeline") == 0) timeline = 1;
        else argv2[argc2++] = argv[i];
    }
    if (parse_common(&o, argc2, argv2) != 0) {
        fprintf(stderr, "usage: nomnom bench <file.nnq> [--decode 128] [--prefill 512] [--depth 1800] [--reps 3] [--json] [--temp T]\n");
        return 2;
    }
    if (o.open.ctx <= 0) o.open.ctx = depth + 256 > 4096 ? depth + 256 : 4096;
    const double t_open0 = now_s();
    struct stat st;
    stat(o.artifact, &st);
    const double weights_gb = (double)st.st_size / 1e9;
    nn_model_t *m = NULL;
    if (nn_model_open(o.artifact, &o.open, &m) != NN_OK) { fprintf(stderr, "model load failed: %s\n", nn_last_error()); return 1; }
    nn_ctx_t *c = nn_ctx_new(m, 0);
    if (!c) { fprintf(stderr, "context: %s\n", nn_last_error()); return 1; }
    const double load_ms = (now_s() - t_open0) * 1e3;
    const int64_t V = nn_model_vocab(m);
    int32_t *ids = malloc((size_t)(depth + n_pf + 8) * sizeof *ids);
    synth_ids(ids, depth + n_pf + 8, V);
    nn_gen_params_t gp = o.gen;
    gp.ignore_eos = 1;

    double dec[16], dd[16], pf[16], pf1800[16], ttft[16], idle[16], gpu_ms[16];
    int dispatches = 0;
    for (int r = 0; r <= reps && r < 16; r++) {
        nn_ctx_reset(c);
        nn_stats_t before = *nn_stats(c);
        gp.max_tokens = n_dec;
        if (nn_generate(c, ids, 4, &gp, bench_quiet, NULL) != NN_OK) { fprintf(stderr, "decode bench: %s\n", nn_last_error()); return 1; }
        const nn_stats_t *st = nn_stats(c);
        double toks = (double)(st->gen_tokens - before.gen_tokens) - 1;
        dec[r] = toks / ((st->decode_ms - before.decode_ms) / 1e3);
        idle[r] = st->gpu_idle_us_per_token;
        gpu_ms[r] = st->gpu_ms_per_token;
        dispatches = st->dispatches_per_token;

        nn_ctx_reset(c);
        before = *nn_stats(c);
        if (nn_prefill(c, ids, (size_t)n_pf, 0) != NN_OK) { fprintf(stderr, "prefill bench: %s\n", nn_last_error()); return 1; }
        st = nn_stats(c);
        pf[r] = n_pf / ((st->prefill_ms - before.prefill_ms) / 1e3);
        gp.max_tokens = 1;
        const double t_ttft0 = now_s();
        nn_ctx_reset(c);
        if (nn_generate(c, ids, (size_t)n_pf, &gp, bench_quiet, NULL) != NN_OK) { fprintf(stderr, "ttft bench: %s\n", nn_last_error()); return 1; }
        ttft[r] = (now_s() - t_ttft0) * 1e3;

        nn_ctx_reset(c);
        before = *nn_stats(c);
        if (nn_prefill(c, ids, (size_t)depth, 0) != NN_OK) { fprintf(stderr, "depth prefill: %s\n", nn_last_error()); return 1; }
        st = nn_stats(c);
        pf1800[r] = depth / ((st->prefill_ms - before.prefill_ms) / 1e3);
        before = *st;
        gp.max_tokens = 32;
        if (nn_generate(c, NULL, 0, &gp, bench_quiet, NULL) != NN_OK) { fprintf(stderr, "depth decode: %s\n", nn_last_error()); return 1; }
        st = nn_stats(c);
        toks = (double)(st->gen_tokens - before.gen_tokens) - 1;
        dd[r] = toks / ((st->decode_ms - before.decode_ms) / 1e3);
        if (!o.json) fprintf(stderr, "rep %d%s: decode %.1f tok/s | d%d %.1f | prefill %.1f | prefill%d %.1f | ttft %.1f ms | gpu %.3f ms/tok idle %.0f us\n",
                             r, r == 0 ? " (warm-up)" : "", dec[r], depth, dd[r], pf[r], depth, pf1800[r], ttft[r], gpu_ms[r], idle[r]);
    }
    const int n = reps < 16 ? reps : 15;
    double *d = dec + 1, *e = dd + 1, *p = pf + 1, *q = pf1800 + 1, *t = ttft + 1, *g = gpu_ms + 1, *id = idle + 1;
    printf("{\"decode_tps\":%.2f,\"decode_depth_tps\":%.2f,\"depth\":%d,\"prefill_tps\":%.2f,\"prefill_depth_tps\":%.2f,\"ttft_ms\":%.2f,"
           "\"rss_gb\":%.3f,\"footprint_gb\":%.3f,\"weights_gb\":%.3f,\"load_ms\":%.1f,\"gpu_idle_us\":%.1f,\"gpu_ms_per_token\":%.4f,\"dispatches_per_token\":%d,\"reps\":%d,"
           "\"decode_samples\":[",
           median(d, n), median(e, n), depth, median(p, n), median(q, n), median(t, n), rss_mb() / 1e3, footprint_mb() / 1e3, weights_gb, load_ms,
           median(id, n), median(g, n), dispatches, n);
    for (int r = 1; r <= n; r++) printf("%s%.2f", r > 1 ? "," : "", dec[r]);
    printf("],\"prefill_samples\":[");
    for (int r = 1; r <= n; r++) printf("%s%.2f", r > 1 ? "," : "", pf[r]);
    printf("]}\n");
    if (timeline) {
        double kt[NN_KERNEL_COUNT] = { 0 };
        int64_t nt = 0;
        nn_exec_kernel_timeline(c, kt, &nt);
        double total = 0;
        for (int k = 0; k < NN_KERNEL_COUNT; k++) {
            fprintf(stderr, "  %-20s %8.1f µs (includes per-CB overhead)\n", nn_kernel_name(k), kt[k]);
            total += kt[k];
        }
        fprintf(stderr, "  %-20s %8.1f µs total\n", "TOTAL", total);
    }
    free(ids);
    nn_ctx_free(c);
    nn_model_close(m);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "nomnom %s - usage: nomnom <pack|verify|run|chat|bench|probe> ...\n", NOMNOM_VERSION);
        return 2;
    }
    const char *cmd = argv[1];
    if (strcmp(cmd, "pack") == 0) return cmd_pack(argc - 2, argv + 2);
    if (strcmp(cmd, "verify") == 0) return cmd_verify(argc - 2, argv + 2);
    if (strcmp(cmd, "run") == 0) return cmd_run(argc - 2, argv + 2);
    if (strcmp(cmd, "chat") == 0) return cmd_chat(argc - 2, argv + 2);
    if (strcmp(cmd, "bench") == 0) return cmd_bench(argc - 2, argv + 2);
    if (strcmp(cmd, "serve") == 0) {
        nn_serve_opts_t so = { 0 };
        so.artifact = NULL; so.host = "127.0.0.1"; so.port = 8080; so.slots = 1; so.ctx = 4096;
        for (int i = 2; i < argc; i++) {
            if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) so.port = atoi(argv[++i]);
            else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) so.host = argv[++i];
            else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) so.ctx = atoll(argv[++i]);
            else if (strcmp(argv[i], "--slots") == 0 && i + 1 < argc) so.slots = atoi(argv[++i]);
            else if (!so.artifact) so.artifact = argv[i];
        }
        if (!so.artifact) { fprintf(stderr, "usage: nomnom serve <file.nnq> [--port 8080] [--host 127.0.0.1] [--ctx 4096] [--slots 1]\n"); return 2; }
        char err[1024];
        if (nn_serve(&so, err, sizeof err) != 0) { fprintf(stderr, "serve: %s\n", err); return 1; }
        return 0;
    }
    if (strcmp(cmd, "probe") == 0) return cmd_probe(argc - 2, argv + 2);
    fprintf(stderr, "nomnom: unknown command '%s'\n", cmd);
    return 2;
}
