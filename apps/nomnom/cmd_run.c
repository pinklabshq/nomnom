#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cli.h"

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

int cmd_run(int argc, char **argv) {
    cli_t o;
    if (parse_common(&o, argc, argv) != 0) {
        fprintf(stderr, "usage: nomnom run <file.nnq> --prompt <text>|--prompt-file <f>|--ids-file <f> [-n N] [--temp T] [--top-k K] "
                        "[--top-p P] [--min-p M] [--seed S] [--ctx C] [--chunk 512] [--chat] [--stats] [--json]\n");
        return 2;
    }
    nn_model_t *m = NULL;
    if (nn_model_open(o.artifact, &o.open, &m) != NN_OK) { fprintf(stderr, "model load failed: %s\n", nn_last_error()); return 1; }
    nn_ctx_t *c = nn_ctx_new(m, 0);
    if (!c) { fprintf(stderr, "context: %s\n", nn_last_error()); return 1; }

    int32_t *ids = NULL; size_t n_ids = 0;
    if (load_prompt_ids(m, &o, &ids, &n_ids) != 0) return 1;

    stream_t s = { stdout, {0}, 0, NULL, 0, 0, o.json };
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
               "\"kv_reserved_mb\":%.2f,\"weights_mb\":%.2f,\"load_ms\":%.1f,\"rss_mb\":%.1f}\n",
               st->prefill_ms, st->decode_ms, st->ttft_ms, (t1 - t0) * 1e3,
               st->gen_tokens > 1 ? (st->gen_tokens - 1) / (st->decode_ms / 1e3) : 0.0,
               st->kv_reserved_bytes / 1e6, st->weights_bytes / 1e6, st->load_ms, rss_mb());
    }
    if (o.stats || !o.json) {
        if (o.stats) print_stats(st);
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
    return 0;
}
