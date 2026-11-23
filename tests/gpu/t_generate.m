/* t_generate - the public text and generation API on the tiny random checkpoint (tools/ref/make_tiny.py)
 * converted together with the real Inkling-2-Mini tokenizer files.
 *
 * The tiny model's 500-token vocabulary covers only the first ids of the real tokenizer, so prompts are
 * id lists and the output is mostly byte tokens, which exercises UTF-8 withholding. Checks: the tokenizer
 * region loads and round-trips the chat template; greedy nn_generate equals nn_prefill plus repeated
 * argmax(nn_logits) decode steps, and its text equals nn_detokenize of its ids; max_tokens, callback stop,
 * continuation from the logits left behind, stop strings (including one split across tokens and one held
 * back to the end), the context end, sampling determinism, and that no callback text ends inside an
 * incomplete UTF-8 sequence. `nomnom ppl` must report the perplexity and top-1 accuracy of the same windows
 * scored through the public API. Exits 77 without the Python reference or the tokenizer files. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "nomnom/nomnom.h"

#define PY ".venv/bin/python"
#define N_PROMPT 8
#define N_GEN 24

static int fails;

#define CHECK(cond, ...)                                                                                               \
    do {                                                                                                               \
        printf((cond) ? "ok   - " : "FAIL - ");                                                                        \
        printf(__VA_ARGS__);                                                                                           \
        printf("\n");                                                                                                  \
        if (!(cond)) fails++;                                                                                          \
    } while (0)

static int sh(const char *cmd) {
    const int rc = system(cmd);
    if (rc != 0) fprintf(stderr, "command failed (%d): %s\n", rc, cmd);
    return rc;
}

static const int32_t prompt[N_PROMPT] = {1, 7, 42, 99, 3, 250, 17, 64};

typedef struct {
    int32_t ids[512];
    int n_ids, n_calls, flushes, stop_after, withheld;
    char text[8192];
    size_t len;
    size_t cut[512]; /* text offset after each token's callback */
} rec_t;

/* length of the valid UTF-8 sequence at s, 0 if there is none */
static size_t utf8_seq(const unsigned char *s, size_t n) {
    const unsigned c = s[0];
    if (c < 0x80) return 1;
    const size_t len = c >= 0xC2 && c <= 0xDF ? 2 : c >= 0xE0 && c <= 0xEF ? 3 : c >= 0xF0 && c <= 0xF4 ? 4 : 0;
    const unsigned lo = c == 0xE0 ? 0xA0 : c == 0xF0 ? 0x90 : 0x80, hi = c == 0xED ? 0x9F : c == 0xF4 ? 0x8F : 0xBF;
    if (!len || n < len || s[1] < lo || s[1] > hi) return 0;
    for (size_t i = 2; i < len; i++)
        if ((s[i] & 0xC0) != 0x80) return 0;
    return len;
}

/* token callbacks whose text ends inside a valid UTF-8 sequence of the whole output */
static int torn(const rec_t *r) {
    static char inside[8192];
    memset(inside, 0, r->len + 1);
    for (size_t i = 0; i < r->len;) {
        const size_t l = utf8_seq((const unsigned char *)r->text + i, r->len - i);
        for (size_t k = 1; k < l; k++) inside[i + k] = 1;
        i += l ? l : 1;
    }
    int n = 0;
    for (int i = 0; i < r->n_ids; i++) n += inside[r->cut[i]];
    return n;
}

static int record(void *user, int32_t id, const char *text, size_t len) {
    rec_t *r = user;
    r->n_calls++;
    if (id < 0) r->flushes++;
    if (id >= 0 && !len) r->withheld++;
    if (r->len + len < sizeof r->text) {
        memcpy(r->text + r->len, text, len);
        r->len += len;
    }
    if (id >= 0 && r->n_ids < 512) {
        r->cut[r->n_ids] = r->len;
        r->ids[r->n_ids++] = id;
    }
    return r->stop_after && id >= 0 && r->n_ids == r->stop_after;
}

static int gen(nn_ctx_t *c, const int32_t *p, size_t n, const nn_gen_params_t *gp, rec_t *r, int stop_after) {
    memset(r, 0, sizeof *r);
    r->stop_after = stop_after;
    return nn_generate(c, p, n, gp, record, r);
}

static char *detok(nn_model_t *m, const int32_t *ids, size_t n, size_t *len) {
    char *s = NULL;
    if (nn_detokenize(m, ids, n, &s, len) != NN_OK) return NULL;
    return s;
}

static void test_text(nn_model_t *m) {
    const nn_chat_msg_t msgs[] = {{"user", "Hello, world!"}};
    char *s = nn_chat_render(m, msgs, 1, NULL);
    CHECK(s && !strcmp(s, "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
                          "<|message_user|><|content_text|>Hello, world!<|end_message|>"),
          "chat render, default effort: %s", s ? s : nn_last_error());
    int32_t *ids = NULL;
    size_t n = 0, len = 0;
    CHECK(s && nn_tokenize(m, s, strlen(s), &ids, &n) == NN_OK && n > 4 && ids[0] == 200002 && ids[1] == 200004,
          "special tokens in text encode as themselves, nothing is added");
    char *back = s ? detok(m, ids, n, &len) : NULL;
    CHECK(back && len == strlen(s) && !strcmp(back, s), "detokenize round-trips the rendered chat");
    free(back);
    free(ids);
    free(s);
    const nn_chat_msg_t two[] = {{"system", "Be brief."}, {"user", "Hi"}, {"assistant", "Hello."}, {"user", "Bye"}};
    s = nn_chat_render(m, two, 4, "none");
    CHECK(s && !strcmp(s, "<|message_system|><|content_text|>Be brief.<|end_message|><|message_system|>"
                          "<|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>"
                          "Hi<|end_message|><|message_model|><|content_text|>Hello.<|end_message|>"
                          "<|content_model_end_sampling|><|message_user|><|content_text|>Bye<|end_message|>"),
          "assistant turns render as the model role; effort by name");
    free(s);
    s = nn_chat_render(m, msgs, 1, "0.25");
    CHECK(s && strstr(s, "Thinking effort level: 0.25<"), "numeric effort");
    free(s);
    CHECK(!nn_chat_render(m, msgs, 1, "extreme") && strstr(nn_last_error(), "extreme"), "unknown effort: %s",
          nn_last_error());
    const nn_chat_msg_t bad[] = {{"wizard", "x"}};
    CHECK(!nn_chat_render(m, bad, 1, NULL), "unknown role: %s", nn_last_error());
    CHECK(nn_tokenize(m, "\xff", 1, &ids, &n) == NN_E_TOK, "invalid UTF-8 is NN_E_TOK");
}

static void test_generate(nn_model_t *m, nn_ctx_t *c) {
    const int64_t vocab = nn_model_vocab(m);
    int32_t ref[N_GEN];
    nn_ctx_reset(c);
    nn_prefill(c, prompt, N_PROMPT, 0);
    for (int i = 0; i < N_GEN; i++) {
        ref[i] = nn_argmax(nn_logits(c), vocab);
        if (i + 1 < N_GEN) nn_decode_step(c, ref[i]);
    }
    size_t ref_len = 0;
    char *ref_text = detok(m, ref, N_GEN, &ref_len);

    rec_t r;
    nn_gen_params_t gp = {.max_tokens = N_GEN};
    nn_ctx_reset(c);
    int rc = gen(c, prompt, N_PROMPT, &gp, &r, 0);
    CHECK(rc == NN_OK && r.n_ids == N_GEN && !memcmp(r.ids, ref, sizeof ref),
          "greedy ids equal prefill + argmax decode");
    CHECK(r.flushes == 1 && r.n_calls == N_GEN + 1, "one callback per token, then one flush");
    CHECK(nn_ctx_pos(c) == N_PROMPT + N_GEN - 1, "every token but the last is run: pos %lld", (long long)nn_ctx_pos(c));
    CHECK(ref_text && r.len == ref_len && !memcmp(r.text, ref_text, ref_len), "streamed text equals nn_detokenize");
    CHECK(torn(&r) == 0, "no token's text ends inside a UTF-8 sequence");

    gp.max_tokens = 1;
    nn_ctx_reset(c);
    rc = gen(c, prompt, N_PROMPT, &gp, &r, 0);
    CHECK(rc == NN_OK && r.n_ids == 1 && r.ids[0] == ref[0] && nn_ctx_pos(c) == N_PROMPT, "max_tokens 1");

    gp.max_tokens = 0;
    nn_ctx_reset(c);
    rc = gen(c, prompt, N_PROMPT, &gp, &r, 5);
    CHECK(rc == NN_OK && r.n_ids == 5 && !memcmp(r.ids, ref, 5 * sizeof *ref) && r.flushes == 1 &&
              nn_ctx_pos(c) == N_PROMPT + 4,
          "callback stop after 5 tokens");
    gp.max_tokens = 3;
    rc = gen(c, NULL, 0, &gp, &r, 0);
    CHECK(rc == NN_OK && r.n_ids == 3 && !memcmp(r.ids, ref + 4, 3 * sizeof *ref),
          "continuing redraws the last token, then goes on");

    /* a stop string over a token boundary, whose first occurrence in the text is at that boundary */
    size_t piece_end[N_GEN], off = 0;
    for (int i = 0; i < N_GEN; i++) {
        size_t l = 0;
        char *p = detok(m, ref + i, 1, &l);
        free(p);
        piece_end[i] = off += l;
    }
    char stop[8] = "";
    int k_stop = -1;
    for (int k = 0; k + 1 < N_GEN && k_stop < 0 && ref_text; k++) {
        const size_t b = piece_end[k], a0 = k ? piece_end[k - 1] : 0;
        const size_t a = b - a0 >= 2 ? 2 : b - a0, z = piece_end[k + 1] - b >= 2 ? 2 : piece_end[k + 1] - b;
        if (!a || !z) continue;
        int ascii = 1;
        for (size_t i = b - a; i < b + z; i++) ascii &= ref_text[i] > 0x20 && ref_text[i] < 0x7F;
        if (!ascii) continue;
        memcpy(stop, ref_text + b - a, a + z);
        stop[a + z] = 0;
        const char *first = memmem(ref_text, ref_len, stop, a + z);
        if (first == ref_text + b - a) k_stop = k + 1;
    }
    CHECK(k_stop > 0, "found a stop string split across tokens %d and %d: \"%s\"", k_stop - 1, k_stop, stop);
    if (k_stop > 0) {
        const char *stops[] = {"never appears", stop};
        gp = (nn_gen_params_t){.max_tokens = N_GEN, .stop = stops, .n_stop = 2};
        nn_ctx_reset(c);
        rc = gen(c, prompt, N_PROMPT, &gp, &r, 0);
        const size_t want = (size_t)(strstr(ref_text, stop) - ref_text);
        CHECK(rc == NN_OK && r.n_ids == k_stop + 1 && r.len == want && !memcmp(r.text, ref_text, want),
              "split stop string: %d tokens, text cut just before it (%zu bytes)", r.n_ids, r.len);
    }
    /* a stop string whose first byte ends the output stays withheld until the final flush */
    if (ref_text && ref_len) {
        const char tail[] = {ref_text[ref_len - 1], '\x01', 0};
        const char *stops[] = {tail};
        gp = (nn_gen_params_t){.max_tokens = N_GEN, .stop = stops, .n_stop = 1};
        nn_ctx_reset(c);
        rc = gen(c, prompt, N_PROMPT, &gp, &r, 0);
        CHECK(rc == NN_OK && r.n_ids == N_GEN && r.len == ref_len && !memcmp(r.text, ref_text, ref_len),
              "a held-back stop prefix is released at the end");
    }
    free(ref_text);

    /* sampling: same seed, same ids; text still equals the detokenized ids; UTF-8 withheld until complete */
    int withheld = 0, n_torn = 0, same = 1, text_ok = 1;
    for (uint64_t seed = 1; seed <= 12; seed++) {
        rec_t a, b;
        gp = (nn_gen_params_t){.temp = 1.0f, .top_k = 200, .seed = seed, .max_tokens = 64};
        nn_ctx_reset(c);
        gen(c, prompt, N_PROMPT, &gp, &a, 0);
        nn_ctx_reset(c);
        gen(c, prompt, N_PROMPT, &gp, &b, 0);
        same &= a.n_ids == b.n_ids && !memcmp(a.ids, b.ids, (size_t)a.n_ids * sizeof *a.ids);
        size_t l = 0;
        char *t = detok(m, a.ids, (size_t)a.n_ids, &l);
        text_ok &= t && l == a.len && !memcmp(t, a.text, l);
        free(t);
        withheld += a.withheld;
        n_torn += torn(&a);
    }
    CHECK(same, "sampling is deterministic per seed");
    CHECK(text_ok, "sampled text equals nn_detokenize of the sampled ids");
    CHECK(withheld > 0 && n_torn == 0, "%d tokens withheld for incomplete UTF-8, %d torn sequences", withheld, n_torn);

    gp = (nn_gen_params_t){.rep_penalty = 1.5f, .freq_penalty = 0.5f, .penalty_last_n = 16, .max_tokens = 32};
    rec_t a, b;
    nn_ctx_reset(c);
    gen(c, prompt, N_PROMPT, &gp, &a, 0);
    nn_ctx_reset(c);
    gen(c, prompt, N_PROMPT, &gp, &b, 0);
    CHECK(a.n_ids == 32 && b.n_ids == 32 && !memcmp(a.ids, b.ids, sizeof a.ids[0] * 32), "penalized greedy runs");
    gp = (nn_gen_params_t){.rep_penalty = 1.5f, .max_tokens = N_GEN};
    nn_ctx_reset(c);
    gen(c, prompt, N_PROMPT, &gp, &a, 0);
    CHECK(!memcmp(a.ids, ref, sizeof ref), "a penalty with penalty_last_n 0 changes nothing");
}

static void test_ctx_end(const char *nnq) {
    const nn_open_opts_t o = {.ctx = 16};
    nn_model_t *m = NULL;
    if (nn_model_open(nnq, &o, &m) != NN_OK) {
        CHECK(0, "open with ctx 16: %s", nn_last_error());
        return;
    }
    nn_ctx_t *c = nn_ctx_new(m);
    rec_t r;
    int rc = gen(c, prompt, N_PROMPT, NULL, &r, 0);
    CHECK(rc == NN_E_CTX && r.n_ids == 16 - N_PROMPT + 1 && r.flushes == 1 && nn_ctx_pos(c) == 16,
          "NULL params run greedy to the context end: %d tokens, rc %d", r.n_ids, rc);
    int32_t long_prompt[20] = {0};
    nn_ctx_reset(c);
    rc = gen(c, long_prompt, 20, NULL, &r, 0);
    CHECK(rc == NN_E_CTX && r.n_calls == 0, "a prompt over the context is NN_E_CTX before any callback");
    const nn_gen_params_t bad[] = {{.temp = -1},
                                   {.temp = NAN},
                                   {.top_k = -1},
                                   {.top_p = 1.5f},
                                   {.min_p = -0.1f},
                                   {.rep_penalty = -1},
                                   {.rep_penalty = INFINITY},
                                   {.penalty_last_n = -1},
                                   {.max_tokens = -1}};
    int rejected = 1;
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        nn_ctx_reset(c);
        rejected &= gen(c, prompt, N_PROMPT, &bad[i], &r, 0) == NN_E_ARG && r.n_calls == 0 && nn_ctx_pos(c) == 0;
    }
    CHECK(rejected, "parameters outside their ranges are NN_E_ARG before the prompt runs");
    nn_ctx_free(c);
    nn_model_close(m);
}

/* `nomnom ppl` on digits, which the tiny vocabulary covers byte by byte, against the same windows scored here */
static void test_ppl(const char *cli, const char *nnq, const char *dir) {
    enum { CTX = 16, CHUNK = 8, LINES = 40 };
    char path[1100], cmd[4096], out[1024] = {0}, text[LINES * 2 + 1];
    for (int i = 0; i < LINES; i++) {
        text[2 * i] = (char)('0' + (i * 7) % 10);
        text[2 * i + 1] = '\n';
    }
    text[2 * LINES] = 0;
    snprintf(path, sizeof path, "%s/ppl.txt", dir);
    FILE *f = fopen(path, "w");
    if (!f || fputs(text, f) < 0 || fclose(f)) {
        CHECK(0, "write %s", path);
        return;
    }
    snprintf(cmd, sizeof cmd, "'%s' ppl '%s' '%s' --ctx %d --chunk %d --json", cli, nnq, path, CTX, CHUNK);
    FILE *p = popen(cmd, "r");
    const size_t got = p ? fread(out, 1, sizeof out - 1, p) : 0;
    const int rc = p ? pclose(p) : -1;
    double nll = NAN, ppl = NAN, top1 = NAN;
    long long evaluated = -1;
    const char *a = strstr(out, "\"evaluated\":"), *b = strstr(out, "\"mean_nll\":"), *c = strstr(out, "\"ppl\":"),
               *d = strstr(out, "\"top1\":");
    if (a && b && c && d) {
        sscanf(a + 12, "%lld", &evaluated);
        sscanf(b + 11, "%lf", &nll);
        sscanf(c + 6, "%lf", &ppl);
        sscanf(d + 7, "%lf", &top1);
    }
    CHECK(rc == 0 && got && isfinite(nll) && isfinite(ppl) && fabs(ppl - exp(nll)) < 1e-3 * ppl,
          "nomnom ppl runs and reports a finite perplexity: %s", out);

    const nn_open_opts_t o = {.ctx = CTX, .chunk = CHUNK};
    nn_model_t *m = NULL;
    nn_ctx_t *cx = NULL;
    int32_t *ids = NULL;
    size_t n = 0;
    if (nn_model_open(nnq, &o, &m) != NN_OK || !(cx = nn_ctx_new(m)) ||
        nn_tokenize(m, text, strlen(text), &ids, &n) != NN_OK) {
        CHECK(0, "ppl reference setup: %s", nn_last_error());
        nn_ctx_free(cx);
        nn_model_close(m);
        return;
    }
    const int64_t V = nn_model_vocab(m);
    double sum = 0;
    long long cnt = 0, hit = 0;
    for (size_t w0 = 0; w0 + 1 < n; w0 += CTX) {
        const size_t len = n - w0 < CTX ? n - w0 : CTX;
        nn_ctx_reset(cx);
        if (nn_prefill(cx, ids + w0, len, 1) != NN_OK) break;
        for (size_t i = 0; i + 1 < len; i++) {
            const float *x = nn_logits_row(cx, i);
            double mx = -INFINITY, z = 0;
            for (int64_t k = 0; k < V; k++) mx = fmax(mx, x[k]);
            for (int64_t k = 0; k < V; k++) z += exp(x[k] - mx);
            sum += log(z) + mx - x[ids[w0 + i + 1]];
            hit += nn_argmax(x, V) == ids[w0 + i + 1];
            cnt++;
        }
    }
    CHECK(evaluated == cnt && fabs(nll - sum / cnt) < 1e-5 && fabs(top1 - (double)hit / cnt) < 1e-5,
          "ppl matches windows of %d scored through the API: %lld rows, mean nll %.6f vs %.6f, top-1 %.4f vs %.4f", CTX,
          cnt, nll, sum / cnt, top1, (double)hit / cnt);
    free(ids);
    nn_ctx_free(cx);
    nn_model_close(m);
}

int main(int argc, char **argv) {
    (void)argc;
    const char *dir = getenv("NOMNOM_INKLING_DIR");
    char def[1024], tok[1200], build[1024], cli[1100], ckpt[1100], nnq[1100], bare[1100], cmd[8192];
    if (!dir) {
        snprintf(def, sizeof def, "%s/models/inkling-2-mini", getenv("HOME") ? getenv("HOME") : "");
        dir = def;
    }
    snprintf(tok, sizeof tok, "%s/tiktoken/tokenizer.model", dir);
    if (access(PY, X_OK) != 0 || access("tools/ref/make_tiny.py", R_OK) != 0 || access(tok, R_OK) != 0) {
        printf("t_generate: needs %s, tools/ref and %s; skipped\n", PY, tok);
        return 77;
    }
    snprintf(build, sizeof build, "%s", argv[0]);
    for (int up = 0; up < 2; up++) {
        char *sl = strrchr(build, '/');
        if (sl) *sl = 0;
        else snprintf(build, sizeof build, ".");
    }
    snprintf(cli, sizeof cli, "%s/nomnom", build);
    snprintf(ckpt, sizeof ckpt, "%s/tests/generate_tiny", build);
    snprintf(nnq, sizeof nnq, "%s/tests/generate_tiny.nnq", build);
    snprintf(bare, sizeof bare, "%s/tests/generate_tiny_notok.nnq", build);
    if (access(cli, X_OK) != 0) {
        fprintf(stderr, "t_generate: CLI %s not built\n", cli);
        return 1;
    }
    snprintf(
        cmd, sizeof cmd,
        "set -e; d='%s'; if [ ! -f \"$d/model.safetensors\" ]; then rm -rf \"$d\" \"$d.tmp\"; mkdir -p \"$d.tmp\"; " PY
        " tools/ref/make_tiny.py --out \"$d.tmp\" --no-check >/dev/null; mv \"$d.tmp\" \"$d\"; fi; "
        "'%s' convert \"$d\" -o '%s' --quant native >/dev/null; "
        "for f in tiktoken tokenizer_config.json generation_config.json; do ln -sfn '%s'/$f \"$d\"/$f; done; "
        "'%s' convert \"$d\" -o '%s' --quant native >/dev/null; "
        "rm -f \"$d\"/tiktoken \"$d\"/tokenizer_config.json \"$d\"/generation_config.json",
        ckpt, cli, bare, dir, cli, nnq);
    if (sh(cmd)) return 1;

    nn_model_t *m = NULL;
    if (nn_model_open(bare, NULL, &m) != NN_OK) {
        CHECK(0, "open without a tokenizer: %s", nn_last_error());
    } else {
        int32_t *ids = NULL;
        size_t n = 0;
        const nn_chat_msg_t msgs[] = {{"user", "x"}};
        CHECK(nn_tokenize(m, "x", 1, &ids, &n) == NN_E_UNSUPPORTED && strstr(nn_last_error(), "tokenizer"),
              "no tokenizer region: %s", nn_last_error());
        CHECK(!nn_chat_render(m, msgs, 1, NULL), "no tokenizer region: chat render fails");
        nn_ctx_t *c = nn_ctx_new(m);
        const nn_gen_params_t gp = {.max_tokens = 4};
        rec_t r;
        CHECK(c && gen(c, prompt, N_PROMPT, &gp, &r, 0) == NN_OK && r.n_ids == 4 && r.len == 0,
              "no tokenizer region: generation still yields ids");
        nn_ctx_free(c);
        nn_model_close(m);
    }

    if (nn_model_open(nnq, NULL, &m) != NN_OK) {
        CHECK(0, "open %s: %s", nnq, nn_last_error());
    } else {
        nn_ctx_t *c = nn_ctx_new(m);
        test_text(m);
        test_generate(m, c);
        nn_ctx_free(c);
        nn_model_close(m);
    }
    test_ctx_end(nnq);
    snprintf(def, sizeof def, "%s/tests", build);
    test_ppl(cli, nnq, def);
    printf("t_generate: %s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
