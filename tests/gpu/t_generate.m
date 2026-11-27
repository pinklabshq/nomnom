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
 * scored through the public API. nn_ctx_copy must let a context continue another's prompt bit for bit, from
 * the source's logits or with more tokens, and
 * `nomnom serve` must answer a request that extends a cached prompt as it does without the cache, prefilling
 * only the new tokens, and end a stream that asks for usage with the usage chunk. Exits 77 without the
 * Python reference or the tokenizer files. */
#include <arpa/inet.h>
#include <fcntl.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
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

/* The experimental proxy must reproduce greedy decoding exactly at K = 64 on the tiny fixture, while a
 * file without the proxy refuses the knob instead of silently taking the slow path. */
static void test_unembed_proxy(const char *proxy_nnq, const char *plain_nnq, const char *augmented_nnq) {
    nn_model_t *m = NULL;
    setenv("NOMNOM_EXP_UNEMBED_PROXY", "64", 1);
    const int missing = nn_model_open(plain_nnq, NULL, &m);
    CHECK(missing != NN_OK && !m && strstr(nn_last_error(), "unembed.proxy_u2h"),
          "a q4 file without the proxy refuses NOMNOM_EXP_UNEMBED_PROXY: %s", nn_last_error());
    unsetenv("NOMNOM_EXP_UNEMBED_PROXY");

    nn_model_t *a = NULL, *b = NULL;
    if (nn_model_open(proxy_nnq, NULL, &a) != NN_OK) {
        CHECK(0, "open proxy fixture with the knob off: %s", nn_last_error());
        return;
    }
    setenv("NOMNOM_EXP_UNEMBED_PROXY", "64", 1);
    const int orc = nn_model_open(proxy_nnq, NULL, &b);
    unsetenv("NOMNOM_EXP_UNEMBED_PROXY");
    if (orc != NN_OK) {
        CHECK(0, "open proxy fixture with NOMNOM_EXP_UNEMBED_PROXY=64: %s", nn_last_error());
        nn_model_close(a);
        return;
    }
    nn_ctx_t *ca = nn_ctx_new(a), *cb = nn_ctx_new(b);
    rec_t ra, rb;
    const nn_gen_params_t gp = {.max_tokens = 96};
    const int rc1 = ca ? gen(ca, prompt, N_PROMPT, &gp, &ra, 0) : -1;
    const int rc2 = cb ? gen(cb, prompt, N_PROMPT, &gp, &rb, 0) : -1;
    CHECK(rc1 == NN_OK && rc2 == NN_OK && ra.n_ids == 96 && rb.n_ids == 96 &&
              !memcmp(ra.ids, rb.ids, sizeof(int32_t) * 96),
          "greedy generation with NOMNOM_EXP_UNEMBED_PROXY=64 equals the full unembedding for 96 tokens");
    const float *la = ca ? nn_logits(ca) : NULL, *lb = cb ? nn_logits(cb) : NULL;
    CHECK(la && lb && !memcmp(la, lb, (size_t)nn_model_vocab(a) * sizeof(float)),
          "nn_logits after proxy generation is the exact full unembedding");

    nn_model_t *am = NULL;
    setenv("NOMNOM_EXP_UNEMBED_PROXY", "64", 1);
    const int arc = nn_model_open(augmented_nnq, NULL, &am);
    unsetenv("NOMNOM_EXP_UNEMBED_PROXY");
    nn_ctx_t *ac = am ? nn_ctx_new(am) : NULL;
    rec_t arr;
    const nn_gen_params_t agp = {.max_tokens = 24};
    const int grc = ac ? gen(ac, prompt, N_PROMPT, &agp, &arr, 0) : -1;
    CHECK(arc == NN_OK && grc == NN_OK && arr.n_ids == 24 && !memcmp(arr.ids, ra.ids, sizeof(int32_t) * 24),
          "--add-proxy output runs the same greedy tokens");
    nn_ctx_free(ac);
    nn_model_close(am);
    nn_ctx_free(ca);
    nn_ctx_free(cb);
    nn_model_close(a);
    nn_model_close(b);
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

/* a prompt prefilled in one context and continued in a copy equals the whole prompt in a third, bit for bit
 * (chunk 1 runs prompts token by token), and the source context is untouched by the copy's generation */
static void test_copy(const char *nnq) {
    const nn_open_opts_t o = {.ctx = 128, .chunk = 1};
    nn_model_t *m = NULL, *other = NULL;
    if (nn_model_open(nnq, &o, &m) != NN_OK || nn_model_open(nnq, &o, &other) != NN_OK) {
        CHECK(0, "open for nn_ctx_copy: %s", nn_last_error());
        nn_model_close(m);
        return;
    }
    nn_ctx_t *a = nn_ctx_new(m), *b = nn_ctx_new(m), *full = nn_ctx_new(m), *foreign = nn_ctx_new(other);
    int32_t ids[48];
    for (int i = 0; i < 48; i++) ids[i] = (int32_t)((i * 37 + 5) % 400);
    const size_t V = (size_t)nn_model_vocab(m);
    const nn_gen_params_t gp = {.max_tokens = 16, .ignore_eos = 1};
    rec_t ra, rb;
    int rc = a && b && full && foreign ? nn_prefill(a, ids, 40, 0) : NN_E_GPU;
    if (rc == NN_OK) rc = nn_ctx_copy(b, a);
    CHECK(rc == NN_OK && nn_ctx_pos(b) == 40 && nn_logits(b) && !memcmp(nn_logits(b), nn_logits(a), V * 4) &&
              nn_logits_row(b, 39) == nn_logits(b),
          "copy: position and the source's logits");
    rec_t rcopy, rsrc;
    nn_ctx_t *cont = rc == NN_OK ? nn_ctx_new(m) : NULL;
    int crc = cont ? nn_ctx_copy(cont, a) : NN_E_GPU;
    if (crc == NN_OK) crc = gen(cont, NULL, 0, &gp, &rcopy, 0);
    if (crc == NN_OK) crc = gen(full, ids, 40, &gp, &rsrc, 0);
    CHECK(crc == NN_OK && rcopy.n_ids == 16 && rsrc.n_ids == 16 && !memcmp(rcopy.ids, rsrc.ids, sizeof rsrc.ids[0] * 16),
          "copy: generation continues from the copied logits without a prompt: %s", nn_last_error());
    nn_ctx_free(cont);
    nn_ctx_reset(full);
    if (rc == NN_OK) rc = nn_prefill(b, ids + 40, 8, 0);
    if (rc == NN_OK) rc = nn_prefill(full, ids, 48, 0);
    CHECK(rc == NN_OK && !memcmp(nn_logits(b), nn_logits(full), V * 4), "copy + suffix == whole prompt, bit for bit");
    if (rc == NN_OK) rc = gen(b, NULL, 0, &gp, &rb, 0);
    if (rc == NN_OK) rc = gen(full, NULL, 0, &gp, &ra, 0);
    CHECK(rc == NN_OK && rb.n_ids == 16 && !memcmp(ra.ids, rb.ids, sizeof ra.ids[0] * 16),
          "copy: the same greedy tokens");
    nn_ctx_reset(full);
    if (rc == NN_OK) rc = nn_prefill(full, ids, 48, 0);
    if (rc == NN_OK) rc = nn_prefill(a, ids + 40, 8, 0);
    CHECK(rc == NN_OK && !memcmp(nn_logits(a), nn_logits(full), V * 4), "copy: the source is unchanged");
    CHECK(nn_ctx_copy(a, a) == NN_E_ARG && nn_ctx_copy(NULL, a) == NN_E_ARG && nn_ctx_copy(foreign, a) == NN_E_ARG,
          "copy: same, NULL and foreign contexts rejected");
    nn_ctx_free(foreign);
    nn_ctx_free(full);
    nn_ctx_free(b);
    nn_ctx_free(a);
    nn_model_close(other);
    nn_model_close(m);
}

/* one HTTP exchange with the server at port: the response, NUL-terminated, in out */
static int http_post(int port, const char *path, const char *body, char *out, size_t cap) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port)};
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (fd < 0 || connect(fd, (struct sockaddr *)&a, sizeof a) != 0) {
        if (fd >= 0) close(fd);
        return -1;
    }
    char head[256];
    const int hl = snprintf(head, sizeof head, "%s %s HTTP/1.1\r\nContent-Length: %zu\r\n\r\n", body ? "POST" : "GET",
                            path, body ? strlen(body) : 0);
    int rc = send(fd, head, (size_t)hl, 0) == hl && (!body || send(fd, body, strlen(body), 0) == (ssize_t)strlen(body))
                 ? 0
                 : -1;
    size_t n = 0;
    for (ssize_t k; rc == 0 && n + 1 < cap && (k = recv(fd, out + n, cap - 1 - n, 0)) > 0;) n += (size_t)k;
    out[n] = 0;
    close(fd);
    return rc;
}

/* the integer after key in s, -1 when absent */
static long json_int(const char *s, const char *key) {
    const char *p = strstr(s, key);
    return p ? strtol(p + strlen(key), NULL, 10) : -1;
}

/* the raw (escaped) string after "text":" in s, into out */
static void json_text(const char *s, char *out, size_t cap) {
    const char *p = strstr(s, "\"text\":\""), *e = p ? strstr(p, "\",\"finish_reason\"") : NULL;
    const size_t n = p && e ? (size_t)(e - p) : 0;
    snprintf(out, cap, "%.*s", (int)(n < cap ? n : cap - 1), p ? p : "");
}

/* nomnom serve with its prompt caches: B, then A (a prefix of B), then B again, which must start
 * from A's cached context and answer as the first time; A's second run uses the disk snapshot */
static void test_serve_cache(const char *cli, const char *nnq, const char *dir) {
    char port_s[16], log[1200], prefix[1200], clean[1400], a[1024], b[1100], exact[600], body[2048], r1[16384],
        r2[16384], r3[16384], t1[8192], t3[8192];
    const int port = 20000 + (int)(getpid() % 20000);
    snprintf(port_s, sizeof port_s, "%d", port);
    snprintf(log, sizeof log, "%s/t_generate_serve.log", dir);
    snprintf(prefix, sizeof prefix, "%s/t_generate_prefix", dir);
    snprintf(clean, sizeof clean, "rm -rf '%s'", prefix);
    if (sh(clean) != 0) return;
    char *const argv[] = {(char *)cli, "serve",      (char *)nnq, "--port",         port_s, "--ctx",
                          "1024",      "--parallel", "3",         "--prefix-cache", prefix, NULL};
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 2, log, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    pid_t pid;
    if (posix_spawn(&pid, cli, &fa, NULL, argv, NULL) != 0) {
        CHECK(0, "serve: could not start %s", cli);
        return;
    }
    posix_spawn_file_actions_destroy(&fa);
    int up = 0;
    for (int i = 0; i < 200 && !up; i++) {
        up = http_post(port, "/health", NULL, r1, sizeof r1) == 0 && strstr(r1, "\"ok\"");
        if (!up) usleep(50000);
    }
    size_t n = 0;
    for (int i = 0; i < 300; i++) n += (size_t)snprintf(a + n, sizeof a - n, "%s%c", i ? "," : "", "abcdefgh"[i % 8]);
    snprintf(b, sizeof b, "%s,z,y", a);
    snprintf(body, sizeof body, "{\"prompt\":\"%s\",\"max_tokens\":20}", b);
    int ok = up && http_post(port, "/v1/completions", body, r1, sizeof r1) == 0;
    snprintf(body, sizeof body, "{\"prompt\":\"%s\",\"max_tokens\":20}", a);
    ok = ok && http_post(port, "/v1/completions", body, r2, sizeof r2) == 0;
    snprintf(body, sizeof body, "{\"prompt\":\"%s\",\"max_tokens\":20}", b);
    ok = ok && http_post(port, "/v1/completions", body, r3, sizeof r3) == 0;
    json_text(r1, t1, sizeof t1);
    json_text(r3, t3, sizeof t3);
    const long pa = json_int(r2, "\"prompt_tokens\":"), c1 = json_int(r1, "\"cached_tokens\":"),
               c2 = json_int(r2, "\"cached_tokens\":"), c3 = json_int(r3, "\"cached_tokens\":");
    CHECK(ok && t1[0] && !strcmp(t1, t3) && json_int(r1, "\"completion_tokens\":") == 20,
          "serve: a request after a cached prefix answers as without it");
    const long disk = pa / 512 * 512;
    CHECK(ok && c1 == 0 && pa > 512 && c3 == pa && json_int(r3, "\"prompt_tokens\":") > pa,
          "serve: only the new tokens are prefilled (cached %ld of the first request, %ld of the last, prefix %ld)", c1,
          c3, pa);
    CHECK(c2 == disk && disk >= 512, "serve: the disk prefix cache hit its longest 512-token boundary (%ld of %ld)", c2,
          pa);
    memcpy(exact, a, 512);
    exact[512] = 0;
    snprintf(body, sizeof body, "{\"prompt\":\"%s\",\"max_tokens\":4}", exact);
    ok = ok && http_post(port, "/v1/completions", body, r2, sizeof r2) == 0;
    CHECK(ok && json_int(r2, "\"prompt_tokens\":") == 512 && json_int(r2, "\"cached_tokens\":") == 512 &&
              json_int(r2, "\"completion_tokens\":") == 4,
          "serve: a prompt exactly at a disk boundary starts generating without prefill");
    snprintf(body, sizeof body,
             "{\"prompt\":\"a,b\",\"max_tokens\":4,\"stream\":true,\"stream_options\":{\"include_usage\":true},"
             "\"tools\":[]}");
    ok = up && http_post(port, "/v1/completions", body, r1, sizeof r1) == 0;
    const char *usage = strstr(r1, "\"choices\":[],\"usage\":"), *done = strstr(r1, "data: [DONE]");
    CHECK(ok && usage && done && usage < done && json_int(usage, "\"completion_tokens\":") == 4,
          "serve: a stream with include_usage ends with the usage chunk before [DONE]");
    kill(pid, SIGINT);
    int st = 0;
    waitpid(pid, &st, 0);
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0, "serve: exits cleanly on SIGINT");
}

typedef struct {
    int port, rc;
    const char *body;
    char *out;
    size_t cap;
} post_job_t;

static void *post_one(void *p) {
    post_job_t *j = p;
    j->rc = http_post(j->port, "/v1/completions", j->body, j->out, j->cap);
    return NULL;
}

/* two requests admitted together with SPEC on answer as the same requests run one after another */
static void test_serve_spec(const char *cli, const char *nnq, const char *dir) {
    char port_s[16], log[1200], pa[1024], pb[1024], ba[1400], bb[1400], ra[16384], rb[16384], sa[16384], sb[16384],
        ta[8192], tb[8192], ua[8192], ub[8192], health[256];
    const int port = 21000 + (int)(getpid() % 20000);
    snprintf(port_s, sizeof port_s, "%d", port);
    snprintf(log, sizeof log, "%s/t_generate_serve_spec.log", dir);
    char *const argv[] = {(char *)cli, "serve", (char *)nnq, "--port", port_s, "--ctx", "1024", "--parallel", "2", NULL};
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 2, log, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    setenv("NOMNOM_EXP_SPEC", "1", 1);
    setenv("NOMNOM_EXP_SPEC_MIN", "0", 1);
    pid_t pid;
    extern char **environ;
    const int spawned = posix_spawn(&pid, cli, &fa, NULL, argv, environ) == 0;
    unsetenv("NOMNOM_EXP_SPEC");
    unsetenv("NOMNOM_EXP_SPEC_MIN");
    posix_spawn_file_actions_destroy(&fa);
    if (!spawned) {
        CHECK(0, "serve spec: could not start %s", cli);
        return;
    }
    int up = 0;
    for (int i = 0; i < 200 && !up; i++) {
        up = http_post(port, "/health", NULL, health, sizeof health) == 0 && strstr(health, "\"ok\"");
        if (!up) usleep(50000);
    }
    size_t na = 0, nb = 0;
    for (int i = 0; i < 220; i++) na += (size_t)snprintf(pa + na, sizeof pa - na, "!,");
    for (int i = 0; i < 190; i++) nb += (size_t)snprintf(pb + nb, sizeof pb - nb, "!;");
    snprintf(ba, sizeof ba, "{\"prompt\":\"%s\",\"max_tokens\":8}", pa);
    snprintf(bb, sizeof bb, "{\"prompt\":\"%s\",\"max_tokens\":40}", pb);
    post_job_t ja = {port, -1, ba, ra, sizeof ra}, jb = {port, -1, bb, rb, sizeof rb};
    pthread_t ta_thread, tb_thread;
    const int ca = up ? pthread_create(&ta_thread, NULL, post_one, &ja) : -1;
    const int cb = ca ? -1 : pthread_create(&tb_thread, NULL, post_one, &jb);
    if (ca == 0) pthread_join(ta_thread, NULL);
    if (cb == 0) pthread_join(tb_thread, NULL);
    const int both = ca == 0 && cb == 0;
    int ok = both && ja.rc == 0 && jb.rc == 0;
    ok = ok && http_post(port, "/v1/completions", ba, sa, sizeof sa) == 0 &&
         http_post(port, "/v1/completions", bb, sb, sizeof sb) == 0;
    json_text(ra, ta, sizeof ta);
    json_text(rb, tb, sizeof tb);
    json_text(sa, ua, sizeof ua);
    json_text(sb, ub, sizeof ub);
    CHECK(ok && !strcmp(ta, ua) && !strcmp(tb, ub) && json_int(ra, "\"completion_tokens\":") == 8 &&
              json_int(rb, "\"completion_tokens\":") == 40,
          "serve spec: two concurrent greedy requests finish independently and answer as sequentially");
    kill(pid, SIGINT);
    int st = 0;
    waitpid(pid, &st, 0);
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0, "serve spec: exits cleanly on SIGINT");
    int lines = 0, verifying = 0;
    char line[1200];
    FILE *lf = fopen(log, "r");
    while (lf && fgets(line, sizeof line, lf)) {
        const char *q = strstr(line, "; spec ");
        if (!q) continue;
        lines++;
        verifying += strtol(q + 7, NULL, 10) > 0;
    }
    if (lf) fclose(lf);
    CHECK(lines == 4 && verifying == 4, "serve spec: every request verifies drafts (%d/%d)", verifying, lines);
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
    char def[1024], tok[1200], build[1024], cli[1100], ckpt[1100], zckpt[1100], nnq[1100], bare[1100], proxyq[1100],
        plainq[1100], augq[1100], zeroq[1100], cmd[8192];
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
    snprintf(zckpt, sizeof zckpt, "%s/tests/generate_tiny_zero", build);
    snprintf(nnq, sizeof nnq, "%s/tests/generate_tiny.nnq", build);
    snprintf(bare, sizeof bare, "%s/tests/generate_tiny_notok.nnq", build);
    snprintf(proxyq, sizeof proxyq, "%s/tests/generate_tiny_proxy.nnq", build);
    snprintf(plainq, sizeof plainq, "%s/tests/generate_tiny_q4.nnq", build);
    snprintf(augq, sizeof augq, "%s/tests/generate_tiny_augmented.nnq", build);
    snprintf(zeroq, sizeof zeroq, "%s/tests/generate_tiny_zero.nnq", build);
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
        "'%s' convert \"$d\" -o '%s' --unembed-proxy >/dev/null; "
        "'%s' convert \"$d\" -o '%s' >/dev/null; "
        "'%s' convert --add-proxy '%s' -o '%s' >/dev/null; "
        "rm -f \"$d\"/tiktoken \"$d\"/tokenizer_config.json \"$d\"/generation_config.json; "
        "z='%s'; if [ ! -f \"$z/model.safetensors\" ]; then rm -rf \"$z\" \"$z.tmp\"; mkdir -p \"$z.tmp\"; " PY
        " tools/ref/make_tiny.py --out \"$z.tmp\" --zero-unembed --no-check >/dev/null; mv \"$z.tmp\" \"$z\"; fi; "
        "for f in tiktoken tokenizer_config.json generation_config.json; do ln -sfn '%s'/$f \"$z\"/$f; done; "
        "'%s' convert \"$z\" -o '%s' >/dev/null; "
        "rm -f \"$z\"/tiktoken \"$z\"/tokenizer_config.json \"$z\"/generation_config.json",
        ckpt, cli, bare, dir, cli, nnq, cli, proxyq, cli, plainq, cli, plainq, augq, zckpt, dir, cli, zeroq);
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
    test_unembed_proxy(proxyq, plainq, augq);
    test_ctx_end(nnq);
    test_copy(nnq);
    snprintf(def, sizeof def, "%s/tests", build);
    test_ppl(cli, nnq, def);
    test_serve_cache(cli, nnq, def);
    test_serve_spec(cli, zeroq, def);
    printf("t_generate: %s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
