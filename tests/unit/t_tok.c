/* t_tok - tokenizer pieces that need no model: the pre-tokenizer regex on
 * hand-written cases (expected splits taken from HF tokenizers 0.23.3), BPE
 * order, special-token matching, decode and the streaming detokenizer on a
 * synthetic vocabulary, rejection of malformed blobs, and the chat renderer
 * against tests/fixtures/chat (rendered by tests/ref/gen_chat_ref.py). */
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "format/json_walk.h"
#include "format/map.h"
#include "tok/chat_template.h"
#include "tok/tok_build.h"
#include "tok/tokenizer.h"

#include "check.h"

static const struct {
    const char *text;
    const char *pieces[8];
} PRETOK[] = {
    /* letters, optional prefix, contractions (A1, A2) */
    {"hello world", {"hello", " world"}},
    {"it's they're we've I'm you'll he'd don't", {"it's", " they're", " we've", " I'm", " you'll", " he'd", " don't"}},
    {"IT'S WE'VE YOU'LL HE'D", {"IT'S", " WE'VE", " YOU'LL", " HE'D"}},
    {"it'S it'Ll", {"it'S", " it'Ll"}},
    {"it'ſ", {"it'ſ"}},
    {"x'z", {"x", "'z"}},
    {"'s", {"'s"}},
    {"foo's bar", {"foo's", " bar"}},
    {"CamelCase HTTPServer iPhone", {"Camel", "Case", " HTTPServer", " i", "Phone"}},
    {"ABCdef", {"ABCdef"}},
    {"ABCd", {"ABCd"}},
    {"ǅungla", {"ǅungla"}},
    {"ʰello", {"ʰello"}},
    {"(hello)", {"(hello", ")"}},
    {"\thello", {"\thello"}},
    {" word", {" word"}},
    {"　日本語", {"　日本語"}},
    {"日本ABC", {"日本", "ABC"}},
    {"ABC DEF", {"ABC", " DEF"}},
    {"ABC'S", {"ABC'S"}},
    {"Ⅳ", {"Ⅳ"}},
    {"ǅ", {"ǅ"}},
    /* numbers (A3) */
    {"1234567", {"123", "456", "7"}},
    {"3.14159", {"3", ".", "141", "59"}},
    {"٣٤٥٦", {"٣٤٥", "٦"}},
    {"x123y", {"x", "123", "y"}},
    {"½12", {"½12"}},
    {"$1,234.50", {"$", "1", ",", "234", ".", "50"}},
    /* punctuation runs with trailing newlines and slashes (A4) */
    {"...", {"..."}},
    {"'''", {"'''"}},
    {" !!!", {" !!!"}},
    {"a/b", {"a", "/b"}},
    {"--\n", {"--\n"}},
    {"==\n\n", {"==\n\n"}},
    {" //\n/x", {" //\n/", "x"}},
    {"*/\r\n", {"*/\r\n"}},
    {"<|end_message|>", {"<|", "end", "_message", "|>"}},
    {"😀😀", {"😀😀"}},
    {" 😀", {" 😀"}},
    /* whitespace (A5, A6, A7) */
    {"a  b", {"a", " ", " b"}},
    {"a   b", {"a", "  ", " b"}},
    {"  hello", {" ", " hello"}},
    {"\n hello", {"\n", " hello"}},
    {"hello\n", {"hello", "\n"}},
    {"a \n b", {"a", " \n", " b"}},
    {"a  \n\n  b", {"a", "  \n\n", " ", " b"}},
    {"x\n\n  ", {"x", "\n\n", "  "}},
    {"x\t\ty", {"x", "\t", "\ty"}},
    {"trailing  ", {"trailing", "  "}},
    {"end   ", {"end", "   "}},
    {"\n\n", {"\n\n"}},
    {"\r\n", {"\r\n"}},
    {" \r\n ", {" \r\n", " "}},
    {"a  b", {"a", " ", " b"}},
    {"x y", {"x", " y"}},
    {"a\x1c"
     "b",
     {"a", "\x1c"
           "b"}},
    {"a\vb", {"a", "\vb"}},
    /* combining marks, CJK, other scripts, emoji */
    {"é", {"é"}},
    {"́x", {"́x"}},
    {" ́", {" ́"}},
    {"naïve café", {"naïve", " café"}},
    {"日本語テキスト", {"日本語テキスト"}},
    {"한국어 문장", {"한국어", " 문장"}},
    {"हिन्दी", {"हिन्दी"}},
    {"👍🏽 ok", {"👍🏽", " ok"}},
    {"a😀b", {"a", "😀b"}},
};

static void test_pretok(void) {
    int ok = 0;
    const int n = (int)(sizeof PRETOK / sizeof PRETOK[0]);
    for (int i = 0; i < n; i++) {
        const uint8_t *s = (const uint8_t *)PRETOK[i].text;
        const size_t len = strlen(PRETOK[i].text);
        size_t pos = 0;
        int k = 0, same = 1;
        for (; pos < len && same; k++) {
            const size_t e = nn_pretok_next(s, len, pos);
            const char *want = k < 8 ? PRETOK[i].pieces[k] : NULL;
            same = want && strlen(want) == e - pos && memcmp(want, s + pos, e - pos) == 0;
            pos = e;
        }
        if (same && (k == 8 || !PRETOK[i].pieces[k])) ok++;
        else printf("  pre-tokenizer differs on case %d (piece %d)\n", i, k - 1);
    }
    CHECK(ok == n, "pre-tokenizer splits %d of %d hand-written cases like HF", ok, n);
}

enum { T_BC = 256, T_AB, T_S, T_SX, T_LT, T_N };

static uint8_t *
make_blob(const char *const *extra, int n_extra, const uint32_t *special, uint32_t n_special, size_t *len) {
    uint8_t arena[1024];
    uint32_t offsets[T_N + 8], pos = 0, n = 0;
    for (; n < 256; n++) {
        offsets[n] = pos;
        arena[pos++] = (uint8_t)n;
    }
    for (int i = 0; i < n_extra; i++, n++) {
        offsets[n] = pos;
        memcpy(arena + pos, extra[i], strlen(extra[i]));
        pos += (uint32_t)strlen(extra[i]);
    }
    offsets[n] = pos;
    const uint32_t eos = T_SX;
    uint8_t *blob = NULL;
    if (nn_tok_blob_write(arena, offsets, n, special, n_special, &eos, 1, &blob, len) != 0) return NULL;
    return blob;
}

static const char *const EXTRA[] = {"bc", "ab", "<|s|>", "<|s|>x", "<|s"};
static const uint32_t SPECIAL[] = {T_S, T_SX};

static int encodes_to(const nn_tok_t *t, const char *text, const int32_t *want, size_t n_want) {
    int32_t *ids = NULL;
    size_t n = 0;
    char err[128];
    const int ok = nn_tok_encode(t, text, strlen(text), &ids, &n, err, sizeof err) == 0 && n == n_want &&
                   memcmp(ids, want, n * sizeof *ids) == 0;
    free(ids);
    return ok;
}

static void test_synthetic(void) {
    size_t len;
    char err[256];
    uint8_t *blob = make_blob(EXTRA, 5, SPECIAL, 2, &len);
    nn_tok_t *t = blob ? nn_tok_open(blob, len, err, sizeof err) : NULL;
    CHECK(t != NULL, "a synthetic blob round-trips through the writer and reader");
    if (!t) {
        free(blob);
        return;
    }
    CHECK(encodes_to(t, "abc", (const int32_t[]){'a', T_BC}, 2), "BPE merges the lower-id pair first (bc before ab)");
    const char *const swapped[] = {"ab", "bc", "<|s|>", "<|s|>x", "<|s"};
    size_t len2;
    uint8_t *blob2 = make_blob(swapped, 5, SPECIAL, 2, &len2);
    nn_tok_t *t2 = blob2 ? nn_tok_open(blob2, len2, err, sizeof err) : NULL;
    CHECK(t2 && encodes_to(t2, "abc", (const int32_t[]){256, 'c'}, 2), "with the ids swapped, ab merges first");
    nn_tok_close(t2);
    free(blob2);
    CHECK(encodes_to(t, "ab", (const int32_t[]){T_AB}, 1) && encodes_to(t, "<|s", (const int32_t[]){'<', '|', 's'}, 3),
          "a whole piece maps to its token; a regular token spanning two pieces is never formed");
    CHECK(encodes_to(t, "x<|s|>y", (const int32_t[]){'x', T_S, 'y'}, 3) &&
              encodes_to(t, "<|s|>x<|s|>", (const int32_t[]){T_SX, T_S}, 2) &&
              encodes_to(t, "<|<|s|>", (const int32_t[]){'<', '|', T_S}, 3),
          "special tokens match leftmost-longest in raw text");
    int32_t *ids = NULL;
    size_t n = 0;
    CHECK(nn_tok_encode(t, "\xff", 1, &ids, &n, err, sizeof err) != 0 &&
              nn_tok_encode(t, "a\xc3", 2, &ids, &n, err, sizeof err) != 0 &&
              nn_tok_encode(t, "\xc0\x80", 2, &ids, &n, err, sizeof err) != 0 &&
              nn_tok_encode(t, "\xed\xa0\x80", 3, &ids, &n, err, sizeof err) != 0 && strstr(err, "UTF-8"),
          "invalid UTF-8 (stray, truncated, overlong, surrogate) is rejected");
    CHECK(nn_tok_encode(t, "", 0, &ids, &n, err, sizeof err) == 0 && n == 0, "empty text encodes to no ids");
    free(ids);
    const char *text = "abc <|s|>x naïve 日本 😀\n";
    char *back = NULL;
    size_t bl = 0;
    ids = NULL;
    CHECK(nn_tok_encode(t, text, strlen(text), &ids, &n, err, sizeof err) == 0 &&
              nn_tok_decode(t, ids, n, &back, &bl, err, sizeof err) == 0 && bl == strlen(text) &&
              strcmp(back, text) == 0,
          "decode(encode(x)) == x");
    free(ids);
    free(back);
    CHECK(nn_tok_decode(t, (const int32_t[]){'a', T_N}, 2, &back, &bl, err, sizeof err) != 0 &&
              nn_tok_decode(t, (const int32_t[]){-1}, 1, &back, &bl, err, sizeof err) != 0,
          "decode rejects out-of-range ids");
    CHECK(nn_tok_is_eos(t, T_SX) && !nn_tok_is_eos(t, T_S) && nn_tok_is_special(t, T_S) &&
              !nn_tok_is_special(t, T_LT) && !nn_tok_is_special(t, -1) && nn_tok_n_vocab(t) == T_N,
          "eos, special flags and vocabulary size");

    nn_detok_t *d = nn_detok_new(t);
    size_t ol = 99;
    const char *o1 = "x", *o2, *o3, *o4, *o5, *o6, *o7;
    int rc = nn_detok_push(d, 0xC3, &o1, &ol);
    const int withheld = rc == 0 && o1 == NULL && ol == 0;
    rc |= nn_detok_push(d, 0xA9, &o2, &ol);
    CHECK(withheld && rc == 0 && o2 && strcmp(o2, "é") == 0 && ol == 2,
          "the detokenizer withholds a split UTF-8 sequence");
    rc = nn_detok_push(d, 0xFF, &o3, &ol);
    CHECK(rc == 0 && o3 && ol == 1 && (uint8_t)o3[0] == 0xFF, "a byte that cannot start a sequence is emitted at once");
    rc = nn_detok_push(d, T_S, &o4, &ol);
    nn_detok_set_render_special(d, 1);
    rc |= nn_detok_push(d, T_S, &o5, &ol);
    CHECK(rc == 0 && !o4 && o5 && strcmp(o5, "<|s|>") == 0, "special tokens are hidden unless rendering is on");
    rc = nn_detok_push(d, 0xE2, &o6, &ol);
    rc |= nn_detok_push(d, 0x82, &o6, &ol);
    rc |= nn_detok_flush(d, &o6, &ol);
    const int flushed = o6 && ol == 2 && memcmp(o6, "\xe2\x82", 2) == 0;
    rc |= nn_detok_flush(d, &o7, &ol);
    CHECK(rc == 0 && flushed && !o7 && ol == 0, "flush emits the withheld bytes once");
    rc = nn_detok_push(d, T_N, &o7, &ol);
    CHECK(rc == 0 && !o7 && ol == 0, "the detokenizer ignores out-of-range ids");
    nn_detok_free(d);
    nn_tok_close(t);
    free(blob);
}

static void put_u32(uint8_t *p, uint32_t v) {
    for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i));
}

static int opens(const uint8_t *b, size_t len, const char *want_err) {
    char err[256] = "";
    nn_tok_t *t = nn_tok_open(b, len, err, sizeof err);
    nn_tok_close(t);
    if (!t && want_err && !strstr(err, want_err)) printf("  unexpected error: %s\n", err);
    return t != NULL || (want_err && !strstr(err, want_err));
}

static void test_malformed(void) {
    size_t len;
    uint8_t *good = make_blob(EXTRA, 5, SPECIAL, 2, &len);
    uint8_t *b = malloc(len);
    if (!good || !b) {
        CHECK(0, "malformed-blob setup");
        free(good);
        free(b);
        return;
    }
    int bad = 0;
    for (size_t k = 0; k < len; k++) bad += opens(good, k, NULL);
    bad += opens(NULL, 0, NULL);
    CHECK(bad == 0, "every truncation is rejected");

    const size_t offs = NN_TOK_HEADER, spec = offs + 4 * (T_N + 1), eos = spec + 8;
#define MUTATE(at, val, want, msg)                                                                                     \
    do {                                                                                                               \
        memcpy(b, good, len);                                                                                          \
        put_u32(b + (at), (val));                                                                                      \
        CHECK(!opens(b, len, want), msg);                                                                              \
    } while (0)
    MUTATE(0, 0x4b544e4f, "magic", "bad magic is rejected");
    MUTATE(4, 2, "version", "an unknown version is rejected");
    MUTATE(8, 0xFFFFFFFFu, "counts need", "a token count that disagrees with the length is rejected");
    MUTATE(20, 0xFFFFFFF0u, "counts need", "an arena length that disagrees with the length is rejected");
    MUTATE(offs, 1, "span the arena", "offsets[0] != 0 is rejected");
    MUTATE(offs + 4 * 100, 0xFFFFFF, "decrease", "an offset past the arena is rejected");
    MUTATE(offs + 4 * 100, 50, "decrease", "decreasing offsets are rejected");
    MUTATE(spec, T_N, "special ids", "a special id out of range is rejected");
    MUTATE(spec, T_SX + 1, "special ids", "unsorted special ids are rejected");
    MUTATE(eos, T_N, "eos id", "an eos id out of range is rejected");
    memcpy(b, good, len);
    b[eos + 4 + 'b'] = 'a';
    CHECK(!opens(b, len, "same bytes"), "two regular tokens with the same bytes are rejected");

    uint32_t rng = 12345;
    int opened = 0;
    for (int it = 0; it < 20000; it++) {
        memcpy(b, good, len);
        for (int k = 0; k < 1 + it % 3; k++) {
            rng = rng * 1664525u + 1013904223u;
            const size_t at = (rng >> 8) % len;
            rng = rng * 1664525u + 1013904223u;
            b[at] = (uint8_t)(rng >> 24);
        }
        char err[256];
        nn_tok_t *t = nn_tok_open(b, len, err, sizeof err);
        if (!t) continue;
        opened++;
        const char *text = "abc <|s|>x naïve\n";
        int32_t *ids = NULL;
        size_t n = 0;
        char *back = NULL;
        size_t bl;
        if (nn_tok_encode(t, text, strlen(text), &ids, &n, err, sizeof err) == 0)
            nn_tok_decode(t, ids, n, &back, &bl, err, sizeof err);
        free(ids);
        free(back);
        nn_tok_close(t);
    }
    printf("  %d of 20000 mutated blobs still opened\n", opened);
    CHECK(1, "random byte mutations never read outside the blob (meaningful under ASan)");
    free(b);
    free(good);

    const uint32_t with_byte[] = {'a', T_S, T_SX};
    uint8_t *nb = make_blob(EXTRA, 5, with_byte, 3, &len);
    CHECK(nb && !opens(nb, len, "byte 0x61"), "a single byte without a regular token is rejected");
    free(nb);
    const char *const empty_tok[] = {"bc", "ab", "<|s|>", "<|s|>x", ""};
    nb = make_blob(empty_tok, 5, SPECIAL, 2, &len);
    CHECK(nb && !opens(nb, len, "empty"), "an empty regular token is rejected");
    free(nb);
}

typedef struct {
    nn_chat_turn_t msgs[16];
    char text[16][4][1024];
    size_t n;
    double effort;
    int bad_effort;
    nn_chat_turn_t *cur;
    int cur_i;
} conv_t;

static int msg_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    conv_t *v = ctx;
    static const char *const keys[] = {"role", "content", "reasoning_content", "name"};
    int k = 0;
    while (k < 4 && strcmp(keys[k], key) != 0) k++;
    if (k == 4) return nn_fmt_fail(err, errlen, "unexpected key %s", key);
    if (jl_peek(c) == 'n') return jl_skip_value(c) ? nn_fmt_fail(err, errlen, "bad null") : 0;
    char *buf = v->text[v->cur_i][k];
    if (jw_string(c, buf, sizeof v->text[0][0])) return nn_fmt_fail(err, errlen, "bad string for %s", key);
    const char **slot[] = {&v->cur->role, &v->cur->content, &v->cur->reasoning, &v->cur->name};
    *slot[k] = buf;
    return 0;
}

static int msg_item(jl_cursor *c, size_t idx, void *ctx, char *err, size_t errlen) {
    conv_t *v = ctx;
    if (idx >= 16) return nn_fmt_fail(err, errlen, "too many messages");
    v->cur_i = (int)idx;
    v->cur = &v->msgs[idx];
    memset(v->cur, 0, sizeof *v->cur);
    v->n = idx + 1;
    return jw_object(c, msg_member, v, err, errlen);
}

static int conv_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    conv_t *v = ctx;
    if (strcmp(key, "messages") == 0) return jw_array(c, msg_item, v, err, errlen);
    if (strcmp(key, "reasoning_effort") != 0) return nn_fmt_fail(err, errlen, "unexpected key %s", key);
    if (jl_peek(c) == '"') {
        char buf[64];
        if (jw_string(c, buf, sizeof buf)) return nn_fmt_fail(err, errlen, "bad effort");
        v->bad_effort = nn_chat_effort(buf, &v->effort) != 0;
        return 0;
    }
    int64_t i;
    int is_int;
    return jl_parse_num(c, &i, &v->effort, &is_int) ? nn_fmt_fail(err, errlen, "bad effort") : 0;
}

static void test_chat_fixtures(void) {
    const char *dir = "tests/fixtures/chat";
    DIR *dp = opendir(dir);
    int total = 0, ok = 0;
    struct dirent *de;
    static conv_t v;
    while (dp && (de = readdir(dp))) {
        const size_t nl = strlen(de->d_name);
        if (nl < 6 || strcmp(de->d_name + nl - 5, ".json") != 0) continue;
        total++;
        char path[1024], err[256] = "";
        const uint8_t *js = NULL, *want = NULL;
        size_t jl = 0, wl = 0;
        snprintf(path, sizeof path, "%s/%s", dir, de->d_name);
        int good = nn_map_file(path, &js, &jl, err, sizeof err) == 0;
        snprintf(path, sizeof path, "%s/%.*s.txt", dir, (int)(nl - 5), de->d_name);
        good = good && nn_map_file(path, &want, &wl, err, sizeof err) == 0;
        memset(&v, 0, sizeof v);
        v.effort = NN_CHAT_EFFORT_DEFAULT;
        jl_cursor c = {(const char *)js, (const char *)js + jl};
        good = good && jw_object(&c, conv_member, &v, err, sizeof err) == 0 && !v.bad_effort;
        char *got = good ? nn_chat_format(v.msgs, v.n, v.effort, err, sizeof err) : NULL;
        if (got && strlen(got) == wl && memcmp(got, want, wl) == 0) ok++;
        else printf("  %s: %s\n  ours: %s\n", de->d_name, err, got ? got : "(null)");
        free(got);
        if (js) nn_unmap_file(js, jl);
        if (want) nn_unmap_file(want, wl);
    }
    if (dp) closedir(dp);
    CHECK(total >= 20 && ok == total, "chat renderer matches %d of %d transformers fixtures byte for byte", ok, total);
}

static void test_chat_errors(void) {
    char err[256];
    const nn_chat_turn_t bad_role = {.role = "model", .content = "x"};
    const nn_chat_turn_t user = {.role = "user", .content = "x"};
    char *a = nn_chat_format(&bad_role, 1, NN_CHAT_EFFORT_DEFAULT, err, sizeof err);
    CHECK(!a && strstr(err, "'model'"), "an unknown role is an error naming it");
    char *b = nn_chat_format(&user, 1, 1.0, err, sizeof err);
    char *c = nn_chat_format(&user, 1, -0.01, err, sizeof err);
    char *d = nn_chat_format(&user, 1, NAN, err, sizeof err);
    CHECK(!b && !c && !d && strstr(err, "0.99"), "effort outside [0, 0.99] (or NaN) is an error");
    CHECK(!nn_chat_format(&user, 0, NN_CHAT_EFFORT_DEFAULT, err, sizeof err), "an empty conversation is an error");
    double e = -1;
    CHECK(nn_chat_effort("bogus", &e) == -1 && nn_chat_effort(" max\t", &e) == 0 && e == 0.99,
          "named effort levels trim whitespace and reject unknown names");
}

static void test_build(void) {
    uint8_t *blob = NULL;
    size_t len = 0;
    char err[256] = "";
    CHECK(nn_tok_build("tests/fixtures/tok", &blob, &len, err, sizeof err) == 1,
          "a checkpoint directory builds a tokenizer blob");
    nn_tok_t *t = blob ? nn_tok_open(blob, len, err, sizeof err) : NULL;
    CHECK(t && nn_tok_n_vocab(t) == 262 && nn_tok_is_special(t, 259) && nn_tok_is_eos(t, 259) &&
              !nn_tok_is_special(t, 258),
          "the built blob has the tiktoken token count, the configured specials and the eos id");
    CHECK(t && encodes_to(t, "hello world", (const int32_t[]){256, 257}, 2) &&
              encodes_to(t, "hello world<|content_text|>", (const int32_t[]){256, 257, 260}, 3),
          "the built blob encodes");
    nn_tok_close(t);
    free(blob);
    blob = NULL;
    CHECK(nn_tok_build("tests/fixtures/chat", &blob, &len, err, sizeof err) == 0 && !blob,
          "a directory without tiktoken/tokenizer.model is reported absent, not an error");
    err[0] = 0;
    CHECK(nn_tok_build("tests/fixtures/tok/tokenizer_config.json", &blob, &len, err, sizeof err) == -1 && !blob &&
              strstr(err, "Not a directory"),
          "a tokenizer path that cannot be checked is an error, not an absent tokenizer");
}

int main(void) {
    test_pretok();
    test_synthetic();
    test_malformed();
    test_build();
    test_chat_fixtures();
    test_chat_errors();
    printf(g_fail ? "FAILED %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
