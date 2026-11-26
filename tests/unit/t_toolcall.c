/* t_toolcall - the parser that turns a generated assistant reply into OpenAI
 * tool calls: complete blocks, text outside them, malformed and truncated
 * blocks falling back to content, and several calls in one reply. */
#include "../../apps/nomnom/toolcall.c"

#include <stdio.h>
#include <string.h>

#include "check.h"

enum { ID_INVOKE = 1, ID_END = 2, ID_TEXT = 3, ID_THINK = 4, ID_MODEL = 5 };

typedef struct {
    nn_tool_parser_t p;
    char content[4096];
    size_t len;
} reply_t;

static void init(reply_t *r) {
    memset(r, 0, sizeof *r);
    nn_tool_parser_init(&r->p, ID_INVOKE, ID_END, ID_TEXT, ID_THINK, ID_MODEL);
}

static void add(reply_t *r, const char *s, size_t n) {
    if (r->len + n >= sizeof r->content) n = sizeof r->content - r->len - 1;
    memcpy(r->content + r->len, s, n);
    r->len += n;
    r->content[r->len] = 0;
}

static void feed(reply_t *r, int32_t id, const char *text) {
    const char *out = NULL;
    size_t n = 0;
    const nn_tool_action_t act = nn_tool_parser_step(&r->p, id, text, strlen(text), &out, &n);
    if (act == NN_TOOL_PASS) add(r, text, strlen(text));
    else if (act == NN_TOOL_TEXT) add(r, out, n);
}

static void finish(reply_t *r) {
    const char *out = NULL;
    size_t n = 0;
    if (nn_tool_parser_finish(&r->p, &out, &n) == NN_TOOL_TEXT) add(r, out, n);
}

static void test_plain(void) {
    static reply_t r;
    init(&r);
    feed(&r, 0, "Hello");
    feed(&r, ID_THINK, "");
    feed(&r, 0, " world");
    finish(&r);
    CHECK(r.p.calls.n == 0 && strcmp(r.content, "Hello world") == 0, "text without calls stays content");
    nn_tool_parser_free(&r.p);
}

static void test_call_with_prefix(void) {
    static reply_t r;
    init(&r);
    feed(&r, ID_MODEL, "");
    feed(&r, 0, "read_file");
    feed(&r, ID_INVOKE, "");
    feed(&r, 0, "{\"name\":\"read_file\",\"args\":{");
    feed(&r, 0, "\"path\":\"src/main.c\"}}");
    feed(&r, ID_END, "");
    finish(&r);
    CHECK(r.p.calls.n == 1 && strcmp(r.p.calls.v[0].name, "read_file") == 0 &&
              strcmp(r.p.calls.v[0].arguments, "{\"path\":\"src/main.c\"}") == 0 && r.len == 0,
          "a call with the message marker becomes a tool call");
    nn_tool_parser_free(&r.p);
}

static void test_call_without_prefix(void) {
    static reply_t r;
    init(&r);
    feed(&r, 0, "Checking. ");
    feed(&r, ID_INVOKE, "");
    feed(&r, 0, "{\"name\":\"search\",\"args\":{\"query\":\"x\"}}");
    feed(&r, ID_END, "");
    feed(&r, ID_TEXT, "");
    feed(&r, 0, "Done.");
    finish(&r);
    CHECK(r.p.calls.n == 1 && strcmp(r.p.calls.v[0].name, "search") == 0 && strcmp(r.content, "Checking. Done.") == 0,
          "text around a call stays content, in order");
    nn_tool_parser_free(&r.p);
}

static void test_two_calls(void) {
    static reply_t r;
    init(&r);
    feed(&r, ID_INVOKE, "");
    feed(&r, 0, "{\"name\":\"a\",\"args\":{\"x\":1}}");
    feed(&r, ID_END, "");
    feed(&r, ID_INVOKE, "");
    feed(&r, 0, "{\"name\":\"b\",\"args\":{\"y\":[1,2]}}");
    feed(&r, ID_END, "");
    finish(&r);
    CHECK(r.p.calls.n == 2 && strcmp(r.p.calls.v[0].name, "a") == 0 &&
              strcmp(r.p.calls.v[1].arguments, "{\"y\":[1,2]}") == 0 && r.len == 0,
          "two calls in one reply");
    nn_tool_parser_free(&r.p);
}

static void test_malformed(void) {
    static reply_t r;
    init(&r);
    feed(&r, ID_INVOKE, "");
    feed(&r, 0, "{\"name\":\"f\",\"args\":}");
    feed(&r, ID_END, "");
    finish(&r);
    CHECK(r.p.calls.n == 0 && strcmp(r.content, "{\"name\":\"f\",\"args\":}") == 0,
          "a malformed block falls back to content");
    nn_tool_parser_free(&r.p);

    init(&r);
    feed(&r, ID_MODEL, "");
    feed(&r, 0, "f");
    feed(&r, ID_INVOKE, "");
    feed(&r, 0, "{\"name\":\"f\",\"args\":{\"a\":1}");
    finish(&r);
    CHECK(r.p.calls.n == 0 && strcmp(r.content, "{\"name\":\"f\",\"args\":{\"a\":1}") == 0,
          "a truncated block falls back to content");
    nn_tool_parser_free(&r.p);
}

static void test_args(void) {
    static reply_t r;
    init(&r);
    feed(&r, ID_INVOKE, "");
    feed(&r, 0, "{\"name\":\"f\",\"args\":{\"b\":[1,2],\"a\":\"x\\ny\"}}");
    feed(&r, ID_END, "");
    finish(&r);
    CHECK(r.p.calls.n == 1 && strcmp(r.p.calls.v[0].arguments, "{\"b\":[1,2],\"a\":\"x\\ny\"}") == 0,
          "arguments keep their JSON values and spelling");
    nn_tool_parser_free(&r.p);
}

static void test_marker_before_text(void) {
    static reply_t r;
    init(&r);
    feed(&r, ID_MODEL, "");
    feed(&r, ID_TEXT, "");
    feed(&r, 0, "plain answer");
    feed(&r, ID_END, "");
    finish(&r);
    CHECK(r.p.calls.n == 0 && strcmp(r.content, "plain answer") == 0,
          "a message marker before a text part does not swallow the answer");
    nn_tool_parser_free(&r.p);
}

static void test_marker_with_text(void) {
    static reply_t r;
    init(&r);
    feed(&r, ID_MODEL, "held");
    feed(&r, ID_INVOKE, "");
    feed(&r, 0, "{\"name\":\"f\",\"args\":{}}");
    feed(&r, ID_END, "");
    finish(&r);
    CHECK(r.p.calls.n == 1 && strcmp(r.content, "held") == 0, "text held back before a message marker stays content");
    nn_tool_parser_free(&r.p);

    init(&r);
    feed(&r, 0, "Checking");
    feed(&r, ID_INVOKE, ".");
    feed(&r, 0, "{\"name\":\"f\",\"args\":{}}");
    feed(&r, ID_END, "");
    finish(&r);
    CHECK(r.p.calls.n == 1 && strcmp(r.content, "Checking.") == 0,
          "text held back before the invoke marker stays content");
    nn_tool_parser_free(&r.p);
}

static void test_bad_values(void) {
    static reply_t r;
    const char *bad[] = {
        "{\"name\":\"f\"}", "{\"args\":{}}", "{\"name\":1,\"args\":{}}", "{\"name\":\"f\",\"args\":[]}", "[]",
    };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        init(&r);
        feed(&r, ID_INVOKE, "");
        feed(&r, 0, bad[i]);
        feed(&r, ID_END, "");
        finish(&r);
        CHECK(r.p.calls.n == 0 && strcmp(r.content, bad[i]) == 0, "block %zu is not a call and falls back", i);
        nn_tool_parser_free(&r.p);
    }
}

int main(int argc, char **argv) {
    (void)argv;
    if (argc > 1) return 2;
    test_plain();
    test_call_with_prefix();
    test_call_without_prefix();
    test_two_calls();
    test_malformed();
    test_args();
    test_marker_before_text();
    test_marker_with_text();
    test_bad_values();
    printf(g_fail ? "FAILED %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
