/* t_http - the server's request framing and body parsing (apps/nomnom/http.c),
 * without a model: header rules, body length rules, read deadlines and size
 * caps over a socketpair, JSON bodies (escapes, unicode, malformed input,
 * rejected features) and JSON string output. */
#include "../../apps/nomnom/http.c"

#include <pthread.h>
#include <unistd.h>

#include "check.h"

static int head(const char *s, http_req_t *r) { return http_parse_head(s, strlen(s), r); }

static void test_head(void) {
    http_req_t r;
    CHECK(head("POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: a\r\nContent-Length: 12\r\n\r\n", &r) == 0 &&
              !strcmp(r.method, "POST") && !strcmp(r.path, "/v1/chat/completions") && r.content_length == 12,
          "request line, query stripped, Content-Length");
    CHECK(head("GET /health HTTP/1.0\r\n\r\n", &r) == 0 && r.content_length == -1, "no headers, HTTP/1.0");
    CHECK(head("GET /health HTTP/1.1\r\ncontent-LENGTH:  7 \r\n\r\n", &r) == 0 && r.content_length == 7,
          "header names are case-insensitive, OWS trimmed");
    CHECK(head("POST / HTTP/1.1\r\nContent-Length: 5\r\nContent-Length: 5\r\n\r\n", &r) == 0,
          "equal duplicate lengths");
    CHECK(head("POST / HTTP/1.1\r\nContent-Length: 5\r\nContent-Length: 6\r\n\r\n", &r) == 400, "conflicting lengths");
    CHECK(head("POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n", &r) == 400, "negative length");
    CHECK(head("POST / HTTP/1.1\r\nContent-Length: 1e3\r\n\r\n", &r) == 400, "non-digit length");
    CHECK(head("POST / HTTP/1.1\r\nContent-Length:\r\n\r\n", &r) == 400, "empty length");
    CHECK(head("POST / HTTP/1.1\r\nContent-Length: 99999999999999999999\r\n\r\n", &r) == 400, "huge length");
    CHECK(head("POST / HTTP/1.1\r\nContent-Length: 8388609\r\n\r\n", &r) == 413, "8 MiB + 1 is 413");
    CHECK(head("POST / HTTP/1.1\r\nContent-Length: 8388608\r\n\r\n", &r) == 0, "8 MiB is allowed");
    CHECK(head("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n", &r) == 501, "chunked is 501");
    CHECK(head("GET /health\r\n\r\n", &r) == 400, "no version");
    CHECK(head("GET /health HTTP/2.0\r\n\r\n", &r) == 400, "HTTP/2.0");
    CHECK(head("get /health HTTP/1.1\r\n\r\n", &r) == 400, "lowercase method");
    CHECK(head("GET health HTTP/1.1\r\n\r\n", &r) == 400, "path without /");
    CHECK(head("GET /h HTTP/1.1\r\nNoColon\r\n\r\n", &r) == 400, "header without colon");
    CHECK(head("GET /h HTTP/1.1\r\nBad Name: x\r\n\r\n", &r) == 400, "space in header name");
    CHECK(head("GET /h HTTP/1.1\r\nA: b\nContent-Length: 3\r\n\r\n", &r) == 400, "bare LF");
    CHECK(head("GET /h HTTP/1.1\r\nA: b\rc\r\n\r\n", &r) == 400, "bare CR");
    CHECK(head("\r\n\r\n", &r) == 400, "empty request line");
    char big[400];
    snprintf(big, sizeof big, "GET /%0300d HTTP/1.1\r\n\r\n", 0);
    CHECK(head(big, &r) == 400, "path over 255 bytes");
    const char nul[] = "GET /h HTTP/1.1\r\nA: \0\r\n\r\n";
    CHECK(http_parse_head(nul, sizeof nul - 1, &r) == 400, "NUL in headers");
    CHECK(http_head_end("GET / HTTP/1.1\r\n\r\nbody", 22) == 18 && http_head_end("GET / HTTP/1.1\r\n\r", 17) == 0,
          "header end found only when complete");
    CHECK(head("GET /v1/models HTTP/1.1\r\nauthorization:   Bearer secret-123 \r\n\r\n", &r) == 0 && r.auth_seen &&
              !r.auth_overflow && !strcmp(r.auth, "Bearer secret-123"),
          "Authorization header captured");
    CHECK(head("GET /v1/models HTTP/1.1\r\nAuthorization: Bearer a\r\nAuthorization: Bearer b\r\n\r\n", &r) == 400,
          "duplicate Authorization rejected");
    char long_auth[1200];
    snprintf(long_auth, sizeof long_auth, "GET /v1/models HTTP/1.1\r\nAuthorization: Bearer %01050d\r\n\r\n", 0);
    CHECK(head(long_auth, &r) == 0 && r.auth_overflow && !http_bearer_ok(&r, "x"),
          "oversized Authorization flagged and rejected");
}

typedef struct {
    int fd;
    const char *data;
    size_t len;
    int delay_ms; /* between the two halves */
    int keep_open;
} writer_t;

static void *writer(void *arg) {
    writer_t *w = arg;
    const size_t half = w->len / 2;
    if (write(w->fd, w->data, half) < 0) return NULL;
    if (w->delay_ms) usleep((useconds_t)w->delay_ms * 1000);
    if (write(w->fd, w->data + half, w->len - half) < 0) return NULL;
    if (!w->keep_open) shutdown(w->fd, SHUT_WR);
    return NULL;
}

/* http_read_request on one end of a socketpair while a thread writes data to the other, then shuts its
 * writing side unless keep_open */
static int read_req(const char *data, size_t len, int delay_ms, int header_ms, int keep_open, http_req_t *r) {
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return -100;
    const int one = 1;
    setsockopt(sv[0], SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
    writer_t w = {sv[0], data, len, delay_ms, keep_open};
    pthread_t t;
    pthread_create(&t, NULL, writer, &w);
    const int rc = http_read_request(sv[1], header_ms, 300, r);
    pthread_join(t, NULL);
    close(sv[0]);
    close(sv[1]);
    return rc;
}

static void test_read(void) {
    http_req_t r;
    const char *ok = "POST /v1/completions HTTP/1.1\r\nContent-Length: 15\r\n\r\n{\"prompt\":\"hi\"}";
    int rc = read_req(ok, strlen(ok), 50, 1000, 0, &r);
    CHECK(rc == 0 && r.body_len == 15 && !strcmp(r.body, "{\"prompt\":\"hi\"}"), "request split over two writes");
    free(r.body);

    const char *slow = "GET /health HTTP/1.1\r\nHost: x\r\n\r\n";
    rc = read_req(slow, strlen(slow), 400, 150, 1, &r);
    CHECK(rc == 408, "header deadline is total: %d", rc);

    const char *short_body = "POST /v1/completions HTTP/1.1\r\nContent-Length: 50\r\n\r\n{\"prompt\":";
    rc = read_req(short_body, strlen(short_body), 0, 1000, 1, &r);
    CHECK(rc == 408 && !r.body, "body shorter than Content-Length times out: %d", rc);
    rc = read_req(short_body, strlen(short_body), 0, 1000, 0, &r);
    CHECK(rc == -1 && !r.body, "body cut by the peer: %d", rc);

    rc = read_req("", 0, 0, 1000, 0, &r);
    CHECK(rc == -1, "connection closed before a byte: %d", rc);

    char *huge = malloc(HTTP_MAX_HEADER + 100);
    memset(huge, 'a', HTTP_MAX_HEADER + 100);
    memcpy(huge, "GET / HTTP/1.1\r\nX: ", 19);
    rc = read_req(huge, HTTP_MAX_HEADER + 100, 0, 1000, 0, &r);
    CHECK(rc == 431, "headers over the cap: %d", rc);
    free(huge);

    const char *big = "POST / HTTP/1.1\r\nContent-Length: 9000000\r\n\r\n";
    rc = read_req(big, strlen(big), 0, 1000, 0, &r);
    CHECK(rc == 413 && !r.body, "oversized body refused before reading it: %d", rc);
}

static int gen(const char *body, int chat, http_gen_req_t *r, char *err) {
    const int rc = http_parse_gen(body, body ? strlen(body) : 0, chat, r, err, 256);
    if (rc) printf("       (%s)\n", err);
    return rc;
}

static void test_body(void) {
    http_gen_req_t r;
    char err[256];
    int rc = gen("{\"model\":\"x\",\"messages\":[{\"role\":\"system\",\"content\":\"be brief\"},"
                 "{\"role\":\"user\",\"content\":\"hi\",\"name\":\"bob\"}],\"temperature\":0.5,\"top_p\":0.9,"
                 "\"max_tokens\":32,\"stream\":true,\"seed\":-1,\"stop\":[\"a\",\"bc\"],\"reasoning_effort\":\"low\","
                 "\"unknown\":{\"deep\":[1,{\"x\":\"}\"}]},\"logit_bias\":null}",
                 1, &r, err);
    CHECK(rc == 0 && r.n_msgs == 2 && !strcmp(r.msgs[0].role, "system") && !strcmp(r.msgs[1].content, "hi") &&
              r.temperature == 0.5 && r.top_p == 0.9 && r.max_tokens == 32 && r.stream && r.seed == UINT64_MAX &&
              r.n_stop == 2 && !strcmp(r.stop[1], "bc") && !strcmp(r.effort, "low"),
          "chat body with every field, unknown fields skipped");
    http_gen_req_free(&r);

    rc = gen("{\"messages\":[{\"role\":\"user\",\"content\":\"\\\"q\\\" \\\\ \\/ \\b\\f\\n\\r\\t \\u00e9 \\u4e2d "
             "\\ud83d\\ude00 caf\xc3\xa9\"}]}",
             1, &r, err);
    CHECK(rc == 0 &&
              !strcmp(r.msgs[0].content, "\"q\" \\ / \b\f\n\r\t \xc3\xa9 \xe4\xb8\xad \xf0\x9f\x98\x80 caf\xc3\xa9"),
          "escapes, \\u, surrogate pair, raw UTF-8");
    http_gen_req_free(&r);

    rc = gen("{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"a\"},"
             "{\"type\":\"text\",\"text\":\"b\"}]}]}",
             1, &r, err);
    CHECK(rc == 0 && !r.msgs[0].content && r.msgs[0].n_parts == 2 && !strcmp(r.msgs[0].parts[0], "a") &&
              !strcmp(r.msgs[0].parts[1], "b"),
          "text content parts are kept as parts");
    http_gen_req_free(&r);

    rc = gen("{\"messages\":[{\"role\":\"user\",\"content\":null},{\"role\":\"assistant\",\"content\":null},"
             "{\"role\":\"tool\",\"name\":\"f\",\"content\":null}]}",
             1, &r, err);
    CHECK(rc == 0 && r.n_msgs == 3 && !r.msgs[0].content && !r.msgs[0].n_parts && !r.msgs[1].content &&
              !r.msgs[1].n_parts && !r.msgs[2].content && !r.msgs[2].n_parts,
          "a null content stays NULL");
    http_gen_req_free(&r);

    rc = gen("{\"messages\":[{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"a\",\"function\":{\"name\":"
             "\"f\",\"arguments\":\"{}\"}}],\"tool_calls\":[{\"id\":\"b\",\"function\":{\"name\":\"g\","
             "\"arguments\":\"{}\"}}]}]}",
             1, &r, err);
    CHECK(rc == 0 && r.msgs[0].n_calls == 1 && !strcmp(r.msgs[0].calls[0].id, "b"),
          "duplicate tool_calls: the last array wins");
    http_gen_req_free(&r);

    rc = gen("{\"messages\":[{\"role\":\"system\",\"content\":\"s\"},{\"role\":\"user\",\"content\":\"hi\"}],"
             "\"stream\":true,\"stream_options\":{\"include_usage\":true,\"other\":1},\"tools\":[],"
             "\"tool_choice\":\"auto\"}",
             1, &r, err);
    CHECK(rc == 0 && r.stream && r.include_usage && r.n_msgs == 2 && !r.has_tools,
          "stream_options.include_usage, empty tools list");
    http_gen_req_free(&r);
    rc = gen("{\"prompt\":\"x\",\"stream_options\":null,\"tools\":null}", 0, &r, err);
    CHECK(rc == 0 && !r.include_usage && !r.has_tools, "null stream_options and tools");
    http_gen_req_free(&r);
    rc = gen("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"type\":\"function\","
             "\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\"}}}],\"functions\":[{\"name\":\"g\"}]}",
             1, &r, err);
    CHECK(rc == 0 && r.has_tools && r.n_msgs == 1, "a tools list parses and is flagged");
    http_gen_req_free(&r);

    rc = gen("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"type\":\"function\","
             "\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\"}}},{\"name\":\"g\"}],"
             "\"tool_choice\":\"none\"}",
             1, &r, err);
    CHECK(rc == 0 && r.has_tools && r.n_tools == 2 &&
              !strcmp(r.tools[0], "{\"type\":\"function\","
                                  "\"function\":{\"name\":\"f\","
                                  "\"parameters\":{\"type\":\"object\"}}}") &&
              r.tools_suppressed,
          "tool definitions are kept as received, tool_choice none is flagged");
    http_gen_req_free(&r);

    rc = gen("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":null,"
             "\"reasoning_content\":\"think\",\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\","
             "\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"a\\\":1}\"}},{\"id\":\"call_2\","
             "\"function\":{\"name\":\"g\",\"arguments\":{\"b\":2}}}]},"
             "{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"r\"}]}",
             1, &r, err);
    CHECK(rc == 0 && r.n_msgs == 3 && r.msgs[1].n_calls == 2 && !r.msgs[1].content &&
              !strcmp(r.msgs[1].reasoning, "think") && !strcmp(r.msgs[1].calls[0].id, "call_1") &&
              !strcmp(r.msgs[1].calls[0].arguments, "{\"a\":1}") &&
              !strcmp(r.msgs[1].calls[1].arguments, "{\"b\":2}") && !strcmp(r.msgs[2].role, "tool") &&
              !strcmp(r.msgs[2].tool_call_id, "call_1"),
          "assistant tool calls and a tool result parse");
    http_gen_req_free(&r);

    rc = gen("{\"messages\":[{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"f\"}},"
             "{\"function\":{\"name\":\"f\",\"arguments\":null}},{\"function\":{\"name\":\"f\",\"arguments\":[]}}]}]}",
             1, &r, err);
    CHECK(rc == 0 && r.msgs[0].n_calls == 3 && !r.msgs[0].calls[0].arguments && !r.msgs[0].calls[1].arguments &&
              !r.msgs[0].calls[2].arguments,
          "missing, null and empty tool arguments stay NULL");
    http_gen_req_free(&r);

    rc = gen("{\"prompt\":\"x\",\"tools\":[{\"name\":\"g\"}],\"tool_choice\":\"auto\"}", 0, &r, err);
    CHECK(rc == 0 && r.has_tools && !r.tools_suppressed, "tool_choice auto keeps the definitions");
    http_gen_req_free(&r);
    rc = gen("{\"prompt\":\"x\",\"stream_options\":{\"include_usage\":false}}", 0, &r, err);
    CHECK(rc == 0 && !r.include_usage, "include_usage false");
    http_gen_req_free(&r);

    rc = gen("{\"prompt\":\"once\",\"stop\":\"\\n\",\"max_tokens\":null,\"temperature\":null}", 0, &r, err);
    CHECK(rc == 0 && !strcmp(r.prompt, "once") && r.n_stop == 1 && !strcmp(r.stop[0], "\n") && r.max_tokens == 0 &&
              r.temperature == 0 && r.top_p == 1 && r.freq_penalty == 0 && r.presence_penalty == 0,
          "completion body, single stop string, null fields keep defaults, penalties off");
    http_gen_req_free(&r);

    static const struct {
        const char *body;
        int chat;
        const char *why;
    } bad_bodies[] = {
        {"", 1, "empty body"},
        {"   ", 1, "whitespace body"},
        {"[]", 1, "array body"},
        {"{\"messages\":[]}", 1, "no messages"},
        {"{}", 0, "no prompt"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]", 1, "unterminated object"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]} x", 1, "trailing data"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"hi}]}", 1, "unterminated string"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"\\ud83d\"}]}", 1, "lone high surrogate"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"\\udc00\"}]}", 1, "lone low surrogate"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"\\u12\"}]}", 1, "short \\u escape"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"\\x\"}]}", 1, "unknown escape"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"a\\u0000b\"}]}", 1, "NUL in a string"},
        {"{\"messages\":[{\"content\":\"hi\"}]}", 1, "message without a role"},
        {"{\"messages\":[{\"role\":\"wizard\",\"content\":\"hi\"}]}", 1, "unknown role"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":5}]}", 1, "number content"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"x\"}}]}]}", 1,
         "image part"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_audio\"}]}]}", 1, "audio part"},
        {"{\"messages\":[{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"1\"}]}]}", 1,
         "tool call without a function"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\",\"tool_calls\":[{\"id\":\"1\",\"function\":"
         "{\"name\":\"f\",\"arguments\":\"{}\"}}]}]}",
         1, "tool calls on a user message"},
        {"{\"messages\":[{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"f\","
         "\"arguments\":5}}]}]}",
         1, "tool call arguments that are not a string or object"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[1]}", 1, "a tool that is not an object"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"name\":\"f\"}],"
         "\"tool_choice\":\"required\"}",
         1, "tool_choice required"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"name\":\"f\"}],"
         "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"f\"}}}",
         1, "a named tool_choice"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tool_choice\":\"sometimes\"}", 1,
         "an unknown tool_choice"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tool_choice\":1}", 1, "a numeric tool_choice"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"audio\":{\"voice\":\"x\"}}", 1, "audio output"},
        {"{\"prompt\":\"x\",\"temperature\":3}", 0, "temperature out of range"},
        {"{\"prompt\":\"x\",\"temperature\":\"hot\"}", 0, "temperature as a string"},
        {"{\"prompt\":\"x\",\"top_p\":0}", 0, "top_p 0"},
        {"{\"prompt\":\"x\",\"max_tokens\":0}", 0, "max_tokens 0"},
        {"{\"prompt\":\"x\",\"max_tokens\":1.5}", 0, "fractional max_tokens"},
        {"{\"prompt\":\"x\",\"n\":2}", 0, "n 2"},
        {"{\"prompt\":\"x\",\"stream\":1}", 0, "stream as a number"},
        {"{\"prompt\":\"x\",\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\"]}", 0, "five stop strings"},
        {"{\"prompt\":\"x\",\"stop\":[\"\"]}", 0, "empty stop string"},
        {"{\"prompt\":[\"a\",\"b\"]}", 0, "prompt array"},
        {"{\"prompt\":\"x\",,}", 0, "double comma"},
        {"{\"prompt\" \"x\"}", 0, "missing colon"},
        {"{\"prompt\":\"x\",\"frequency_penalty\":nan}", 0, "nan literal"},
        {"{\"prompt\":tru}", 0, "bad literal"},
        {"{\"prompt\":\"x\",\"stream_options\":{\"include_usage\":1}}", 0, "include_usage as a number"},
        {"{\"prompt\":\"x\",\"stream_options\":true}", 0, "stream_options not an object"},
    };
    for (size_t i = 0; i < sizeof bad_bodies / sizeof bad_bodies[0]; i++) {
        rc = gen(bad_bodies[i].body, bad_bodies[i].chat, &r, err);
        CHECK(rc != 0 && err[0], "rejected: %s", bad_bodies[i].why);
        http_gen_req_free(&r);
    }

    /* 8 MiB of nesting must not recurse */
    const size_t depth = 1 << 20;
    char *deep = malloc(2 * depth + 32);
    size_t k = (size_t)snprintf(deep, 32, "{\"prompt\":\"x\",\"u\":");
    memset(deep + k, '[', depth);
    memset(deep + k + depth, ']', depth);
    strcpy(deep + k + 2 * depth, "}");
    rc = http_parse_gen(deep, strlen(deep), 0, &r, err, sizeof err);
    CHECK(rc == 0 && !strcmp(r.prompt, "x"), "a million nested arrays in an unknown field");
    http_gen_req_free(&r);
    deep[k] = '{';
    rc = http_parse_gen(deep, strlen(deep), 0, &r, err, sizeof err);
    CHECK(rc != 0, "a million nested brackets with the outermost one mismatched");
    http_gen_req_free(&r);
    free(deep);
    rc = gen("{\"prompt\":\"x\",\"prompt\":\"y\",\"stop\":\"a\",\"stop\":\"b\"}", 0, &r, err);
    CHECK(rc == 0 && !strcmp(r.prompt, "y") && r.n_stop == 1 && !strcmp(r.stop[0], "b"), "duplicate keys: last wins");
    http_gen_req_free(&r);
}

static void test_usage_event(void) {
    http_buf_t b = {0};
    http_put_usage_event(&b, "chatcmpl-7", "chat.completion.chunk", 1700000000, "m", 27, 20, 67);
    CHECK(
        !b.oom &&
            !strcmp(
                b.p,
                "data: {\"id\":\"chatcmpl-7\",\"object\":\"chat.completion.chunk\",\"created\":"
                "1700000000,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":27,"
                "\"completion_tokens\":67,\"total_tokens\":94,\"prompt_tokens_details\":{\"cached_tokens\":20}}}\n\n"),
        "usage event: no choices, the counts");
    free(b.p);
}

static void test_json_out(void) {
    static const struct {
        const char *in;
        size_t n;
        const char *out;
    } cases[] = {
        {"plain", 5, "\"plain\""},
        {"q\"b\\s/", 6, "\"q\\\"b\\\\s/\""},
        {"\n\r\t\b\f", 5, "\"\\n\\r\\t\\b\\f\""},
        {"\x01\x1f\x7f", 3, "\"\\u0001\\u001f\\u007f\""},
        {"a\0b", 3, "\"a\\u0000b\""},
        {"caf\xc3\xa9 \xe4\xb8\xad \xf0\x9f\x98\x80", 14, "\"caf\xc3\xa9 \xe4\xb8\xad \xf0\x9f\x98\x80\""},
        {"\xe2\x80\xa8", 3, "\"\xe2\x80\xa8\""},
        {"a\xc3", 2, "\"a\\ufffd\""},
        {"\xff\xfe", 2, "\"\\ufffd\\ufffd\""},
        {"\xed\xa0\x80", 3, "\"\\ufffd\\ufffd\\ufffd\""},
        {"\xc0\xaf", 2, "\"\\ufffd\\ufffd\""},
        {"\xf4\x90\x80\x80", 4, "\"\\ufffd\\ufffd\\ufffd\\ufffd\""},
        {"\xe4\xb8z", 3, "\"\\ufffd\\ufffdz\""},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        http_buf_t b = {0};
        http_put_json_str(&b, cases[i].in, cases[i].n);
        CHECK(!b.oom && b.p && !strcmp(b.p, cases[i].out), "json output %zu: %s", i, b.p ? b.p : "(null)");
        free(b.p);
    }
    http_gen_req_t r;
    char err[256];
    const char *s = "caf\xc3\xa9 \"x\" \\ \n \x01 \xf0\x9f\x98\x80";
    http_buf_t b = {0};
    http_put(&b, "{\"prompt\":", 10);
    http_put_json_str(&b, s, strlen(s));
    http_put(&b, "}", 1);
    CHECK(http_parse_gen(b.p, b.len, 0, &r, err, sizeof err) == 0 && !strcmp(r.prompt, s), "output parses back");
    http_gen_req_free(&r);
    free(b.p);
}

static void test_auth_and_net(void) {
    http_req_t r;
    CHECK(head("GET /v1/models HTTP/1.1\r\nAuthorization: Bearer topsecret\r\n\r\n", &r) == 0, "parse auth request");
    CHECK(http_bearer_ok(&r, NULL) && http_bearer_ok(&r, ""), "empty key disables auth");
    CHECK(http_bearer_ok(&r, "topsecret"), "matching bearer token");
    CHECK(!http_bearer_ok(&r, "topsecre"), "shorter key rejected");
    CHECK(!http_bearer_ok(&r, "topsecret1"), "longer key rejected");
    CHECK(!http_bearer_ok(&r, "topsecrxt"), "same-length wrong key rejected");

    CHECK(head("GET /v1/models HTTP/1.1\r\nAuthorization: bearer topsecret\r\n\r\n", &r) == 0 &&
              http_bearer_ok(&r, "topsecret"),
          "case-insensitive Bearer scheme");
    CHECK(head("GET /v1/models HTTP/1.1\r\nAuthorization: Bearer   \t topsecret\r\n\r\n", &r) == 0 &&
              http_bearer_ok(&r, "topsecret"),
          "multiple spaces/tabs after Bearer");
    CHECK(head("GET /v1/models HTTP/1.1\r\nAuthorization: Bearertopsecret\r\n\r\n", &r) == 0 &&
              !http_bearer_ok(&r, "topsecret"),
          "Bearer without whitespace rejected");
    CHECK(head("GET /v1/models HTTP/1.1\r\nAuthorization: Basic dXNlcjpwYXNz\r\n\r\n", &r) == 0 &&
              !http_bearer_ok(&r, "dXNlcjpwYXNz"),
          "non-Bearer scheme rejected");
    CHECK(head("GET /v1/models HTTP/1.1\r\n\r\n", &r) == 0 && !http_bearer_ok(&r, "topsecret"),
          "missing Authorization rejected");
    CHECK(!strcmp(http_reason(204), "No Content") && !strcmp(http_reason(401), "Unauthorized"),
          "204 and 401 reason phrases");

    struct sockaddr_in v4_lo = {.sin_family = AF_INET};
    inet_pton(AF_INET, "127.0.0.1", &v4_lo.sin_addr);
    CHECK(http_is_loopback((const struct sockaddr *)&v4_lo), "127.0.0.1 is loopback");
    inet_pton(AF_INET, "127.0.42.9", &v4_lo.sin_addr);
    CHECK(http_is_loopback((const struct sockaddr *)&v4_lo), "127.0.42.9 is loopback");
    inet_pton(AF_INET, "0.0.0.0", &v4_lo.sin_addr);
    CHECK(!http_is_loopback((const struct sockaddr *)&v4_lo), "0.0.0.0 is non-loopback");
    inet_pton(AF_INET, "192.168.1.10", &v4_lo.sin_addr);
    CHECK(!http_is_loopback((const struct sockaddr *)&v4_lo), "192.168.1.10 is non-loopback");

    struct sockaddr_in6 v6 = {.sin6_family = AF_INET6};
    inet_pton(AF_INET6, "::1", &v6.sin6_addr);
    CHECK(http_is_loopback((const struct sockaddr *)&v6), "::1 is loopback");
    inet_pton(AF_INET6, "::", &v6.sin6_addr);
    CHECK(!http_is_loopback((const struct sockaddr *)&v6), ":: is non-loopback");

    char err[256];
    CHECK(http_host_valid("127.0.0.1", 8080, err, sizeof err) == 0, "127.0.0.1 valid");
    CHECK(http_host_valid("localhost", 8080, err, sizeof err) == 0, "localhost valid");
    CHECK(http_host_valid("::1", 8080, err, sizeof err) == 0, "::1 valid");
    CHECK(http_host_valid("", 8080, err, sizeof err) != 0, "empty host rejected");
    CHECK(http_host_valid("nonexistent.invalid", 8080, err, sizeof err) != 0, "unresolvable host rejected");

    static const char *const HOSTS[] = {"127.0.0.1", "::1", "localhost"};
    for (size_t i = 0; i < sizeof HOSTS / sizeof HOSTS[0]; i++) {
        int fds[HTTP_MAX_LISTEN], non_loopback = 1;
        for (int k = 0; k < HTTP_MAX_LISTEN; k++) fds[k] = -1;
        const int n = http_bind_listeners(HOSTS[i], 0, fds, HTTP_MAX_LISTEN, &non_loopback, err, sizeof err);
        CHECK(n >= 1 && !non_loopback, "bind %s on ephemeral port: %s", HOSTS[i], n < 1 ? err : "ok");
        for (int k = 0; k < n; k++) {
            struct sockaddr_storage ss;
            socklen_t sl = sizeof ss;
            CHECK(getsockname(fds[k], (struct sockaddr *)&ss, &sl) == 0, "getsockname %s[%d]", HOSTS[i], k);
            const int cfd = socket(ss.ss_family, SOCK_STREAM, 0);
            CHECK(cfd >= 0 && connect(cfd, (const struct sockaddr *)&ss, sl) == 0, "connect to %s[%d]", HOSTS[i], k);
            const int afd = accept(fds[k], NULL, NULL);
            CHECK(afd >= 0, "accept on %s[%d]", HOSTS[i], k);
            if (afd >= 0) close(afd);
            if (cfd >= 0) close(cfd);
            close(fds[k]);
        }
    }
}

int main(int argc, char **argv) {
    (void)argv;
    if (argc > 1) return 2;
    test_head();
    test_read();
    test_body();
    test_json_out();
    test_usage_event();
    test_auth_and_net();
    printf(g_fail ? "FAILED %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
