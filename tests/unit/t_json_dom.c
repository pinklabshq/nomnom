/* t_json_dom - the JSON tree behind the chat renderer: Python's spelling of
 * numbers, the escapes json.dumps uses for control characters and NUL, and
 * duplicate keys keeping the last value at the first position. The expected
 * strings come from python3's json.loads plus json.dumps. */
#include "util/json_dom.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "check.h"

static char *dump(const char *json, int sort_keys) {
    nn_jdom_t *v = NULL;
    char err[128];
    if (nn_jdom_parse(json, strlen(json), &v, err, sizeof err) != 0) return NULL;
    size_t n = 0;
    char *s = nn_jdom_dump(v, sort_keys, &n, err, sizeof err);
    nn_jdom_free(v);
    return s;
}

static void test_numbers(void) {
    static const struct {
        const char *in, *out;
    } cases[] = {
        {"0", "0"},
        {"-0", "0"},
        {"1", "1"},
        {"-1", "-1"},
        {"123456789012345678901234567890", "123456789012345678901234567890"},
        {"1.50", "1.5"},
        {"6e4", "60000.0"},
        {"1e16", "1e+16"},
        {"1e15", "1000000000000000.0"},
        {"1e-7", "1e-07"},
        {"0.0001", "0.0001"},
        {"0.00001", "1e-05"},
        {"-0.0", "-0.0"},
        {"1E5", "100000.0"},
        {"2.5e-5", "2.5e-05"},
        {"3.141592653589793", "3.141592653589793"},
        {"1.7976931348623157e308", "1.7976931348623157e+308"},
        {"5e-324", "5e-324"},
        {"123.456", "123.456"},
        {"100.0", "100.0"},
        {"1e-4", "0.0001"},
        {"0.1", "0.1"},
        {"1e22", "1e+22"},
        {"9007199254740993.0", "9007199254740992.0"},
        {"-1.5e-10", "-1.5e-10"},
        {"1234567890.1234567", "1234567890.1234567"},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        char *got = dump(cases[i].in, 0);
        CHECK(got && !strcmp(got, cases[i].out), "number %s: %s", cases[i].in, got ? got : "(null)");
        free(got);
    }
}

static void test_strings(void) {
    static const struct {
        const char *in, *out;
    } cases[] = {
        {"\"a\\u0000b\"", "\"a\\u0000b\""},
        {"\"\\u0000\\u0001\\n\\r\\t\\b\\f\\u001f\"", "\"\\u0000\\u0001\\n\\r\\t\\b\\f\\u001f\""},
        {"\"x\\u007fy\"", "\"x\x7fy\""},
        {"\"caf\\u00e9\"", "\"caf\xc3\xa9\""},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        char *got = dump(cases[i].in, 0);
        CHECK(got && !strcmp(got, cases[i].out), "string %zu: %s", i, got ? got : "(null)");
        free(got);
    }
}

static void test_duplicate_keys(void) {
    static const struct {
        const char *in, *plain, *sorted;
    } cases[] = {
        {"{\"a\":1,\"b\":2,\"a\":3}", "{\"a\":3,\"b\":2}", "{\"a\":3,\"b\":2}"},
        {"{\"b\":1,\"a\":2,\"b\":3}", "{\"b\":3,\"a\":2}", "{\"a\":2,\"b\":3}"},
        {"{\"a\\u0000b\":1,\"a\\u0000b\":2}", "{\"a\\u0000b\":2}", "{\"a\\u0000b\":2}"},
        {"{\"b\":1,\"a\\u0000\":2}", "{\"b\":1,\"a\\u0000\":2}", "{\"a\\u0000\":2,\"b\":1}"},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        char *got = dump(cases[i].in, 0);
        CHECK(got && !strcmp(got, cases[i].plain), "duplicate keys %zu: %s", i, got ? got : "(null)");
        free(got);
        got = dump(cases[i].in, 1);
        CHECK(got && !strcmp(got, cases[i].sorted), "sorted duplicate keys %zu: %s", i, got ? got : "(null)");
        free(got);
    }
}

int main(int argc, char **argv) {
    (void)argv;
    if (argc > 1) return 2;
    test_numbers();
    test_strings();
    test_duplicate_keys();
    printf(g_fail ? "FAILED %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
