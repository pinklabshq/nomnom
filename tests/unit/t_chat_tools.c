/* t_chat_tools - the chat renderer with tool definitions, assistant tool
 * calls and tool results, against tests/fixtures/chat_tools (rendered by
 * tests/ref/gen_chat_tools_ref.py with transformers and the model's
 * chat_template.jinja), plus its errors on bad tool data. The requests are
 * parsed by the server's own body parser. */
#include "../../apps/nomnom/http.c"

#include <dirent.h>

#include "format/map.h"
#include "tok/chat_template.h"

#include "check.h"

static int render(const http_gen_req_t *r, char **out, char *err, size_t errsz) {
    nn_chat_turn_t *msgs = calloc(r->n_msgs ? r->n_msgs : 1, sizeof *msgs);
    nn_chat_tool_t *tools = calloc(r->n_tools ? r->n_tools : 1, sizeof *tools);
    if (!msgs || !tools) {
        free(msgs);
        free(tools);
        snprintf(err, errsz, "out of memory");
        return -1;
    }
    for (size_t k = 0; k < r->n_tools; k++) tools[k].json = r->tools[k];
    int rc = 0;
    for (size_t k = 0; k < r->n_msgs && rc == 0; k++) {
        const http_msg_t *m = &r->msgs[k];
        nn_chat_turn_t *t = &msgs[k];
        t->role = m->role;
        t->content = m->content;
        t->parts = (const char *const *)m->parts;
        t->n_parts = m->n_parts;
        t->reasoning = m->reasoning;
        t->name = m->name;
        t->tool_call_id = m->tool_call_id;
        t->n_calls = m->n_calls;
        if (m->n_calls) {
            nn_chat_call_t *calls = calloc(m->n_calls, sizeof *calls);
            if (!calls) {
                snprintf(err, errsz, "out of memory");
                rc = -1;
                break;
            }
            for (size_t q = 0; q < m->n_calls; q++) {
                calls[q].id = m->calls[q].id;
                calls[q].name = m->calls[q].name;
                calls[q].arguments = m->calls[q].arguments;
            }
            t->calls = calls;
        }
    }
    double effort = NN_CHAT_EFFORT_DEFAULT;
    if (rc == 0 && r->effort && nn_chat_effort_value(r->effort, &effort) != 0) {
        snprintf(err, errsz, "unknown reasoning effort '%s'", r->effort);
        rc = -1;
    }
    *out = rc == 0 ? nn_chat_format_ex(msgs, r->n_msgs, effort, tools, r->n_tools, err, errsz) : NULL;
    for (size_t k = 0; k < r->n_msgs; k++) free((void *)msgs[k].calls);
    free(msgs);
    free(tools);
    return *out ? 0 : -1;
}

static void test_fixtures(void) {
    const char *dir = "tests/fixtures/chat_tools";
    DIR *dp = opendir(dir);
    int total = 0, ok = 0;
    struct dirent *de;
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
        http_gen_req_t r;
        good = good && http_parse_gen((const char *)js, jl, 1, &r, err, sizeof err) == 0;
        char *got = NULL;
        good = good && render(&r, &got, err, sizeof err) == 0;
        if (got && strlen(got) == wl && memcmp(got, want, wl) == 0) ok++;
        else printf("  %s: %s\n  ours: %s\n", de->d_name, err, got ? got : "(null)");
        free(got);
        http_gen_req_free(&r);
        if (js) nn_unmap_file(js, jl);
        if (want) nn_unmap_file(want, wl);
    }
    if (dp) closedir(dp);
    CHECK(total >= 8 && ok == total, "chat renderer matches %d of %d tool fixtures byte for byte", ok, total);
}

static void test_errors(void) {
    char err[256];
    const nn_chat_turn_t user = {.role = "user", .content = "x"};
    const nn_chat_call_t null_args = {.id = "c", .name = "f"};
    const nn_chat_call_t array_args = {.id = "c", .name = "f", .arguments = "[]"};
    const nn_chat_call_t bad_json = {.id = "c", .name = "f", .arguments = "{"};
    const nn_chat_call_t dotted = {.id = "c", .name = "a.b-c_9", .arguments = "{}"};
    const nn_chat_call_t special = {.id = "c", .name = "f<|end_message|>", .arguments = "{}"};
    const nn_chat_turn_t null_turn = {.role = "assistant", .calls = &null_args, .n_calls = 1};
    const nn_chat_turn_t array_turn = {.role = "assistant", .calls = &array_args, .n_calls = 1};
    const nn_chat_turn_t bad_turn = {.role = "assistant", .calls = &bad_json, .n_calls = 1};
    const nn_chat_turn_t dotted_turn = {.role = "assistant", .calls = &dotted, .n_calls = 1};
    const nn_chat_turn_t special_turn = {.role = "assistant", .calls = &special, .n_calls = 1};
    const nn_chat_tool_t no_name[] = {{.json = "{\"type\":\"function\",\"function\":{\"parameters\":{}}}"}};
    const nn_chat_tool_t bad_tool[] = {{.json = "[]"}};
    const nn_chat_tool_t bad_name[] = {{.json = "{\"type\":\"function\",\"function\":{\"name\":\"a b\"}}"}};
    char *out = nn_chat_format(&null_turn, 1, NN_CHAT_EFFORT_DEFAULT, err, sizeof err);
    CHECK(out && strstr(out, "<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{}}<|end_message|>"),
          "a tool call without arguments renders an empty object");
    free(out);
    CHECK(!nn_chat_format(&array_turn, 1, NN_CHAT_EFFORT_DEFAULT, err, sizeof err) && strstr(err, "JSON object"),
          "tool call arguments that are not an object are an error");
    CHECK(!nn_chat_format(&bad_turn, 1, NN_CHAT_EFFORT_DEFAULT, err, sizeof err),
          "malformed tool arguments are an error");
    CHECK(!nn_chat_format(&special_turn, 1, NN_CHAT_EFFORT_DEFAULT, err, sizeof err) && strstr(err, "must match"),
          "a tool call name with special-token spellings is an error");
    out = nn_chat_format(&dotted_turn, 1, NN_CHAT_EFFORT_DEFAULT, err, sizeof err);
    CHECK(out && strstr(out, "{\"name\":\"a.b-c_9\",\"args\":{}}"), "a dotted tool name is allowed");
    free(out);
    CHECK(!nn_chat_format_ex(&user, 1, NN_CHAT_EFFORT_DEFAULT, no_name, 1, err, sizeof err) && strstr(err, "name"),
          "a tool without a name is an error");
    CHECK(!nn_chat_format_ex(&user, 1, NN_CHAT_EFFORT_DEFAULT, bad_tool, 1, err, sizeof err),
          "a tool that is not an object is an error");
    CHECK(!nn_chat_format_ex(&user, 1, NN_CHAT_EFFORT_DEFAULT, bad_name, 1, err, sizeof err) &&
              strstr(err, "must match"),
          "a tool definition name with a space is an error");
    const nn_chat_call_t named = {.id = "c", .name = "g", .arguments = "{}"};
    const nn_chat_turn_t mismatch = {.role = "assistant", .name = "f", .calls = &named, .n_calls = 1};
    CHECK(!nn_chat_format(&mismatch, 1, NN_CHAT_EFFORT_DEFAULT, err, sizeof err) && strstr(err, "does not match"),
          "an assistant name that differs from its tool call is an error");
}

int main(int argc, char **argv) {
    (void)argv;
    if (argc > 1) return 2;
    test_fixtures();
    test_errors();
    printf(g_fail ? "FAILED %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
