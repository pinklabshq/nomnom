/* t_tok - chat template acceptance: the chatml fixtures render byte for byte. */
#include "tok/chat_template.h"
#include "util/json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (cond) printf("ok   - %s\n", msg); \
    else { printf("FAIL - %s\n", msg); g_fail++; } \
} while (0)

static int exists(const char *p) { struct stat st; return stat(p, &st) == 0; }

static unsigned char *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc((size_t)sz + 1);
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[n] = 0;
    *len = n;
    return buf;
}

/* ---- chat fixtures ---------------------------------------------------------- */

static int parse_conv(const char *json, size_t len, nn_chat_msg_t *msgs, size_t cap, size_t *n) {
    jl_cursor c = { json, json + len };
    *n = 0;
    if (jl_expect(&c, '[') != 0) return -1;
    while (jl_peek(&c) != ']') {
        if (*n) { if (jl_expect(&c, ',') != 0) return -1; }
        if (jl_expect(&c, '{') != 0 || *n >= cap) return -1;
        char *role = NULL, *content = NULL;
        while (jl_peek(&c) != '}') {
            if (role || content) { if (jl_expect(&c, ',') != 0) return -1; }
            char key[64]; size_t kl, vl;
            if (jl_parse_string(&c, key, sizeof key, &kl) != 0 || jl_expect(&c, ':') != 0) return -1;
            char *val = malloc(65536);
            if (jl_parse_string(&c, val, 65536, &vl) != 0) { free(val); return -1; }
            if (strcmp(key, "role") == 0) role = val;
            else if (strcmp(key, "content") == 0) content = val;
            else free(val);
        }
        c.p++;
        if (!role || !content) return -1;
        msgs[*n].role = role; msgs[*n].content = content;
        (*n)++;
    }
    return 0;
}

static void test_chat(void) {
    char cmd[512], path[256], err[256];
    int need = 0;
    for (int i = 1; i <= 6; i++) {
        snprintf(path, sizeof path, "tests/fixtures/chat/conv_%d.qwen15.txt", i);
        if (!exists(path)) need = 1;
    }
    if (need) {
        snprintf(cmd, sizeof cmd, "python3 tests/ref/gen_chat_ref.py >/dev/null 2>&1");
        if (system(cmd) != 0) { printf("FAIL - chat reference generation\n"); g_fail++; return; }
    }
    int ok = 0;
    for (int i = 1; i <= 6; i++) {
        size_t jlen, rlen;
        snprintf(path, sizeof path, "tests/fixtures/chat/conv_%d.json", i);
        unsigned char *json = read_file(path, &jlen);
        snprintf(path, sizeof path, "tests/fixtures/chat/conv_%d.qwen15.txt", i);
        unsigned char *ref = read_file(path, &rlen);
        nn_chat_msg_t msgs[16]; size_t n = 0;
        if (!json || !ref || parse_conv((const char *)json, jlen, msgs, 16, &n) != 0) {
            printf("FAIL - conv_%d: cannot read fixture\n", i); g_fail++;
            free(json); free(ref);
            continue;
        }
        char *out = nn_chat_render_id(NN_CHAT_CHATML, msgs, n, 1, err, sizeof err);
        if (out && strlen(out) == rlen && memcmp(out, ref, rlen) == 0) ok++;
        else {
            printf("DIFF conv_%d:\n--- ours ---\n%s\n--- ref ---\n%s\n", i, out ? out : "(NULL)", ref);
        }
        free(out);
        for (size_t k = 0; k < n; k++) { free((char *)msgs[k].role); free((char *)msgs[k].content); }
        free(json); free(ref);
    }
    CHECK(ok == 6, "chatml renders the 6 fixture conversations byte for byte");
    char *none = nn_chat_render_id(NN_CHAT_LLAMA3, NULL, 0, 1, err, sizeof err);
    CHECK(none == NULL && strstr(err, "llama3"), "unimplemented templates return NULL with an error naming them");
}

int main(void) {
    test_chat();
    printf(g_fail ? "FAILED %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
