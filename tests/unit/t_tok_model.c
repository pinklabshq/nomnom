/* t_tok_model - the tokenizer built from the real Inkling-2-Mini files by the
 * converter: the docs/inkling2.md §7 chat example encodes to its 19 ids, and
 * every string of the tests/ref/gen_tok_ref.py corpus pre-tokenizes, encodes
 * and round-trips exactly like HF tokenizers. Skips without the model directory
 * ($NOMNOM_INKLING_DIR, default ~/models/inkling-2-mini) or the .venv.
 * --bench reports encode throughput on English text instead. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "../../apps/nomnom/convert_tok.c"
#include "tok/chat_template.h"

static int g_fail = 0;
#define CHECK(cond, msg)                                                                                               \
    do {                                                                                                               \
        if (cond) printf("ok   - %s\n", msg);                                                                          \
        else {                                                                                                         \
            printf("FAIL - %s\n", msg);                                                                                \
            g_fail++;                                                                                                  \
        }                                                                                                              \
    } while (0)

#define VENV_PY ".venv/bin/python"

static int exists(const char *p) {
    struct stat st;
    return stat(p, &st) == 0;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void print_escaped(const char *label, const uint8_t *s, size_t n) {
    printf("  %s \"", label);
    for (size_t i = 0; i < n && i < 400; i++) {
        if (s[i] >= 0x20 && s[i] < 0x7f && s[i] != '"' && s[i] != '\\') putchar(s[i]);
        else printf("\\x%02x", s[i]);
    }
    printf(n > 400 ? "\"... (%zu bytes)\n" : "\" (%zu bytes)\n", n);
}

static void print_ids(const char *label, const uint32_t *ids, size_t n) {
    printf("  %s [", label);
    for (size_t i = 0; i < n && i < 40; i++) printf("%s%u", i ? ", " : "", ids[i]);
    printf(n > 40 ? ", ...] (%zu)\n" : "] (%zu)\n", n);
}

static void test_example(const nn_tok_t *t) {
    const nn_chat_turn_t msg = {.role = "user", .content = "Hello, world!"};
    char err[256];
    char *text = nn_chat_format(&msg, 1, NN_CHAT_EFFORT_DEFAULT, err, sizeof err);
    static const int32_t want[] = {200002, 200004, 34182,  279,    154554, 150628, 25,     220, 15,    13,
                                   24,     200010, 200000, 200004, 32269,  11,     150770, 0,   200010};
    int32_t *ids = NULL;
    size_t n = 0;
    const int ok = text && nn_tok_encode(t, text, strlen(text), &ids, &n, err, sizeof err) == 0 &&
                   n == sizeof want / sizeof want[0] && memcmp(ids, want, sizeof want) == 0;
    CHECK(ok, "the §7 single-turn example renders and encodes to its 19 ids");
    free(ids);
    free(text);
    CHECK(nn_tok_n_vocab(t) == 200058 && nn_tok_is_eos(t, 200006) && !nn_tok_is_eos(t, 200010) &&
              nn_tok_is_special(t, 199998) && nn_tok_is_special(t, 200057) && !nn_tok_is_special(t, 199997),
          "200,058 ids, specials 199998..200057, eos 200006");
}

typedef struct {
    const uint8_t *p, *end;
} rd_t;

static int rd_u32(rd_t *r, uint32_t *v) {
    if (r->end - r->p < 4) return -1;
    *v = (uint32_t)r->p[0] | (uint32_t)r->p[1] << 8 | (uint32_t)r->p[2] << 16 | (uint32_t)r->p[3] << 24;
    r->p += 4;
    return 0;
}

static int rd_span(rd_t *r, uint32_t n, size_t width, const uint8_t **out) {
    if ((uint64_t)(r->end - r->p) < (uint64_t)n * width) return -1;
    *out = r->p;
    r->p += (size_t)n * width;
    return 0;
}

static void test_corpus(const nn_tok_t *t, const char *dir) {
    char cmd[8192], path[4096] = "", err[256];
    snprintf(cmd, sizeof cmd, VENV_PY " -I tests/ref/gen_tok_ref.py '%s' build/fixtures/tok", dir);
    FILE *p = popen(cmd, "r");
    if (!p || !fgets(path, sizeof path, p) || pclose(p) != 0) {
        CHECK(0, "gen_tok_ref.py produced the corpus");
        return;
    }
    path[strcspn(path, "\n")] = 0;
    const uint8_t *map;
    size_t size;
    if (nn_map_file(path, &map, &size, err, sizeof err) != 0) {
        CHECK(0, err);
        return;
    }
    rd_t r = {map, map + size};
    uint32_t count = 0;
    const int bad_magic = size < 8 || memcmp(map, "NNTC", 4) != 0;
    r.p += 4;
    if (bad_magic || rd_u32(&r, &count)) {
        CHECK(0, "corpus header");
        nn_unmap_file(map, size);
        return;
    }
    uint32_t n_ok = 0, n_split = 0, n_rt = 0, rec = 0;
    int shown_ids = 0, shown_split = 0, shown_rt = 0;
    for (; rec < count; rec++) {
        uint32_t tl, ni, np;
        const uint8_t *text, *want, *pieces;
        if (rd_u32(&r, &tl) || rd_span(&r, tl, 1, &text) || rd_u32(&r, &ni) || rd_span(&r, ni, 4, &want) ||
            rd_u32(&r, &np) || rd_span(&r, np, 4, &pieces))
            break;
        int32_t *ids = NULL;
        size_t n = 0;
        if (nn_tok_encode(t, (const char *)text, tl, &ids, &n, err, sizeof err) == 0 && n == ni &&
            memcmp(ids, want, 4 * (size_t)ni) == 0) {
            n_ok++;
        } else if (!shown_ids++) {
            printf("first id mismatch, string %u:\n", rec);
            print_escaped("text", text, tl);
            print_ids("want", (const uint32_t *)want, ni);
            print_ids("got ", (const uint32_t *)ids, ids ? n : 0);
        }
        size_t pos = 0, k = 0;
        int same = 1;
        for (; pos < tl && same; k++) {
            const size_t e = nn_pretok_next(text, tl, pos);
            uint32_t w = 0;
            if (k < np) memcpy(&w, pieces + 4 * k, 4);
            same = k < np && e - pos == w;
            pos = e;
        }
        if (same && k == np) n_split++;
        else if (!shown_split++) {
            printf("first pre-tokenizer mismatch, string %u, piece %zu:\n", rec, k - 1);
            print_escaped("text", text, tl);
        }
        char *back = NULL;
        size_t bl = 0;
        if (ids && nn_tok_decode(t, ids, n, &back, &bl, err, sizeof err) == 0 && bl == tl &&
            memcmp(back, text, tl) == 0)
            n_rt++;
        else if (!shown_rt++) {
            printf("first round-trip mismatch, string %u:\n", rec);
            print_escaped("text", text, tl);
        }
        free(back);
        free(ids);
    }
    nn_unmap_file(map, size);
    char msg[256];
    snprintf(msg, sizeof msg, "corpus read whole (%u of %u strings)", rec, count);
    CHECK(rec == count && r.p == r.end && count >= 2000, msg);
    snprintf(msg, sizeof msg, "ids match HF tokenizers on %u of %u strings", n_ok, count);
    CHECK(n_ok == count, msg);
    snprintf(msg, sizeof msg, "pre-tokenizer pieces match HF on %u of %u strings", n_split, count);
    CHECK(n_split == count, msg);
    snprintf(msg, sizeof msg, "decode(encode(x)) == x on %u of %u strings", n_rt, count);
    CHECK(n_rt == count, msg);
}

static int bench(const nn_tok_t *t, const char *dir) {
    char path[4096], err[256];
    snprintf(path, sizeof path, "%s/README.md", dir);
    const uint8_t *map;
    size_t size;
    if (nn_map_file(path, &map, &size, err, sizeof err) != 0 || size == 0) {
        fprintf(stderr, "bench: %s\n", err);
        return 1;
    }
    const size_t reps = (16u << 20) / size + 1, total = reps * size;
    char *buf = malloc(total);
    for (size_t i = 0; buf && i < reps; i++) memcpy(buf + i * size, map, size);
    nn_unmap_file(map, size);
    if (!buf) return 1;
    double best = 1e30;
    size_t n = 0;
    for (int run = 0; run < 3; run++) {
        int32_t *ids = NULL;
        const double t0 = now_s();
        if (nn_tok_encode(t, buf, total, &ids, &n, err, sizeof err) != 0) {
            fprintf(stderr, "bench: %s\n", err);
            free(buf);
            return 1;
        }
        const double dt = now_s() - t0;
        if (dt < best) best = dt;
        free(ids);
    }
    printf("encode: %.1f MB in %.3f s = %.1f MB/s, %zu tokens (%.2f bytes/token)\n", total / 1e6, best,
           total / 1e6 / best, n, (double)total / (double)n);
    free(buf);
    return 0;
}

int main(int argc, char **argv) {
    const char *dir = getenv("NOMNOM_INKLING_DIR");
    char def[4096], tj[4096], err[256];
    if (!dir) {
        snprintf(def, sizeof def, "%s/models/inkling-2-mini", getenv("HOME") ? getenv("HOME") : "");
        dir = def;
    }
    snprintf(tj, sizeof tj, "%s/tokenizer.json", dir);
    if (!exists(tj) || !exists(VENV_PY)) {
        printf("SKIP - needs %s and " VENV_PY "\n", tj);
        return 77;
    }
    uint8_t *blob = NULL;
    size_t len = 0;
    const double t0 = now_s();
    if (convert_tok(dir, &blob, &len) != 1) {
        printf("FAIL - convert_tok on %s\n", dir);
        return 1;
    }
    const double t1 = now_s();
    nn_tok_t *t = nn_tok_open(blob, len, err, sizeof err);
    printf("blob %zu bytes, built in %.0f ms, opened in %.0f ms\n", len, (t1 - t0) * 1e3, (now_s() - t1) * 1e3);
    CHECK(t != NULL, "the converter's blob opens");
    if (!t) return 1;
    int rc;
    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {
        rc = bench(t, dir);
    } else {
        test_example(t);
        test_corpus(t, dir);
        printf(g_fail ? "FAILED %d\n" : "all passed\n", g_fail);
        rc = g_fail ? 1 : 0;
    }
    nn_tok_close(t);
    free(blob);
    return rc;
}
