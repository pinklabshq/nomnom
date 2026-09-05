/* t_tok - tokenizer acceptance (tasks.md 1.6).
 *
 * 1. id-for-id parity with HF tokenizers on the 2000-line corpus
 * 2. decode(encode(line)) == line (byte-level round trip)
 * 3. streaming detokenizer never emits partial UTF-8
 * 4. encode throughput >= 2M tok/s English
 */
#include "nnq/nnq.h"
#include "tok/tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#define MLX_DIR "/Users/pavanmanish/models/mlx/qwen15-4bit"
#define HF_DIR  "/Users/pavanmanish/models/nomnom/src/qwen15"

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (cond) printf("ok   - %s\n", msg); \
    else { printf("FAIL - %s\n", msg); g_fail++; } \
} while (0)

static int exists(const char *p) { struct stat st; return stat(p, &st) == 0; }

static double now_s(void) { return (double)clock() / CLOCKS_PER_SEC; }

int main(void) {
    char cmd[1024], err[4096];

    /* pack a fresh artifact if needed */
    if (!exists("/tmp/t_tok_artifact.nnq")) {
        const char *src = exists(MLX_DIR "/config.json") ? MLX_DIR : (exists(HF_DIR "/config.json") ? HF_DIR : NULL);
        if (!src) { printf("SKIP - no model directories present\n"); return 0; }
        snprintf(cmd, sizeof cmd, "./build/nomnom pack %s -o /tmp/t_tok_artifact.nnq >/dev/null 2>&1", src);
        if (system(cmd) != 0) { printf("FAIL - could not pack artifact\n"); return 1; }
    }

    nnq_file_t *f = NULL;
    if (nnq_open(&f, "/tmp/t_tok_artifact.nnq", err, sizeof err) != 0) {
        printf("FAIL - artifact open: %s\n", err);
        return 1;
    }
    const void *blob; uint64_t blob_len;
    blob = nnq_tokenizer(f, &blob_len);

    nn_tok_t *tok = NULL;
    if (nn_tok_load(&tok, blob, blob_len, err, sizeof err) != 0) {
        printf("FAIL - tokenizer load: %s\n", err);
        return 1;
    }
    CHECK(tok != NULL, "tokenizer loads from the artifact blob");

    /* reference ids: regenerate if missing */
    if (!exists("build/fixtures/tok/qwen15.ids")) {
        snprintf(cmd, sizeof cmd, "python3 tools/gen_tok_ref.py " HF_DIR "/tokenizer.json >/dev/null 2>&1 || python3 tools/gen_tok_ref.py " MLX_DIR "/tokenizer.json >/dev/null 2>&1");
        if (system(cmd) != 0) { printf("FAIL - reference generation\n"); return 1; }
    }
    FILE *rf = fopen("build/fixtures/tok/qwen15.ids", "r");
    if (!rf) { printf("FAIL - no reference ids\n"); return 1; }

    FILE *cf = fopen("tests/fixtures/tok_corpus.txt", "rb");
    if (!cf) { printf("FAIL - no corpus\n"); return 1; }

    /* ---- 1+2: id parity and round trip over the whole corpus ---- */
    int lines = 0, lines_ok = 0, rt_bad = 0;
    char line[8192];
    while (fgets(line, sizeof line, cf)) {
        size_t ll = strlen(line);
        while (ll && (line[ll-1] == '\n' || line[ll-1] == '\r')) line[--ll] = 0;
        /* the reference file preserves one trailing empty "line" for the final \n */
        int32_t *ids = NULL; size_t n = 0;
        if (nn_tok_encode(tok, line, ll, &ids, &n, err, sizeof err) != 0) { printf("FAIL - encode: %s\n", err); g_fail++; free(ids); break; }

        char ref[16384];
        if (!fgets(ref, sizeof ref, rf)) ref[0] = 0;
        /* compare ids against the reference */
        size_t ref_n = 0; int ref_ok = 1;
        int32_t ref_ids[4096];
        char *save = NULL; char *tok_s = strtok_r(ref, " \n", &save);
        while (tok_s && ref_n < 4096) { ref_ids[ref_n++] = (int32_t)atoi(tok_s); tok_s = strtok_r(NULL, " \n", &save); }
        if (ref_n != n) ref_ok = 0;
        else for (size_t k = 0; k < n; k++) if (ids[k] != ref_ids[k]) { ref_ok = 0; break; }
        if (ref_ok) lines_ok++; else {
            if (lines - lines_ok < 3)
                printf("DIFF line %d: ours %zu ids, ref %zu ids\n", lines, n, ref_n);
        }
        lines++;

        /* round trip */
        unsigned char *dec = NULL; size_t dec_len = 0;
        if (nn_tok_decode(tok, ids, n, &dec, &dec_len, err, sizeof err) != 0) { printf("FAIL - decode line %d: %s\n", lines, err); g_fail++; }
        else {
            if (dec_len != ll || memcmp(dec, line, ll) != 0) rt_bad++;
            free(dec);
        }
        free(ids);
    }
    fclose(cf); fclose(rf);
    printf("corpus: %d lines, %d id-parity ok\n", lines, lines_ok);
    CHECK(lines >= 2000 && lines_ok == lines, "2000+ lines id-for-id vs HF tokenizers");
    CHECK(rt_bad == 0, "decode(encode(line)) == line for every line");

    /* ---- 3: streaming detokenizer: never emits partial UTF-8 ---- */
    {
        const char *s = "héllo wörld 你好世界 🎉🌍 emoji 😀 end";
        int32_t *ids = NULL; size_t n = 0;
        nn_tok_encode(tok, s, strlen(s), &ids, &n, err, sizeof err);
        nn_detok_t *d = nn_detok_new(tok);
        unsigned char acc[4096]; size_t acc_len = 0;
        for (size_t i = 0; i < n; i++) {
            size_t el = 0;
            const char *em = nn_detok_push(d, ids[i], &el);
            if (em && el) { memcpy(acc + acc_len, em, el); acc_len += el; }
        }
        size_t fl = 0;
        const char *tail = nn_detok_flush(d, &fl);
        if (tail && fl) { memcpy(acc + acc_len, tail, fl); acc_len += fl; }
        CHECK(acc_len == strlen(s) && memcmp(acc, s, acc_len) == 0,
              "streaming detokenizer: complete UTF-8 only, full round trip");
        nn_detok_free(d);
        free(ids);
    }

    /* ---- 4: bench >= 2M tok/s on English ---- */
    {
        const char *unit = "The quick brown fox jumps over the lazy dog and packs "
                           "a surprisingly long tail of tokens for the benchmark harness. ";
        size_t unit_len = strlen(unit);
        size_t reps = 20000;
        char *big = malloc(unit_len * reps + 1);
        for (size_t i = 0; i < reps; i++) memcpy(big + i * unit_len, unit, unit_len);
        size_t big_len = unit_len * reps;
        int32_t *ids = NULL; size_t n = 0;
        double t0 = now_s();
        nn_tok_encode(tok, big, big_len, &ids, &n, err, sizeof err);
        double dt = now_s() - t0;
        double tps = dt > 0 ? (double)n / dt : 0;
        printf("bench: %zu tokens in %.3fs = %.0f tok/s\n", n, dt, tps);
        CHECK(n > 100000 && tps >= 2e6, "encode throughput >= 2M tok/s");
        free(ids); free(big);
    }

    nn_tok_free(tok);
    nnq_close(f);
    printf(g_fail ? "FAILED %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
