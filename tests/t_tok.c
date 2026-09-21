/* t_tok - tokenizer acceptance.
 *
 *   ./build/tests/t_tok          correctness: HF id parity on the 2000-line corpus,
 *                                decode(encode(x)) == NFC(x), streaming UTF-8, added
 *                                tokens, chatml fixtures
 *   ./build/tests/t_tok --bench  throughput gates (English >= 2M tok/s, CJK >= 500k tok/s,
 *                                512-token prompt <= 1 ms), best of 5
 */
#include "nnq/nnq.h"
#include "nnq/sha256.h"
#include "tok/chat_template.h"
#include "tok/tokenizer.h"
#include "util/json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

/* Optional local checkpoint dirs; override with NOMNUM_MLX_DIR / NOMNUM_HF_DIR.
   Tests SKIP cleanly when neither is present. */
static const char *mlx_dir(void) { const char *e = getenv("NOMNUM_MLX_DIR"); return e ? e : "models/mlx/qwen15-4bit"; }
static const char *hf_dir(void)  { const char *e = getenv("NOMNUM_HF_DIR");  return e ? e : "models/nomnom/src/qwen15"; }
#define ARTIFACT "/tmp/t_tok_artifact.nnq"
#define CORPUS  "tests/fixtures/tok_corpus.txt"
#define REF     "build/fixtures/tok/qwen15"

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

typedef struct { char **v; size_t *len; size_t n; } lines_t;

/* split on '\n' in place; a trailing newline does not produce an empty line */
static lines_t split_lines(unsigned char *buf, size_t len) {
    lines_t L = { NULL, NULL, 0 };
    size_t cap = 2048;
    L.v = malloc(cap * sizeof(char *)); L.len = malloc(cap * sizeof(size_t));
    size_t start = 0;
    for (size_t i = 0; i <= len; i++) {
        if (i == len || buf[i] == '\n') {
            if (i == len && start == len) break;
            if (L.n == cap) { cap *= 2; L.v = realloc(L.v, cap * sizeof(char *)); L.len = realloc(L.len, cap * sizeof(size_t)); }
            L.v[L.n] = (char *)buf + start; L.len[L.n] = i - start;
            if (i < len) buf[i] = 0;
            L.n++;
            start = i + 1;
        }
    }
    return L;
}

static size_t parse_ids(const char *s, int32_t *out, size_t cap) {
    size_t n = 0;
    while (*s && n < cap) {
        char *end;
        long v = strtol(s, &end, 10);
        if (end == s) break;
        out[n++] = (int32_t)v;
        s = end;
    }
    return n;
}

static void print_escaped(const char *s, size_t len) {
    for (size_t i = 0; i < len && i < 200; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\r') fputs("\\r", stdout);
        else if (c == '\t') fputs("\\t", stdout);
        else if (c < 0x20) printf("\\x%02x", c);
        else putchar(c);
    }
    if (len > 200) fputs("...", stdout);
}

static void print_ids(const int32_t *ids, size_t n) {
    putchar('[');
    for (size_t i = 0; i < n && i < 40; i++) printf(i ? " %d" : "%d", ids[i]);
    if (n > 40) fputs(" ...", stdout);
    putchar(']');
}

static int utf8_valid(const unsigned char *s, size_t len) {
    for (size_t i = 0; i < len; ) {
        unsigned char c = s[i];
        size_t need = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
        if (need == 0 || i + need > len) return 0;
        for (size_t k = 1; k < need; k++) if ((s[i + k] & 0xC0) != 0x80) return 0;
        i += need;
    }
    return 1;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int is_cjk_line(const char *s, size_t len) {
    size_t cps = 0, cjk = 0;
    for (size_t i = 0; i < len; ) {
        unsigned char c = (unsigned char)s[i];
        size_t need = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : 4;
        uint32_t cp = need == 1 ? c : need == 2 ? (c & 0x1Fu) : need == 3 ? (c & 0x0Fu) : (c & 0x07u);
        for (size_t k = 1; k < need && i + k < len; k++) cp = (cp << 6) | ((unsigned char)s[i + k] & 0x3Fu);
        i += need;
        cps++;
        if ((cp >= 0x2E80 && cp <= 0x9FFF) || (cp >= 0xAC00 && cp <= 0xD7AF) || (cp >= 0xF900 && cp <= 0xFAFF) ||
            (cp >= 0xFF00 && cp <= 0xFFEF) || (cp >= 0x20000 && cp <= 0x3134F)) cjk++;
    }
    return cps >= 4 && cjk * 2 >= cps;
}

static int is_ascii_line(const char *s, size_t len) {
    for (size_t i = 0; i < len; i++) if ((unsigned char)s[i] >= 0x80) return 0;
    return len > 0;
}

/* join the selected lines with '\n', repeated `reps` times */
static char *join_lines(const lines_t *L, int (*pred)(const char *, size_t), int reps, size_t *out_len) {
    size_t total = 0;
    for (size_t i = 0; i < L->n; i++) if (pred(L->v[i], L->len[i])) total += L->len[i] + 1;
    char *buf = malloc(total * (size_t)reps + 1);
    size_t o = 0;
    for (int r = 0; r < reps; r++)
        for (size_t i = 0; i < L->n; i++)
            if (pred(L->v[i], L->len[i])) { memcpy(buf + o, L->v[i], L->len[i]); o += L->len[i]; buf[o++] = '\n'; }
    buf[o] = 0;
    *out_len = o;
    return buf;
}

static double best_encode_s(const nn_tok_t *tok, const char *text, size_t len, size_t *n_ids) {
    char err[256];
    double best = 1e30;
    for (int i = 0; i < 5; i++) {
        int32_t *ids = NULL; size_t n = 0;
        double t0 = now_s();
        nn_tok_encode(tok, text, len, 0, &ids, &n, err, sizeof err);
        double dt = now_s() - t0;
        if (dt < best) best = dt;
        *n_ids = n;
        free(ids);
    }
    return best;
}

static int run_bench(const nn_tok_t *tok, const lines_t *corpus) {
    char err[256];
    size_t eng_len, cjk_len, n;
    char *eng = join_lines(corpus, is_ascii_line, 8, &eng_len);
    char *cjk = join_lines(corpus, is_cjk_line, 8, &cjk_len);

    double eng_s = best_encode_s(tok, eng, eng_len, &n);
    double eng_tps = (double)n / eng_s;
    printf("bench: english %zu tokens, %.3f ms, %.0f tok/s\n", n, eng_s * 1e3, eng_tps);
    CHECK(eng_tps >= 2e6, "english >= 2,000,000 tok/s");

    double cjk_s = best_encode_s(tok, cjk, cjk_len, &n);
    double cjk_tps = (double)n / cjk_s;
    printf("bench: cjk %zu tokens, %.3f ms, %.0f tok/s\n", n, cjk_s * 1e3, cjk_tps);
    CHECK(cjk_tps >= 5e5, "cjk >= 500,000 tok/s");

    int32_t *ids = NULL; size_t n_all = 0;
    nn_tok_encode(tok, eng, eng_len, 0, &ids, &n_all, err, sizeof err);
    unsigned char *prompt = NULL; size_t plen = 0;
    nn_tok_decode(tok, ids, n_all < 512 ? n_all : 512, &prompt, &plen, err, sizeof err);
    double p_s = best_encode_s(tok, (const char *)prompt, plen, &n);
    printf("bench: %zu-token prompt (%zu bytes) in %.3f ms\n", n, plen, p_s * 1e3);
    CHECK(p_s <= 1e-3, "512-token prompt <= 1 ms");

    free(ids); free(prompt); free(eng); free(cjk);
    return 0;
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
        snprintf(cmd, sizeof cmd, "python3 tools/gen_chat_ref.py >/dev/null 2>&1");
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

/* ---- main ---------------------------------------------------------------------- */

int main(int argc, char **argv) {
    char cmd[1024], err[4096];
    int bench = argc > 1 && strcmp(argv[1], "--bench") == 0;

    if (!exists(ARTIFACT)) {
        char cfg[512];
        snprintf(cfg, sizeof cfg, "%s/config.json", mlx_dir());
        const char *src = exists(cfg) ? mlx_dir() : NULL;
        if (!src) { snprintf(cfg, sizeof cfg, "%s/config.json", hf_dir()); src = exists(cfg) ? hf_dir() : NULL; }
        if (!src) { printf("SKIP - no model directories present\n"); return 0; }
        snprintf(cmd, sizeof cmd, "./build/nomnom pack %s -o " ARTIFACT " >/dev/null 2>&1", src);
        if (system(cmd) != 0) { printf("FAIL - could not pack artifact\n"); return 1; }
    }

    nnq_file_t *f = NULL;
    if (nnq_open(&f, ARTIFACT, err, sizeof err) != 0) { printf("FAIL - artifact open: %s\n", err); return 1; }
    uint64_t blob_len;
    const void *blob = nnq_tokenizer(f, &blob_len);
    nn_tok_t *tok = NULL;
    if (nn_tok_load(&tok, blob, blob_len, err, sizeof err) != 0) { printf("FAIL - tokenizer load: %s\n", err); return 1; }
    CHECK(tok != NULL, "tokenizer loads from the artifact blob");

    size_t corpus_len;
    unsigned char *corpus_buf = read_file(CORPUS, &corpus_len);
    if (!corpus_buf) { printf("FAIL - no corpus\n"); return 1; }

    uint8_t sha[32]; char sha_hex[65];
    nn_sha256(corpus_buf, corpus_len, sha);
    for (int i = 0; i < 32; i++) snprintf(sha_hex + 2 * i, 3, "%02x", sha[i]);
    size_t ref_sha_len; unsigned char *ref_sha = read_file(REF ".sha", &ref_sha_len);
    int stale = !ref_sha || ref_sha_len < 64 || memcmp(ref_sha, sha_hex, 64) != 0 || !exists(REF ".ids") || !exists(REF ".nfc");
    free(ref_sha);
    if (stale) {
        snprintf(cmd, sizeof cmd, "python3 tools/gen_tok_ref.py %s/tokenizer.json >/dev/null 2>&1 || python3 tools/gen_tok_ref.py %s/tokenizer.json >/dev/null 2>&1", hf_dir(), mlx_dir());
        if (system(cmd) != 0) {
            /* no checkpoint to regenerate the reference from: the parity
             * checks below all need it, so skip the whole suite rather
             * than fail (matches the contract in the README) */
            printf("SKIP - reference generation needs a checkpoint in %s or %s\n", hf_dir(), mlx_dir());
            return 0;
        }
    }
    lines_t corpus = split_lines(corpus_buf, corpus_len);

    if (bench) {
        run_bench(tok, &corpus);
        nn_tok_free(tok); nnq_close(f);
        printf(g_fail ? "FAILED %d\n" : "all passed\n", g_fail);
        return g_fail ? 1 : 0;
    }

    size_t ids_len, nfc_len;
    unsigned char *ids_buf = read_file(REF ".ids", &ids_len);
    unsigned char *nfc_buf = read_file(REF ".nfc", &nfc_len);
    if (!ids_buf || !nfc_buf) { printf("FAIL - no reference files\n"); return 1; }
    lines_t ref_ids = split_lines(ids_buf, ids_len);
    lines_t ref_nfc = split_lines(nfc_buf, nfc_len);
    CHECK(corpus.n == 2000 && ref_ids.n == corpus.n && ref_nfc.n == corpus.n, "corpus has 2000 lines and matching references");

    /* ---- 1+2: id parity and round trip ---- */
    size_t lines_ok = 0, rt_ok = 0, diffs = 0, rt_diffs = 0;
    int32_t *ref = malloc(65536 * sizeof(int32_t));
    for (size_t i = 0; i < corpus.n && i < ref_ids.n && i < ref_nfc.n; i++) {
        int32_t *ids = NULL; size_t n = 0;
        if (nn_tok_encode(tok, corpus.v[i], corpus.len[i], 0, &ids, &n, err, sizeof err) != 0) {
            printf("FAIL - encode line %zu: %s\n", i, err); g_fail++; break;
        }
        size_t rn = parse_ids(ref_ids.v[i], ref, 65536);
        int same = rn == n && memcmp(ids, ref, n * sizeof(int32_t)) == 0;
        if (same) lines_ok++;
        else if (diffs++ < 3) {
            printf("DIFF line %zu: \"", i); print_escaped(corpus.v[i], corpus.len[i]); printf("\"\n  ours "); print_ids(ids, n);
            printf("\n  ref  "); print_ids(ref, rn); printf("\n");
        }
        unsigned char *dec = NULL; size_t dec_len = 0;
        if (nn_tok_decode(tok, ids, n, &dec, &dec_len, err, sizeof err) != 0) {
            printf("FAIL - decode line %zu: %s\n", i, err); g_fail++;
        } else {
            if (dec_len == ref_nfc.len[i] && memcmp(dec, ref_nfc.v[i], dec_len) == 0) rt_ok++;
            else if (rt_diffs++ < 3) {
                printf("RT DIFF line %zu: \"", i); print_escaped(corpus.v[i], corpus.len[i]);
                printf("\"\n  ours \""); print_escaped((const char *)dec, dec_len);
                printf("\"\n  nfc  \""); print_escaped(ref_nfc.v[i], ref_nfc.len[i]); printf("\"\n");
            }
            free(dec);
        }
        free(ids);
    }
    free(ref);
    printf("corpus: %zu lines, %zu id-parity ok, %zu round-trip ok\n", corpus.n, lines_ok, rt_ok);
    CHECK(corpus.n == 2000 && lines_ok == corpus.n, "2000/2000 lines id-for-id vs HF tokenizers");
    CHECK(rt_ok == corpus.n, "decode(encode(line)) == NFC(line) for every line");

    /* ---- 3: streaming detokenizer ---- */
    {
        const char *s = "日本語 🇯🇵 👨‍👩‍👧 héllo";
        int32_t *ids = NULL; size_t n = 0;
        nn_tok_encode(tok, s, strlen(s), 0, &ids, &n, err, sizeof err);
        nn_detok_t *d = nn_detok_new(tok);
        unsigned char acc[4096]; size_t acc_len = 0; int all_valid = 1, nul_ok = 1;
        for (size_t i = 0; i < n; i++) {
            size_t el = 0;
            const char *em = nn_detok_push(d, ids[i], &el);
            if (!em) continue;
            if (!utf8_valid((const unsigned char *)em, el)) all_valid = 0;
            if (strlen(em) != el) nul_ok = 0;
            memcpy(acc + acc_len, em, el); acc_len += el;
        }
        size_t fl = 0;
        const char *tail = nn_detok_flush(d, &fl);
        if (tail && fl) { memcpy(acc + acc_len, tail, fl); acc_len += fl; }
        CHECK(all_valid && nul_ok, "streaming: every emitted segment is valid, NUL-terminated UTF-8");
        CHECK(acc_len == strlen(s) && memcmp(acc, s, acc_len) == 0, "streaming: concatenation equals the input");
        free(ids);

        int32_t im_end = 151645;
        size_t el = 0;
        const char *em = nn_detok_push(d, im_end, &el);
        CHECK(em == NULL && el == 0 && nn_tok_id_is_special(tok, im_end), "streaming: special id emits nothing by default");
        nn_detok_set_render_special(d, 1);
        em = nn_detok_push(d, im_end, &el);
        CHECK(em && el == 10 && strcmp(em, "<|im_end|>") == 0, "streaming: render_special emits <|im_end|>");
        nn_detok_free(d);

        size_t pl = 0;
        const char *piece = nn_tok_piece(tok, 56940, &pl);
        CHECK(piece && pl == 128, "nn_tok_piece: id 56940 is 128 bytes");
        CHECK(nn_tok_n_vocab(tok) == 151665 && !nn_tok_id_is_special(tok, 0), "nn_tok_n_vocab == 151665");
    }

    /* ---- 4: verified added-token and NBSP cases ---- */
    {
        struct { const char *text; int32_t ids[8]; size_t n; } cases[] = {
            { "Hi!<|im_end|>", { 13048, 0, 151645 }, 3 },
            { "hello <|im_end|>", { 14990, 220, 151645 }, 3 },
            { "x\xc2\xa0\xc2\xa0y", { 87, 4102, 4102, 88 }, 4 },
        };
        int ok = 1;
        for (size_t c = 0; c < 3; c++) {
            int32_t *ids = NULL; size_t n = 0;
            nn_tok_encode(tok, cases[c].text, strlen(cases[c].text), 0, &ids, &n, err, sizeof err);
            if (n != cases[c].n || memcmp(ids, cases[c].ids, n * sizeof(int32_t)) != 0) {
                ok = 0; printf("DIFF \"%s\": ", cases[c].text); print_ids(ids, n); printf("\n");
            }
            free(ids);
        }
        CHECK(ok, "added tokens inside chunks and NBSP runs match HF");
        int32_t *ids = NULL; size_t n = 0;
        nn_tok_encode(tok, "Hi", 2, 1, &ids, &n, err, sizeof err);
        CHECK(n == 1 && ids[0] == 13048 && nn_tok_bos(tok) < 0, "add_special adds nothing for a family without bos");
        free(ids);
    }

    /* ---- 5: chat template ---- */
    test_chat();

    nn_tok_free(tok);
    nnq_close(f);
    printf(g_fail ? "FAILED %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
