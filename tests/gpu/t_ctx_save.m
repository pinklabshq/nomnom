/* t_ctx_save - persistent context snapshots on the tiny random checkpoint: a prefilled context saves,
 * a fresh context loads it, their next-step logits and greedy continuations are bit-identical, ids are
 * verified, a copy after lazy proxy generation carries the exact logits, and a snapshot rejects a context of
 * another size. Exits 77 when the Python reference is unavailable. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "nomnom/nomnom.h"

#define PY ".venv/bin/python"
#define CTX 1120
#define N_PROMPT 600
#define N_GEN 32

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

static int sh_out(const char *cmd, char *out, size_t n) {
    FILE *p = popen(cmd, "r");
    if (!p) return -1;
    const size_t got = fread(out, 1, n - 1, p);
    out[got] = 0;
    return pclose(p);
}

static int prepare(const char *build, char *nnq, size_t nn, char *proxy, size_t np) {
    char hash[128], dir[1100], ckpt[1200], cli[1100], cmd[4096];
    if (sh_out("cat tools/ref/*.py | shasum -a 256", hash, sizeof hash) != 0 || strlen(hash) < 16) return -1;
    hash[16] = 0;
    snprintf(dir, sizeof dir, "%s/fixtures/ctx_save_tiny/%s", build, hash);
    snprintf(ckpt, sizeof ckpt, "%s/ckpt", dir);
    snprintf(nnq, nn, "%s/model.nnq", dir);
    snprintf(proxy, np, "%s/model_proxy.nnq", dir);
    snprintf(cli, sizeof cli, "%s/nomnom", build);
    if (access(cli, X_OK) != 0) {
        fprintf(stderr, "t_ctx_save: CLI %s not built\n", cli);
        return -1;
    }
    if (access(ckpt, R_OK) != 0) {
        snprintf(cmd, sizeof cmd,
                 "rm -rf '%s' && mkdir -p '%s' && " PY
                 " tools/ref/make_tiny.py --out '%s' --window 1024 --no-check >/dev/null",
                 ckpt, ckpt, ckpt);
        if (sh(cmd) != 0) return -1;
    }
    if (access(nnq, R_OK) != 0) {
        snprintf(cmd, sizeof cmd, "'%s' convert '%s' -o '%s' --quant native >/dev/null", cli, ckpt, nnq);
        if (sh(cmd) != 0) return -1;
    }
    if (access(proxy, R_OK) != 0) {
        snprintf(cmd, sizeof cmd, "'%s' convert '%s' -o '%s' --unembed-proxy >/dev/null", cli, ckpt, proxy);
        if (sh(cmd) != 0) return -1;
    }
    return 0;
}

typedef struct {
    int32_t ids[128];
    int n;
} rec_t;

static int record(void *user, int32_t id, const char *text, size_t len) {
    (void)text;
    (void)len;
    rec_t *r = user;
    if (id >= 0 && r->n < 128) r->ids[r->n++] = id;
    return 0;
}

static int same_logits(nn_ctx_t *a, nn_ctx_t *b, int64_t vocab) {
    const float *x = nn_logits(a), *y = nn_logits(b);
    return x && y && memcmp(x, y, (size_t)vocab * sizeof *x) == 0;
}

static int patch_byte(const char *path, off_t off, int byte) {
    FILE *f = fopen(path, "r+");
    if (!f || fseek(f, off, SEEK_SET) != 0 || fputc(byte, f) == EOF) {
        if (f) fclose(f);
        return -1;
    }
    return fclose(f);
}

int main(int argc, char **argv) {
    (void)argc;
    if (access(PY, X_OK) != 0 || access("tools/ref/make_tiny.py", R_OK) != 0) {
        printf("t_ctx_save: needs %s and tools/ref; skipped\n", PY);
        return 77;
    }
    char build[1024], nnq[1200], proxyq[1200];
    snprintf(build, sizeof build, "%s", argv[0]);
    for (int up = 0; up < 2; up++) {
        char *slash = strrchr(build, '/');
        if (slash) *slash = 0;
        else snprintf(build, sizeof build, ".");
    }
    if (prepare(build, nnq, sizeof nnq, proxyq, sizeof proxyq) != 0) return 1;

    int32_t prompt[N_PROMPT];
    for (int i = 0; i < N_PROMPT; i++) prompt[i] = (i * 37 + 11) % 499 + 1;
    char path[1200], path2[1200], path3[1200];
    snprintf(path, sizeof path, "%s/tests/ctx_save.snap", build);
    snprintf(path2, sizeof path2, "%s/tests/ctx_save_generated.snap", build);
    snprintf(path3, sizeof path3, "%s/tests/ctx_save_proxy.snap", build);
    unlink(path);
    unlink(path2);
    unlink(path3);

    const nn_open_opts_t opts = {.ctx = CTX, .chunk = 128};
    nn_model_t *m = NULL;
    nn_ctx_t *a = NULL, *b = NULL, *d = NULL;
    if (nn_model_open(nnq, &opts, &m) != NN_OK) {
        CHECK(0, "open %s: %s", nnq, nn_last_error());
        return 1;
    }
    a = nn_ctx_new(m);
    b = nn_ctx_new(m);
    d = nn_ctx_new(m);
    CHECK(a && b && d, "create contexts");
    const int64_t vocab = nn_model_vocab(m);
    float *before = malloc((size_t)vocab * sizeof *before);
    int ok = a && nn_prefill(a, prompt, N_PROMPT, 0) == NN_OK;
    CHECK(ok, "prefill %d tokens", N_PROMPT);
    if (ok) memcpy(before, nn_logits(a), (size_t)vocab * sizeof *before);
    ok = ok && nn_ctx_save(a, path) == NN_OK;
    CHECK(ok, "save the prefilled context: %s", nn_last_error());
    CHECK(ok && memcmp(before, nn_logits(a), (size_t)vocab * sizeof *before) == 0, "save leaves the source unchanged");
    ok = ok && nn_ctx_load_prefix(b, path, prompt, N_PROMPT) == NN_OK;
    CHECK(ok, "load into a fresh context with prefix verification: %s", nn_last_error());
    CHECK(ok && nn_ctx_pos(b) == N_PROMPT && same_logits(a, b, vocab), "loaded logits are bit-identical");
    if (ok) {
        const int32_t next = nn_argmax(nn_logits(a), vocab);
        CHECK(nn_decode_step(a, next) == NN_OK && nn_decode_step(b, next) == NN_OK && same_logits(a, b, vocab),
              "the next step's logits are bit-identical");
    }

    rec_t ra, rb;
    memset(&ra, 0, sizeof ra);
    memset(&rb, 0, sizeof rb);
    const nn_gen_params_t gp = {.max_tokens = N_GEN, .ignore_eos = 1};
    const int rca = ok ? nn_generate(a, NULL, 0, &gp, record, &ra) : -1;
    const int rcb = ok ? nn_generate(b, NULL, 0, &gp, record, &rb) : -1;
    CHECK(rca == NN_OK && rcb == NN_OK && ra.n == rb.n && memcmp(ra.ids, rb.ids, (size_t)ra.n * sizeof(int32_t)) == 0,
          "greedy generation after load equals the original (%d tokens)", ra.n);
    CHECK(nn_ctx_save(a, path2) == NN_OK && nn_ctx_load(d, path2) == NN_OK && nn_ctx_pos(d) == nn_ctx_pos(a) &&
              same_logits(a, d, vocab),
          "a post-generation snapshot round-trips: %s", nn_last_error());

    nn_model_t *pm = NULL;
    setenv("NOMNOM_EXP_UNEMBED_PROXY", "64", 1);
    const int prc = nn_model_open(proxyq, &opts, &pm);
    unsetenv("NOMNOM_EXP_UNEMBED_PROXY");
    nn_ctx_t *pa = pm ? nn_ctx_new(pm) : NULL, *pb = pm ? nn_ctx_new(pm) : NULL;
    rec_t rp;
    memset(&rp, 0, sizeof rp);
    const int grc = pa ? nn_generate(pa, prompt, N_PROMPT, &gp, record, &rp) : -1;
    CHECK(prc == NN_OK && grc == NN_OK, "proxy generation before saving: %s", nn_last_error());
    nn_ctx_t *pc = pm ? nn_ctx_new(pm) : NULL;
    const int pcopy = grc == NN_OK && pc ? nn_ctx_copy(pc, pa) : -1;
    CHECK(pcopy == NN_OK && same_logits(pc, pa, vocab), "a copy after lazy proxy generation takes the exact logits: %s",
          nn_last_error());
    nn_ctx_free(pc);
    const int psave = grc == NN_OK ? nn_ctx_save(pa, path3) : -1;
    const int pload = psave == NN_OK ? nn_ctx_load(pb, path3) : -1;
    CHECK(psave == NN_OK && pload == NN_OK && nn_ctx_pos(pb) == nn_ctx_pos(pa) && same_logits(pa, pb, vocab),
          "a snapshot after lazy proxy generation round-trips its logits: %s", nn_last_error());
    nn_ctx_free(pa);
    nn_ctx_free(pb);
    nn_model_close(pm);

    nn_ctx_reset(b);
    CHECK(nn_ctx_save(b, path2) == NN_OK && nn_ctx_load(d, path2) == NN_OK && nn_ctx_pos(d) == 0,
          "an empty snapshot after a reset round-trips: %s", nn_last_error());

    nn_ctx_reset(b);
    CHECK(nn_ctx_load_prefix(b, path, prompt, N_PROMPT - 1) == NN_E_FORMAT && strstr(nn_last_error(), "do not match"),
          "a different prefix is rejected: %s", nn_last_error());
    const nn_open_opts_t wide = {.ctx = CTX + 512, .chunk = 128};
    nn_model_t *wm = NULL;
    nn_ctx_t *wc = NULL;
    const int open_wide = nn_model_open(nnq, &wide, &wm);
    if (open_wide == NN_OK) wc = nn_ctx_new(wm);
    CHECK(open_wide == NN_OK && wc && nn_ctx_load(wc, path) == NN_E_ARG && strstr(nn_last_error(), "positions"),
          "a snapshot from another context size is rejected: %s", nn_last_error());

    nn_ctx_reset(b);
    CHECK(patch_byte(path, 0, 'X') == 0, "corrupt the snapshot magic");
    CHECK(nn_ctx_load(b, path) == NN_E_FORMAT && strstr(nn_last_error(), "not a version"),
          "bad snapshot magic is rejected: %s", nn_last_error());
    CHECK(patch_byte(path, 0, 'N') == 0, "restore the snapshot magic");
    CHECK(patch_byte(path, 72, 1) == 0, "corrupt the KV size");
    CHECK(nn_ctx_load(b, path) == NN_E_FORMAT && strstr(nn_last_error(), "state sizes"),
          "a mismatched KV size is rejected: %s", nn_last_error());
    CHECK(patch_byte(path, 72, 0) == 0, "restore the KV size");
    CHECK(patch_byte(path, 128, 0xff) == 0 && patch_byte(path, 129, 0xff) == 0 && patch_byte(path, 130, 0xff) == 0 &&
              patch_byte(path, 131, 0xff) == 0,
          "corrupt the first stored token id");
    CHECK(nn_ctx_load(b, path) == NN_E_FORMAT && strstr(nn_last_error(), "outside the model"),
          "an out-of-range stored token id is rejected: %s", nn_last_error());
    CHECK(patch_byte(path, 128, prompt[0] & 0xff) == 0 && patch_byte(path, 129, (prompt[0] >> 8) & 0xff) == 0 &&
              patch_byte(path, 130, 0) == 0 && patch_byte(path, 131, 0) == 0,
          "restore the first stored token id");
    struct stat st;
    CHECK(stat(path, &st) == 0, "stat the snapshot");
    FILE *extra = fopen(path, "a");
    int extended = extra != NULL;
    if (extra) extended = fputc(0, extra) != EOF && fclose(extra) == 0;
    CHECK(extended, "extend the snapshot");
    const int wrong_len = nn_ctx_load(b, path);
    CHECK(wrong_len == NN_E_FORMAT && strstr(nn_last_error(), "expected"),
          "a snapshot of the wrong length is rejected: %s", nn_last_error());
    const int truncated = truncate(path, st.st_size);
    const int restored = nn_ctx_load(b, path);
    CHECK(truncated == 0 && restored == NN_OK, "the restored snapshot still loads");

    nn_ctx_free(wc);
    nn_model_close(wm);
    nn_ctx_free(a);
    nn_ctx_free(b);
    nn_ctx_free(d);
    nn_model_close(m);
    free(before);
    unlink(path);
    unlink(path2);
    unlink(path3);
    printf("t_ctx_save: %s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
