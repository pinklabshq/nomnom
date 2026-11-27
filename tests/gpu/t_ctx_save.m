/* t_ctx_save - persistent context snapshots on the tiny random checkpoint (window 8): compact
 * snapshots below, across and above the local ring round-trip bit for bit, including fp8 global KV;
 * copies over stale rows continue bit-identically; capture and background write split save from file
 * IO; a copy after lazy proxy generation carries the exact logits; and malformed versions, sizes,
 * ids, lengths and context widths are rejected without touching the target. Exits 77 when the
 * Python reference is unavailable. */
#include <pthread.h>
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
#define TINY_W 8
#define TINY_VISITS 48
#define TINY_G 2
#define TINY_HEAD 32
#define TINY_HIDDEN 256

static int fails;

#define CHECK(cond, ...)                                                                                               \
    do {                                                                                                               \
        const int check_ok_ = (cond);                                                                                  \
        printf(check_ok_ ? "ok   - " : "FAIL - ");                                                                     \
        printf(__VA_ARGS__);                                                                                           \
        printf("\n");                                                                                                  \
        if (!check_ok_) fails++;                                                                                       \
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
    snprintf(dir, sizeof dir, "%s/fixtures/ctx_save_tiny/%s-w8", build, hash);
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
                 " tools/ref/make_tiny.py --out '%s' --window 8 --no-check >/dev/null",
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

static int flip_byte(const char *path, off_t off) {
    FILE *f = fopen(path, "r+");
    if (!f) return -1;
    int rc = fseek(f, off, SEEK_SET);
    int ch = rc == 0 ? fgetc(f) : EOF;
    if (ch != EOF && fseek(f, off, SEEK_SET) == 0 && fputc(ch ^ 1, f) != EOF) rc = 0;
    else rc = -1;
    if (fclose(f) != 0) rc = -1;
    return rc;
}

static int copy_file(const char *src, const char *dst) {
    FILE *in = fopen(src, "rb"), *out = NULL;
    int rc = -1;
    if (in) out = fopen(dst, "wb");
    if (in && out) {
        uint8_t buf[65536];
        size_t n;
        rc = 0;
        while ((n = fread(buf, 1, sizeof buf, in)) != 0)
            if (fwrite(buf, 1, n, out) != n) rc = -1;
        if (ferror(in)) rc = -1;
    }
    if (out && fclose(out) != 0) rc = -1;
    if (in) fclose(in);
    return rc;
}

static int files_equal(const char *a, const char *b) {
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    if (!fa || !fb) {
        if (fa) fclose(fa);
        if (fb) fclose(fb);
        return 0;
    }
    uint8_t x[65536], y[65536];
    int same = 1;
    for (;;) {
        const size_t nx = fread(x, 1, sizeof x, fa), ny = fread(y, 1, sizeof y, fb);
        if (nx != ny || memcmp(x, y, nx) != 0) same = 0;
        if (!nx || !same) break;
    }
    if (ferror(fa) || ferror(fb)) same = 0;
    fclose(fa);
    fclose(fb);
    return same;
}

static int tiny_visit_layer(int v) {
    if (v < 18) return v;
    if (v < 42) return 6 + (v - 18) % 12;
    return v - 24;
}

static uint64_t tiny_compact_kv_bytes(int64_t pos, int fp8) {
    uint64_t total = 0;
    for (int v = 0; v < TINY_VISITS; v++) {
        const int global = (tiny_visit_layer(v) + 1) % 6 == 0;
        const int64_t rows = global ? CTX : TINY_W;
        const int64_t used = pos < rows ? pos : rows;
        const int esize = global && fp8 ? 1 : 2;
        total += (uint64_t)2 * TINY_G * (uint64_t)used * TINY_HEAD * (uint64_t)esize;
    }
    return total;
}

static uint64_t tiny_conv_bytes(void) {
    return (uint64_t)TINY_VISITS * (2u * 3 * TINY_G * TINY_HEAD * 4 + 2u * 3 * TINY_HIDDEN * 4);
}

static uint64_t expected_snap_bytes(int64_t pos, int64_t vocab, int fp8) {
    return 128 + (uint64_t)pos * 4 + tiny_compact_kv_bytes(pos, fp8) + tiny_conv_bytes() + 2 * (uint64_t)vocab * 4;
}

static int continuation_equal(nn_ctx_t *x, nn_ctx_t *y, int64_t vocab) {
    for (int i = 0; i < 8; i++) {
        const float *xl = nn_logits(x), *yl = nn_logits(y);
        int32_t tok = 17;
        if (xl && yl) {
            if (memcmp(xl, yl, (size_t)vocab * sizeof *xl) != 0) return 0;
            const int32_t ax = nn_argmax(xl, vocab), ay = nn_argmax(yl, vocab);
            if (ax != ay) return 0;
            tok = ax;
        } else if (xl) {
            tok = nn_argmax(xl, vocab);
        } else if (yl) {
            tok = nn_argmax(yl, vocab);
        }
        if (nn_decode_step(x, tok) != NN_OK || nn_decode_step(y, tok) != NN_OK) return 0;
        if (!same_logits(x, y, vocab)) return 0;
    }
    return 1;
}

typedef struct {
    const nn_snap_t *snap;
    const char *path;
    int rc;
    char err[1024];
} snap_write_job_t;

static void *snap_write_thread(void *arg) {
    snap_write_job_t *j = arg;
    j->rc = nn_snap_write(j->snap, j->path);
    if (j->rc != NN_OK) snprintf(j->err, sizeof j->err, "%s", nn_last_error());
    return NULL;
}

static void check_case(nn_model_t *m, const int32_t *ids, int n, int fp8, const char *tag, const char *build) {
    char savep[1400], threadp[1400], badp[1400];
    snprintf(savep, sizeof savep, "%s/tests/ctx_save_%s.snap", build, tag);
    snprintf(threadp, sizeof threadp, "%s/tests/ctx_save_%s_thread.snap", build, tag);
    snprintf(badp, sizeof badp, "%s/tests/ctx_save_%s_bad.snap", build, tag);
    unlink(savep);
    unlink(threadp);
    unlink(badp);

    nn_ctx_t *src = nn_ctx_new(m), *ld = nn_ctx_new(m), *ref = nn_ctx_new(m);
    nn_ctx_t *cp = nn_ctx_new(m), *victim = nn_ctx_new(m);
    const int have = src && ld && ref && cp && victim;
    CHECK(have, "%s: create case contexts", tag);
    if (!have) goto done;
    if (n) {
        const int prc = nn_prefill(src, ids, (size_t)n, 0);
        CHECK(prc == NN_OK, "%s: prefill %d tokens: %s", tag, n, nn_last_error());
        if (prc != NN_OK) goto done;
    }
    CHECK(nn_ctx_pos(src) == n, "%s: source position is %d", tag, n);

    const int64_t vocab = nn_model_vocab(m);
    const uint64_t want_bytes = expected_snap_bytes(n, vocab, fp8);
    int rc = nn_ctx_save(src, savep);
    CHECK(rc == NN_OK, "%s: save compact snapshot: %s", tag, nn_last_error());
    if (rc != NN_OK) goto done;
    struct stat st;
    CHECK(stat(savep, &st) == 0 && st.st_size >= 0 && (uint64_t)st.st_size == want_bytes,
          "%s: snapshot file is header + ids + compact KV + conv + logits (%llu bytes)", tag,
          (unsigned long long)want_bytes);

    nn_snap_t *snap = NULL;
    rc = nn_ctx_snapshot(src, &snap);
    CHECK(rc == NN_OK && snap, "%s: capture snapshot without file IO: %s", tag, nn_last_error());
    if (rc == NN_OK && snap) {
        CHECK(nn_snap_bytes(snap) == want_bytes, "%s: captured snapshot size is the file size", tag);
        snap_write_job_t job = {.snap = snap, .path = threadp, .rc = -1, .err = ""};
        pthread_t thread;
        const int prc = pthread_create(&thread, NULL, snap_write_thread, &job);
        if (prc == 0) pthread_join(thread, NULL);
        CHECK(prc == 0 && job.rc == NN_OK, "%s: snapshot writes from a second thread: %s", tag, job.err);
        CHECK(prc == 0 && job.rc == NN_OK && files_equal(savep, threadp),
              "%s: background snapshot equals nn_ctx_save byte for byte", tag);
    }
    nn_snap_free(snap);

    int32_t dirty[CTX];
    const int dirty_n = n + 16;
    for (int i = 0; i < dirty_n; i++) dirty[i] = (i * 53 + 7) % 499 + 1;
    rc = nn_ctx_load(ref, savep);
    CHECK(rc == NN_OK, "%s: load the copy reference: %s", tag, nn_last_error());
    if (rc == NN_OK) {
        const int prefill_dirty = nn_prefill(cp, dirty, (size_t)dirty_n, 0);
        const int copy_rc = prefill_dirty == NN_OK ? nn_ctx_copy(cp, ref) : prefill_dirty;
        CHECK(copy_rc == NN_OK, "%s: copy into a context with stale rows: %s", tag, nn_last_error());
        CHECK(copy_rc == NN_OK && nn_ctx_pos(cp) == n && continuation_equal(ref, cp, vocab),
              "%s: a copy over a longer different sequence continues bit-identically", tag);
    }

    const int dirty_ld = nn_prefill(ld, dirty, (size_t)dirty_n, 0);
    rc = dirty_ld == NN_OK ? nn_ctx_load(ld, savep) : dirty_ld;
    CHECK(rc == NN_OK, "%s: load compact snapshot over stale rows: %s", tag, nn_last_error());
    if (rc == NN_OK) {
        const int initial = n ? same_logits(src, ld, vocab) : !nn_logits(src) && !nn_logits(ld);
        CHECK(initial, "%s: loaded logits are bit-identical", tag);
        CHECK(continuation_equal(src, ld, vocab), "%s: the next step and 8-token continuation are bit-identical",
              tag);
    }

    int32_t vids[32];
    for (int i = 0; i < 32; i++) vids[i] = (i * 29 + 3) % 499 + 1;
    rc = nn_prefill(victim, vids, 32, 0);
    CHECK(rc == NN_OK, "%s: prefill the rejection victim: %s", tag, nn_last_error());
    if (rc == NN_OK) {
        const int64_t vpos = nn_ctx_pos(victim);
        float *vbefore = malloc((size_t)vocab * sizeof *vbefore);
        if (vbefore) memcpy(vbefore, nn_logits(victim), (size_t)vocab * sizeof *vbefore);
        const int copied = copy_file(savep, badp);
        const int patched = copied == 0 ? patch_byte(badp, 8, 1) : -1;
        const int v1 = patched == 0 ? nn_ctx_load(victim, badp) : NN_OK;
        CHECK(copied == 0 && patched == 0 && v1 == NN_E_FORMAT && strstr(nn_last_error(), "not a version 2"),
              "%s: a version 1 header is rejected: %s", tag, nn_last_error());
        const float *vnow = nn_logits(victim);
        CHECK(vbefore && nn_ctx_pos(victim) == vpos && vnow &&
                  memcmp(vbefore, vnow, (size_t)vocab * sizeof *vnow) == 0,
              "%s: a version 1 header leaves the target position and logits unchanged", tag);

        const int copied_kv = copy_file(savep, badp);
        const int flipped = copied_kv == 0 ? flip_byte(badp, 72) : -1;
        const int wrong_kv = flipped == 0 ? nn_ctx_load(victim, badp) : NN_OK;
        CHECK(copied_kv == 0 && flipped == 0 && wrong_kv == NN_E_FORMAT && strstr(nn_last_error(), "state sizes"),
              "%s: a wrong compact KV size is rejected: %s", tag, nn_last_error());
        vnow = nn_logits(victim);
        CHECK(vbefore && nn_ctx_pos(victim) == vpos && vnow &&
                  memcmp(vbefore, vnow, (size_t)vocab * sizeof *vnow) == 0,
              "%s: a wrong compact KV size leaves the target position and logits unchanged", tag);
        free(vbefore);
    }

done:
    nn_ctx_free(src);
    nn_ctx_free(ld);
    nn_ctx_free(ref);
    nn_ctx_free(cp);
    nn_ctx_free(victim);
    unlink(savep);
    unlink(threadp);
    unlink(badp);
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
    check_case(m, prompt, 5, 0, "short", build);
    check_case(m, prompt, N_PROMPT, 0, "wrapped", build);
    check_case(m, NULL, 0, 0, "empty", build);

    nn_model_t *fm = NULL;
    setenv("NOMNOM_EXP_KV_FP8", "1", 1);
    const int frc = nn_model_open(nnq, &opts, &fm);
    unsetenv("NOMNOM_EXP_KV_FP8");
    CHECK(frc == NN_OK && fm, "open the fp8 KV sub-run: %s", nn_last_error());
    if (fm) {
        check_case(fm, prompt, N_PROMPT, 1, "fp8", build);
        nn_model_close(fm);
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
    const int kv_flipped = flip_byte(path, 72);
    CHECK(kv_flipped == 0, "corrupt the KV size");
    CHECK(nn_ctx_load(b, path) == NN_E_FORMAT && strstr(nn_last_error(), "state sizes"),
          "a mismatched KV size is rejected: %s", nn_last_error());
    const int kv_restored = flip_byte(path, 72);
    CHECK(kv_restored == 0, "restore the KV size");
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
