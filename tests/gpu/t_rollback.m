/* t_rollback - nn_exec_ctx_rollback after captured consecutive multi-row steps on tiny q4 checkpoints.
 * State is checked bitwise: conv histories against the captured inputs and pre-step snapshot, and KV
 * against the post-step cache with rejected rows' ring entries restored from the pre-step cache.
 * Exits 77 when the Python reference is unavailable. */
#import <Metal/Metal.h>

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gpu/kv_layout.h"
#include "model/ctx.h"
#include "model/exec.h"
#include "model/rows.h"
#include "model/weights.h"

#define PY ".venv/bin/python"
#define CTX 1088
#define BASE_POS 1020
#define CONTINUE 3
#define TINY_D 256
#define TINY_G 2
#define TINY_HEAD_D 32
#define TINY_V 500

static int fails;

static void expect(const char *name, int ok, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void expect(const char *name, int ok, const char *fmt, ...) {
    printf("%-58s %s  ", name, ok ? "ok  " : "FAIL");
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
    if (!ok) fails++;
}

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

static int32_t tok_at(int64_t pos, int salt) { return (int32_t)((pos * 131 + salt * 29 + 17) % 499 + 1); }

static nn_dims_t tiny_dims(int window) {
    nn_dims_t dm = {0};
    dm.D = TINY_D;
    dm.G = TINY_G;
    dm.d = TINY_HEAD_D;
    dm.W = window;
    dm.Vu = TINY_V;
    return dm;
}

/* the tiny checkpoint with the requested local window, converted q4 beside it */
static int prepare(const char *build, int window, char *nnq, size_t nn) {
    char hash[128], dir[1100], ckpt[1200], cli[1100], cmd[4096];
    if (sh_out("cat tools/ref/*.py | shasum -a 256", hash, sizeof hash) != 0 || strlen(hash) < 16) return -1;
    hash[16] = 0;
    snprintf(dir, sizeof dir, "%s/fixtures/rollback_tiny/%s/w%d", build, hash, window);
    snprintf(ckpt, sizeof ckpt, "%s/ckpt", dir);
    snprintf(nnq, nn, "%s/model.nnq", dir);
    snprintf(cli, sizeof cli, "%s/nomnom", build);
    if (access(cli, X_OK) != 0) {
        fprintf(stderr, "t_rollback: CLI %s not built\n", cli);
        return -1;
    }
    if (access(nnq, R_OK) == 0) return 0;
    printf("generating the rollback checkpoint in %s\n", ckpt);
    snprintf(cmd, sizeof cmd,
             "rm -rf '%s' && mkdir -p '%s' && " PY
             " tools/ref/make_tiny.py --out '%s' --window %d --no-check >/dev/null && "
             "'%s' convert '%s' -o '%s' --quant q4 >/dev/null",
             ckpt, ckpt, ckpt, window, cli, ckpt, nnq);
    return sh(cmd);
}

/* a private GPU buffer's bytes in a shared copy */
static id<MTLBuffer> gpu_copy(id<MTLBuffer> src, size_t n) {
    id<MTLDevice> dev = [src device];
    id<MTLBuffer> dst = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:n];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted ? dst : nil;
}

/* a copy of base advanced to position p with teacher-forced decode */
static nn_exec_ctx_t *ctx_at(nn_exec_model_t *m, nn_exec_ctx_t *base, int64_t p, char *err, size_t errlen, int *rc) {
    nn_exec_ctx_t *c = NULL;
    *rc = nn_exec_ctx_new(&c, m, err, sizeof err);
    if (*rc == NN_OK) *rc = nn_exec_ctx_copy(c, base, err, errlen);
    while (*rc == NN_OK && nn_exec_ctx_pos(c) < p) {
        const int64_t pos = nn_exec_ctx_pos(c);
        int32_t ids[16];
        const int n = (int)((p - pos) < 16 ? (p - pos) : 16);
        for (int i = 0; i < n; i++) ids[i] = tok_at(pos + i, 0);
        *rc = nn_exec_run(c, ids, (size_t)n, NULL, err, errlen);
    }
    if (*rc != NN_OK) {
        nn_exec_ctx_free(c);
        return NULL;
    }
    return c;
}

static float rb_bf16(uint16_t x) {
    const uint32_t u = (uint32_t)x << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* expected conv histories: the last three captured inputs for j >= 3, otherwise the pre-step state
 * replayed over the first j captured inputs */
static int conv_matches(nn_exec_ctx_t *c, const uint8_t *pre, const uint8_t *rb, int row0, int j, int window) {
    const nn_ctx_bufs_t *b = (const nn_ctx_bufs_t *)nn_exec_ctx_bufs(c);
    const nn_dims_t dm = tiny_dims(window);
    const uint8_t *conv = b->conv.contents;
    for (int v = 0; v < NN_VISITS; v++)
        for (int s = 0; s < 4; s++) {
            const size_t C = s < 2 ? (size_t)(TINY_G * TINY_HEAD_D) : (size_t)TINY_D;
            const uint16_t *in = (const uint16_t *)(rb + nn_rollback_conv_off(&dm, v, s));
            const float *ps = (const float *)(pre + b->conv_off[v][s]);
            const float *out = (const float *)(conv + b->conv_off[v][s]);
            for (size_t ch = 0; ch < C; ch++) {
                float m3, m2, m1;
                if (j >= 3) {
                    const size_t base = (size_t)row0 + (size_t)j;
                    m3 = rb_bf16(in[(base - 3) * C + ch]);
                    m2 = rb_bf16(in[(base - 2) * C + ch]);
                    m1 = rb_bf16(in[(base - 1) * C + ch]);
                } else {
                    m3 = ps[ch];
                    m2 = ps[C + ch];
                    m1 = ps[2 * C + ch];
                    for (int i = 0; i < j; i++) {
                        const float x = rb_bf16(in[((size_t)row0 + (size_t)i) * C + ch]);
                        m3 = m2;
                        m2 = m1;
                        m1 = x;
                    }
                }
                if (memcmp(&out[ch], &m3, 4) || memcmp(&out[C + ch], &m2, 4) || memcmp(&out[2 * C + ch], &m1, 4))
                    return 0;
            }
        }
    return 1;
}

/* expected KV: the post-step cache, with every ring row a rejected row overwrote restored from the
 * pre-step cache; global rows past the rolled-back position remain physically present but unreachable */
static int kv_matches(nn_exec_ctx_t *c, const uint8_t *pre, const uint8_t *post, int64_t p, int j, int k, int window) {
    const nn_ctx_bufs_t *b = (const nn_ctx_bufs_t *)nn_exec_ctx_bufs(c);
    nn_dims_t dm = tiny_dims(window);
    uint8_t *want = malloc(b->kv_bytes);
    memcpy(want, post, b->kv_bytes);
    for (int v = 0; v < NN_VISITS; v++) {
        if (nn_layer_global(nn_visit_layer(v))) continue;
        const int64_t crows = nn_visit_kv_rows(&dm, v, b->ctx);
        const size_t half = nn_kv_half_bytes(TINY_G, TINY_HEAD_D, crows);
        for (int i = j; i < k; i++) {
            const int64_t row = nn_kv_row(p + i, window);
            for (int y = 0; y < 2; y++)
                for (int g = 0; g < TINY_G; g++) {
                    const size_t off =
                        (size_t)b->kv_off[v] + (size_t)y * half + nn_kv_row_offset(g, row, TINY_HEAD_D, crows);
                    memcpy(want + off, pre + off, (size_t)TINY_HEAD_D * 2);
                }
        }
    }
    id<MTLBuffer> actualb = gpu_copy(b->kv, b->kv_bytes);
    const int same = !memcmp(actualb.contents, want, b->kv_bytes);
    free(want);
    return same;
}

enum { RB_ONCE, RB_TWICE, RB_END_FIRST };

/* capture k rows, roll back to p + j and check the whole restored state bitwise. With lead, one
 * independent row precedes the run so the run starts at step row 1. */
static void case_rb(nn_exec_model_t *m, nn_exec_ctx_t *base, int64_t p, int k, int j, int lead, int mode) {
    char err[512], name[160];
    int rc = NN_OK, orc = NN_OK;
    nn_exec_ctx_t *a = ctx_at(m, base, p, err, sizeof err, &rc);
    nn_exec_ctx_t *x = lead ? ctx_at(m, base, p, err, sizeof err, &orc) : NULL;
    if (!a || (lead && !x)) {
        expect("rollback: context at position", 0, "%s", err);
        nn_exec_ctx_free(a);
        nn_exec_ctx_free(x);
        return;
    }
    const nn_ctx_bufs_t *ab = (const nn_ctx_bufs_t *)nn_exec_ctx_bufs(a);
    const size_t V = (size_t)nn_exec_model_info(m)->vocab;
    uint8_t *pre_conv = malloc(ab->conv_bytes);
    float *pre_lg = malloc(V * 4), *lg = malloc((size_t)NN_ROWS_MAX * V * 4);
    id<MTLBuffer> pre_kvb = gpu_copy(ab->kv, ab->kv_bytes);
    const uint8_t *pre_kv = pre_kvb.contents;
    memcpy(pre_conv, ab->conv.contents, ab->conv_bytes);
    memcpy(pre_lg, nn_exec_logits(a), V * 4);

    nn_exec_row_t rows[NN_ROWS_MAX];
    const int n = k + lead;
    if (lead) rows[0] = (nn_exec_row_t){x, tok_at(nn_exec_ctx_pos(x), 7)};
    for (int i = 0; i < k; i++) rows[lead + i] = (nn_exec_row_t){a, tok_at(p + i, 0)};
    if (rc == NN_OK) rc = nn_exec_step_rows_capture(m, rows, n, lg, NULL, err, sizeof err);
    id<MTLBuffer> post_kvb = rc == NN_OK ? gpu_copy(ab->kv, ab->kv_bytes) : nil;
    const uint8_t *post_kv = post_kvb.contents;

    size_t rb_len = 0;
    const uint8_t *rb = nn_exec_model_rb(m, &rb_len);
    const nn_dims_t dm = tiny_dims(1024);
    const nn_rollback_layout_t rl = nn_rollback_layout(&dm, 1);
    snprintf(name, sizeof name, "rollback p=%lld k=%d j=%d lead=%d GPU state snapshot", (long long)p, k, j, lead);
    expect(name,
           rc == NN_OK && rb && !memcmp(rb + rl.state, pre_conv, ab->conv_bytes) &&
               !memcmp(rb + rl.logits, pre_lg, V * 4),
           "%s", rc != NN_OK ? err : "");

    if (rc == NN_OK && mode == RB_TWICE) rc = nn_exec_ctx_rollback(a, p + j + 2, err, sizeof err);
    if (rc == NN_OK && mode == RB_END_FIRST) rc = nn_exec_ctx_rollback(a, p + k, err, sizeof err);
    if (rc == NN_OK) rc = nn_exec_ctx_rollback(a, p + j, err, sizeof err);

    snprintf(name, sizeof name, "rollback p=%lld k=%d j=%d lead=%d position", (long long)p, k, j, lead);
    expect(name, rc == NN_OK && nn_exec_ctx_pos(a) == p + j, "%s", rc != NN_OK ? err : "");

    const float *want_lg = j ? lg + (size_t)(lead + j - 1) * V : pre_lg;
    snprintf(name, sizeof name, "rollback p=%lld k=%d j=%d lead=%d logits slot", (long long)p, k, j, lead);
    expect(name, rc == NN_OK && !memcmp(nn_exec_logits(a), want_lg, V * 4), "%s", rc != NN_OK ? err : "");

    snprintf(name, sizeof name, "rollback p=%lld k=%d j=%d lead=%d conv state", (long long)p, k, j, lead);
    expect(name, rc == NN_OK && conv_matches(a, pre_conv, rb, lead, j, 1024), "%s", rc != NN_OK ? err : "");
    snprintf(name, sizeof name, "rollback p=%lld k=%d j=%d lead=%d KV state", (long long)p, k, j, lead);
    expect(name, rc == NN_OK && kv_matches(a, pre_kv, post_kv, p, j, k, 1024), "%s", rc != NN_OK ? err : "");

    nn_exec_ctx_t *z = NULL;
    int zrc = rc;
    if (zrc == NN_OK) zrc = nn_exec_ctx_new(&z, m, err, sizeof err);
    if (zrc == NN_OK) zrc = nn_exec_ctx_copy(z, a, err, sizeof err);
    snprintf(name, sizeof name, "rollback p=%lld k=%d j=%d lead=%d copied logits", (long long)p, k, j, lead);
    expect(name, zrc == NN_OK && !memcmp(nn_exec_logits(z), nn_exec_logits(a), V * 4), "%s", zrc != NN_OK ? err : "");
    float *la = malloc(V * 4), *lz = malloc(V * 4);
    int same = zrc == NN_OK;
    for (int q = 0; same && q < CONTINUE; q++) {
        const int32_t tok = tok_at(p + j + q, 1);
        zrc = nn_exec_run(a, &tok, 1, la, err, sizeof err);
        if (zrc == NN_OK) zrc = nn_exec_run(z, &tok, 1, lz, err, sizeof err);
        same = zrc == NN_OK && !memcmp(la, lz, V * 4);
    }
    snprintf(name, sizeof name, "rollback p=%lld k=%d j=%d lead=%d continuation", (long long)p, k, j, lead);
    expect(name, same, "%s", zrc != NN_OK ? err : "");

    free(la);
    free(lz);
    free(pre_conv);
    free(pre_lg);
    free(lg);
    nn_exec_ctx_free(z);
    nn_exec_ctx_free(a);
    nn_exec_ctx_free(x);
}

static nn_exec_ctx_t *
captured(nn_exec_model_t *m, nn_exec_ctx_t *base, int64_t p, int k, int *rc, char *err, size_t errlen) {
    nn_exec_ctx_t *c = ctx_at(m, base, p, err, errlen, rc);
    if (!c) return NULL;
    nn_exec_row_t rows[NN_ROWS_MAX];
    for (int i = 0; i < k; i++) rows[i] = (nn_exec_row_t){c, tok_at(p + i, 0)};
    *rc = nn_exec_step_rows_capture(m, rows, k, NULL, NULL, err, errlen);
    if (*rc != NN_OK) {
        nn_exec_ctx_free(c);
        return NULL;
    }
    return c;
}

enum { NEG_RUN, NEG_PREFILL, NEG_STEP, NEG_COPY, NEG_RESET, NEG_PLAIN };

static void case_negative(nn_exec_model_t *m, nn_exec_ctx_t *base, int which) {
    static const char *const what[] = {"nn_exec_run", "nn_exec_prefill", "another step",
                                       "copy over",   "reset",           "uncaptured step"};
    char err[512], name[128];
    int rc = NN_OK;
    const int64_t p = 24;
    nn_exec_ctx_t *c = captured(m, base, p, 4, &rc, err, sizeof err);
    if (!c) {
        expect("rollback negative: capture", 0, "%s", err);
        return;
    }
    nn_exec_ctx_t *o = NULL;
    int32_t tok = tok_at(p + 4, 2);
    if (which == NEG_RUN) rc = nn_exec_run(c, &tok, 1, NULL, err, sizeof err);
    if (which == NEG_PREFILL) {
        int32_t ids[2] = {tok, tok_at(p + 5, 2)};
        rc = nn_exec_prefill(c, ids, 2, 2, NULL, err, sizeof err);
    }
    if (which == NEG_STEP) {
        int orc = NN_OK;
        o = ctx_at(m, base, p, err, sizeof err, &orc);
        nn_exec_row_t rows[2] = {{o, tok_at(p, 3)}, {o, tok_at(p + 1, 3)}};
        if (orc == NN_OK) rc = nn_exec_step_rows(m, rows, 2, NULL, NULL, err, sizeof err);
        else rc = orc;
    }
    if (which == NEG_COPY) {
        int orc = NN_OK;
        o = ctx_at(m, base, p, err, sizeof err, &orc);
        if (orc == NN_OK) rc = nn_exec_ctx_copy(c, o, err, sizeof err);
        else rc = orc;
    }
    if (which == NEG_RESET) nn_exec_ctx_reset(c);
    if (which == NEG_PLAIN) {
        nn_exec_ctx_free(c);
        c = ctx_at(m, base, p, err, sizeof err, &rc);
        nn_exec_row_t rows[4];
        for (int i = 0; i < 4; i++) rows[i] = (nn_exec_row_t){c, tok_at(p + i, 0)};
        if (rc == NN_OK) rc = nn_exec_step_rows(m, rows, 4, NULL, NULL, err, sizeof err);
    }
    const int arc = rc == NN_OK || which == NEG_RESET ? nn_exec_ctx_rollback(c, p + 1, err, sizeof err) : rc;
    snprintf(name, sizeof name, "rollback invalidated by %s", what[which]);
    expect(name, arc == NN_E_ARG, "rc %d", arc);
    nn_exec_ctx_free(o);
    nn_exec_ctx_free(c);
}

static void case_bad_positions(nn_exec_model_t *m, nn_exec_ctx_t *base) {
    char err[512];
    int rc = NN_OK;
    const int64_t p = 24;
    nn_exec_ctx_t *c = captured(m, base, p, 4, &rc, err, sizeof err);
    int low = c ? nn_exec_ctx_rollback(c, p - 1, err, sizeof err) : NN_E_IO;
    int high = c ? nn_exec_ctx_rollback(c, p + 5, err, sizeof err) : NN_E_IO;
    expect("rollback outside run rejected", low == NN_E_ARG && high == NN_E_ARG, "low %d high %d", low, high);
    nn_exec_ctx_free(c);
}

static void case_long_ring(const char *nnq8) {
    char err[512];
    nn_exec_model_t *m = NULL;
    nn_exec_ctx_t *c = NULL;
    int rc = nn_exec_model_open(&m, nnq8, 32, 0, err, sizeof err);
    if (rc == NN_OK) rc = nn_exec_ctx_new(&c, m, err, sizeof err);
    if (rc == NN_OK) {
        nn_exec_row_t rows[NN_ROWS_MAX];
        for (int i = 0; i < NN_ROWS_MAX; i++) rows[i] = (nn_exec_row_t){c, tok_at(i, 0)};
        rc = nn_exec_step_rows_capture(m, rows, NN_ROWS_MAX, NULL, NULL, err, sizeof err);
    }
    const int arc = rc == NN_OK ? nn_exec_ctx_rollback(c, 8, err, sizeof err) : rc;
    expect("rollback run longer than the ring rejected", arc == NN_E_UNSUPPORTED, "rc %d", arc);
    nn_exec_ctx_free(c);
    nn_exec_model_close(m);
}

int main(int argc, char **argv) {
    (void)argc;
    if (access(PY, X_OK) != 0 || access("tools/ref/make_tiny.py", R_OK) != 0) {
        printf("t_rollback: no Python reference (%s, tools/ref); skipped\n", PY);
        return 77;
    }
    char build[1024], nnq[1200], nnq8[1200];
    snprintf(build, sizeof build, "%s", argv[0]);
    for (int up = 0; up < 2; up++) {
        char *sl = strrchr(build, '/');
        if (sl) *sl = 0;
        else snprintf(build, sizeof build, ".");
    }
    if (prepare(build, 1024, nnq, sizeof nnq) != 0 || prepare(build, 8, nnq8, sizeof nnq8) != 0) return 1;

    char err[512];
    nn_exec_model_t *m = NULL;
    nn_exec_ctx_t *base = NULL, *base_small = NULL;
    int rc = nn_exec_model_open(&m, nnq, CTX, 0, err, sizeof err);
    if (rc == NN_OK) rc = nn_exec_ctx_new(&base, m, err, sizeof err);
    if (rc == NN_OK) rc = nn_exec_ctx_new(&base_small, m, err, sizeof err);
    int32_t *ids = malloc((size_t)BASE_POS * 4);
    for (int i = 0; i < BASE_POS; i++) ids[i] = tok_at(i, 0);
    if (rc == NN_OK) rc = nn_exec_prefill(base, ids, BASE_POS, 256, NULL, err, sizeof err);
    if (rc == NN_OK) rc = nn_exec_prefill(base_small, ids, 24, 24, NULL, err, sizeof err);
    free(ids);
    if (rc != NN_OK) {
        expect("rollback: model and base context", 0, "%s", err);
        nn_exec_ctx_free(base);
        nn_exec_ctx_free(base_small);
        nn_exec_model_close(m);
        return 1;
    }

    case_rb(m, base_small, 24, 2, 0, 0, RB_ONCE);
    case_rb(m, base_small, 24, 2, 1, 0, RB_ONCE);
    case_rb(m, base_small, 24, 2, 2, 0, RB_ONCE);
    case_rb(m, base_small, 24, 5, 3, 0, RB_ONCE);
    case_rb(m, base_small, 24, 6, 2, 0, RB_END_FIRST);
    case_rb(m, base_small, 24, 8, 5, 1, RB_ONCE);
    case_rb(m, base_small, 24, 9, 4, 0, RB_ONCE);
    case_rb(m, base_small, 24, 12, 0, 0, RB_ONCE);
    case_rb(m, base, 1020, 8, 4, 0, RB_ONCE);
    case_rb(m, base, 1021, 8, 0, 0, RB_ONCE);
    case_rb(m, base, 1022, 8, 2, 0, RB_TWICE);
    case_rb(m, base, 1023, 8, 7, 0, RB_ONCE);
    case_rb(m, base, 1024, 6, 3, 0, RB_ONCE);
    case_rb(m, base, 1025, 4, 1, 0, RB_ONCE);
    case_rb(m, base, 1026, 8, 8, 0, RB_ONCE);
    case_rb(m, base, 1020, 16, 9, 0, RB_ONCE);
    case_rb(m, base, 1026, 16, 15, 0, RB_ONCE);

    nn_exec_model_t *mf = NULL;
    nn_exec_ctx_t *bf = NULL;
    setenv("NOMNOM_EXP_KV_FP8", "1", 1);
    rc = nn_exec_model_open(&mf, nnq, CTX, 0, err, sizeof err);
    unsetenv("NOMNOM_EXP_KV_FP8");
    if (rc == NN_OK) rc = nn_exec_ctx_new(&bf, mf, err, sizeof err);
    int32_t *fids = malloc((size_t)BASE_POS * 4);
    for (int i = 0; i < BASE_POS; i++) fids[i] = tok_at(i, 0);
    if (rc == NN_OK) rc = nn_exec_prefill(bf, fids, BASE_POS, 256, NULL, err, sizeof err);
    free(fids);
    if (rc != NN_OK) {
        expect("fp8 rollback: model and base context", 0, "%s", err);
    } else {
        case_rb(mf, bf, 1020, 8, 4, 0, RB_ONCE);
        case_rb(mf, bf, 1021, 8, 0, 0, RB_ONCE);
        case_rb(mf, bf, 1026, 16, 15, 0, RB_ONCE);
    }
    nn_exec_ctx_free(bf);
    nn_exec_model_close(mf);

    for (int i = 0; i <= NEG_PLAIN; i++) case_negative(m, base_small, i);
    case_bad_positions(m, base_small);
    case_long_ring(nnq8);

    nn_exec_ctx_free(base);
    nn_exec_ctx_free(base_small);
    nn_exec_model_close(m);
    printf("t_rollback: %s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
