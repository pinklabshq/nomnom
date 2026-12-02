/* t_xcache - the expert pool on the tiny random checkpoint: slot bytes equal the checkpoint bytes,
 * repeated ids count once, hits do not read, eviction follows the LRU and never a grant's own expert,
 * the NVFP4 and MXFP8 formats coexist, and the counters add up. Exits 77 when the Python reference is
 * unavailable. */
#import <Metal/Metal.h>

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gpu/gpu_test.h"
#include "model/weights.h"
#include "model/xcache.h"
#include "nomnom/nomnom.h"

#define PY ".venv/bin/python"

static void expect(const char *name, int ok, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void expect(const char *name, int ok, const char *fmt, ...) {
    printf("%-52s %s  ", name, ok ? "ok  " : "FAIL");
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
    if (!ok) gt_fails++;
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

/* the same tiny-checkpoint cache as t_exec_tiny */
static int prepare_ckpt(char *ckpt, size_t cn) {
    char hash[128], base[512], cmd[4096];
    if (sh_out("cat tools/ref/*.py tests/ref/gen_exec_noise.py | shasum -a 256", hash, sizeof hash) != 0 ||
        strlen(hash) < 16)
        return -1;
    hash[16] = 0;
    snprintf(base, sizeof base, "build/fixtures/exec_tiny/%s", hash);
    snprintf(ckpt, cn, "%s/ckpt", base);
    char probe[1100];
    snprintf(probe, sizeof probe, "%s/model.safetensors", ckpt);
    if (access(probe, R_OK) == 0) return 0;
    printf("generating the tiny checkpoint in %s\n", ckpt);
    snprintf(cmd, sizeof cmd,
             "rm -rf '%s' && mkdir -p '%s' && " PY " tools/ref/make_tiny.py --out '%s' --no-check >/dev/null", ckpt,
             ckpt, ckpt);
    return sh(cmd);
}

static uint64_t align16(uint64_t x) { return (x + 15) & ~15ull; }

static int format_layout(const nn_weights_t *w, int fmt, uint64_t *slot_bytes, uint64_t *payload) {
    for (int l = 0; l < NN_LAYERS; l++)
        if (w->layer[l].xfmt == fmt) {
            uint64_t slot = 0, raw_sum = 0;
            for (int p = 0; p < NN_XPARTS; p++) {
                slot += align16(w->layer[l].xsrc[p].raw);
                raw_sum += w->layer[l].xsrc[p].raw;
            }
            *slot_bytes = slot;
            *payload = raw_sum;
            return l;
        }
    return -1;
}

static int layer_of_format(const nn_weights_t *w, int fmt, int skip) {
    for (int l = 0; l < NN_LAYERS; l++)
        if (w->layer[l].xfmt == fmt && l != skip) return l;
    return -1;
}

static const hf_tensor_t *part_tensor(const nn_weights_t *w, int layer, int part) {
    static const char *const name[NN_XPARTS] = {"w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"};
    char full[192];
    snprintf(full, sizeof full, "model.llm.layers.%d.mlp.experts.%s", layer, name[part]);
    return hf_find(w->hf, full);
}

/* every part's table entry points at the slot memory, whose bytes equal the checkpoint's bytes of expert e */
static int expert_ok(const nn_xcache_t *c, const nn_weights_t *w, int layer, int e) {
    const int fmt = w->layer[layer].xfmt;
    const nn_xcache_fmt_t *f = &c->fmt[fmt];
    const int s = c->slot_of[layer * c->E + e];
    if (s < 0 || s >= f->slots || f->owner_layer[s] != layer || f->owner_expert[s] != e) return 0;
    id<MTLBuffer> seg = f->seg[f->slot_seg[s]];
    const uint8_t *base = (const uint8_t *)seg.contents + f->slot_off[s];
    const uint64_t *tab = (const uint64_t *)w->xtab.contents + (uint64_t)layer * NN_XPARTS * (uint64_t)c->E;
    for (int p = 0; p < NN_XPARTS; p++) {
        const hf_tensor_t *t = part_tensor(w, layer, p);
        const uint64_t raw = w->layer[layer].xsrc[p].raw;
        if (!t) return 0;
        if ((tab[p * c->E + e] & 15u) || tab[p * c->E + e] != seg.gpuAddress + f->slot_off[s] + f->part_off[p])
            return 0;
        if (memcmp(base + f->part_off[p], t->data + (uint64_t)e * raw, (size_t)raw) != 0) return 0;
    }
    return 1;
}

static int table_same(const uint64_t *resident, const nn_weights_t *w, int layer, int e) {
    const int E = (int)w->dm.E;
    const uint64_t *tab = (const uint64_t *)w->xtab.contents + (uint64_t)layer * NN_XPARTS * (uint64_t)E;
    const uint64_t *want = resident + (uint64_t)layer * NN_XPARTS * (uint64_t)E;
    for (int p = 0; p < NN_XPARTS; p++)
        if (tab[p * E + e] != want[p * E + e]) return 0;
    return 1;
}

static int table_differs(const uint64_t *resident, const nn_weights_t *w, int layer, int e) {
    const int E = (int)w->dm.E;
    const uint64_t *tab = (const uint64_t *)w->xtab.contents + (uint64_t)layer * NN_XPARTS * (uint64_t)E;
    const uint64_t *old = resident + (uint64_t)layer * NN_XPARTS * (uint64_t)E;
    for (int p = 0; p < NN_XPARTS; p++)
        if (tab[p * E + e] == old[p * E + e]) return 0;
    return 1;
}

static void run_xcache(const char *ckpt) {
    char err[512];
    nn_weights_t *w = NULL;
    nn_xcache_t *c = NULL, *small = NULL;
    uint64_t *resident = NULL;
    int ok = 1;

    if (nn_weights_open(&w, ckpt, 0, 0, NN_PRECISION_OFFICIAL, err, sizeof err) != NN_OK) {
        expect("weights open", 0, "%s", err);
        goto done;
    }
    expect("weights open", 1, " ");
    if (nn_weights_load(w, gt_gpu, 0, 0, err, sizeof err) != NN_OK) {
        expect("weights load", 0, "%s", err);
        goto done;
    }
    expect("weights load", 1, " ");

    const int E = (int)w->dm.E;
    uint64_t nv_slot = 0, nv_payload = 0, mx_slot = 0, mx_payload = 0;
    const int nv0 = format_layout(w, NN_QFMT_NVFP4, &nv_slot, &nv_payload);
    const int mx0 = format_layout(w, NN_QFMT_MXFP8, &mx_slot, &mx_payload);
    const int nv1 = nv0 >= 0 ? layer_of_format(w, NN_QFMT_NVFP4, nv0) : -1;
    ok = nv0 >= 0 && nv1 >= 0 && mx0 >= 0 && E >= 10;
    expect("tiny checkpoint has two NVFP4 layers, MXFP8 and E >= 10", ok, "nv %d,%d mx %d E %d", nv0, nv1, mx0, E);
    if (!ok) goto done;
    const uint64_t pool_bytes = (uint64_t)E * (nv_slot + mx_slot);
    const size_t tab_bytes = (size_t)NN_LAYERS * NN_XPARTS * (size_t)E * 8;
    resident = malloc(tab_bytes);
    if (!resident) {
        expect("copy the resident expert table", 0, "out of memory");
        goto done;
    }
    memcpy(resident, w->xtab.contents, tab_bytes);

    const int small_rc = nn_xcache_new(&small, w, gt_gpu, pool_bytes - 1, err, sizeof err);
    expect("one byte below E slots per format rejected", small_rc == NN_E_UNSUPPORTED && !small, "rc %d", small_rc);
    nn_xcache_free(small, gt_gpu);
    small = NULL;

    if (nn_xcache_new(&c, w, gt_gpu, pool_bytes, err, sizeof err) != NN_OK) {
        expect("pool open", 0, "%s", err);
        goto done;
    }
    nn_xcache_stats_t st;
    nn_xcache_stats(c, &st);
    expect("pool open with exactly E slots per format",
           st.pool_bytes == pool_bytes && st.slots[NN_QFMT_NVFP4] == E && st.slots[NN_QFMT_MXFP8] == E &&
               st.grants == 0 && st.hits == 0 && st.misses == 0 && st.bytes_read == 0,
           "pool %llu slots %d/%d", (unsigned long long)st.pool_bytes, st.slots[NN_QFMT_NVFP4],
           st.slots[NN_QFMT_MXFP8]);

    const int32_t first_ids[] = {3, 7, 3, 1};
    int rc = nn_xcache_grant(c, nv0, first_ids, 4, err, sizeof err);
    expect("first grant with a repeated id", rc == NN_OK, "%s", rc == NN_OK ? " " : err);
    nn_xcache_stats(c, &st);
    expect("repeated ids count once as misses",
           st.grants == 1 && st.hits == 0 && st.misses == 3 && st.bytes_read == 3 * nv_payload,
           "hits %llu misses %llu bytes %llu", (unsigned long long)st.hits, (unsigned long long)st.misses,
           (unsigned long long)st.bytes_read);
    int bytes_ok = expert_ok(c, w, nv0, 3) && expert_ok(c, w, nv0, 7) && expert_ok(c, w, nv0, 1);
    expect("granted expert bytes equal the checkpoint", bytes_ok, " ");
    int tables = table_differs(resident, w, nv0, 3) && table_differs(resident, w, nv0, 7) &&
                 table_differs(resident, w, nv0, 1) && table_same(resident, w, nv0, 0) &&
                 table_same(resident, w, nv0, 2);
    expect("grant rewrites only its experts' table entries", tables, " ");

    const uint64_t before_hit = st.bytes_read;
    rc = nn_xcache_grant(c, nv0, first_ids, 4, err, sizeof err);
    nn_xcache_stats(c, &st);
    expect("a repeated grant is all hits", rc == NN_OK && st.hits == 3 && st.misses == 3 && st.bytes_read == before_hit,
           "hits %llu bytes %llu", (unsigned long long)st.hits, (unsigned long long)st.bytes_read);

    nn_xcache_free(c, gt_gpu);
    c = NULL;
    if (nn_xcache_new(&c, w, gt_gpu, pool_bytes, err, sizeof err) != NN_OK) {
        expect("pool reopen", 0, "%s", err);
        goto done;
    }

    int32_t all[NN_ROUTER_MAX_E] = {0};
    for (int e = 0; e < E; e++) all[e] = e;
    rc = nn_xcache_grant(c, nv0, all, E, err, sizeof err);
    int fill = rc == NN_OK;
    for (int e = 0; e < E; e++) fill &= expert_ok(c, w, nv0, e);
    expect("full-E grant fills every slot", fill, "%s", rc == NN_OK ? " " : err);

    const int32_t zero = 0, two = 2;
    rc = nn_xcache_grant(c, nv0, &zero, 1, err, sizeof err);
    expect("touch expert 0", rc == NN_OK, "%s", rc == NN_OK ? " " : err);
    rc = nn_xcache_grant(c, nv1, &two, 1, err, sizeof err);
    int gone = 0;
    for (int e = 0; e < E; e++) gone += c->slot_of[nv0 * E + e] == -1;
    const int evicted =
        gone == 1 && c->slot_of[nv0 * E] >= 0 && c->slot_of[nv1 * E + 2] >= 0 && expert_ok(c, w, nv1, 2);
    expect("one miss evicts the least recently used expert", rc == NN_OK && evicted, "%s", rc == NN_OK ? " " : err);

    rc = nn_xcache_grant(c, nv1, all, E, err, sizeof err);
    int full = rc == NN_OK;
    for (int e = 0; e < E; e++) full &= expert_ok(c, w, nv1, e) && c->slot_of[nv0 * E + e] == -1;
    expect("full-E second-layer grant succeeds without self-eviction", full, "%s", rc == NN_OK ? " " : err);

    const int32_t mx_ids[] = {4, 4, 5, 9};
    rc = nn_xcache_grant(c, mx0, mx_ids, 4, err, sizeof err);
    const int coexists = rc == NN_OK && expert_ok(c, w, mx0, 4) && expert_ok(c, w, mx0, 5) && expert_ok(c, w, mx0, 9) &&
                         expert_ok(c, w, nv1, 0) && expert_ok(c, w, nv1, E - 1);
    expect("NVFP4 and MXFP8 experts coexist", coexists, "%s", rc == NN_OK ? " " : err);
    rc = nn_xcache_grant(c, mx0, mx_ids, 4, err, sizeof err);
    expect("MXFP8 repeat is hits", rc == NN_OK, "%s", rc == NN_OK ? " " : err);

    nn_xcache_stats(c, &st);
    expect("counters add up across eviction and both formats",
           st.grants == 6 && st.hits == 5 && st.misses == (uint64_t)(2 * E + 3) &&
               st.bytes_read == (uint64_t)(2 * E) * nv_payload + 3 * mx_payload && st.read_s >= 0,
           "grants %llu hits %llu misses %llu bytes %llu", (unsigned long long)st.grants, (unsigned long long)st.hits,
           (unsigned long long)st.misses, (unsigned long long)st.bytes_read);
    expect("bytes_read is the per-miss slot payloads", st.bytes_read == (uint64_t)(2 * E) * nv_payload + 3 * mx_payload,
           "%llu", (unsigned long long)st.bytes_read);

    /* the least recently used expert is in the grant: the miss must take the next one, not its slot */
    nn_xcache_free(c, gt_gpu);
    c = NULL;
    if (nn_xcache_new(&c, w, gt_gpu, pool_bytes, err, sizeof err) != NN_OK) {
        expect("pool reopen for pinning", 0, "%s", err);
        goto done;
    }
    rc = NN_OK;
    for (int e = 0; e < E - 1 && rc == NN_OK; e++) rc = nn_xcache_grant(c, nv0, &all[e], 1, err, sizeof err);
    if (rc == NN_OK) rc = nn_xcache_grant(c, nv1, &zero, 1, err, sizeof err);
    const int32_t pin_ids[] = {0, E - 1};
    if (rc == NN_OK) rc = nn_xcache_grant(c, nv0, pin_ids, 2, err, sizeof err);
    expect("a grant never evicts its own least recently used expert",
           rc == NN_OK && expert_ok(c, w, nv0, 0) && expert_ok(c, w, nv0, E - 1) && c->slot_of[nv0 * E + 1] == -1 &&
               expert_ok(c, w, nv1, 0),
           "%s", rc == NN_OK ? " " : err);

    nn_xcache_stats(c, &st);
    const uint64_t grants = st.grants;
    const int32_t bad_id = E, neg_id = -1;
    const int bad = nn_xcache_grant(c, NN_LAYERS, &zero, 1, err, sizeof err) == NN_E_ARG &&
                    nn_xcache_grant(c, -1, &zero, 1, err, sizeof err) == NN_E_ARG &&
                    nn_xcache_grant(c, nv0, all, E + 1, err, sizeof err) == NN_E_ARG &&
                    nn_xcache_grant(c, nv0, NULL, 1, err, sizeof err) == NN_E_ARG &&
                    nn_xcache_grant(c, nv0, &bad_id, 1, err, sizeof err) == NN_E_ARG &&
                    nn_xcache_grant(c, nv0, &neg_id, 1, err, sizeof err) == NN_E_ARG;
    nn_xcache_stats(c, &st);
    expect("bad grants are rejected and count nothing", bad && st.grants == grants, "grants %llu",
           (unsigned long long)st.grants);
done:
    nn_xcache_free(c, gt_gpu);
    nn_xcache_free(small, gt_gpu);
    nn_weights_free(w, gt_gpu);
    free(resident);
}

int main(int argc, char **argv) {
    if (access(PY, X_OK) != 0 || access("tools/ref/inkling_ref.py", R_OK) != 0) {
        printf("t_xcache: no Python reference (%s, tools/ref); skipped\n", PY);
        return 77;
    }
    gt_init(argc, argv);
    char ckpt[600];
    if (prepare_ckpt(ckpt, sizeof ckpt) != 0) return 1;
    run_xcache(ckpt);
    nn_gpu_free(gt_gpu);
    printf("t_xcache: %s\n", gt_fails ? "FAILED" : "all passed");
    return gt_fails ? 1 : 0;
}
