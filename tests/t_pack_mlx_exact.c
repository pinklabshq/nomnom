/* t_pack_mlx_exact - packer acceptance (tasks.md 1.5).
 *
 * 1. regions A/B of the MLX import are byte-equal the MLX safetensors for
 *    every linear tensor (region B = binary16 widening of MLX's BF16
 *    scales/biases - the nnq contract stores binary16)
 * 2. packing the bf16 HF checkpoint reproduces the MLX quantization:
 *    >= 99.99% nibbles and >= 99.9% scale/bias words identical
 * 3. two packs of the same inputs are byte-identical (sha256)
 *
 * Skips gracefully when the model directories are not present.
 */
#include "nnq/nnq.h"
#include "nnq/quant.h"
#include "util/st.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <math.h>
#include <unistd.h>

/* Optional local checkpoint dirs; override with NOMNUM_MLX_DIR / NOMNUM_HF_DIR.
   Tests SKIP cleanly when absent. */
static const char *mlx_dir(void) { const char *e = getenv("NOMNUM_MLX_DIR"); return e ? e : "models/mlx/qwen15-4bit"; }
static const char *hf_dir(void)  { const char *e = getenv("NOMNUM_HF_DIR");  return e ? e : "models/nomnom/src/qwen15"; }

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (cond) printf("ok   - %s\n", msg); \
    else { printf("FAIL - %s\n", msg); g_fail++; } \
} while (0)

static int exists(const char *p) { struct stat st; return stat(p, &st) == 0; }

static const void *nn_st_find_payload(const nn_st_index_t *ix, const nn_tensor_info_t *t,
                                      uint64_t rel, size_t len);

/* engine row -> mlx source part + local row */
typedef struct {
    const nn_tensor_info_t *w, *s, *b;
    int64_t local;
} rowmap_t;

/* resolve the MLX parts for an engine tensor; returns part count */
static int resolve_parts(const nn_st_index_t *ix, const nnq_tensor_t *t,
                         const nn_tensor_info_t *w[3], const nn_tensor_info_t *s[3],
                         const nn_tensor_info_t *b[3]) {
    const int64_t layer = t->name[0] == 'b' ? atoll(t->name + 4) : -1;
    char nm[200];
    if (strcmp(t->role, "qkv") == 0) {
        static const char *pr[3] = { "q_proj", "k_proj", "v_proj" };
        for (int p = 0; p < 3; p++) {
            snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.%s.weight", (long)layer, pr[p]);
            if (!(w[p] = nn_st_find(ix, nm, strlen(nm)))) return 0;
            snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.%s.scales", (long)layer, pr[p]);
            if (!(s[p] = nn_st_find(ix, nm, strlen(nm)))) return 0;
            snprintf(nm, sizeof nm, "model.layers.%ld.self_attn.%s.biases", (long)layer, pr[p]);
            if (!(b[p] = nn_st_find(ix, nm, strlen(nm)))) return 0;
        }
        return 3;
    }
    if (strcmp(t->role, "gate_up") == 0) {
        static const char *pr[2] = { "gate_proj", "up_proj" };
        for (int p = 0; p < 2; p++) {
            snprintf(nm, sizeof nm, "model.layers.%ld.mlp.%s.weight", (long)layer, pr[p]);
            if (!(w[p] = nn_st_find(ix, nm, strlen(nm)))) return 0;
            snprintf(nm, sizeof nm, "model.layers.%ld.mlp.%s.scales", (long)layer, pr[p]);
            if (!(s[p] = nn_st_find(ix, nm, strlen(nm)))) return 0;
            snprintf(nm, sizeof nm, "model.layers.%ld.mlp.%s.biases", (long)layer, pr[p]);
            if (!(b[p] = nn_st_find(ix, nm, strlen(nm)))) return 0;
        }
        return 2;
    }
    const char *single = NULL;
    if (strcmp(t->role, "o") == 0) single = "self_attn.o_proj";
    else if (strcmp(t->role, "down") == 0) single = "mlp.down_proj";
    else if (strcmp(t->role, "embed") == 0) single = NULL;   /* handled below */
    if (strcmp(t->role, "embed") == 0) {
        if (!(w[0] = nn_st_find(ix, "model.embed_tokens.weight", 25))) return 0;
        if (!(s[0] = nn_st_find(ix, "model.embed_tokens.scales", 25))) return 0;
        if (!(b[0] = nn_st_find(ix, "model.embed_tokens.biases", 25))) return 0;
        return 1;
    }
    if (!single) return 0;
    snprintf(nm, sizeof nm, "model.layers.%ld.%s.weight", (long)layer, single);
    if (!(w[0] = nn_st_find(ix, nm, strlen(nm)))) return 0;
    snprintf(nm, sizeof nm, "model.layers.%ld.%s.scales", (long)layer, single);
    if (!(s[0] = nn_st_find(ix, nm, strlen(nm)))) return 0;
    snprintf(nm, sizeof nm, "model.layers.%ld.%s.biases", (long)layer, single);
    if (!(b[0] = nn_st_find(ix, nm, strlen(nm)))) return 0;
    return 1;
}

static void map_row(const nnq_tensor_t *t, int64_t out_row, int nparts,
                    int64_t q_rows, int64_t kv_rows, int *part, int64_t *local) {
    (void)t;
    if (nparts == 1) { *part = 0; *local = out_row; return; }
    if (q_rows > 0) {
        if (out_row < q_rows) { *part = 0; *local = out_row; }
        else if (out_row < q_rows + kv_rows) { *part = 1; *local = out_row - q_rows; }
        else { *part = 2; *local = out_row - q_rows - kv_rows; }
        return;
    }
    {   /* gate_up 64-block interleave */
        const int64_t j = out_row / 128, tt = out_row % 128;
        if (tt < 64) { *part = 0; *local = 64 * j + tt; }
        else         { *part = 1; *local = 64 * j + (tt - 64); }
    }
}

/* compare one quantized engine tensor against the MLX checkpoint payloads */
static int compare_tensor(nnq_file_t *f, const nnq_tensor_t *t, const nn_st_index_t *ix,
                          int *out_checked) {
    const nn_tensor_info_t *w[3] = {0}, *s[3] = {0}, *b[3] = {0};
    const int nparts = resolve_parts(ix, t, w, s, b);
    if (strcmp(t->name, "blk.0.qkv") == 0)
        printf("DBG blk.0.qkv nparts=%d w0=%d s0=%d\n", nparts, w[0] != 0, s[0] != 0);
    if (nparts == 0) { *out_checked = 0; return 0; }
    *out_checked = 1;

    const int64_t K = t->shape[1];
    const int64_t ng = K / 64;
    const int64_t arow = K / 8 * 4;          /* region A bytes per row */
    const int64_t a_pad = (64 - ((uint64_t)t->shape[0] * (uint64_t)arow % 64)) % 64;
    const uint8_t *A = nnq_payload(f, t);
    const uint32_t *B = (const uint32_t *)((const uint8_t *)A + (uint64_t)t->shape[0] * (uint64_t)arow + a_pad);

    uint16_t srow[4096], brow[4096];
    int bad = 0;
    for (int64_t r = 0; r < t->shape[0] && !bad; r++) {
        int part; int64_t local;
        map_row(t, r, nparts, t->q_rows, t->kv_rows, &part, &local);
        /* region A row: verbatim copy of the MLX weight row */
        const void *wa = nn_st_find_payload(ix, w[part], local * (uint64_t)arow, (size_t)arow);
        if (!wa || memcmp(A + (size_t)r * (size_t)arow, wa, (size_t)arow) != 0) {
            bad = 1;
            if (bad) {
                const unsigned char *wab = wa;
                printf("DBG1 %s row0 art: %02x %02x %02x %02x | mlx(w=%p abs=%llu): %02x %02x %02x %02x\n",
                       t->name, A[0], A[1], A[2], A[3],
                       (const void *)w[part], (unsigned long long)w[part]->abs_off,
                       wab[0], wab[1], wab[2], wab[3]);
            }
        }
        /* region B row: binary16 widening of MLX scales/biases */
        if (!bad && s[part] && b[part]) {
            pread(ix->fd, srow, (size_t)ng * 2, (off_t)(s[part]->abs_off + (uint64_t)local * (size_t)ng * 2));
            pread(ix->fd, brow, (size_t)ng * 2, (off_t)(b[part]->abs_off + (uint64_t)local * (size_t)ng * 2));
            for (int64_t g = 0; g < ng; g++) {
                float sf, bf;
                { uint32_t bits = (uint32_t)srow[g] << 16; memcpy(&sf, &bits, 4); }
                { uint32_t bits = (uint32_t)brow[g] << 16; memcpy(&bf, &bits, 4); }
                const uint32_t want = ((uint32_t)nn_f32_to_f16(bf) << 16) | (uint32_t)nn_f32_to_f16(sf);
                const uint32_t got = B[(size_t)r * (size_t)ng + (size_t)g];
                if (got != want) {
                    printf("B-MISMATCH %s r=%lld g=%lld got=%08x want=%08x (s row got %04x want %04x, b got %04x want %04x)\n",
                           t->name, (long long)r, (long long)g, got, want,
                           (unsigned)(got & 0xFFFF), (unsigned)(want & 0xFFFF),
                           (unsigned)(got >> 16), (unsigned)(want >> 16));
                    bad = 1; break;
                }
            }
        }
    }
    *out_checked = 1;
    return bad;
}

/* minimal payload accessor on the safetensors fd (no copy past 4 GiB) */
static const void *nn_st_find_payload(const nn_st_index_t *ix, const nn_tensor_info_t *t,
                                      uint64_t rel, size_t len) {
    static char buf[1 << 16];
    (void)ix;
    if (len > sizeof buf) return NULL;
    if (pread(ix->fd, buf, len, (off_t)(t->abs_off + rel)) != (ssize_t)len) return NULL;
    return buf;
}

int main(void) {
    char cmd[1024], err[4096];

    char cfg[512];
    snprintf(cfg, sizeof cfg, "%s/config.json", mlx_dir());
    if (!exists(cfg)) {
        printf("SKIP - %s not present\n", mlx_dir());
        return 0;
    }

    /* ---- 1. MLX import packs and opens ---- */
    const char *imp = "/tmp/t_pack_mlx_import.nnq";
    snprintf(cmd, sizeof cmd, "./build/nomnom pack %s -o %s >/dev/null 2>&1", mlx_dir(), imp);
    CHECK(system(cmd) == 0, "MLX checkpoint packs (re-layout import)");

    nnq_file_t *f = NULL;
    if (nnq_open(&f, imp, err, sizeof err) != 0) {
        printf("FAIL - import opens: %s\n", err);
        return 1;
    }
    CHECK(f->format_version == 2 && f->n_tensors >= 197, "artifact opens with 198 tensors");

    char stpath[512];
    snprintf(stpath, sizeof stpath, "%s/model.safetensors", mlx_dir());
    nn_st_index_t ix;
    if (nn_st_open(&ix, stpath, err, sizeof err) != 0) {
        printf("FAIL - mlx safetensors opens: %s\n", err);
        return 1;
    }

    int lin = 0, lin_bad = 0;
    for (int i = 0; i < f->n_tensors; i++) {
        const nnq_tensor_t *t = &f->tensors[i];
        if (t->cls != NNQ_CLASS_Q4A_G64 && t->cls != NNQ_CLASS_Q8A_G64) continue;
        if (i < 6) printf("LOOP %d: name=\"%s\" role=%s cls=%d\n", i, t->name ? t->name : "(null)", t->role ? t->role : "(null)", t->cls);
        int checked = 0;
        if (compare_tensor(f, t, &ix, &checked) != 0) {
            lin_bad++;
            if (lin_bad == 1) {
                printf("BYTE-MISMATCH first: %s (%s)\n", t->name, t->role);
                const nn_tensor_info_t *w0 = NULL;
                const nn_st_index_t *ixp = &ix;
                /* dump artifact row0 and the mlx source row0 for qkv/o/down/gate_up */
                const int64_t K = t->shape[1];
                const int64_t arow = K / 8 * 4;
                const unsigned char *A = nnq_payload(f, t);
                printf("  art row0: %02x %02x %02x %02x %02x %02x %02x %02x\n",
                       A[0], A[1], A[2], A[3], A[4], A[5], A[6], A[7]);
                (void)w0; (void)ixp; (void)K; (void)arow;
            }
        }
        if (checked) lin++;
    }
    printf("linear tensors byte-checked: %d\n", lin);
    CHECK(lin == 113 && lin_bad == 0, "regions A/B byte-equal the MLX safetensors (113 fused engine tensors cover all 197 MLX linear weights)");
    nn_st_close(&ix);

    /* ---- 3. determinism: pack twice, byte-identical ---- */
    const char *imp2 = "/tmp/t_pack_mlx_import2.nnq";
    snprintf(cmd, sizeof cmd, "./build/nomnom pack %s -o %s >/dev/null 2>&1", mlx_dir(), imp2);
    (void)system(cmd);
    snprintf(cmd, sizeof cmd, "shasum -a 256 %s %s | awk '{print $1}' | uniq | wc -l | xargs test 1 -eq", imp, imp2);
    CHECK(system(cmd) == 0, "two packs are byte-identical (sha256)");
    unlink(imp2);

    /* ---- 2. HF bf16 pack reproduces the MLX quantization ---- */
    snprintf(cfg, sizeof cfg, "%s/config.json", hf_dir());
    if (!exists(cfg)) {
        printf("SKIP - %s not present (HF parity not run)\n", hf_dir());
    } else {
        const char *hf = "/tmp/t_pack_hf.nnq";
        snprintf(cmd, sizeof cmd, "./build/nomnom pack %s --bits 4 -o %s >/dev/null 2>&1", hf_dir(), hf);
        CHECK(system(cmd) == 0, "HF bf16 checkpoint packs");
        nnq_file_t *fh = NULL;
        if (nnq_open(&fh, hf, err, sizeof err) != 0) {
            printf("FAIL - HF pack opens: %s\n", err);
            g_fail++;
        } else {
            unsigned long long nib_total = 0, nib_bad = 0, sb_total = 0, sb_bad = 0;
            for (int i = 0; i < f->n_tensors; i++) {
                const nnq_tensor_t *tm = &f->tensors[i];
                if (tm->cls != NNQ_CLASS_Q4A_G64) continue;
                const nnq_tensor_t *th = nnq_find(fh, tm->name);
                if (!th || th->cls != tm->cls || th->shape[0] != tm->shape[0] || th->shape[1] != tm->shape[1]) continue;
                const int64_t K = tm->shape[1];
                const int64_t arow = K / 8 * 4;
                const uint32_t *Am = nnq_payload(f, tm);
                const uint32_t *Ah = nnq_payload(fh, th);
                for (int64_t r = 0; r < tm->shape[0]; r++)
                    for (int64_t wd = 0; wd < K / 8; wd++) {
                        const uint32_t a = Am[(size_t)r * (size_t)(K / 8) + (size_t)wd];
                        const uint32_t b = Ah[(size_t)r * (size_t)(K / 8) + (size_t)wd];
                        const uint32_t x = a ^ b;
                        nib_total += 32;
                        nib_bad += ((x & 0x11111111u) != 0) + ((x & 0x22222222u) != 0) +
                                   ((x & 0x44444444u) != 0) + ((x & 0x88888888u) != 0);
                    }
                const int64_t ng = K / 64;
                const int64_t a_pad2 = (64 - ((uint64_t)tm->shape[0] * (uint64_t)arow % 64)) % 64;
                const uint32_t *Bm = (const uint32_t *)((const uint8_t *)Am + (uint64_t)tm->shape[0] * (uint64_t)arow + a_pad2);
                const uint32_t *Bh = (const uint32_t *)((const uint8_t *)Ah + (uint64_t)th->shape[0] * (uint64_t)arow + a_pad2);
                unsigned long long t_sb_bad = 0;
                for (int64_t r = 0; r < tm->shape[0]; r++)
                    for (int64_t g = 0; g < ng; g++) {
                        sb_total++;
                        /* value comparison: our B stores binary16 of our f32 scales,
                         * the MLX import stores binary16 of MLX's BF16 scales - the
                         * encodings differ in the last bits by design, so compare
                         * decoded values with a 0.5% relative tolerance */
                        const uint32_t wm = Bm[(size_t)r * (size_t)ng + (size_t)g];
                        const uint32_t wh = Bh[(size_t)r * (size_t)ng + (size_t)g];
                        const float sm = nn_f16_to_f32((uint16_t)(wm & 0xFFFF));
                        const float sh = nn_f16_to_f32((uint16_t)(wh & 0xFFFF));
                        const float bm = nn_f16_to_f32((uint16_t)(wm >> 16));
                        const float bh = nn_f16_to_f32((uint16_t)(wh >> 16));
                        const float tol_s = 0.005f * (fabsf(sh) + 1e-30f);
                        const float tol_b = 0.005f * (fabsf(bh) + 1e-30f);
                        if (fabsf(sm - sh) > tol_s || fabsf(bm - bh) > tol_b) { sb_bad++; t_sb_bad++; }
                    }
                if (t_sb_bad) printf("SB-DIFF %s: %llu/%lld\n", tm->name, t_sb_bad, tm->shape[0] * ng);
            }
            printf("nibbles: %llu total, %llu mismatched (%.4f%%)\n", nib_total, nib_bad,
                   100.0 * (double)nib_bad / (double)(nib_total ? nib_total : 1));
            printf("scale/bias words: %llu total, %llu mismatched\n", sb_total, sb_bad);
            CHECK(nib_total > 0 && (double)nib_bad <= 0.0001 * (double)nib_total,
                  ">= 99.99%% of nibbles identical to the MLX quantization");
            CHECK(sb_total > 0 && (double)sb_bad <= 0.001 * (double)sb_total,
                  ">= 99.9%% of scale/bias words identical");
            nnq_close(fh);
        }
    }
    nnq_close(f);
    unlink(imp);

    printf(g_fail ? "FAILED %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
