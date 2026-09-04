/* pack.c — oracle dir -> .nnq artifact (Phase F1). See pack.h.
 *
 * Quantizers here are the PORTABLE, DETERMINISTIC definitions of the
 * artifact classes (plan SS5): the NEON/GPU kernels (F2/C1/C2) must
 * reproduce these bits, not the other way around.
 *
 * I8_G32_T4x64 (SS5.2): tile = 4 rows x 32 k, 144 B =
 *   [128 B: row r int8 q at r*32][16 B: 4 f32 scales, one per row].
 *   d = amax/127 (0 -> 1e-12), q = lrintf(w/d) clamp [-128,127] — the
 *   same math as nn_repack_q8_tiles (mac_accel.c), scales inline.
 *
 * Q4A_G64_T4x64 (SS5.1, MLX's exact format): tile = 4 rows x 64 k,
 *   144 B = [128 B nibbles][16 B: 4 x {f16 scale, f16 bias}].
 *   byte j of row r half h: low nibble = k (h*32 + j),
 *   high nibble = k (h*32 + 16 + j).
 *   Per group of 64: mn = min, mx = max, scale = (mx-mn)/15
 *   (0 -> q=0, scale=0), bias = mn, q = clamp(lrintf((w-bias)/s),0,15),
 *   scale/bias stored f16 RNE; dequant math uses the STORED (rounded)
 *   f16 values so the receipts match what every kernel will compute.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <unistd.h>
#include <sys/types.h>

#include "nomnom/nomnom.h"   /* nn_st_* safetensors indexer + json DOM */

#include "pack.h"
#include "nnq.h"
#include "tensor.h"

const char *nn_role_names[NN_ROLE_COUNT] = {
    "embed", "norm", "bias", "q", "k", "v", "o",
    "w1", "w2", "w3", "lm_head",
};

/* ---- small helpers --------------------------------------------------- */

static float bf16_to_f32(uint16_t b) {          /* exact shift widen */
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)b << 16;
    return v.f;
}

/* f16 -> f32 exact bit expansion (subnormals included). */
static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t ex  = (h >> 10) & 0x1fu;
    const uint32_t ma  = h & 0x3ffu;
    union { uint32_t u; float f; } e;
    if (ex == 0) {
        if (ma == 0) { e.u = sign; return e.f; }
        uint32_t m = ma;
        int e2 = -14;
        while ((m & 0x400u) == 0) { m <<= 1; e2--; }
        m &= 0x3ffu;
        e.u = sign | ((uint32_t)(e2 + 127) << 23) | (m << 13);
        return e.f;
    }
    if (ex == 0x1f) { e.u = sign | 0x7f800000u | (ma << 13); return e.f; }
    e.u = sign | ((ex + 112u) << 23) | (ma << 13);
    return e.f;
}

/* ---- source reading (oracle.safetensors, bf16) ---------------------- */

typedef struct {
    nn_st_index_t ix;
    uint64_t data_start;
} src_t;

static int src_open(const char *path, src_t *s, char *err, size_t errsz) {
    memset(s, 0, sizeof *s);
    if (nn_st_open(&s->ix, path, err, errsz) != 0) return -1;
    s->data_start = s->ix.data_start;
    return 0;
}

static void src_close(src_t *s) { nn_st_close(&s->ix); }

/* Read n bf16 elements at absolute payload offset, widened to f32. */
static int src_read_f32(const src_t *s, uint64_t abs_off, size_t n,
                        float **out, char *err, size_t errsz) {
    uint16_t *raw = malloc(n * 2);
    float *f32 = malloc(n * sizeof(float));
    if (!raw || !f32) { free(raw); free(f32); snprintf(err, errsz, "oom"); return -1; }
    size_t got = 0;
    while (got < n * 2) {
        const ssize_t r = pread(s->ix.fd, (char *)raw + got, n * 2 - got,
                                (off_t)(abs_off + got));   /* abs_off is absolute (st.c) */
        if (r <= 0) { free(raw); free(f32);
            snprintf(err, errsz, "pread failed at %zu", got); return -1; }
        got += (size_t)r;
    }
    for (size_t i = 0; i < n; i++) f32[i] = bf16_to_f32(raw[i]);
    free(raw);
    *out = f32;
    return 0;
}

/* Read n RAW bf16 elements at absolute payload offset. */
static int src_read_raw(const src_t *s, uint64_t abs_off, size_t n,
                        uint16_t **out, char *err, size_t errsz) {
    uint16_t *raw = malloc(n * 2);
    if (!raw) { snprintf(err, errsz, "oom"); return -1; }
    size_t got = 0;
    while (got < n * 2) {
        const ssize_t r = pread(s->ix.fd, (char *)raw + got, n * 2 - got,
                                (off_t)(abs_off + got));   /* abs_off is absolute (st.c) */
        if (r <= 0) { free(raw); snprintf(err, errsz, "pread failed at %zu", got); return -1; }
        got += (size_t)r;
    }
    *out = raw;
    return 0;
}

/* ---- packers (portable, deterministic; see file head) ---------------- */

static void pack_i8g32(const float *w, int64_t out, int64_t in, uint8_t *dst) {
    const int64_t nb = in / 32;
    const int64_t nrbs = (out + 3) / 4;
    for (int64_t rb = 0; rb < nrbs; rb++)
        for (int64_t kb = 0; kb < nb; kb++) {
            uint8_t *tile = dst + ((size_t)(rb * nb + kb)) * 144;
            float *scales = (float *)(tile + 128);
            for (int r4 = 0; r4 < 4; r4++) {
                const int64_t r = rb * 4 + r4;
                int8_t *row8 = (int8_t *)(tile + (size_t)r4 * 32);
                if (r >= out) {   /* pad rows: zeros, scale 0 */
                    memset(row8, 0, 32);
                    scales[r4] = 0.0f;
                    continue;
                }
                const float *row = w + r * in + kb * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) {
                    const float f = fabsf(row[i]);
                    if (f > amax) amax = f;
                }
                float d = amax / 127.0f;
                if (d == 0.0f) d = 1e-12f;
                scales[r4] = d;
                for (int i = 0; i < 32; i++) {
                    const int q = (int)lrintf(row[i] / d);
                    row8[i] = (int8_t)(q > 127 ? 127 : (q < -128 ? -128 : q));
                }
            }
        }
}

static void pack_q4ag64(const float *w, int64_t out, int64_t in, uint8_t *dst) {
    const int64_t kb64 = in / 64;
    const int64_t nrbs = (out + 3) / 4;
    for (int64_t rb = 0; rb < nrbs; rb++)
        for (int64_t kb = 0; kb < kb64; kb++) {
            uint8_t *tile = dst + ((size_t)(rb * kb64 + kb)) * 144;
            memset(tile, 0, 144);
            uint16_t *sb = (uint16_t *)(tile + 128);
            for (int r4 = 0; r4 < 4; r4++) {
                const int64_t r = rb * 4 + r4;
                if (r >= out) continue;   /* pad rows stay zero */
                const float *row = w + r * in + kb * 64;
                float mn = row[0], mx = row[0];
                for (int i = 1; i < 64; i++) {
                    if (row[i] < mn) mn = row[i];
                    if (row[i] > mx) mx = row[i];
                }
                float s = (mx - mn) / 15.0f;
                float b = mn;
                uint16_t s16, b16;
                if (s == 0.0f) {
                    /* plan SS5.1 zero-scale rule: q = 0, scale = 0 — but
                     * the affine BIAS is still stored, so dequant =
                     * s*q + b = mn is EXACT for a constant group. Zeroing
                     * the bias would silently destroy constant rows
                     * (the fixture kills exactly that bug). */
                    s16 = 0;
                    b16 = nnq_f32_to_f16(b);
                } else {
                    s16 = nnq_f32_to_f16(s);
                    b16 = nnq_f32_to_f16(b);
                }
                sb[r4 * 2]     = s16;
                sb[r4 * 2 + 1] = b16;
                /* dequant math uses the STORED f16 (rounded) values */
                const float s_st = f16_to_f32(s16);
                const float b_st = f16_to_f32(b16);
                /* byte layout: row r half h 16 bytes at r*32 + h*16;
                 * byte j: low nibble k(h*32+j), high k(h*32+16+j).
                 * BOTH halves: h=0 covers k 0..31, h=1 covers k 32..63.
                 * (Missing the h loop leaves k>=32 dequantizing to zero —
                 * exactly the bug the fixture's full-row check kills.) */
                uint8_t *nib = tile + (size_t)r4 * 32;
                for (int h = 0; h < 2; h++)
                    for (int j = 0; j < 16; j++) {
                        const int k0 = h * 32 + j;      /* low nibble  */
                        const int k1 = h * 32 + j + 16; /* high nibble */
                        int q0 = 0, q1 = 0;
                        if (s_st != 0.0f) {
                            q0 = (int)lrintf((row[k0] - b_st) / s_st);
                            q1 = (int)lrintf((row[k1] - b_st) / s_st);
                            if (q0 < 0) q0 = 0;
                            if (q0 > 15) q0 = 15;
                            if (q1 < 0) q1 = 0;
                            if (q1 > 15) q1 = 15;
                        }
                        nib[h * 16 + j] = (uint8_t)((q0 & 0xf) | ((q1 & 0xf) << 4));
                    }
            }
        }
}

/* ---- receipt profiler (independent decoder of the packed bytes) ------
 * Metric = nn_quant_profile's: per sampled row (<= 64, evenly spaced):
 * rel = sum_i |w-dq| / sum_i |w|; report mean over sampled rows and the
 * worst sampled row. NO epsilon: outlier rows must show their real loss
 * — the worst-row receipt exists to expose exactly that (M4 doctrine). */
typedef struct { double mean_rel, worst_rel; int64_t worst_row; } receipt_t;

static void profile_i8g32(const float *w, int64_t out, int64_t in,
                          const uint8_t *packed, receipt_t *rp) {
    const int64_t nb = in / 32;
    const int64_t nsample = out < 64 ? out : 64;
    double sum = 0.0, worst = 0.0;
    int64_t wrow = 0;
    for (int64_t si = 0; si < nsample; si++) {
        const int64_t r = out <= nsample ? si : si * out / nsample;
        double num = 0.0, den = 0.0;
        for (int64_t kb = 0; kb < nb; kb++) {
            const uint8_t *tile = packed + ((size_t)((r / 4) * nb + kb)) * 144;
            const int r4 = (int)(r % 4);
            const int8_t *row8 = (const int8_t *)(tile + (size_t)r4 * 32);
            float sc;
            memcpy(&sc, tile + 128 + r4 * 4, 4);
            for (int i = 0; i < 32; i++) {
                const double wv = (double)w[r * in + kb * 32 + i];
                const double dv = (double)sc * (double)row8[i] - wv;
                const double aw = wv < 0 ? -wv : wv;
                if (aw == 0.0) continue;
                num += dv < 0 ? -dv / aw : dv / aw;
                den += 1.0;
            }
        }
        const double rel = den > 0 ? num / den : 0.0;
        sum += rel;
        if (rel > worst) { worst = rel; wrow = r; }
    }
    rp->mean_rel = nsample ? sum / (double)nsample : 0.0;
    rp->worst_rel = worst;
    rp->worst_row = wrow;
}

static void profile_q4ag64(const float *w, int64_t out, int64_t in,
                           const uint8_t *packed, receipt_t *rp) {
    const int64_t kb64 = in / 64;
    const int64_t nsample = out < 64 ? out : 64;
    double sum = 0.0, worst = 0.0;
    int64_t wrow = 0;
    for (int64_t si = 0; si < nsample; si++) {
        const int64_t r = out <= nsample ? si : si * out / nsample;
        double num = 0.0, den = 0.0;
        for (int64_t kb = 0; kb < kb64; kb++) {
            const uint8_t *tile = packed + ((size_t)((r / 4) * kb64 + kb)) * 144;
            const int r4 = (int)(r % 4);
            const uint8_t *nib = tile + (size_t)r4 * 32;
            const uint16_t *sb = (const uint16_t *)(tile + 128);
            const double s = (double)f16_to_f32(sb[r4 * 2]);
            const double b = (double)f16_to_f32(sb[r4 * 2 + 1]);
            for (int h = 0; h < 2; h++)
                for (int j = 0; j < 16; j++) {
                    const int q0 = nib[h * 16 + j] & 0xf;
                    const int q1 = (nib[h * 16 + j] >> 4) & 0xf;
                    const double w0 = (double)w[r * in + kb * 64 + h * 32 + j];
                    const double w1 = (double)w[r * in + kb * 64 + h * 32 + j + 16];
                    const double d0 = s * q0 + b - w0;
                    const double d1 = s * q1 + b - w1;
                    const double a0 = w0 < 0 ? -w0 : w0;
                    const double a1 = w1 < 0 ? -w1 : w1;
                    if (a0 != 0.0) { num += d0 < 0 ? -d0 / a0 : d0 / a0; den += 1.0; }
                    if (a1 != 0.0) { num += d1 < 0 ? -d1 / a1 : d1 / a1; den += 1.0; }
                }
        }
        const double rel = den > 0 ? num / den : 0.0;
        sum += rel;
        if (rel > worst) { worst = rel; wrow = r; }
    }
    rp->mean_rel = nsample ? sum / (double)nsample : 0.0;
    rp->worst_rel = worst;
    rp->worst_row = wrow;
}

/* ---- role classification + policy ----------------------------------- */

static int classify(const char *name, nn_role_t *role) {
    static const struct { const char *suffix; nn_role_t r; } table[] = {
        { "embed_tokens.weight",    NN_ROLE_EMBED   },
        { "final_norm.weight",      NN_ROLE_NORM    },
        { "input_norm.weight",      NN_ROLE_NORM    },
        { "post_norm.weight",       NN_ROLE_NORM    },
        { "q_proj.weight",          NN_ROLE_Q       },
        { "k_proj.weight",          NN_ROLE_K       },
        { "v_proj.weight",          NN_ROLE_V       },
        { "o_proj.weight",          NN_ROLE_O       },
        { ".w1",                    NN_ROLE_W1      },
        { ".w2",                    NN_ROLE_W2      },
        { ".w3",                    NN_ROLE_W3      },
        { "lm_head.weight",         NN_ROLE_LM_HEAD },
    };
    for (size_t i = 0; i < sizeof table / sizeof table[0]; i++)
        if (strstr(name, table[i].suffix)) { *role = table[i].r; return 0; }
    const size_t ln = strlen(name);
    if (ln > 5 && strcmp(name + ln - 5, ".bias") == 0) {
        *role = NN_ROLE_BIAS;
        return 0;
    }
    return -1;
}

static int cls_from_name(const char *s, nn_cls_t *out) {
    for (int c = 0; c < NN_CLS_COUNT; c++)
        if (strcmp(s, nn_cls_table[c].name) == 0) { *out = (nn_cls_t)c; return 0; }
    return -1;
}

/* read a file fully (configs); NULL on error */
static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    size_t len = 0, cap = 0;
    char *buf = NULL;
    int ch;
    while ((ch = fgetc(f)) != EOF) {
        if (len + 2 > cap) { cap = cap ? cap * 2 : 4096;
            char *nb = realloc(buf, cap);
            if (!nb) { free(buf); fclose(f); return NULL; }
            buf = nb;
        }
        buf[len++] = (char)ch;
    }
    fclose(f);
    if (buf) buf[len] = 0;
    return buf;
}

/* extract the model config object from oracle_cfg.json as compact text
 * (the artifact stores exactly this object; deterministic). */
static char *extract_model_json(const char *cfg_text) {
    const char *mkey = strstr(cfg_text, "\"model\"");
    if (!mkey) return NULL;
    const char *ob = strchr(mkey, '{');
    if (!ob) return NULL;
    int depth = 0;
    const char *oe = NULL;
    for (const char *p = ob; *p; p++) {
        if (*p == '{') depth++;
        else if (*p == '}') { depth--; if (depth == 0) { oe = p + 1; break; } }
    }
    if (!oe) return NULL;
    const size_t n = (size_t)(oe - ob);
    char *out = malloc(n + 1);
    if (!out) return NULL;
    memcpy(out, ob, n);
    out[n] = 0;
    return out;
}

/* dotted-path lookup inside the model config object (moe.expert_hidden) */
static const nn_jval_t *cfg_get(const nn_jval_t *obj, const char *path) {
    const nn_jval_t *cur = obj;
    char dot[NN_CFG_KEY_MAX];
    size_t i = 0, n = strlen(path);
    while (i <= n) {
        size_t j = i;
        while (j < n && path[j] != '.') j++;
        if (j == i) return NULL;
        if (j - i >= sizeof dot) return NULL;
        memcpy(dot, path + i, j - i);
        dot[j - i] = 0;
        cur = nn_json_get(cur, dot);
        if (!cur) return NULL;
        i = j + 1;
    }
    return cur;
}

/* ---- dims by role ---------------------------------------------------- */

typedef struct {
    int64_t hidden, ffn, heads, kvh, hd, vocab;
} dims_t;

static int dims_from_config(const char *model_json, dims_t *d, char *err, size_t errsz) {
    nn_jval_t *root = NULL;
    char jerr[192];
    if (nn_json_parse(model_json, strlen(model_json), &root, jerr, sizeof jerr) != 0) {
        snprintf(err, errsz, "model config: %s", jerr);
        return -1;
    }
    int bad = 0;
    static const char *req[] = { "hidden_size", "moe.expert_hidden", "heads",
                                 "kv_heads", "head_dim", "vocab_size" };
    int64_t *dst[] = { &d->hidden, &d->ffn, &d->heads, &d->kvh, &d->hd, &d->vocab };
    for (size_t i = 0; i < sizeof req / sizeof req[0]; i++) {
        const nn_jval_t *v = cfg_get(root, req[i]);
        if (!v || (v->t != NN_J_INT && v->t != NN_J_DBL)) {
            snprintf(err + strlen(err), errsz - strlen(err), "%s%s,",

                     strlen(err) ? " " : "dims missing:", req[i]);
            bad = 1;
            continue;
        }
        *dst[i] = v->t == NN_J_INT ? v->u.i : (int64_t)v->u.d;
    }
    nn_jval_free(root);
    return bad ? -1 : 0;
}

static void dims_for_role(const dims_t *d, nn_role_t role, int64_t ne,
                          int64_t *out_dim, int64_t *in_dim) {
    switch (role) {
    case NN_ROLE_Q: *out_dim = d->heads * d->hd; *in_dim = d->hidden; break;
    case NN_ROLE_K:
    case NN_ROLE_V: *out_dim = d->kvh * d->hd; *in_dim = d->hidden; break;
    case NN_ROLE_O: *out_dim = d->hidden; *in_dim = d->heads * d->hd; break;
    case NN_ROLE_W1:
    case NN_ROLE_W3: *out_dim = d->ffn; *in_dim = d->hidden; break;
    case NN_ROLE_W2: *out_dim = d->hidden; *in_dim = d->ffn; break;
    case NN_ROLE_LM_HEAD:
    case NN_ROLE_EMBED: *out_dim = d->vocab; *in_dim = d->hidden; break;
    default: *out_dim = ne; *in_dim = 1; break;   /* norm / bias: raw 1-D */
    }
}

/* ---- the driver ------------------------------------------------------ */

int nnq_pack_dir(const char *oracle_dir, const char *policy_path,
                 const char *out_path, char *err, size_t errsz) {
    if (!oracle_dir || !policy_path || !out_path || !err) return -1;
    err[0] = 0;
    char path[4096];

    snprintf(path, sizeof path, "%s/oracle_cfg.json", oracle_dir);
    char *cfg_text = read_file(path);
    if (!cfg_text) { snprintf(err, errsz, "cannot read %s", path); return -1; }
    char *model_json = extract_model_json(cfg_text);
    free(cfg_text);
    if (!model_json) { snprintf(err, errsz, "oracle_cfg.json: model object not found"); return -1; }

    snprintf(path, sizeof path, "%s", policy_path);
    char *policy_json = read_file(path);
    if (!policy_json) { snprintf(err, errsz, "cannot read %s", path); free(model_json); return -1; }

    /* per-role classes from the policy; fragile classes LOCKED bf16 raw */
    nn_cls_t role_cls[NN_ROLE_COUNT];
    {
        nn_jval_t *root = NULL;
        char jerr[192];
        if (nn_json_parse(policy_json, strlen(policy_json), &root, jerr, sizeof jerr) != 0) {
            snprintf(err, errsz, "policy: %s", jerr);
            free(model_json); free(policy_json); return -1;
        }
        const nn_jval_t *def = nn_json_get(root, "default");
        if (!def || def->t != NN_J_STR) {
            snprintf(err, errsz, "policy: missing 'default' class");
            nn_jval_free(root); free(model_json); free(policy_json); return -1;
        }
        nn_cls_t dc;
        if (cls_from_name(def->u.s.ptr, &dc) != 0) {
            snprintf(err, errsz, "policy: unknown default class '%s'", def->u.s.ptr);
            nn_jval_free(root); free(model_json); free(policy_json); return -1;
        }
        for (int r = 0; r < NN_ROLE_COUNT; r++) {
            role_cls[r] = dc;
            const nn_jval_t *v = nn_json_get(root, nn_role_names[r]);
            if (v && v->t == NN_J_STR) {
                nn_cls_t c;
                if (cls_from_name(v->u.s.ptr, &c) != 0) {
                    snprintf(err, errsz, "policy: role '%s': unknown class '%s'",
                             nn_role_names[r], v->u.s.ptr);
                    nn_jval_free(root); free(model_json); free(policy_json); return -1;
                }
                role_cls[r] = c;
            }
        }
        nn_jval_free(root);
        role_cls[NN_ROLE_EMBED] = NN_CLS_BF16_RAW;
        role_cls[NN_ROLE_NORM]  = NN_CLS_BF16_RAW;
        role_cls[NN_ROLE_BIAS]  = NN_CLS_BF16_RAW;
    }

    dims_t dims;
    if (dims_from_config(model_json, &dims, err, errsz) != 0) {
        free(model_json); free(policy_json); return -1;
    }

    snprintf(path, sizeof path, "%s/oracle.safetensors", oracle_dir);
    src_t src;
    if (src_open(path, &src, err, errsz) != 0) {
        free(model_json); free(policy_json); return -1;
    }

    char srcj[512];
    snprintf(srcj, sizeof srcj,
             "{\"dir\":\"%s\",\"file\":\"oracle.safetensors\",\"dtype\":\"BF16\"}",
             oracle_dir);
    nnq_write_opts wopts = { .path = out_path, .config_json = model_json,
                             .policy_json = policy_json,
                             .source_json = srcj };
    nnq_writer_t *w = NULL;
    if (nnq_write_begin(&w, &wopts) != 0) {
        src_close(&src); free(model_json); free(policy_json); return -1;
    }

    int rc = 0;
    /* walk the source in safetensors order (deterministic) */
    for (size_t i = 0; i < src.ix.n_tensors && rc == 0; i++) {
        const nn_tensor_info_t *ti = &src.ix.info[i];
        nn_role_t role;
        if (classify(ti->name, &role) != 0) {
            snprintf(err, errsz, "tensor '%s': unknown role (refuse-to-guess)", ti->name);
            rc = -1;
            break;
        }
        const nn_cls_t cls = role_cls[role];
        int64_t out_dim, in_dim;
        const int64_t ne = (int64_t)(ti->nbytes / 2);
        dims_for_role(&dims, role, ne, &out_dim, &in_dim);
        if ((role == NN_ROLE_NORM || role == NN_ROLE_BIAS)
            && (int64_t)ti->nbytes % 2 != 0) {
            snprintf(err, errsz, "tensor '%s': odd byte count", ti->name);
            rc = -1;
            break;
        }
        if (out_dim * in_dim != ne) {
            snprintf(err, errsz, "tensor '%s': dims %lld*%lld != %lld elems",
                     ti->name, (long long)out_dim, (long long)in_dim, (long long)ne);
            rc = -1;
            break;
        }
        nn_tensor_t t;
        memset(&t, 0, sizeof t);
        t.name = ti->name;
        t.role = nn_role_names[role];
        t.cls = cls;
        t.shape[0] = (int32_t)out_dim;
        t.shape[1] = (int32_t)in_dim;
        t.n_dims = 2;
        t.nelems = (size_t)ne;
        t.src_file = "oracle.safetensors";
        t.src_tensor = ti->name;
        t.src_dtype = "BF16";
        if (cls == NN_CLS_BF16_RAW) {
            uint16_t *raw = NULL;
            if (src_read_raw(&src, ti->abs_off, (size_t)ne, &raw, err, errsz) != 0) {
                rc = -1;
                break;
            }
            t.ptr = (const uint8_t *)raw;
            t.nbytes = (size_t)ne * 2;
            /* receipts zero: no quantization, no error */
        } else {
            float *wf = NULL;
            if (src_read_f32(&src, ti->abs_off, (size_t)ne, &wf, err, errsz) != 0) {
                rc = -1;
                break;
            }
            /* non-finite source weights would quantize into a NaN receipt
             * (JSON-invalid artifact): refuse loudly, naming the tensor. */
            for (int64_t k = 0; k < ne; k++) {
                if (!isfinite(wf[k])) {
                    snprintf(err, errsz, "tensor '%s': non-finite source weight at elem %lld (refuse-to-guess)",
                             ti->name, (long long)k);
                    free(wf);
                    rc = -1;
                    break;
                }
            }
            if (rc != 0) break;
            /* geometry refusals name the dims (contract #6) */
            const nn_cls_info_t *ci = &nn_cls_table[cls];
            if ((ci->in_mul && in_dim % ci->in_mul != 0) ||
                (ci->out_mul && out_dim % ci->out_mul != 0)) {
                snprintf(err, errsz,
                         "tensor '%s': class %s needs in%%%d==0 out%%%d==0, got [%lld,%lld]",
                         ti->name, ci->name, ci->in_mul, ci->out_mul,
                         (long long)out_dim, (long long)in_dim);
                free(wf);
                rc = -1;
                break;
            }
            size_t nbytes;
            if (cls == NN_CLS_I8_G32_T4x64) {
                const int64_t nb = in_dim / 32, nrbs = (out_dim + 3) / 4;
                nbytes = (size_t)(nb * nrbs) * 144;
            } else {
                const int64_t kb = in_dim / 64, nrbs = (out_dim + 3) / 4;
                nbytes = (size_t)(kb * nrbs) * 144;
            }
            uint8_t *payload = malloc(nbytes);
            if (!payload) { free(wf); snprintf(err, errsz, "oom"); rc = -1; break; }
            if (cls == NN_CLS_I8_G32_T4x64)
                pack_i8g32(wf, out_dim, in_dim, payload);
            else
                pack_q4ag64(wf, out_dim, in_dim, payload);
            receipt_t rp = { 0.0, 0.0, 0 };
            if (cls == NN_CLS_I8_G32_T4x64)
                profile_i8g32(wf, out_dim, in_dim, payload, &rp);
            else
                profile_q4ag64(wf, out_dim, in_dim, payload, &rp);
            free(wf);
            t.ptr = payload;
            t.nbytes = nbytes;
            t.mean_rel = (float)rp.mean_rel;
            t.worst_rel = (float)rp.worst_rel;
            t.worst_row = (int32_t)rp.worst_row;
        }
        nnq_sha256(t.ptr, t.nbytes, t.sha256);
        if (nnq_write_tensor(w, &t) != 0) {
            snprintf(err, errsz, "write_tensor '%s' failed", ti->name);
            free((void *)t.ptr);
            rc = -1;
            break;
        }
        free((void *)t.ptr);
    }
    if (rc == 0)
        rc = nnq_write_end(w);
    else
        nnq_write_end(w);   /* flush the (invalid) file; caller sees rc */
    src_close(&src);
    free(model_json);
    free(policy_json);
    return rc;
}

int nnq_verify_path(const char *path, char *err, size_t errsz) {
    nnq_file_t *f = NULL;
    if (nnq_open(path, &f) != 0) {
        snprintf(err, errsz, "open/validate failed (diagnostics on stderr)");
        return -1;
    }
    char missing[1024];
    if (nnq_check_tensor_set(f, missing, sizeof missing) != 0) {
        snprintf(err, errsz, "incomplete tensor set: %s", missing);
        nnq_close(f);
        return -1;
    }
    const int rc = nnq_verify(f);
    nnq_close(f);
    return rc;
}
