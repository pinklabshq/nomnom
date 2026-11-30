/* t_convert - `nomnom convert` on the tiny random checkpoint from tools/ref/make_tiny.py.
 * --quant native: every dense tensor and expert block matches the source bytes, the fused uq
 * rows and the sliced unembed are in place, the NVFP4 factors use bf16-rounded
 * amax/denominator (docs/inkling2.md ambiguity 3).
 * --quant q4 (the default): the GEMV weights and the unembed are NVFP4 within the
 * encoders' error bounds of the source, NVFP4 experts are still byte-identical, MXFP8 experts
 * are requantized to NVFP4 within bound, everything else is byte-identical. With --unembed mxfp8
 * the unembed is MXFP8 within bound instead; --unembed with --quant native is refused.
 * Both: a bad checkpoint or a failed rename leaves no output or temp file, an index.json pointing
 * at one shard or splitting the tensors over two converts to the same bytes (with one or two
 * threads instead of four), and a tensor in both shards is refused. Skips without the generator
 * or venv. */
#include <dirent.h>
#include <libgen.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "format/map.h"
#include "format/nnq.h"
#include "format/safetensors.h"
#include "nomnom/nomnom.h"
#include "ref/ref_quant.h"
#include "tok/tok_build.h"

#include "check.h"

#define PREFIX "model.llm."

static int run(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static int run(const char *fmt, ...) {
    char cmd[8192];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(cmd, sizeof cmd, fmt, ap);
    va_end(ap);
    const int st = system(cmd);
    return st == -1 ? -1 : WEXITSTATUS(st);
}

static float bf16_round(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    memcpy(&x, &u, 4);
    return x;
}

static float f32_at(const void *p, int64_t i) {
    float v;
    memcpy(&v, (const uint8_t *)p + 4 * i, 4);
    return v;
}

static int same_tensor_meta(const nnq_tensor_t *o, const st_tensor_t *t) {
    if (o->format != (t->dtype == ST_F32    ? NNQ_F32
                      : t->dtype == ST_BF16 ? NNQ_BF16
                                            : 0) ||
        o->ndim != t->ndim || o->data.nbytes != t->nbytes || o->scales.nbytes)
        return 0;
    for (int i = 0; i < t->ndim; i++)
        if (o->shape[i] != t->shape[i]) return 0;
    return 1;
}

static const char *const UQ_PARTS[] = {"attn.wq_du.weight", "attn.gate_attn.weight", "attn.wr_du.weight",
                                       "attn.attn_sink_proj.weight"};

static int uq_part(const char *name) {
    const char *dot = strstr(name, ".attn.");
    for (int k = 0; dot && k < 4; k++)
        if (strcmp(dot + 1, UQ_PARTS[k]) == 0) return 1;
    return 0;
}

static void check_output(const nnq_file_t *f, const st_file_t *s) {
    const nnq_config_t *c = &f->cfg;
    const int64_t D = c->hidden_size, E = c->n_routed_experts;
    int dense_ok = 1, n_dense = 0, n_uq = 0, n_factor = 0;
    for (int i = 0; i < s->n_tensors; i++) {
        const st_tensor_t *t = &s->tensors[i];
        const char *nm = t->name + strlen(PREFIX);
        if (strncmp(t->name, PREFIX, strlen(PREFIX)) != 0 || strstr(nm, ".mlp.experts.") || uq_part(nm)) continue;
        const nnq_tensor_t *o = nnq_find(f, nm);
        if (strcmp(nm, "unembed.weight") == 0) {
            const uint64_t n = (uint64_t)c->unpadded_vocab_size * (uint64_t)D * 2;
            CHECK(o && o->format == NNQ_BF16 && o->shape[0] == c->unpadded_vocab_size && o->shape[1] == D &&
                      o->data.nbytes == n && memcmp(nnq_data(f, o), st_data(s, t), n) == 0,
                  "unembed holds the first unpadded_vocab_size rows");
        } else if (!o || !same_tensor_meta(o, t) || memcmp(nnq_data(f, o), st_data(s, t), t->nbytes) != 0) {
            printf("  dense mismatch: %s\n", nm);
            dense_ok = 0;
        }
        n_dense++;
    }
    CHECK(dense_ok, "every unfused dense tensor is byte-identical with its dtype and shape");

    int uq_ok = 1;
    for (int l = 0; l < c->num_hidden_layers; l++) {
        char name[128];
        snprintf(name, sizeof name, "layers.%d.attn.uq_fused", l);
        const nnq_tensor_t *o = nnq_find(f, name);
        int64_t rows = 0;
        uint64_t off = 0;
        for (int k = 0; o && k < 4; k++) {
            snprintf(name, sizeof name, PREFIX "layers.%d.%s", l, UQ_PARTS[k]);
            const st_tensor_t *t = st_find(s, name);
            if (!t || t->shape[1] != D || off + t->nbytes > o->data.nbytes ||
                memcmp((const uint8_t *)nnq_data(f, o) + off, st_data(s, t), t->nbytes) != 0)
                uq_ok = 0;
            if (t) rows += t->shape[0], off += t->nbytes;
        }
        if (!o || o->format != NNQ_BF16 || o->ndim != 2 || o->shape[0] != rows || o->shape[1] != D ||
            off != o->data.nbytes)
            uq_ok = 0;
        n_uq += o != NULL;
    }
    CHECK(uq_ok, "uq_fused = wq_du | gate_attn | wr_du | attn_sink_proj rows, per layer");

    int x_ok = 1, factors_ok = 1, rounding_seen = 0, n_nv = 0;
    for (int l = 0; l < c->num_hidden_layers; l++) {
        const nnq_experts_t *x = nnq_experts(f, l);
        char name[128];
        snprintf(name, sizeof name, PREFIX "layers.%d.mlp.experts.w13_weight_amax", l);
        const int nv = st_find(s, name) != NULL;
        n_nv += nv;
        if (!x || x->format != (nv ? NNQ_NVFP4 : NNQ_MXFP8)) {
            x_ok = 0;
            continue;
        }
        static const char *const parts[] = {"w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"};
        const nnq_span_t *sp[] = {&x->w13_codes, &x->w13_scales, &x->w2_codes, &x->w2_scales};
        for (int k = 0; k < 4; k++) {
            snprintf(name, sizeof name, PREFIX "layers.%d.mlp.experts.%s", l, parts[k]);
            const st_tensor_t *t = st_find(s, name);
            if (!t || sp[k]->nbytes * (uint64_t)E != t->nbytes) {
                x_ok = 0;
                continue;
            }
            for (int64_t e = 0; e < E; e++)
                if (memcmp(nnq_expert_block(f, x, (int)e) + sp[k]->off,
                           (const uint8_t *)st_data(s, t) + (uint64_t)e * sp[k]->nbytes, sp[k]->nbytes) != 0)
                    x_ok = 0;
        }
        if (!nv) {
            factors_ok &= x->factors == NULL;
            continue;
        }
        n_factor++;
        for (int k = 0; k < 2; k++) {
            const char *m = k ? "w2" : "w13";
            snprintf(name, sizeof name, PREFIX "layers.%d.mlp.experts.%s_weight_amax", l, m);
            const st_tensor_t *amax = st_find(s, name);
            snprintf(name, sizeof name, PREFIX "layers.%d.mlp.experts.%s_weight_outer_scale_denominator", l, m);
            const float den = f32_at(st_data(s, st_find(s, name)), 0);
            for (int64_t e = 0; x->factors && e < E; e++) {
                const float a = f32_at(st_data(s, amax), e), want = bf16_round(a) / bf16_round(den);
                const float got = f32_at(nnq_data(f, x->factors), k * E + e);
                factors_ok &= memcmp(&got, &want, 4) == 0;
                rounding_seen |= got != a / den;
            }
        }
    }
    CHECK(x_ok, "every expert block part is byte-identical to its checkpoint slice");
    CHECK(factors_ok, "factor rows are f32(bf16(amax)) / f32(bf16(denominator)) for w13 and w2");
    CHECK(rounding_seen, "bf16 rounding changes at least one factor (the w2 denominator is not bf16-exact)");
    CHECK(n_nv > 0 && n_nv < c->num_hidden_layers, "both nvfp4 and mxfp8 layers present");
    CHECK(f->n_tensors == n_dense + n_uq + n_factor, "no tensors beyond the converted, fused and factor ones");
}

static double bf16_at(const void *p, int64_t i) {
    uint16_t h;
    memcpy(&h, (const uint8_t *)p + 2 * i, 2);
    const uint32_t u = (uint32_t)h << 16;
    float v;
    memcpy(&v, &u, 4);
    return v;
}

static int q4_nvfp4_name(const char *nm) {
    static const char *const suffix[] = {".attn.wk_dv.weight", ".attn.wv_dv.weight", ".attn.wo_ud.weight",
                                         "_sconv.weight_proj", ".down_weight",       ".forget_weight",
                                         ".gain_weight"};
    if (strcmp(nm, "embed.weight") == 0) return 1;
    const size_t n = strlen(nm);
    for (size_t k = 0; k < sizeof suffix / sizeof suffix[0]; k++)
        if (n >= strlen(suffix[k]) && strcmp(nm + n - strlen(suffix[k]), suffix[k]) == 0) return 1;
    return 0;
}

typedef struct {
    double err2, ref2, worst; /* sum of squares, and the largest |err| / bound */
    int64_t n;
} qstat_t;

static double qstat_rel_rms(const qstat_t *q) { return q->ref2 > 0 ? sqrt(q->err2 / q->ref2) : 0; }

static double amax_of(const double *w, int64_t n) {
    double a = 0;
    for (int64_t i = 0; i < n; i++) a = fmax(a, fabs(w[i]));
    return a;
}

/* NVFP4 [N, K] against w: f is amax / 2688 and |err| <= 17/64 bmax + 6 2^-10 f per 1x16 block. */
static int
nvfp4_close(const uint8_t *codes, const uint8_t *scales, float f, const double *w, int64_t N, int64_t K, qstat_t *q) {
    if (f != (float)(amax_of(w, N * K) / 2688)) return 0;
    for (int64_t b = 0; b < N * K / 16; b++) {
        const double bound = 17.0 / 64.0 * amax_of(w + 16 * b, 16) + 6 * 0x1p-10 * f;
        for (int i = 0; i < 16; i++) {
            const int64_t j = 16 * b + i;
            const uint8_t code = j & 1 ? codes[j / 2] >> 4 : codes[j / 2] & 15;
            const double e = fabs((double)nn_ref_e2m1(code) * nn_ref_e4m3(scales[b]) * f - w[j]);
            q->err2 += e * e, q->ref2 += w[j] * w[j], q->n++;
            if (bound > 0) q->worst = fmax(q->worst, e / bound);
            if (e > bound) return 0;
        }
    }
    return 1;
}

/* MXFP8 [N, K] against w: |err| <= max(|w| / 16, 2^-10 2^k) and the block max stays within 448 2^k. */
static int mxfp8_close(const uint8_t *vals, const uint8_t *scales, const double *w, int64_t n, qstat_t *q) {
    for (int64_t j = 0; j < n; j++) {
        const double s = nn_ref_ue8m0(scales[j / 32]), e = fabs((double)nn_ref_e4m3(vals[j]) * s - w[j]);
        const double bound = fmax(fabs(w[j]) / 16, 0x1p-10 * s);
        q->err2 += e * e, q->ref2 += w[j] * w[j], q->n++;
        q->worst = fmax(q->worst, e / bound);
        if (e > bound || fabs(w[j]) > 448 * s) return 0;
    }
    return 1;
}

static double *src_values(const st_tensor_t *t, const void *p, int64_t n) {
    double *w = malloc((size_t)n * sizeof *w);
    for (int64_t i = 0; i < n; i++) {
        float v;
        if (t->dtype == ST_F32) memcpy(&v, (const uint8_t *)p + 4 * i, 4);
        w[i] = t->dtype == ST_F32 ? v : bf16_at(p, i);
    }
    return w;
}

static void check_q4(const nnq_file_t *f, const st_file_t *s, int unembed_nv) {
    const nnq_config_t *c = &f->cfg;
    const int64_t D = c->hidden_size, E = c->n_routed_experts, I = c->intermediate_size;
    CHECK(f->quant == NNQ_QUANT_Q4, "header quant is q4");
    qstat_t qd = {0}, qu = {0}, qx = {0};
    int kept_ok = 1, nv_ok = 1, n_dense = 0, n_nv = 0, n_uq = 0;
    for (int i = 0; i < s->n_tensors; i++) {
        const st_tensor_t *t = &s->tensors[i];
        const char *nm = t->name + strlen(PREFIX);
        if (strncmp(t->name, PREFIX, strlen(PREFIX)) != 0 || strstr(nm, ".mlp.experts.") || uq_part(nm)) continue;
        const nnq_tensor_t *o = nnq_find(f, nm);
        n_dense++;
        if (strcmp(nm, "unembed.weight") == 0) {
            const int64_t Vu = c->unpadded_vocab_size, n = Vu * D;
            double *w = src_values(t, st_data(s, t), n);
            const int shape_ok = o && o->ndim == 2 && o->shape[0] == Vu && o->shape[1] == D;
            if (unembed_nv)
                CHECK(shape_ok && o->format == NNQ_NVFP4 &&
                          nvfp4_close(nnq_data(f, o), nnq_scales(f, o), o->factor, w, Vu, D, &qu),
                      "unembed is NVFP4 over the first unpadded_vocab_size rows, within bound, f = amax / 2688");
            else
                CHECK(shape_ok && o->format == NNQ_MXFP8 && mxfp8_close(nnq_data(f, o), nnq_scales(f, o), w, n, &qu),
                      "unembed is MXFP8 over the first unpadded_vocab_size rows, within bound");
            free(w);
        } else if (q4_nvfp4_name(nm)) {
            double *w = src_values(t, st_data(s, t), t->shape[0] * t->shape[1]);
            const int ok = o && o->format == NNQ_NVFP4 && o->ndim == 2 && o->shape[0] == t->shape[0] &&
                           o->shape[1] == t->shape[1] &&
                           nvfp4_close(nnq_data(f, o), nnq_scales(f, o), o->factor, w, t->shape[0], t->shape[1], &qd);
            if (!ok) printf("  nvfp4 mismatch: %s\n", nm);
            nv_ok &= ok;
            n_nv++;
            free(w);
        } else if (!o || !same_tensor_meta(o, t) || memcmp(nnq_data(f, o), st_data(s, t), t->nbytes) != 0) {
            printf("  dense mismatch: %s\n", nm);
            kept_ok = 0;
        }
    }
    for (int l = 0; l < c->num_hidden_layers; l++) {
        char name[128];
        snprintf(name, sizeof name, "layers.%d.attn.uq_fused", l);
        const nnq_tensor_t *o = nnq_find(f, name);
        int64_t rows = 0;
        double *w = malloc(sizeof *w);
        for (int k = 0; k < 4; k++) {
            snprintf(name, sizeof name, PREFIX "layers.%d.%s", l, UQ_PARTS[k]);
            const st_tensor_t *t = st_find(s, name);
            if (!t || t->shape[1] != D) continue;
            w = realloc(w, (size_t)(rows + t->shape[0]) * (size_t)D * sizeof *w);
            for (int64_t j = 0; j < t->shape[0] * D; j++) w[rows * D + j] = bf16_at(st_data(s, t), j);
            rows += t->shape[0];
        }
        const int ok = o && o->format == NNQ_NVFP4 && o->shape[0] == rows && o->shape[1] == D &&
                       nvfp4_close(nnq_data(f, o), nnq_scales(f, o), o->factor, w, rows, D, &qd);
        if (!ok) printf("  uq_fused mismatch in layer %d\n", l);
        nv_ok &= ok;
        n_uq += o != NULL;
        free(w);
    }
    CHECK(kept_ok, "norms, conv taps, queries, router, rel bank, clip scales and gate bias are byte-identical");
    CHECK(nv_ok && n_nv > 0 && n_uq == c->num_hidden_layers,
          "%d GEMV weights and %d uq_fused are NVFP4 within bound, f = amax / 2688", n_nv, n_uq);

    int copied_ok = 1, requant_ok = 1, n_copied = 0, n_requant = 0;
    for (int l = 0; l < c->num_hidden_layers; l++) {
        const nnq_experts_t *x = nnq_experts(f, l);
        char name[128];
        snprintf(name, sizeof name, PREFIX "layers.%d.mlp.experts.w13_weight_amax", l);
        const int native_nv = st_find(s, name) != NULL;
        if (!x || x->format != NNQ_NVFP4 || !x->factors) {
            requant_ok = copied_ok = 0;
            continue;
        }
        static const char *const parts[] = {"w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"};
        const nnq_span_t *sp[] = {&x->w13_codes, &x->w13_scales, &x->w2_codes, &x->w2_scales};
        const st_tensor_t *t[4];
        for (int k = 0; k < 4; k++) {
            snprintf(name, sizeof name, PREFIX "layers.%d.mlp.experts.%s", l, parts[k]);
            t[k] = st_find(s, name);
        }
        if (native_nv) {
            n_copied++;
            for (int k = 0; k < 4; k++)
                for (int64_t e = 0; e < E; e++)
                    copied_ok &=
                        memcmp(nnq_expert_block(f, x, (int)e) + sp[k]->off,
                               (const uint8_t *)st_data(s, t[k]) + (uint64_t)e * sp[k]->nbytes, sp[k]->nbytes) == 0;
            continue;
        }
        n_requant++;
        for (int m = 0; m < 2; m++) {
            const int64_t N = m ? D : 2 * I, K = m ? I : D;
            double *w = malloc((size_t)(N * K) * sizeof *w);
            for (int64_t e = 0; e < E; e++) {
                const uint8_t *v = (const uint8_t *)st_data(s, t[2 * m]) + e * N * K;
                const uint8_t *sc = (const uint8_t *)st_data(s, t[2 * m + 1]) + e * N * K / 32;
                for (int64_t j = 0; j < N * K; j++) w[j] = (double)nn_ref_e4m3(v[j]) * nn_ref_ue8m0(sc[j / 32]);
                const uint8_t *blk = nnq_expert_block(f, x, (int)e);
                float fe;
                memcpy(&fe, (const uint8_t *)nnq_data(f, x->factors) + 4 * (m * E + e), 4);
                requant_ok &= sp[2 * m]->nbytes == (uint64_t)(N * K / 2) &&
                              nvfp4_close(blk + sp[2 * m]->off, blk + sp[2 * m + 1]->off, fe, w, N, K, &qx);
            }
            free(w);
        }
    }
    CHECK(copied_ok && n_copied > 0, "%d NVFP4 expert layers are byte-identical to the checkpoint", n_copied);
    CHECK(requant_ok && n_requant > 0, "%d MXFP8 expert layers are NVFP4 within bound, factor row = amax_e / 2688",
          n_requant);
    CHECK(f->n_tensors == n_dense + n_uq + c->num_hidden_layers,
          "no tensors beyond the converted, fused and per-layer factor ones");
    printf("  relative rms error: dense nvfp4 %.4f (worst |err|/bound %.2f), unembed %s %.4f (%.2f), "
           "requantized experts %.4f (%.2f)\n",
           qstat_rel_rms(&qd), qd.worst, unembed_nv ? "nvfp4" : "mxfp8", qstat_rel_rms(&qu), qu.worst,
           qstat_rel_rms(&qx), qx.worst);
}

static int same_file(const char *a, const char *b) {
    const uint8_t *pa, *pb;
    size_t na, nb;
    char err[256];
    if (nn_map_file(a, &pa, &na, err, sizeof err) != NN_OK) return 0;
    if (nn_map_file(b, &pb, &nb, err, sizeof err) != NN_OK) return nn_unmap_file(pa, na), 0;
    const int same = na == nb && memcmp(pa, pb, na) == 0;
    nn_unmap_file(pa, na);
    nn_unmap_file(pb, nb);
    return same;
}

/* Copies src to dst with one same-length rename inside the safetensors header. */
static int copy_renamed(const char *src, const char *dst, const char *from, const char *to) {
    const uint8_t *p;
    size_t n;
    char err[256];
    if (nn_map_file(src, &p, &n, err, sizeof err) != NN_OK) return -1;
    uint8_t *buf = n >= 8 ? malloc(n) : NULL;
    if (buf) memcpy(buf, p, n);
    nn_unmap_file(p, n);
    if (!buf) return -1;
    uint64_t hlen = 0;
    for (int i = 0; i < 8; i++) hlen |= (uint64_t)buf[i] << (8 * i);
    char *hit = hlen <= n - 8 ? memmem(buf + 8, hlen, from, strlen(from)) : NULL;
    if (hit) memcpy(hit, to, strlen(to));
    FILE *fp = fopen(dst, "wb");
    const int ok = hit && fp && fwrite(buf, 1, n, fp) == n;
    if (fp) fclose(fp);
    free(buf);
    return ok ? 0 : -1;
}

/* Copies src to dst with the n bytes at off replaced by p. */
static int copy_patched(const char *src, const char *dst, uint64_t off, const void *p, size_t n) {
    const uint8_t *m;
    size_t len;
    char err[256];
    if (nn_map_file(src, &m, &len, err, sizeof err) != NN_OK) return -1;
    FILE *fp = off <= len && n <= len - off ? fopen(dst, "wb") : NULL;
    int ok = fp && fwrite(m, 1, off, fp) == off && fwrite(p, 1, n, fp) == n &&
             fwrite(m + off + n, 1, len - off - n, fp) == len - off - n;
    if (fp) ok &= fclose(fp) == 0;
    nn_unmap_file(m, len);
    return ok ? 0 : -1;
}

/* Writes the tensors of s whose index has the given parity, plus the one named extra, as one shard. */
static int write_shard(const char *path, const st_file_t *s, int parity, const char *extra) {
    char *hdr = NULL;
    size_t hlen = 0;
    FILE *h = open_memstream(&hdr, &hlen);
    if (!h) return -1;
    uint64_t off = 0;
    int first = 1;
    fputc('{', h);
    for (int i = 0; i < s->n_tensors; i++) {
        const st_tensor_t *t = &s->tensors[i];
        if (i % 2 != parity && !(extra && strcmp(t->name, extra) == 0)) continue;
        fprintf(h, "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[", first ? "" : ",", t->name, st_dtype_name(t->dtype));
        first = 0;
        for (int k = 0; k < t->ndim; k++) fprintf(h, "%s%lld", k ? "," : "", (long long)t->shape[k]);
        fprintf(h, "],\"data_offsets\":[%llu,%llu]}", (unsigned long long)off, (unsigned long long)(off + t->nbytes));
        off += t->nbytes;
    }
    fputc('}', h);
    fclose(h);
    FILE *fp = fopen(path, "wb");
    int ok = fp != NULL;
    uint8_t pre[8];
    for (int i = 0; i < 8; i++) pre[i] = (uint8_t)((uint64_t)hlen >> (8 * i));
    ok = ok && fwrite(pre, 1, 8, fp) == 8 && fwrite(hdr, 1, hlen, fp) == hlen;
    for (int i = 0; ok && i < s->n_tensors; i++) {
        const st_tensor_t *t = &s->tensors[i];
        if (i % 2 == parity || (extra && strcmp(t->name, extra) == 0))
            ok = fwrite(st_data(s, t), 1, t->nbytes, fp) == t->nbytes;
    }
    if (fp) ok &= fclose(fp) == 0;
    free(hdr);
    return ok ? 0 : -1;
}

/* A two-shard checkpoint in dir/sub: even tensors in one file, odd in the other, extra in both. */
static int make_two_shards(const char *dir, const char *sub, const st_file_t *s, const char *extra) {
    char path[1200];
    if (run("mkdir -p '%s/%s' && ln -sf ../hf/config.json '%s/%s/config.json'", dir, sub, dir, sub) != 0) return -1;
    if (run("cp -R tests/fixtures/tok/tiktoken '%s/%s/tiktoken' && cp tests/fixtures/tok/tokenizer_config.json "
            "tests/fixtures/tok/generation_config.json '%s/%s/'",
            dir, sub, dir, sub) != 0)
        return -1;
    for (int k = 0; k < 2; k++) {
        snprintf(path, sizeof path, "%s/%s/model-%05d-of-00002.safetensors", dir, sub, k + 1);
        if (write_shard(path, s, k, extra) != 0) return -1;
    }
    snprintf(path, sizeof path, "%s/%s/model.safetensors.index.json", dir, sub);
    FILE *fp = fopen(path, "w");
    if (!fp) return -1;
    fputs("{\"metadata\":{},\"weight_map\":{", fp);
    for (int i = 0; i < s->n_tensors; i++)
        fprintf(fp, "%s\"%s\":\"model-%05d-of-00002.safetensors\"", i ? "," : "", s->tensors[i].name, i % 2 + 1);
    fputs("}}", fp);
    return fclose(fp) == 0 ? 0 : -1;
}

/* Directory entries named "<name>" or starting "<name>.", i.e. an output or one of its temp files. */
static int count_named(const char *dir, const char *name) {
    DIR *d = opendir(dir);
    if (!d) return -1;
    const size_t n = strlen(name);
    int count = 0;
    for (struct dirent *e; (e = readdir(d));)
        count += strncmp(e->d_name, name, n) == 0 && (e->d_name[n] == 0 || e->d_name[n] == '.');
    closedir(d);
    return count;
}

static void read_log(const char *path, char *log, size_t n) {
    memset(log, 0, n);
    FILE *fp = fopen(path, "r");
    if (!fp) return;
    fread(log, 1, n - 1, fp);
    fclose(fp);
}

int main(int argc, char **argv) {
    (void)argc;
    if (access(".venv/bin/python", X_OK) != 0 || access("tools/ref/make_tiny.py", R_OK) != 0) {
        return test_skip("needs .venv/bin/python and tools/ref/make_tiny.py");
    }
    char bin[1100], arg0[1024];
    snprintf(arg0, sizeof arg0, "%s", argv[0]);
    snprintf(bin, sizeof bin, "%s/../nomnom", dirname(arg0));
    if (access(bin, X_OK) != 0) {
        printf("FAIL - nomnom binary not found at %s\n", bin);
        return 1;
    }
    char dir[1024];
    const char *tmp = getenv("TMPDIR");
    snprintf(dir, sizeof dir, "%s/t_convert.XXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) return 1;

    if (run(".venv/bin/python tools/ref/make_tiny.py --out '%s/hf' --no-check >/dev/null", dir) != 0) {
        printf("FAIL - make_tiny.py failed\n");
        return 1;
    }
    if (run("cp -R tests/fixtures/tok/tiktoken '%s/hf/tiktoken' && "
            "cp tests/fixtures/tok/tokenizer_config.json tests/fixtures/tok/generation_config.json '%s/hf/'",
            dir, dir) != 0) {
        printf("FAIL - the tokenizer fixture could not be copied\n");
        return 1;
    }
    char path[1200], err[1024];
    st_file_t *s = NULL;
    snprintf(path, sizeof path, "%s/hf/model.safetensors", dir);
    st_open(&s, path, err, sizeof err);
    static const char *const quants[] = {"native", "q4", "q4mx"};
    static const char *const qargs[] = {" --quant native", "", " --unembed mxfp8"};
    for (int q = 0; q < 3; q++) {
        CHECK(run("'%s' convert '%s/hf' -o '%s/%s.nnq' --threads 4%s", bin, dir, dir, quants[q], qargs[q]) == 0,
              "convert%s succeeds", qargs[q]);
        snprintf(path, sizeof path, "%s/%s.nnq", dir, quants[q]);
        nnq_file_t *f = NULL;
        if (nnq_open(&f, path, err, sizeof err) != NN_OK) printf("  %s\n", err);
        CHECK(f && s, "%s output and source open", quants[q]);
        if (f && s) {
            CHECK(nnq_verify_sha256(f, 0, err, sizeof err) == NN_OK, "%s output passes sha256 verify", quants[q]);
            CHECK(run("'%s' verify '%s' >/dev/null", bin, path) == 0, "nomnom verify passes on %s", quants[q]);
            if (q) check_q4(f, s, q == 1);
            else check_output(f, s);
        }
        nnq_close(f);
    }
    char hf[1200], tok_err[512];
    snprintf(hf, sizeof hf, "%s/hf", dir);
    uint8_t *tok_blob = NULL;
    size_t tok_len = 0;
    const int tok_built = nn_tok_build(hf, &tok_blob, &tok_len, tok_err, sizeof tok_err);
    snprintf(path, sizeof path, "%s/q4.nnq", dir);
    nnq_file_t *tf = NULL;
    if (nnq_open(&tf, path, err, sizeof err) != NN_OK) printf("  %s\n", err);
    CHECK(tok_built == 1 && tf && tok_len > 0 && tf->tok_nbytes == tok_len &&
              memcmp(tf->map + tf->tok_offset, tok_blob, tok_len) == 0,
          "the tokenizer region is the blob nn_tok_build makes from the same directory");
    nnq_close(tf);
    free(tok_blob);
    CHECK(run("'%s' convert '%s/hf' -o '%s/proxydirect.nnq' --threads 4 --unembed-proxy >/dev/null", bin, dir, dir) ==
              0,
          "convert with --unembed-proxy succeeds");
    CHECK(run("cp '%s/q4.nnq' '%s/q4.before.nnq'", dir, dir) == 0, "copy the q4 input before --add-proxy");
    CHECK(run("'%s' convert --add-proxy '%s/q4.nnq' -o '%s/proxyadded.nnq' --threads 4 >/dev/null", bin, dir, dir) == 0,
          "convert --add-proxy succeeds");
    snprintf(path, sizeof path, "%s/q4.nnq", dir);
    char before[1200], direct[1200], added[1200];
    snprintf(before, sizeof before, "%s/q4.before.nnq", dir);
    snprintf(direct, sizeof direct, "%s/proxydirect.nnq", dir);
    snprintf(added, sizeof added, "%s/proxyadded.nnq", dir);
    CHECK(same_file(path, before), "--add-proxy leaves its input byte-identical");
    CHECK(same_file(direct, added), "--add-proxy output equals the --unembed-proxy conversion");
    int rc = run("'%s' convert --add-proxy '%s/q4.nnq' -o '%s/apbad.nnq' --quant q4 2>/dev/null", bin, dir, dir);
    CHECK(rc == 2 && count_named(dir, "apbad.nnq") == 0, "--add-proxy refuses --quant");
    rc = run("'%s' convert --add-proxy '%s/q4.nnq' -o '%s/apbad.nnq' --unembed nvfp4 2>/dev/null", bin, dir, dir);
    CHECK(rc == 2 && count_named(dir, "apbad.nnq") == 0, "--add-proxy refuses --unembed");
    rc = run("'%s' convert --add-proxy '%s/q4.nnq' -o '%s/apbad.nnq' --unembed-proxy 2>/dev/null", bin, dir, dir);
    CHECK(rc == 2 && count_named(dir, "apbad.nnq") == 0, "--add-proxy refuses --unembed-proxy");

    rc = run("'%s' convert '%s/hf' -o '%s/nu.nnq' --quant native --unembed nvfp4 2>/dev/null", bin, dir, dir);
    CHECK(rc == 2 && count_named(dir, "nu.nnq") == 0, "--unembed with --quant native is refused");

    run("mkdir -p '%s/bad' && cp '%s/hf/config.json' '%s/bad/'", dir, dir, dir);
    char src[1200], dst[1200], log[8192];
    snprintf(src, sizeof src, "%s/hf/model.safetensors", dir);
    snprintf(dst, sizeof dst, "%s/bad/model.safetensors", dir);
    copy_renamed(src, dst, "\"model.llm.norm.weight\"", "\"model.llm.norm.weighX\"");
    rc = run("'%s' convert '%s/bad' -o '%s/bad.nnq' 2>'%s/bad.log'", bin, dir, dir, dir);
    snprintf(path, sizeof path, "%s/bad.log", dir);
    read_log(path, log, sizeof log);
    CHECK(rc == 1 && strstr(log, "missing: model.llm.norm.weight") && strstr(log, "unexpected: model.llm.norm.weighX"),
          "a renamed tensor is reported missing and unexpected");
    CHECK(count_named(dir, "bad.nnq") == 0, "a failed convert leaves neither output nor temp file");

    const st_tensor_t *den = NULL;
    for (int l = 0; s && !den && l < 64; l++) {
        char name[128];
        snprintf(name, sizeof name, PREFIX "layers.%d.mlp.experts.w2_weight_outer_scale_denominator", l);
        den = st_find(s, name);
    }
    const float zero = 0;
    run("mkdir -p '%s/den' && ln -sf ../hf/config.json '%s/den/config.json'", dir, dir);
    snprintf(dst, sizeof dst, "%s/den/model.safetensors", dir);
    CHECK(den && copy_patched(src, dst, den->offset, &zero, sizeof zero) == 0, "write a zero outer scale denominator");
    rc = run("'%s' convert '%s/den' -o '%s/den.nnq' 2>'%s/den.log'", bin, dir, dir, dir);
    snprintf(path, sizeof path, "%s/den.log", dir);
    read_log(path, log, sizeof log);
    CHECK(rc == 1 && den && strstr(log, den->name) && strstr(log, "not a positive finite number") &&
              count_named(dir, "den.nnq") == 0,
          "a zero denominator is refused, naming the tensor");

    run("mkdir -p '%s/isdir.nnq' && touch '%s/isdir.nnq/keep'", dir, dir);
    rc = run("'%s' convert '%s/hf' -o '%s/isdir.nnq' --quant native 2>'%s/isdir.log' >/dev/null", bin, dir, dir, dir);
    snprintf(path, sizeof path, "%s/isdir.log", dir);
    read_log(path, log, sizeof log);
    CHECK(rc == 1 && strstr(log, "isdir.nnq") && count_named(dir, "isdir.nnq") == 1,
          "a failed rename exits 1 and leaves no temp file beside the output");

    run("mkdir -p '%s/shard' && ln -s ../hf/config.json '%s/shard/config.json' && "
        "ln -s ../hf/model.safetensors '%s/shard/model-00001-of-00001.safetensors'",
        dir, dir, dir);
    run("cp -R tests/fixtures/tok/tiktoken '%s/shard/tiktoken' && cp tests/fixtures/tok/tokenizer_config.json "
        "tests/fixtures/tok/generation_config.json '%s/shard/'",
        dir, dir);
    snprintf(path, sizeof path, "%s/shard/model.safetensors.index.json", dir);
    FILE *fp = fopen(path, "w");
    if (fp) {
        fputs("{\"metadata\":{\"total_size\":1},\"weight_map\":{\"model.llm.norm.weight\":"
              "\"model-00001-of-00001.safetensors\",\"model.llm.embed.weight\":\"model-00001-of-00001.safetensors\"}}",
              fp);
        fclose(fp);
    }
    CHECK(run("'%s' convert '%s/shard' -o '%s/shard.nnq' --threads 1 >/dev/null", bin, dir, dir) == 0,
          "convert through model.safetensors.index.json");
    snprintf(src, sizeof src, "%s/q4.nnq", dir);
    snprintf(dst, sizeof dst, "%s/shard.nnq", dir);
    CHECK(same_file(src, dst), "sharded one-thread and single-file four-thread q4 conversions are byte-identical");

    CHECK(s && make_two_shards(dir, "two", s, NULL) == 0 &&
              run("'%s' convert '%s/two' -o '%s/two.nnq' --threads 2 >/dev/null", bin, dir, dir) == 0,
          "convert a checkpoint split over two shards");
    snprintf(dst, sizeof dst, "%s/two.nnq", dir);
    CHECK(same_file(src, dst), "two-shard and single-file q4 conversions are byte-identical");

    CHECK(s && make_two_shards(dir, "dup", s, PREFIX "norm.weight") == 0, "write shards sharing one tensor");
    rc = run("'%s' convert '%s/dup' -o '%s/dup.nnq' 2>'%s/dup.log' >/dev/null", bin, dir, dir, dir);
    snprintf(path, sizeof path, "%s/dup.log", dir);
    read_log(path, log, sizeof log);
    CHECK(rc == 1 &&
              strstr(log, PREFIX "norm.weight is in both model-00001-of-00002.safetensors and "
                                 "model-00002-of-00002.safetensors") &&
              count_named(dir, "dup.nnq") == 0,
          "a tensor in both shards is refused");
    st_close(s);

    run("rm -rf '%s'", dir);
    printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
