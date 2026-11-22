/* t_convert - `nomnom convert` on the tiny random checkpoint from tools/ref/make_tiny.py:
 * every dense tensor and expert block matches the source bytes, the fused uq rows and
 * the sliced unembed are in place, the NVFP4 factors use bf16-rounded amax/denominator
 * (docs/inkling2.md ambiguity 3), a bad checkpoint leaves no output, and an index.json
 * pointing at a shard converts to the same bytes. Skips without the generator or venv. */
#include <libgen.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "format/map.h"
#include "format/nnq.h"
#include "format/safetensors.h"
#include "nomnom/nomnom.h"

static int g_fail = 0;
#define CHECK(cond, msg)                                                                                               \
    do {                                                                                                               \
        if (cond) printf("ok   - %s\n", msg);                                                                          \
        else {                                                                                                         \
            printf("FAIL - %s\n", msg);                                                                                \
            g_fail++;                                                                                                  \
        }                                                                                                              \
    } while (0)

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
    uint8_t *buf = malloc(n);
    memcpy(buf, p, n);
    nn_unmap_file(p, n);
    uint64_t hlen = 0;
    for (int i = 0; i < 8; i++) hlen |= (uint64_t)buf[i] << (8 * i);
    char *hit = memmem(buf + 8, hlen, from, strlen(from));
    if (hit) memcpy(hit, to, strlen(to));
    FILE *fp = fopen(dst, "wb");
    const int ok = hit && fp && fwrite(buf, 1, n, fp) == n;
    if (fp) fclose(fp);
    free(buf);
    return ok ? 0 : -1;
}

int main(int argc, char **argv) {
    (void)argc;
    if (access(".venv/bin/python", X_OK) != 0 || access("tools/ref/make_tiny.py", R_OK) != 0) {
        printf("skip: needs .venv and tools/ref/make_tiny.py\n");
        return 77;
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
    CHECK(run("'%s' convert '%s/hf' -o '%s/out.nnq' --threads 4", bin, dir, dir) == 0, "convert succeeds");

    char path[1200], err[1024];
    snprintf(path, sizeof path, "%s/out.nnq", dir);
    nnq_file_t *f = NULL;
    st_file_t *s = NULL;
    if (nnq_open(&f, path, err, sizeof err) != NN_OK) printf("  %s\n", err);
    snprintf(path, sizeof path, "%s/hf/model.safetensors", dir);
    st_open(&s, path, err, sizeof err);
    CHECK(f && s, "output and source open");
    if (f && s) {
        CHECK(nnq_verify_sha256(f, 0, err, sizeof err) == NN_OK, "output passes sha256 verify");
        CHECK(run("'%s' verify '%s/out.nnq' >/dev/null", bin, dir) == 0, "nomnom verify passes");
        check_output(f, s);
    }
    nnq_close(f);
    st_close(s);

    run("mkdir -p '%s/bad' && cp '%s/hf/config.json' '%s/bad/'", dir, dir, dir);
    char src[1200], dst[1200];
    snprintf(src, sizeof src, "%s/hf/model.safetensors", dir);
    snprintf(dst, sizeof dst, "%s/bad/model.safetensors", dir);
    copy_renamed(src, dst, "\"model.llm.norm.weight\"", "\"model.llm.norm.weighX\"");
    const int rc = run("'%s' convert '%s/bad' -o '%s/bad.nnq' 2>'%s/bad.log'", bin, dir, dir, dir);
    snprintf(path, sizeof path, "%s/bad.log", dir);
    FILE *fp = fopen(path, "r");
    char log[8192] = {0};
    if (fp) {
        fread(log, 1, sizeof log - 1, fp);
        fclose(fp);
    }
    CHECK(rc == 1 && strstr(log, "missing: model.llm.norm.weight") && strstr(log, "unexpected: model.llm.norm.weighX"),
          "a renamed tensor is reported missing and unexpected");
    snprintf(path, sizeof path, "%s/bad.nnq", dir);
    struct stat st;
    const int no_out = stat(path, &st) != 0;
    snprintf(path, sizeof path, "%s/bad.nnq.tmp", dir);
    CHECK(no_out && stat(path, &st) != 0, "a failed convert leaves neither output nor temp file");

    run("mkdir -p '%s/shard' && ln -s ../hf/config.json '%s/shard/config.json' && "
        "ln -s ../hf/model.safetensors '%s/shard/model-00001-of-00001.safetensors'",
        dir, dir, dir);
    snprintf(path, sizeof path, "%s/shard/model.safetensors.index.json", dir);
    fp = fopen(path, "w");
    if (fp) {
        fputs("{\"metadata\":{\"total_size\":1},\"weight_map\":{\"model.llm.norm.weight\":"
              "\"model-00001-of-00001.safetensors\",\"model.llm.embed.weight\":\"model-00001-of-00001.safetensors\"}}",
              fp);
        fclose(fp);
    }
    CHECK(run("'%s' convert '%s/shard' -o '%s/shard.nnq' --threads 1 >/dev/null", bin, dir, dir) == 0,
          "convert through model.safetensors.index.json");
    snprintf(src, sizeof src, "%s/out.nnq", dir);
    snprintf(dst, sizeof dst, "%s/shard.nnq", dir);
    CHECK(same_file(src, dst), "sharded and single-file conversions are byte-identical");

    run("rm -rf '%s'", dir);
    printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
