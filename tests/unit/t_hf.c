/* t_hf - the Hugging Face checkpoint-directory reader (src/format/hf.c): single-file and indexed shard sets,
 * tensor metadata and map pointers, the identity digest, and each malformed layout. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "format/hf.h"
#include "format/sha256.h"
#include "nomnom/nomnom.h"

#include "check.h"

static const char CONFIG[] =
    "{\"eos_token_id\":7,\"text_config\":{"
    "\"hidden_size\":32,\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
    "\"head_dim\":16,\"d_rel\":16,\"rel_extent\":8,\"sliding_window_size\":8,\"log_scaling_n_floor\":4,"
    "\"log_scaling_alpha\":0.1,\"rms_norm_eps\":1e-06,\"qk_l2_clip_threshold\":5,\"rel_l2_clip_threshold\":3.0,"
    "\"sconv_kernel_size\":4,\"n_layers_per_attn_res_block\":6,\"n_routed_experts\":2,\"num_experts_per_tok\":1,"
    "\"intermediate_size\":32,\"mlp_gate_softcap\":4,\"mlp_up_softcap\":25,\"route_scale\":8,\"vocab_size\":8,"
    "\"unpadded_vocab_size\":6,\"final_logit_softcapping\":30,"
    "\"loop_config\":{\"core_start\":0,\"core_end\":1,\"num_passes\":3,\"gate_rank\":4}}}";

typedef struct {
    const char *name, *dtype, *shape;
    uint64_t begin, end;
} st_spec_t;

static int write_text(const char *path, const char *text) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    const size_t n = strlen(text);
    int ok = fwrite(text, 1, n, fp) == n;
    ok &= fclose(fp) == 0;
    return ok ? 0 : -1;
}

static int write_st(const char *path, const st_spec_t *spec, int n, size_t data_len, uint64_t *hlen_out) {
    char *hdr = NULL;
    size_t hlen = 0;
    FILE *h = open_memstream(&hdr, &hlen);
    if (!h) return -1;
    fputc('{', h);
    for (int i = 0; i < n; i++)
        fprintf(h, "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%llu,%llu]}", i ? "," : "",
                spec[i].name, spec[i].dtype, spec[i].shape, (unsigned long long)spec[i].begin,
                (unsigned long long)spec[i].end);
    fputc('}', h);
    fclose(h);
    FILE *fp = fopen(path, "wb");
    int ok = fp != NULL;
    uint8_t pre[8];
    for (int i = 0; i < 8; i++) pre[i] = (uint8_t)((uint64_t)hlen >> (8 * i));
    ok = ok && fwrite(pre, 1, 8, fp) == 8 && fwrite(hdr, 1, hlen, fp) == hlen;
    for (size_t i = 0; ok && i < data_len; i++) ok = fputc((int)(i * 3 + 1) & 0xff, fp) != EOF;
    if (fp) ok &= fclose(fp) == 0;
    free(hdr);
    if (hlen_out) *hlen_out = hlen;
    return ok ? 0 : -1;
}

static int write_raw_st(const char *path, const char *header, uint64_t hlen, size_t data_len) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    const size_t n = strlen(header);
    if (!hlen) hlen = n;
    uint8_t pre[8];
    for (int i = 0; i < 8; i++) pre[i] = (uint8_t)(hlen >> (8 * i));
    int ok = fwrite(pre, 1, 8, fp) == 8 && fwrite(header, 1, n, fp) == n;
    for (size_t i = 0; ok && i < data_len; i++) ok = fputc((int)(i + 1), fp) != EOF;
    ok &= fclose(fp) == 0;
    return ok ? 0 : -1;
}

static void path(char *out, size_t n, const char *dir, const char *file) { snprintf(out, n, "%s/%s", dir, file); }

static int make_case(const char *root, const char *name, char *dir, size_t n) {
    snprintf(dir, n, "%s/%s", root, name);
    if (mkdir(dir, 0700) != 0) return -1;
    char p[1200];
    path(p, sizeof p, dir, "config.json");
    return write_text(p, CONFIG);
}

static void expect_bad(const char *dir, const char *expect, const char *what) {
    char err[512] = {0};
    hf_model_t *m = NULL;
    const int rc = hf_open(&m, dir, err, sizeof err);
    CHECK(rc != NN_OK && !m && strstr(err, expect), "%s (rc %d: %s)", what, rc, err);
    hf_close(m);
}

static int patch_header_name(const char *path, const char *from, const char *to) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return -1;
    }
    const long n = ftell(fp);
    if (n < 8 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }
    uint8_t *buf = malloc((size_t)n);
    const int okread = buf && fread(buf, 1, (size_t)n, fp) == (size_t)n;
    fclose(fp);
    if (!okread) {
        free(buf);
        return -1;
    }
    uint64_t hlen = 0;
    for (int i = 0; i < 8; i++) hlen |= (uint64_t)buf[i] << (8 * i);
    const size_t fn = strlen(from), limit = hlen <= (uint64_t)n - 8 ? 8 + (size_t)hlen : (size_t)n;
    size_t at = limit;
    for (size_t i = 8; i + fn <= limit; i++)
        if (memcmp(buf + i, from, fn) == 0) {
            at = i;
            break;
        }
    if (at == limit) {
        free(buf);
        return -1;
    }
    memcpy(buf + at, to, fn);
    fp = fopen(path, "wb");
    if (!fp) {
        free(buf);
        return -1;
    }
    int ok = fwrite(buf, 1, (size_t)n, fp) == (size_t)n;
    ok &= fclose(fp) == 0;
    free(buf);
    return ok ? 0 : -1;
}

static void test_single(const char *root) {
    char dir[1200], p[1200];
    CHECK(make_case(root, "single", dir, sizeof dir) == 0, "write the single-file case");
    path(p, sizeof p, dir, "model.safetensors");
    static const st_spec_t spec[] = {
        {"alpha", "BF16", "2,3", 0, 12},
        {"beta", "F32", "2", 12, 20},
    };
    uint64_t hlen = 0;
    CHECK(write_st(p, spec, 2, 20, &hlen) == 0, "write model.safetensors");
    char err[512];
    hf_model_t *m = NULL;
    CHECK(hf_open(&m, dir, err, sizeof err) == NN_OK, "single-file checkpoint opens");
    if (!m) {
        printf("  %s\n", err);
        return;
    }
    CHECK(m->n_shards == 1 && m->shards[0].map && m->shards[0].size == 8 + hlen + 20 &&
              m->total_bytes == m->shards[0].size,
          "one shard exposes its map, size and total bytes");
    CHECK(m->cfg.hidden_size == 32 && m->cfg.loop_core_end == 1 && m->cfg.eos_token_id == 7 &&
              m->cfg.rms_norm_eps == 1e-6,
          "config fields are parsed");
    const hf_tensor_t *a = hf_find(m, "alpha"), *b = hf_find(m, "beta");
    CHECK(m->n_tensors == 2 && a && b && hf_find(m, "missing") == NULL, "tensor list and lookup");
    const uint64_t data = 8 + hlen;
    CHECK(a && a->dtype == ST_BF16 && a->ndim == 2 && a->shape[0] == 2 && a->shape[1] == 3 && a->shard_index == 0 &&
              a->offset == data && a->nbytes == 12,
          "alpha metadata: dtype, shape, shard, offset and size");
    CHECK(b && b->dtype == ST_F32 && b->ndim == 1 && b->shape[0] == 2 && b->offset == data + 12,
          "beta metadata and offset");
    CHECK(a && a->data == m->shards[0].map + a->offset && a->data[0] == 1 && a->data[11] == 34,
          "tensor pointer addresses bytes inside the shard map");
    uint8_t identity[32];
    memcpy(identity, m->identity, 32);
    hf_close(m);

    m = NULL;
    CHECK(hf_open(&m, dir, err, sizeof err) == NN_OK && m && memcmp(identity, m->identity, 32) == 0,
          "identity is stable for unchanged bytes");
    hf_close(m);

    path(p, sizeof p, dir, "config.json");
    char *changed = malloc(sizeof CONFIG + 2);
    snprintf(changed, sizeof CONFIG + 2, "%s  ", CONFIG);
    CHECK(changed && write_text(p, changed) == 0, "change config.json bytes without changing its values");
    free(changed);
    m = NULL;
    CHECK(hf_open(&m, dir, err, sizeof err) == NN_OK && m && memcmp(identity, m->identity, 32) != 0,
          "identity changes when config.json changes");
    hf_close(m);
    CHECK(write_text(p, CONFIG) == 0, "restore config.json");

    path(p, sizeof p, dir, "model.safetensors");
    CHECK(patch_header_name(p, "alpha", "blpha") == 0, "change one header byte");
    m = NULL;
    CHECK(hf_open(&m, dir, err, sizeof err) == NN_OK && m && memcmp(identity, m->identity, 32) != 0 &&
              hf_find(m, "blpha") != NULL,
          "identity changes when a header byte changes");
    hf_close(m);
}

static void test_two_shards(const char *root) {
    char dir[1200], p[1200];
    CHECK(make_case(root, "two", dir, sizeof dir) == 0, "write the two-shard case");
    static const char shard1[] = "model-00001-of-00002.safetensors";
    static const char shard2[] = "model-00002-of-00002.safetensors";
    static const st_spec_t one[] = {
        {"alpha", "U8", "4", 0, 4},
        {"gamma", "F32", "1", 4, 8},
    };
    static const st_spec_t two[] = {
        {"beta", "BF16", "2,2", 0, 8},
    };
    uint64_t hlen1 = 0, hlen2 = 0;
    path(p, sizeof p, dir, shard1);
    const int ok1 = write_st(p, one, 2, 8, &hlen1) == 0;
    path(p, sizeof p, dir, shard2);
    const int ok2 = write_st(p, two, 1, 8, &hlen2) == 0;
    path(p, sizeof p, dir, "model.safetensors.index.json");
    const int ok3 = write_text(p, "{\"metadata\":{},\"weight_map\":{\"alpha\":\"model-00001-of-00002.safetensors\","
                                  "\"beta\":\"model-00002-of-00002.safetensors\","
                                  "\"gamma\":\"model-00001-of-00002.safetensors\"}}") == 0;
    CHECK(ok1 && ok2 && ok3, "write both shards and their index");
    char err[512];
    hf_model_t *m = NULL;
    CHECK(hf_open(&m, dir, err, sizeof err) == NN_OK, "two-shard indexed checkpoint opens");
    if (!m) {
        printf("  %s\n", err);
        return;
    }
    const hf_tensor_t *a = hf_find(m, "alpha"), *b = hf_find(m, "beta"), *g = hf_find(m, "gamma");
    CHECK(m->n_shards == 2 && m->n_tensors == 3 && a && b && g, "both shards indexed");
    CHECK(a && b && g && a->shard_index == 0 && g->shard_index == 0 && b->shard_index == 1,
          "weight_map shard order is retained");
    CHECK(b && b->offset == 8 + hlen2 && b->nbytes == 8 && b->shape[0] == 2 && b->shape[1] == 2,
          "tensor offset is absolute within its own shard");
    CHECK(m->total_bytes == (uint64_t)(8 + hlen1 + 8) + (uint64_t)(8 + hlen2 + 8), "total bytes covers every shard");
    CHECK(b && b->data == m->shards[1].map + b->offset, "a second-shard tensor points at the second map");
    nn_sha256_t h;
    nn_sha256_init(&h);
    nn_sha256_update(&h, CONFIG, strlen(CONFIG));
    nn_sha256_update(&h, m->shards[0].map, 8 + hlen1);
    nn_sha256_update(&h, m->shards[1].map, 8 + hlen2);
    uint8_t want[32];
    nn_sha256_final(&h, want);
    CHECK(memcmp(want, m->identity, 32) == 0,
          "identity is SHA-256 of config.json, then each shard's length prefix and header in index order");
    hf_close(m);
    path(p, sizeof p, dir, shard2);
    int patched = patch_header_name(p, "beta", "bet2") == 0;
    path(p, sizeof p, dir, "model.safetensors.index.json");
    patched &= write_text(p, "{\"metadata\":{},\"weight_map\":{\"alpha\":\"model-00001-of-00002.safetensors\","
                             "\"bet2\":\"model-00002-of-00002.safetensors\","
                             "\"gamma\":\"model-00001-of-00002.safetensors\"}}") == 0;
    m = NULL;
    CHECK(patched && hf_open(&m, dir, err, sizeof err) == NN_OK && m && memcmp(want, m->identity, 32) != 0,
          "identity changes when the second shard's header changes");
    hf_close(m);
}

static void expect_bad_config(const char *root, const char *name, const char *config, const char *expect) {
    char dir[1200], p[1200];
    snprintf(dir, sizeof dir, "%s/%s", root, name);
    CHECK(mkdir(dir, 0700) == 0, "make %s", name);
    path(p, sizeof p, dir, "config.json");
    CHECK(write_text(p, config) == 0, "write %s", name);
    nn_config_t cfg;
    char err[512] = "";
    CHECK(hf_config_load(&cfg, dir, err, sizeof err) != NN_OK && strstr(err, expect) &&
              !strstr(err, "config.json: config.json"),
          "%s is refused once: %s", name, err);
}

static void test_bad_config(const char *root) {
    char buf[sizeof CONFIG + 8];
    snprintf(buf, sizeof buf, "%s {}", CONFIG);
    expect_bad_config(root, "cfg-trailing", buf, "trailing bytes");
    expect_bad_config(root, "cfg-no-text", "{\"eos_token_id\":7}", "lacks hidden_size");
    expect_bad_config(root, "cfg-two-text", "{\"text_config\":{},\"text_config\":{}}", "text_config given twice");
    expect_bad_config(root, "cfg-two-loop", "{\"text_config\":{\"loop_config\":{},\"loop_config\":{}}}",
                      "loop_config given twice");
}

static void test_malformed(const char *root) {
    char dir[1200], p[1200];

    CHECK(make_case(root, "truncated", dir, sizeof dir) == 0, "write truncated-header case");
    path(p, sizeof p, dir, "model.safetensors");
    write_raw_st(p, "{\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", 0, 1);
    FILE *fp = fopen(p, "r+b");
    if (fp) {
        fseek(fp, 0, SEEK_SET);
        const uint8_t huge[8] = {200, 0, 0, 0, 0, 0, 0, 0};
        fwrite(huge, 1, 8, fp);
        fclose(fp);
    }
    expect_bad(dir, "header length", "truncated header rejected");

    CHECK(make_case(root, "pastend", dir, sizeof dir) == 0, "write data-past-end case");
    path(p, sizeof p, dir, "model.safetensors");
    write_raw_st(p, "{\"a\":{\"dtype\":\"U8\",\"shape\":[8],\"data_offsets\":[0,8]}}", 0, 4);
    expect_bad(dir, "outside", "tensor data past the shard end rejected");

    CHECK(make_case(root, "overlap", dir, sizeof dir) == 0, "write overlapping-offsets case");
    path(p, sizeof p, dir, "model.safetensors");
    static const st_spec_t overlap[] = {
        {"a", "U8", "4", 0, 4},
        {"b", "U8", "4", 2, 6},
    };
    write_st(p, overlap, 2, 6, NULL);
    expect_bad(dir, "overlap", "overlapping tensors rejected");

    CHECK(make_case(root, "badindex", dir, sizeof dir) == 0, "write bad-index case");
    path(p, sizeof p, dir, "model.safetensors.index.json");
    write_text(p, "{\"weight_map\":");
    expect_bad(dir, "model.safetensors.index.json", "malformed index rejected");

    CHECK(make_case(root, "missingshard", dir, sizeof dir) == 0, "write missing-shard case");
    path(p, sizeof p, dir, "model.safetensors.index.json");
    write_text(p, "{\"weight_map\":{\"a\":\"missing.safetensors\"}}");
    expect_bad(dir, "missing.safetensors", "index naming a missing shard rejected");

    CHECK(make_case(root, "traversal", dir, sizeof dir) == 0, "write traversal case");
    path(p, sizeof p, dir, "model.safetensors.index.json");
    write_text(p, "{\"weight_map\":{\"a\":\"../x.safetensors\"}}");
    expect_bad(dir, "plain file name", "shard path traversal rejected");

    CHECK(make_case(root, "dupindex", dir, sizeof dir) == 0, "write duplicate-index-entry case");
    path(p, sizeof p, dir, "model.safetensors.index.json");
    write_text(p, "{\"weight_map\":{\"a\":\"model.safetensors\",\"a\":\"model.safetensors\"}}");
    expect_bad(dir, "names a twice", "duplicate tensor keys in the index rejected");

    CHECK(make_case(root, "absent", dir, sizeof dir) == 0, "write absent-tensor case");
    path(p, sizeof p, dir, "model.safetensors");
    static const st_spec_t one[] = {{"a", "U8", "1", 0, 1}};
    write_st(p, one, 1, 1, NULL);
    path(p, sizeof p, dir, "model.safetensors.index.json");
    write_text(p, "{\"weight_map\":{\"ghost\":\"model.safetensors\"}}");
    expect_bad(dir, "absent", "index naming a tensor absent from its shard rejected");

    CHECK(make_case(root, "shardcap", dir, sizeof dir) == 0, "write shard-cap case");
    path(p, sizeof p, dir, "model.safetensors.index.json");
    fp = fopen(p, "w");
    if (fp) {
        fputs("{\"weight_map\":{", fp);
        for (int i = 0; i < HF_MAX_SHARDS + 1; i++) fprintf(fp, "%s\"t%d\":\"s%02d.safetensors\"", i ? "," : "", i, i);
        fputs("}}", fp);
        fclose(fp);
    }
    expect_bad(dir, "more than 64 shards", "more than the shard cap rejected");

    CHECK(make_case(root, "duplicate", dir, sizeof dir) == 0, "write duplicate-tensor case");
    static const char s1[] = "one.safetensors", s2[] = "two.safetensors";
    path(p, sizeof p, dir, s1);
    write_st(p, one, 1, 1, NULL);
    path(p, sizeof p, dir, s2);
    static const st_spec_t two_entries[] = {
        {"a", "U8", "1", 0, 1},
        {"b", "U8", "1", 1, 2},
    };
    write_st(p, two_entries, 2, 2, NULL);
    path(p, sizeof p, dir, "model.safetensors.index.json");
    write_text(p, "{\"weight_map\":{\"a\":\"one.safetensors\",\"b\":\"two.safetensors\"}}");
    expect_bad(dir, "duplicate tensor name", "duplicate tensor names across shards rejected");
}

static void test_tiny(const char *root) {
    if (access(".venv/bin/python", X_OK) != 0 || access("tools/ref/make_tiny.py", R_OK) != 0) {
        printf("SKIP tiny checkpoint fixture: needs .venv/bin/python and tools/ref/make_tiny.py\n");
        return;
    }
    char dir[1200], cmd[1600];
    snprintf(dir, sizeof dir, "%s/tiny", root);
    snprintf(cmd, sizeof cmd, ".venv/bin/python tools/ref/make_tiny.py --out '%s' --no-check >/dev/null", dir);
    CHECK(system(cmd) == 0, "make_tiny.py writes a checkpoint");
    char err[512];
    hf_model_t *m = NULL;
    CHECK(hf_open(&m, dir, err, sizeof err) == NN_OK, "make_tiny checkpoint opens");
    if (!m) {
        printf("  %s\n", err);
        return;
    }
    const hf_tensor_t *e = hf_find(m, "model.llm.embed.weight");
    CHECK(m->cfg.hidden_size == 256 && m->cfg.num_hidden_layers == 24 && m->cfg.loop_core_start == 6 &&
              m->cfg.loop_core_end == 18,
          "tiny config values");
    CHECK(e && e->dtype == ST_BF16 && e->ndim == 2 && e->shape[0] == 512 && e->shape[1] == 256 &&
              e->nbytes == 512 * 256 * 2 && e->shard_index == 0,
          "tiny embed tensor metadata");
    CHECK(e && e->data == m->shards[0].map + e->offset, "tiny tensor points into the shard map");
    CHECK(m->n_shards == 1 && m->total_bytes == m->shards[0].size, "tiny single-shard totals");
    hf_close(m);
}

int main(void) {
    char root[1024];
    const char *tmp = getenv("TMPDIR");
    snprintf(root, sizeof root, "%s/t_hf.XXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(root)) return 1;

    test_single(root);
    test_two_shards(root);
    test_malformed(root);
    test_bad_config(root);
    test_tiny(root);

    char cmd[1200];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", root);
    system(cmd);
    printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
