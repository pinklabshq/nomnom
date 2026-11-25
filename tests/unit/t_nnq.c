/* t_nnq - the v3 reader opens a hand-built file, exposes its tensors and expert
 * blocks, and refuses each malformed layout. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "format/nnq.h"
#include "format/sha256.h"
#include "nomnom/nomnom.h"

#include "check.h"

/* One layer, hidden 32, intermediate 32, two NVFP4 experts. Dense region at 16384:
 * embed [8, 32] bf16, factor [2, 2] f32, w.q [4, 32] nvfp4, w.m [2, 32] mxfp8.
 * Experts at 32768. */
#define FILE_LEN 65536u
#define DENSE_OFF 16384ull
#define DENSE_LEN 2176ull
#define QUANT_TENSORS                                                                                                  \
    ",{\"name\":\"w.q\",\"format\":\"nvfp4\",\"shape\":[4,32],\"parts\":{\"data\":[17152,64],\"scales\":[17408,8]},"   \
    "\"factor\":0.5},"                                                                                                 \
    "{\"name\":\"w.m\",\"format\":\"mxfp8\",\"shape\":[2,32],\"parts\":{\"data\":[17664,64],\"scales\":[17920,2]}},"   \
    "{\"name\":\"w.u\",\"format\":\"u2h\",\"shape\":[2,32],\"parts\":{\"data\":[18176,16],\"scales\":[18432,4]}}"
#define X_OFF 32768ull
#define X_STRIDE 16384ull

typedef struct {
    const char *magic;
    uint32_t version;
    uint64_t hlen; /* 0: actual length */
    uint64_t embed_off, dense_region_off, w2s_off, x_stride;
    const char *config_extra, *format, *factors_key, *experts_extra, *experts_tail, *tensors_extra, *quant, *tokenizer,
        *trailing;
    float factor0;
    int tamper, tamper_header, drop_config_key;
} spec_t;

static spec_t good_spec(void) {
    return (spec_t){.magic = "NNQ3",
                    .version = 3,
                    .embed_off = DENSE_OFF,
                    .dense_region_off = DENSE_OFF,
                    .w2s_off = 1792,
                    .x_stride = X_STRIDE,
                    .config_extra = "",
                    .format = "nvfp4",
                    .factors_key = ",\"factors\":\"layers.0.mlp.experts.factor\"",
                    .experts_extra = "",
                    .experts_tail = "",
                    .tensors_extra = QUANT_TENSORS,
                    .quant = ",\"quant\":\"native\"",
                    .tokenizer = "",
                    .trailing = "",
                    .factor0 = 0.5f};
}

static void hex(const uint8_t *p, size_t n, char out[65]) {
    uint8_t d[32];
    nn_sha256(p, n, d);
    for (int i = 0; i < 32; i++) snprintf(out + 2 * i, 3, "%02x", d[i]);
}

static char g_path[1100];

static void build(const spec_t *s) {
    uint8_t *buf = calloc(1, FILE_LEN);
    for (unsigned i = 0; i < 512; i++) buf[DENSE_OFF + i] = (uint8_t)(i * 7 + 1);
    for (unsigned i = 768; i < DENSE_LEN; i++) buf[DENSE_OFF + i] = (uint8_t)(i * 3);
    const float factor[4] = {s->factor0, 0.25f, 2.0f, 4.0f};
    memcpy(buf + DENSE_OFF + 512, factor, sizeof factor);
    for (unsigned i = 0; i < 2 * X_STRIDE; i++)
        if (i % X_STRIDE < 1856) buf[X_OFF + i] = (uint8_t)(i * 13 + 5);
    char hd[65], hx[65];
    hex(buf + DENSE_OFF, DENSE_LEN, hd);
    hex(buf + X_OFF, 2 * X_STRIDE, hx);
    char header[8192];
    const int n = snprintf(
        header, sizeof header,
        "{\"model\":\"inkling-2-mini\"%s%s,\"config\":{\"hidden_size\":32,%s\"num_attention_heads\":2,"
        "\"num_key_value_heads\":1,\"head_dim\":16,\"d_rel\":16,\"rel_extent\":8,\"sliding_window_size\":8,"
        "\"log_scaling_n_floor\":4,\"log_scaling_alpha\":0.1,\"rms_norm_eps\":1e-06,\"qk_l2_clip_threshold\":5,"
        "\"rel_l2_clip_threshold\":3.0,\"sconv_kernel_size\":4,\"n_layers_per_attn_res_block\":6,"
        "\"n_routed_experts\":2,\"num_experts_per_tok\":1,\"intermediate_size\":32,\"mlp_gate_softcap\":4,"
        "\"mlp_up_softcap\":25,\"route_scale\":8,\"vocab_size\":8,\"unpadded_vocab_size\":6,"
        "\"final_logit_softcapping\":30,\"eos_token_id\":7,\"loop_core_start\":0,\"loop_core_end\":1,"
        "\"loop_num_passes\":3,\"loop_gate_rank\":4%s},\n"
        "\"tensors\":[{\"name\":\"embed.weight\",\"format\":\"bf16\",\"shape\":[8,32],\"parts\":{\"data\":[%llu,512]}},"
        "{\"name\":\"layers.0.mlp.experts.factor\",\"format\":\"f32\",\"shape\":[2,2],"
        "\"parts\":{\"data\":[16896,16]}}%s],\n"
        "\"experts\":{\"layers\":[{\"layer\":0,\"format\":\"%s\",\"offset\":32768,\"stride\":%llu,"
        "\"w13_codes\":[0,1024],\"w13_scales\":[1024,128],\"w2_codes\":[1280,512],\"w2_scales\":[%llu,64]%s}%s]%s},\n"
        "\"sha256\":[{\"offset\":%llu,\"nbytes\":2176,\"hex\":\"%s\"},{\"offset\":32768,\"nbytes\":32768,\"hex\":\"%"
        "s\"}]}%s",
        s->quant, s->tokenizer, s->drop_config_key ? "" : "\"num_hidden_layers\":1,", s->config_extra,
        (unsigned long long)s->embed_off, s->tensors_extra, s->format, (unsigned long long)s->x_stride,
        (unsigned long long)s->w2s_off, s->factors_key, s->experts_extra, s->experts_tail,
        (unsigned long long)s->dense_region_off, hd, hx, s->trailing);
    memcpy(buf, s->magic, 4);
    for (int i = 0; i < 4; i++) buf[4 + i] = (uint8_t)(s->version >> (8 * i));
    const uint64_t hlen = s->hlen ? s->hlen : (uint64_t)n;
    for (int i = 0; i < 8; i++) buf[8 + i] = (uint8_t)(hlen >> (8 * i));
    memcpy(buf + NNQ_PREAMBLE, header, (size_t)n);
    if (hlen <= FILE_LEN - NNQ_PREAMBLE - NNQ_HEADER_SHA)
        nn_sha256(buf, NNQ_PREAMBLE + hlen, buf + NNQ_PREAMBLE + hlen);
    if (s->tamper) buf[X_OFF + X_STRIDE + 3] ^= 1;
    if (s->tamper_header) {
        char *eps = memmem(buf + NNQ_PREAMBLE, (size_t)n, "1e-06", 5);
        if (eps) *eps = '2';
    }
    FILE *fp = fopen(g_path, "wb");
    fwrite(buf, 1, FILE_LEN, fp);
    fclose(fp);
    free(buf);
}

/* NN_E_FORMAT with expect in the message, else prints what happened and fails. */
static int rejected(const spec_t *s, const char *expect) {
    char err[512] = {0};
    nnq_file_t *f = NULL;
    build(s);
    const int rc = nnq_open(&f, g_path, err, sizeof err);
    nnq_close(f);
    if (rc == NN_E_FORMAT && strstr(err, expect)) return 1;
    printf("  rc %d, err \"%s\", expected \"%s\"\n", rc, err, expect);
    return 0;
}

int main(void) {
    char dir[1024];
    const char *tmp = getenv("TMPDIR");
    snprintf(dir, sizeof dir, "%s/t_nnq.XXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) return 1;
    snprintf(g_path, sizeof g_path, "%s/x.nnq", dir);

    {
        const spec_t s = good_spec();
        build(&s);
        char err[512];
        nnq_file_t *f = NULL;
        CHECK(nnq_open(&f, g_path, err, sizeof err) == NN_OK, "valid file opens");
        if (!f) printf("  %s\n", err);
        if (f) {
            const nnq_tensor_t *t = nnq_find(f, "embed.weight");
            CHECK(t && t->format == NNQ_BF16 && t->ndim == 2 && t->shape[0] == 8 && t->shape[1] == 32 &&
                      t->data.nbytes == 512 && nnq_scales(f, t) == NULL,
                  "embed.weight found with format, shape and one data part");
            const nnq_tensor_t *q = nnq_find(f, "w.q"), *m = nnq_find(f, "w.m");
            CHECK(q && q->format == NNQ_NVFP4 && q->factor == 0.5f && q->data.nbytes == 64 &&
                      nnq_scales(f, q) == f->map + 17408 && q->scales.nbytes == 8,
                  "nvfp4 tensor: data, scales and factor");
            CHECK(m && m->format == NNQ_MXFP8 && m->data.nbytes == 64 && m->scales.nbytes == 2,
                  "mxfp8 tensor: data and scales");
            const nnq_tensor_t *u = nnq_find(f, "w.u");
            CHECK(u && u->format == NNQ_U2H && u->ndim == 2 && u->shape[0] == 2 && u->shape[1] == 32 &&
                      u->data.nbytes == 16 && u->scales.nbytes == 4 && nnq_scales(f, u) == f->map + 18432,
                  "u2h tensor: data and scales");
            CHECK(f->quant == NNQ_QUANT_NATIVE, "quant is native");
            CHECK(t && nnq_data(f, t) == f->map + DENSE_OFF && ((const uint8_t *)nnq_data(f, t))[3] == 22,
                  "tensor data points into the map");
            CHECK(nnq_find(f, "nope") == NULL, "unknown name not found");
            CHECK(f->cfg.hidden_size == 32 && f->cfg.num_hidden_layers == 1 && f->cfg.rms_norm_eps == 1e-6 &&
                      f->cfg.qk_l2_clip_threshold == 5.0 && f->cfg.loop_gate_rank == 4,
                  "config fields parsed, integers accepted for float keys");
            const nnq_experts_t *x = nnq_experts(f, 0);
            CHECK(x && x->format == NNQ_NVFP4 && x->stride == X_STRIDE && x->w2_scales.off == 1792 && x->factors &&
                      ((const float *)nnq_data(f, x->factors))[2] == 2.0f,
                  "expert layer 0: nvfp4 layout and factors");
            CHECK(nnq_experts(f, 1) == NULL && nnq_expert_block(f, x, 2) == NULL, "accessors bound layer and expert");
            CHECK(nnq_expert_block(f, x, 1) == f->map + X_OFF + X_STRIDE, "expert block 1 at offset + stride");
            CHECK(f->tok_nbytes == 0, "no tokenizer");
            CHECK(nnq_verify_sha256(f, 2, err, sizeof err) == NN_OK, "sha256 verify passes");
            nnq_close(f);
        }
    }

    spec_t s;
#define REJECT(field_assign, expect, what)                                                                             \
    do {                                                                                                               \
        s = good_spec();                                                                                               \
        field_assign;                                                                                                  \
        CHECK(rejected(&s, expect), what);                                                                             \
    } while (0)
#define LAYER0_AGAIN                                                                                                   \
    ",{\"layer\":0,\"format\":\"nvfp4\",\"offset\":32768,\"stride\":16384,\"w13_codes\":[0,1024],"                     \
    "\"w13_scales\":[1024,128],\"w2_codes\":[1280,512],\"w2_scales\":[1792,64]}"
    REJECT(s.magic = "NNQ2", "bad magic", "bad magic");
    REJECT(s.version = 2, "version 2", "bad version");
    REJECT(s.hlen = 1ull << 40, "header length", "huge header_len");
    REJECT(s.hlen = UINT64_MAX - 8, "header length", "header_len that wraps past the preamble");
    REJECT(s.hlen = FILE_LEN, "header length", "header_len past the end of the file");
    REJECT(s.hlen = FILE_LEN - NNQ_PREAMBLE - NNQ_HEADER_SHA + 1, "header length",
           "header_len leaving no room for the header sha256");
    REJECT(s.trailing = "x", "trailing bytes", "trailing bytes after the header object");
    REJECT(s.embed_off = (1ull << 63) - 256, "outside every hashed region", "tensor offset near INT64_MAX");
    REJECT(s.embed_off = DENSE_OFF + 1792, "outside every hashed region", "tensor running past its region");
    REJECT(s.embed_off = DENSE_OFF + 16, "not 256-byte aligned", "tensor not 256-byte aligned");
    REJECT((s.dense_region_off = s.embed_off = DENSE_OFF + 256), "region [16640,", "misaligned region");
    REJECT((s.dense_region_off = s.embed_off = 0), "region [0,", "region overlapping the header");
    REJECT(s.w2s_off = X_STRIDE, "part 3", "expert sub-part outside the stride");
    REJECT(s.w2s_off = 1536, "part 3", "expert sub-parts overlapping");
    REJECT(s.x_stride = 8192, "misaligned or outside", "stride not a 16 KiB multiple");
    REJECT(s.x_stride = 1ull << 62, "misaligned or outside", "expert span past the file");
    REJECT(s.x_stride = 1ull << 63, "malformed \"stride\"", "stride beyond INT64_MAX");
    REJECT(s.format = "mxfp8", "part 0", "mxfp8 sizes do not match nvfp4 spans");
    REJECT(s.format = "q4", "unknown format \"q4\"", "unknown expert format");
    REJECT(s.factors_key = "", "is not an F32 [2, 2] tensor", "nvfp4 layer without factors");
    REJECT(s.factors_key = ",\"factors\":\"embed.weight\"", "is not an F32 [2, 2] tensor",
           "factors naming a non-[2, E] tensor");
    REJECT(s.factor0 = 0, "factor 0 in", "expert factor of 0");
    REJECT(s.factor0 = -1, "factor 0 in", "negative expert factor");
    REJECT(s.drop_config_key = 1, "config is missing num_hidden_layers", "missing config key");
    REJECT(s.config_extra = ",\"hidden_size\":32", "config: duplicate key \"hidden_size\"", "duplicate config key");
    REJECT(s.quant = ",\"quant\":\"native\",\"quant\":\"native\"", "duplicate key \"quant\"",
           "duplicate top-level key");
    REJECT(s.experts_extra = LAYER0_AGAIN, "2 expert layers for 1 layers", "more expert layers than layers");
    REJECT((s.drop_config_key = 1, s.config_extra = ",\"num_hidden_layers\":2", s.experts_extra = LAYER0_AGAIN),
           "expert layer 0 out of range or repeated", "repeated expert layer");
    REJECT(s.experts_tail = ",\"layers\":[]", "duplicate key \"experts.layers\"", "repeated experts.layers");
    REJECT(s.quant = "", "header needs", "missing quant");
    REJECT(s.quant = ",\"quant\":\"q3\"", "quant is not", "unknown quant");
    REJECT(s.tensors_extra = ",{\"name\":\"embed.weight\",\"format\":\"bf16\",\"shape\":[8,32],"
                             "\"parts\":{\"data\":[16384,512]}}" QUANT_TENSORS,
           "duplicate tensor embed.weight", "duplicate tensor name");
    REJECT(s.tensors_extra = ",{\"name\":\"w\\u0000x\",\"format\":\"bf16\",\"shape\":[32],"
                             "\"parts\":{\"data\":[17152,64]}}",
           "tensor name malformed", "NUL inside a tensor name");
    REJECT(s.tensors_extra = ",{\"name\":\"w.q\",\"format\":\"nvfp4\",\"shape\":[4,32],"
                             "\"parts\":{\"data\":[17152,64],\"scales\":[17408,8]}}",
           "takes a scales part and a factor", "nvfp4 tensor without a factor");
    REJECT(s.tensors_extra = ",{\"name\":\"w.q\",\"format\":\"nvfp4\",\"shape\":[4,32],"
                             "\"parts\":{\"data\":[17152,64],\"scales\":[17408,8]},\"factor\":0}",
           "not positive", "nvfp4 tensor with a zero factor");
    REJECT(s.tensors_extra = ",{\"name\":\"w.m\",\"format\":\"mxfp8\",\"shape\":[2,32],"
                             "\"parts\":{\"data\":[17664,64],\"scales\":[17920,2]},\"factor\":1}",
           "no factor", "mxfp8 tensor with a factor");
    REJECT(s.tensors_extra = ",{\"name\":\"w.b\",\"format\":\"bf16\",\"shape\":[32],"
                             "\"parts\":{\"data\":[17152,64],\"scales\":[17408,8]}}",
           "no scales part", "bf16 tensor with a scales part");
    REJECT(s.tensors_extra = ",{\"name\":\"w.q\",\"format\":\"nvfp4\",\"shape\":[4,32],"
                             "\"parts\":{\"data\":[17152,64],\"scales\":[17408,16]},\"factor\":1}",
           "part sizes do not match", "nvfp4 scales size mismatch");
    REJECT(s.tensors_extra = ",{\"name\":\"w.q\",\"format\":\"nvfp4\",\"shape\":[4,24],"
                             "\"parts\":{\"data\":[17152,48],\"scales\":[17408,6]},\"factor\":1}",
           "part sizes do not match", "nvfp4 K not a multiple of 16");
    REJECT(s.tensors_extra = ",{\"name\":\"w.u\",\"format\":\"u2h\",\"shape\":[2,24],"
                             "\"parts\":{\"data\":[18176,12],\"scales\":[18432,3]}}",
           "u2h shape must be 2-D with K % 32 == 0", "u2h K not a multiple of 32");
    REJECT(s.tensors_extra = ",{\"name\":\"w.u\",\"format\":\"u2h\",\"shape\":[2,32],"
                             "\"parts\":{\"data\":[18176,16]}}",
           "takes a scales part", "u2h missing scales");
    REJECT(s.tensors_extra = ",{\"name\":\"w.u\",\"format\":\"u2h\",\"shape\":[2,32],"
                             "\"parts\":{\"data\":[18176,16],\"scales\":[18432,8]}}",
           "part sizes do not match", "u2h wrong scales size");
    REJECT(s.tensors_extra = ",{\"name\":\"w.u\",\"format\":\"u2h\",\"shape\":[2,32],"
                             "\"parts\":{\"data\":[18176,15],\"scales\":[18432,4]}}",
           "part sizes do not match", "u2h wrong data size");
    REJECT(s.tensors_extra = ",{\"name\":\"w.q\",\"format\":\"nvfp4\",\"shape\":[4,32],"
                             "\"parts\":{\"data\":[17152,64],\"scales\":[17400,8]},\"factor\":1}",
           "part 1 is not 256-byte aligned", "misaligned scales part");
    REJECT(s.tensors_extra = ",{\"name\":\"w.z\",\"format\":\"mxfp8\",\"shape\":[0,32],"
                             "\"parts\":{\"data\":[17152,0],\"scales\":[17408,0]}}",
           "zero dimension", "tensor with a zero dimension");
    REJECT(s.tensors_extra = ",{\"name\":\"w.q\",\"format\":\"q4\",\"shape\":[4,32],\"parts\":{\"data\":[17152,64]}}",
           "tensor format", "unknown tensor format");
    REJECT((s.drop_config_key = 1, s.config_extra = ",\"num_hidden_layers\":0"), "num_hidden_layers = 0",
           "config value out of range");
    REJECT(s.tokenizer = ",\"tokenizer\":{\"offset\":16640,\"nbytes\":16}", "tokenizer", "misaligned tokenizer");
    REJECT(s.tokenizer = ",\"tokenizer\":{\"offset\":16384,\"nbytes\":0}", "tokenizer", "empty tokenizer");
    REJECT(s.tokenizer = ",\"tokenizer\":{\"offset\":65536,\"nbytes\":16}", "tokenizer",
           "tokenizer outside every hashed region");

    {
        s = good_spec();
        s.tokenizer = ",\"tokenizer\":{\"offset\":16384,\"nbytes\":16}";
        build(&s);
        char err[512] = {0};
        nnq_file_t *f = NULL;
        CHECK(nnq_open(&f, g_path, err, sizeof err) == NN_OK && f->tok_offset == DENSE_OFF && f->tok_nbytes == 16,
              "tokenizer inside a hashed region opens");
        nnq_close(f);
    }

    for (int k = 0; k < 2; k++) {
        s = good_spec();
        s.tamper = !k;
        s.tamper_header = k;
        build(&s);
        char err[512] = {0};
        nnq_file_t *f = NULL;
        CHECK(nnq_open(&f, g_path, err, sizeof err) == NN_OK,
              k ? "file with an edited header still opens" : "tampered file still opens");
        if (f) {
            const int rc = nnq_verify_sha256(f, 0, err, sizeof err);
            CHECK(rc == NN_E_FORMAT && strstr(err, k ? "header sha256 mismatch" : "region [32768,") &&
                      !strstr(err, k ? "region" : "header"),
                  k ? "verify names the edited header" : "verify names the tampered region");
            if (k) CHECK(f->cfg.rms_norm_eps == 2e-6, "the edit reached the parsed config");
            nnq_close(f);
        }
    }

    {
        char err[256];
        nnq_file_t *f = NULL;
        FILE *fp = fopen(g_path, "wb");
        fwrite("NNQ3\3\0\0", 1, 7, fp);
        fclose(fp);
        CHECK(nnq_open(&f, g_path, err, sizeof err) == NN_E_FORMAT, "file shorter than the preamble");
    }

    /* Header lengths 0, 7, 14, ... short of the real one must be refused without reading past that length. */
    {
        s = good_spec();
        build(&s);
        FILE *fp = fopen(g_path, "rb");
        uint8_t *buf = malloc(FILE_LEN);
        fread(buf, 1, FILE_LEN, fp);
        fclose(fp);
        uint64_t hlen = 0;
        for (int i = 0; i < 8; i++) hlen |= (uint64_t)buf[8 + i] << (8 * i);
        int all = 1;
        for (uint64_t k = 0; k < hlen; k += 7) {
            for (int i = 0; i < 8; i++) buf[8 + i] = (uint8_t)(k >> (8 * i));
            fp = fopen(g_path, "wb");
            fwrite(buf, 1, FILE_LEN, fp);
            fclose(fp);
            char err[256];
            nnq_file_t *f = NULL;
            all &= nnq_open(&f, g_path, err, sizeof err) == NN_E_FORMAT;
            nnq_close(f);
        }
        free(buf);
        CHECK(all, "header lengths 0, 7, 14, ... below the real one are refused");
    }

    unlink(g_path);
    rmdir(dir);
    printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
