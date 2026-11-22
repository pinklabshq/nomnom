/* t_nnq - fixture gates for the .nnq v2 reader.
 *
 * Fixture-kills-a-bug doctrine: every case kills one named plausible bug.
 * Builds small synthetic artifacts in a private temp dir and drives nnq_open into each
 * refusal path, then a good artifact through open/find/payload/verify.
 */
#include "format/nnq.h"
#include "format/sha256.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (cond) printf("ok   - %s\n", msg); \
    else { printf("FAIL - %s\n", msg); g_fail++; } \
} while (0)

/* ---- synthetic artifact builder ---------------------------------------
 * Layout: NNQ2 | u64 header_len | header | pad to 16 KiB | payload region.
 * Two tensors: "blk.0.w" Q4A_G64 [64][128], "blk.0.n" F32 [1][128].
 * Tokenizer blob: 64 bytes of pseudo-data at the next boundary.
 */

static const char *GOOD_HEADER =
"{\"format\":{\"version\":2,\"packer\":\"test\"},"
"\"model\":{\"family\":\"qwen2\",\"hidden\":1536,\"layers\":28,\"ffn\":8960,"
"\"heads\":12,\"kv_heads\":2,\"head_dim\":128,\"vocab\":151936,\"eps\":1e-6,"
"\"rope_theta\":1000000.0,\"rope_mode\":\"neox\",\"max_ctx\":32768,\"act\":\"silu\","
"\"tie_embeddings\":true},"
"\"tensors\":["
"{\"name\":\"blk.0.w\",\"role\":\"qkv\",\"class\":\"Q4A_G64\",\"shape\":[64,128],"
" \"offset\":16384,\"q_rows\":1024,\"kv_rows\":512,"
" \"sha256\":\"%s\",\"nbytes\":%llu,\"receipt\":{\"mean_rel\":0.0,\"worst_rel\":0.0,\"worst_row\":0}},"
"{\"name\":\"blk.0.n\",\"role\":\"norm\",\"class\":\"F32\",\"shape\":[1,128],"
" \"offset\":32768,\"sha256\":\"%s\",\"nbytes\":512,"
" \"receipt\":{\"mean_rel\":0.0,\"worst_rel\":0.0,\"worst_row\":0}}],"
"\"tokenizer\":{\"offset\":49152,\"nbytes\":16384,\"kind\":\"bpe_byte\","
" \"pre_tokenizer\":\"QWEN2\",\"chat_template\":\"chatml\",\"bos_id\":0,"
" \"eos_ids\":[151645]},"
"\"provenance\":{\"source_files\":[\"test\"],\"source_dtypes\":[\"bf16\"],\"created_utc\":\"2026-09-05T00:00:00Z\"}}";

#define PAY_A_OFF 16384ull
#define PAY_A_BYTES (64ull * 16ull * 4ull + 64ull * 2ull * 4ull)  /* A: 64*128/8 words + B: 64*2 words */

static void sha_hex(const void *p, size_t n, char out[65]) {
    uint8_t d[32];
    nn_sha256(p, n, d);
    for (int i = 0; i < 32; i++) snprintf(out + 2*i, 3, "%02x", d[i]);
    out[64] = 0;
}

/* builds the artifact; returns bytes written; caller frees */
static uint8_t *build_artifact(size_t *out_len, const char *header_fmt) {
    size_t cap = 1 << 20;
    uint8_t *buf = calloc(1, cap);
    uint8_t *payA = buf + PAY_A_OFF;              /* Q4A [64][128] */
    uint8_t *payB = buf + 32768;                  /* F32 [1][128]  */
    uint8_t *tok  = buf + 49152;                  /* tokenizer blob */
    for (size_t i = 0; i < PAY_A_BYTES; i++) payA[i] = (uint8_t)(i * 7 + 1);
    for (int i = 0; i < 128; i++) ((float *)payB)[i] = (float)i / 8.0f;
    for (int i = 0; i < 16384; i++) tok[i] = (uint8_t)(i * 13);

    char hexA[65], hexB[65];
    sha_hex(payA, PAY_A_BYTES, hexA);
    sha_hex(payB, 512, hexB);

    char header[4096];
    snprintf(header, sizeof header, header_fmt, hexA,
             (unsigned long long)PAY_A_BYTES, hexB);
    size_t hlen = strlen(header);
    memcpy(buf + 4, &(uint64_t){ hlen }, 8);
    memcpy(buf + 12, header, hlen);
    buf[0] = 'N'; buf[1] = 'N'; buf[2] = 'Q'; buf[3] = '2';
    *out_len = 65536;
    return buf;
}

static char g_dir[1024];

static void tmp_path(char *path, size_t n, const char *name) {
    snprintf(path, n, "%s/%s.nnq", g_dir, name);
}

static int write_tmp(const char *name, const uint8_t *buf, size_t len) {
    char path[1100];
    tmp_path(path, sizeof path, name);
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    fwrite(buf, 1, len, fp);
    fclose(fp);
    return 0;
}

static int open_named(const char *name, nnq_file_t **out, char *err, size_t errsz) {
    char path[1100];
    tmp_path(path, sizeof path, name);
    return nnq_open(out, path, err, errsz);
}

static void remove_tmp(void) {
    static const char *names[] = { "good", "badmagic", "misalign", "trunc", "missing", "tamper" };
    char path[1100];
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++) {
        tmp_path(path, sizeof path, names[i]);
        unlink(path);
    }
    rmdir(g_dir);
}

int main(void) {
    char err[1024];
    nnq_file_t *f = NULL;
    const char *tmpdir = getenv("TMPDIR");
    snprintf(g_dir, sizeof g_dir, "%s/t_nnq.XXXXXX", tmpdir && *tmpdir ? tmpdir : "/tmp");
    if (!mkdtemp(g_dir)) { perror("mkdtemp"); return 1; }

    /* 1. good artifact opens and exposes payload, tokenizer, sha verify */
    {
        size_t len; uint8_t *buf = build_artifact(&len, GOOD_HEADER);
        write_tmp("good", buf, len); free(buf);
        CHECK(open_named("good", &f, err, sizeof err) == 0, "good artifact opens");
        if (f) {
            const nnq_tensor_t *t = nnq_find(f, "blk.0.w");
            CHECK(t != NULL && t->cls == NNQ_CLASS_Q4A_G64 && t->shape[0] == 64, "tensor table finds blk.0.w");
            CHECK(nnq_payload(f, t) == (const uint8_t *)f->map + 16384, "payload points into the mapping (no copy)");
            uint64_t tn = 0;
            const void *tp = nnq_tokenizer(f, &tn);
            CHECK(tp && tn == 16384 && ((const uint8_t *)tp)[100] == (uint8_t)(100 * 13), "tokenizer blob readable from mapping");
            CHECK(f->hidden == 1536 && f->heads == 12 && f->tie_embeddings == 1 && f->tok_n_eos == 1, "model + tokenizer flags parsed");
            err[0] = 0;
            CHECK(nnq_verify_sha256(f, err, sizeof err) == 0, "sha256 verify passes on untampered file");
            nnq_close(f); f = NULL;
        }
    }

    /* 2. bad magic: kills "forgot to check the magic" bug */
    {
        size_t len; uint8_t *buf = build_artifact(&len, GOOD_HEADER);
        buf[0] = 'X'; write_tmp("badmagic", buf, len); free(buf);
        CHECK(open_named("badmagic", &f, err, sizeof err) == -1 && strstr(err, "magic"), "bad magic refused naming the magic");
    }

    /* 3. misaligned offset: kills "align later" bug */
    {
        size_t len; uint8_t *buf = build_artifact(&len, GOOD_HEADER);
        /* rewrite header tensor 1 offset 16384 -> 16388 (payload-relative hack:
         * patch the JSON text directly) */
        char *h = strstr((char *)(buf + 12), "\"offset\":16384");
        if (h) memcpy(h, "\"offset\":16388", 15);
        write_tmp("misalign", buf, len); free(buf);
        CHECK(open_named("misalign", &f, err, sizeof err) == -1 &&
              strstr(err, "blk.0.w") && strstr(err, "16388"),
              "misaligned offset refused naming tensor and offset");
    }

    /* 4. truncated payload: kills "bounds checked after use" bug */
    {
        size_t len; uint8_t *buf = build_artifact(&len, GOOD_HEADER);
        write_tmp("trunc", buf, len);
        free(buf);
        /* truncate the file so tensor B's payload overruns */
        char path[1100]; tmp_path(path, sizeof path, "trunc");
        CHECK(truncate(path, 33000) == 0, "file truncated mid-payload");
        CHECK(open_named("trunc", &f, err, sizeof err) == -1 &&
              strstr(err, "blk.0.n") && strstr(err, "overruns"),
              "truncated payload refused naming tensor and overrun");
    }

    /* 5. missing keys listed all at once: kills "report one per attempt" bug */
    {
        /* header lacking model.hidden AND model.rope_theta */
        const char *hdr =
"{\"format\":{\"version\":2,\"packer\":\"test\"},"
"\"model\":{\"family\":\"qwen2\",\"layers\":28,\"ffn\":8960,"
"\"heads\":12,\"kv_heads\":2,\"head_dim\":128,\"vocab\":151936,\"eps\":1e-6,"
"\"rope_mode\":\"neox\",\"max_ctx\":32768,\"act\":\"silu\","
"\"tie_embeddings\":true},"
"\"tensors\":[],"
"\"tokenizer\":{\"offset\":49152,\"nbytes\":16384,\"kind\":\"bpe_byte\","
" \"pre_tokenizer\":\"QWEN2\",\"chat_template\":\"chatml\",\"bos_id\":0,\"eos_ids\":[0]},"
"\"provenance\":{\"source_files\":[],\"source_dtypes\":[],\"created_utc\":\"x\"}}";
        size_t len; uint8_t *buf = build_artifact(&len, GOOD_HEADER);
        memset(buf + 12, 0, len - 12);
        size_t hlen = strlen(hdr);
        memcpy(buf + 4, &(uint64_t){ hlen }, 8);
        memcpy(buf + 12, hdr, hlen);
        write_tmp("missing", buf, len); free(buf);
        CHECK(open_named("missing", &f, err, sizeof err) == -1 &&
              strstr(err, "model.hidden missing") && strstr(err, "model.rope_theta missing"),
              "missing keys reported all at once (hidden + rope_theta both named)");
    }

    /* 6. tamper detection: kills "hashes are decoration" bug */
    {
        size_t len; uint8_t *buf = build_artifact(&len, GOOD_HEADER);
        buf[16384] ^= 0xFF;
        write_tmp("tamper", buf, len); free(buf);
        CHECK(open_named("tamper", &f, err, sizeof err) == 0, "tampered file still opens (open never hashes)");
        if (f) {
            err[0] = 0;
            CHECK(nnq_verify_sha256(f, err, sizeof err) == -1 && strstr(err, "blk.0.w") && strstr(err, "mismatch"),
                  "flipped byte detected by verify naming the tensor");
            nnq_close(f); f = NULL;
        }
    }

    remove_tmp();
    printf(g_fail ? "FAILED %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
