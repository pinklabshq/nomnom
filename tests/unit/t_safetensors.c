/* t_safetensors - the reader accepts a well-formed file and refuses each malformed
 * shape with NN_E_FORMAT, never reading outside the map. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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

static char g_path[1100];

#define DATA_LEN 37

static const char *GOOD = "{\"__metadata__\":{\"format\":\"pt\"},"
                          "\"a\":{\"dtype\":\"BF16\",\"shape\":[2,3],\"data_offsets\":[0,12]},"
                          "\"b\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[12,28]},"
                          "\"c\":{\"dtype\":\"U8\",\"shape\":[5],\"data_offsets\":[28,33]},"
                          "\"d\":{\"dtype\":\"F8_E4M3\",\"shape\":[2,2],\"data_offsets\":[33,37]}}    ";

/* Writes u64 hlen | header | data_len pattern bytes; hlen defaults to strlen(header). */
static void write_file(const char *header, uint64_t hlen, size_t data_len) {
    FILE *fp = fopen(g_path, "wb");
    const size_t n = strlen(header);
    if (!hlen) hlen = n;
    uint8_t pre[8];
    for (int i = 0; i < 8; i++) pre[i] = (uint8_t)(hlen >> (8 * i));
    fwrite(pre, 1, 8, fp);
    fwrite(header, 1, n, fp);
    for (size_t i = 0; i < data_len; i++) fputc((int)(i * 3 + 1) & 0xff, fp);
    fclose(fp);
}

static int open_rc(void) {
    char err[512] = {0};
    st_file_t *f = NULL;
    const int rc = st_open(&f, g_path, err, sizeof err);
    if (rc != NN_OK && !err[0]) return 99;
    st_close(f);
    return rc;
}

static void rejects(const char *header, uint64_t hlen, size_t data_len, const char *what) {
    write_file(header, hlen, data_len);
    CHECK(open_rc() == NN_E_FORMAT, what);
}

int main(void) {
    char dir[1024];
    const char *tmp = getenv("TMPDIR");
    snprintf(dir, sizeof dir, "%s/t_safetensors.XXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) return 1;
    snprintf(g_path, sizeof g_path, "%s/x.safetensors", dir);

    {
        write_file(GOOD, 0, DATA_LEN);
        char err[512];
        st_file_t *f = NULL;
        CHECK(st_open(&f, g_path, err, sizeof err) == NN_OK, "well-formed file opens");
        if (f) {
            const uint64_t data = 8 + strlen(GOOD);
            const st_tensor_t *b = st_find(f, "b"), *d = st_find(f, "d");
            CHECK(f->n_tensors == 4, "__metadata__ is skipped, four tensors listed");
            CHECK(b && b->dtype == ST_F32 && b->ndim == 1 && b->shape[0] == 4 && b->offset == data + 12 &&
                      b->nbytes == 16,
                  "b: dtype, shape, absolute offset and nbytes");
            CHECK(d && d->dtype == ST_F8_E4M3 && d->ndim == 2 && d->nbytes == 4, "d: F8_E4M3 is one byte per element");
            CHECK(b && ((const uint8_t *)st_data(f, b))[0] == (uint8_t)(12 * 3 + 1), "st_data points at b's bytes");
            CHECK(st_find(f, "zz") == NULL && st_find(f, "a") != NULL, "lookup by name");
            st_close(f);
        }
    }

    {
        FILE *fp = fopen(g_path, "wb");
        fwrite("\x10\0\0", 1, 3, fp);
        fclose(fp);
        CHECK(open_rc() == NN_E_FORMAT, "truncated preamble");
        fclose(fopen(g_path, "wb"));
        CHECK(open_rc() == NN_E_FORMAT, "empty file");
    }
    rejects(GOOD, strlen(GOOD) + DATA_LEN + 1, DATA_LEN, "header_len past the end of the file");
    rejects(GOOD, 1ull << 62, DATA_LEN, "huge header_len");
    rejects(GOOD, 0, DATA_LEN - 1, "data shorter than the last tensor's end");
    rejects("{\"a\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[4,0]}}", 0, 8, "reversed data_offsets");
    rejects("{\"a\":{\"dtype\":\"U8\",\"shape\":[1000],\"data_offsets\":[0,1000]}}", 0, 8, "end beyond the data");
    rejects("{\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[18446744073709551615,0]}}", 0, 8,
            "offset beyond int64");
    rejects("{\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[-1,0]}}", 0, 8, "negative offset");
    rejects("{\"a\":{\"dtype\":\"BF16\",\"shape\":[2,3],\"data_offsets\":[0,10]}}", 0, 16,
            "nbytes mismatch with shape");
    rejects("{\"a\":{\"dtype\":\"U8\",\"shape\":[4294967296,4294967296],\"data_offsets\":[0,0]}}", 0, 8,
            "shape product overflows");
    rejects("{\"a\":{\"dtype\":\"U8\",\"shape\":[1,1,1,1,1],\"data_offsets\":[0,1]}}", 0, 8, "more than 4 dims");
    rejects("{\"a\":{\"dtype\":\"Q4\",\"shape\":[1],\"data_offsets\":[0,1]}}", 0, 8, "unknown dtype");
    rejects("{\"a\":{\"shape\":[1],\"data_offsets\":[0,1]}}", 0, 8, "missing dtype");
    rejects("{\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]},"
            "\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[1,2]}}",
            0, 8, "duplicate name");
    rejects("{\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1],\"data_offsets\":[1,2]}}", 0, 8,
            "duplicate key inside a tensor entry");
    rejects("{\"a\":{\"dtype\":\"U8\",\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}", 0, 8,
            "duplicate dtype inside a tensor entry");
    rejects("[1,2,3]", 0, 8, "non-object JSON");
    rejects("{\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}", 0, 8, "unterminated JSON");
    rejects("{\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}} x", 0, 8, "trailing garbage");

    /* Every proper prefix of the header object must be refused without reading past it. */
    const size_t obj_end = (size_t)(strrchr(GOOD, '}') - GOOD) + 1;
    int prefix_ok = 1;
    for (size_t k = 0; k < obj_end; k++) {
        char buf[1024];
        memcpy(buf, GOOD, k);
        buf[k] = 0;
        write_file(k ? buf : " ", k ? 0 : 1, DATA_LEN);
        prefix_ok &= open_rc() == NN_E_FORMAT;
    }
    CHECK(prefix_ok, "every truncated header is refused");

    /* Single-byte structural mutations either parse or fail cleanly (ASan/UBSan catch the rest). */
    static const char subst[] = "\"{}[],:0\\-9e";
    int clean = 1;
    for (size_t k = 0; k < strlen(GOOD); k++)
        for (size_t j = 0; j < sizeof subst - 1; j++) {
            char buf[1024];
            snprintf(buf, sizeof buf, "%s", GOOD);
            buf[k] = subst[j];
            write_file(buf, 0, DATA_LEN);
            const int rc = open_rc();
            clean &= rc == NN_OK || rc == NN_E_FORMAT;
        }
    CHECK(clean, "mutated headers parse or fail with a message");

    unlink(g_path);
    rmdir(dir);
    printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
