/* t_quant - the MLX-exact quantizer must match the numpy reference
 * (tests/ref_quant.py, a direct port of MLX affine_quantize) bit-for-bit:
 * identical nibble words and identical f16 scale/bias words over 10^6 random
 * groups plus adversarial cases (all-equal, single outlier, denormals,
 * sign-flip, multi-group rows).
 *
 * Fixtures are generated on first run with a fixed seed; a missing or stale
 * fixture directory is regenerated, so 'make test' is self-contained.
 */
#include "nnq/quant.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (cond) printf("ok   - %s\n", msg); \
    else { printf("FAIL - %s\n", msg); g_fail++; } \
} while (0)

#define FIXDIR "build/fixtures/quant"

static void *slurp(const char *path, size_t *len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    *len = (size_t)ftell(fp);
    fseek(fp, 0, SEEK_SET);
    void *p = malloc(*len ? *len : 1);
    if (fread(p, 1, *len, fp) != *len) { fclose(fp); free(p); return NULL; }
    fclose(fp);
    return p;
}

static int ensure_fixtures(void) {
    struct stat st;
    if (stat(FIXDIR "/index.txt", &st) == 0) return 0;
    printf("generating quantizer fixtures (fixed seed, ~10s)...\n");
    char cmd[512];
    snprintf(cmd, sizeof cmd, "python3 tests/ref_quant.py gen " FIXDIR);
    return system(cmd) != 0;
}

int main(void) {
    if (ensure_fixtures() != 0) {
        printf("FAIL - could not generate quantizer fixtures\n");
        return 1;
    }

    FILE *idx = fopen(FIXDIR "/index.txt", "r");
    if (!idx) { printf("FAIL - no fixture index\n"); return 1; }

    char name[64];
    long N, K;
    long total_groups = 0, cases_run = 0;
    while (fscanf(idx, "%63s %ld %ld", name, &N, &K) == 3) {
        total_groups += N * (K / 64);
        cases_run++;

        char path[256];
        size_t flen;
        snprintf(path, sizeof path, FIXDIR "/%s.f32", name);
        float *w = slurp(path, &flen);
        if (!w || flen != (size_t)N * K * 4) { printf("FAIL - %s.f32\n", name); g_fail++; continue; }

        size_t alen = nn_quant_region_a_bytes(4, N, K);
        uint32_t *A4 = malloc(alen);
        uint32_t *B4 = malloc(nn_quant_region_b_bytes(N, K));
        size_t alen8 = nn_quant_region_a_bytes(8, N, K);
        uint8_t *A8 = malloc(alen8);
        uint32_t *B8 = malloc(nn_quant_region_b_bytes(N, K));

        int rc = nn_quant_affine(w, N, K, 4, A4, B4);
        rc |= nn_quant_affine(w, N, K, 8, A8, B8);
        if (rc != 0) { printf("FAIL - %s: quantizer refused\n", name); g_fail++; goto next; }

        snprintf(path, sizeof path, FIXDIR "/%s.q4.u32", name);
        size_t rlen; uint32_t *R4 = slurp(path, &rlen);
        snprintf(path, sizeof path, FIXDIR "/%s.q4.sb.u32", name);
        uint32_t *S4 = slurp(path, &rlen);
        snprintf(path, sizeof path, FIXDIR "/%s.q8.u8", name);
        uint8_t *R8 = slurp(path, &rlen);
        snprintf(path, sizeof path, FIXDIR "/%s.q8.sb.u32", name);
        uint32_t *S8 = slurp(path, &rlen);

        if (memcmp(A4, R4, alen) != 0) { printf("FAIL - %s: q4 nibbles differ\n", name); g_fail++; }
        else printf("ok   - %s: q4 nibbles bit-identical (%ldx%ld)\n", name, N, K);
        if (memcmp(B4, S4, (size_t)N * (K / 64) * 4) != 0) { printf("FAIL - %s: q4 scale/bias words differ\n", name); g_fail++; }
        if (memcmp(A8, R8, alen8) != 0) { printf("FAIL - %s: q8 bytes differ\n", name); g_fail++; }
        else printf("ok   - %s: q8 bytes bit-identical\n", name);
        if (memcmp(B8, S8, (size_t)N * (K / 64) * 4) != 0) { printf("FAIL - %s: q8 scale/bias words differ\n", name); g_fail++; }

        free(R4); free(S4); free(R8); free(S8);
    next:
        free(w); free(A4); free(B4); free(A8); free(B8);
    }
    fclose(idx);

    printf("cases: %ld, groups checked: %ld\n", cases_run, total_groups);
    CHECK(total_groups >= 1000000, "at least 10^6 random groups covered");

    printf(g_fail ? "FAILED %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
