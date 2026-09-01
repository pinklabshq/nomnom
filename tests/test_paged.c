/* tests/test_paged.c - PR41 PagedAttention block-table KV cache gates.
 *
 * Run: ./build/test_paged
 */
#include "pagedattn.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails = 0, checks = 0;
static void chk(const char *name, int ok)
{
    printf("  %-58s %s\n", name, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    checks++;
}

static float frand(uint32_t *st)
{
    *st = *st * 1664525u + 1013904223u;
    return ((float)((*st >> 8) & 0xFFFF) / 65535.0f) - 0.5f;
}

int main(void)
{
    int fail_rc;
    nn_paged_kv_t pv;
    /* invalid params refused */
    fail_rc = nn_paged_kv_init(&pv, 0, 16, 2, 4, 64, malloc, free);
    chk("zero block_len refused", fail_rc == -1);
    fail_rc = nn_paged_kv_init(&pv, 8, 0, 2, 4, 64, malloc, free);
    chk("zero head_dim refused", fail_rc == -1);

    const int BL = 8, HD = 16, KVH = 2, MAXSEQ = 4, MAXPG = 64;
    if (nn_paged_kv_init(&pv, BL, HD, KVH, MAXSEQ, MAXPG, malloc, free) != 0) {
        printf("test_paged: init failed\n");
        return 1;
    }
    chk("init ok", 1);

    const int N0 = 20, N1 = 5;   /* seq0 crosses 3 pages (8+8+4), seq1 1 page */
    float *k0 = malloc((size_t)N0 * KVH * HD * sizeof(float));
    float *v0 = malloc((size_t)N0 * KVH * HD * sizeof(float));
    float *k1 = malloc((size_t)N1 * KVH * HD * sizeof(float));
    float *v1 = malloc((size_t)N1 * KVH * HD * sizeof(float));
    uint32_t sd = 0x0D0D;
    int i;
    for (i = 0; i < N0 * KVH * HD; i++) { k0[i] = frand(&sd); v0[i] = frand(&sd); }
    for (i = 0; i < N1 * KVH * HD; i++) { k1[i] = frand(&sd); v1[i] = frand(&sd); }

    chk("append seq0 20 tokens", nn_paged_kv_append(&pv, 0, k0, v0, N0) == 0);
    chk("append seq1 5 tokens", nn_paged_kv_append(&pv, 1, k1, v1, N1) == 0);
    chk("seq_len[0]==20", pv.seq_len[0] == 20);
    chk("seq_len[1]==5", pv.seq_len[1] == 5);
    chk("bad seq id refused", nn_paged_kv_append(&pv, 99, k0, v0, 1) == -1);
    chk("n_tokens<=0 refused", nn_paged_kv_append(&pv, 0, k0, v0, 0) == -1);

    /* read back every token bit-exactly (memcpy storage) */
    int exact = 1;
    for (i = 0; i < N0; i++) {
        int bl = i / BL;
        float *kp = NULL, *vp = NULL;
        int used = nn_paged_kv_get_block(&pv, 0, bl, &kp, &vp);
        int slot = i % BL;
        int gg;
        if (used <= slot) { exact = 0; break; }
        for (gg = 0; gg < KVH * HD; gg++) {
            if (kp[(size_t)slot * KVH * HD + gg] != k0[(size_t)i * KVH * HD + gg]) exact = 0;
            if (vp[(size_t)slot * KVH * HD + gg] != v0[(size_t)i * KVH * HD + gg]) exact = 0;
        }
    }
    chk("seq0 k/v round-trip bit-exact across 3 pages", exact);

    exact = 1;
    for (i = 0; i < N1; i++) {
        int bl = i / BL;
        float *kp = NULL, *vp = NULL;
        int used = nn_paged_kv_get_block(&pv, 1, bl, &kp, &vp);
        int slot = i % BL, gg;
        if (used <= slot) { exact = 0; break; }
        for (gg = 0; gg < KVH * HD; gg++) {
            if (kp[(size_t)slot * KVH * HD + gg] != k1[(size_t)i * KVH * HD + gg]) exact = 0;
            if (vp[(size_t)slot * KVH * HD + gg] != v1[(size_t)i * KVH * HD + gg]) exact = 0;
        }
    }
    chk("seq1 k/v round-trip bit-exact", exact);

    /* used counts per block */
    {
        float *kp = NULL, *vp = NULL;
        chk("block0 used==8", nn_paged_kv_get_block(&pv, 0, 0, &kp, &vp) == 8);
        chk("block1 used==8", nn_paged_kv_get_block(&pv, 0, 1, &kp, &vp) == 8);
        chk("block2 used==4", nn_paged_kv_get_block(&pv, 0, 2, &kp, &vp) == 4);
        chk("block3 (none) refused", nn_paged_kv_get_block(&pv, 0, 3, &kp, &vp) == -1);
    }

    /* page exhaustion: 4-page cache can hold 32 tokens per seq */
    {
        nn_paged_kv_t small;
        chk("tiny init ok", nn_paged_kv_init(&small, BL, HD, KVH, 1, 4, malloc, free) == 0);
        /* 32 tokens = exactly 4 pages */
        float *kb = malloc((size_t)32 * KVH * HD * sizeof(float));
        float *vb = malloc((size_t)32 * KVH * HD * sizeof(float));
        for (i = 0; i < 32 * KVH * HD; i++) { kb[i] = frand(&sd); vb[i] = frand(&sd); }
        chk("append 32 (fills cache)", nn_paged_kv_append(&small, 0, kb, vb, 32) == 0);
        chk("append 33rd -> refused", nn_paged_kv_append(&small, 0, kb, vb, 1) == -1);
        chk("seq_len[0]==32 after full", small.seq_len[0] == 32);
        free(kb); free(vb);
        nn_paged_kv_free(&small, free);
    }

    nn_paged_kv_free(&pv, free);
    free(k0); free(v0); free(k1); free(v1);
    printf("test_paged: %d checks, %d FAILED\n", checks, fails);
    return fails ? 1 : 0;
}
