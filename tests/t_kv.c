/* t_kv - KV slab layout, trim and slot isolation (kv-cache spec). */
#include "model/kv.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (cond) printf("ok   - %s\n", msg); \
    else { printf("FAIL - %s\n", msg); g_fail++; } \
} while (0)

int main(void) {
    nn_kv_t kv;
    const int64_t layers = 28, slots = 2, kvh = 2, ctx = 4096, D = 128;
    CHECK(nn_kv_init(&kv, layers, slots, kvh, ctx, D) == 0, "init");

    CHECK(kv.half_bytes == kvh * ctx * D * 2, "K slab bytes = kv_heads * ctx * head_dim * 2");
    CHECK(kv.total_bytes == layers * slots * 2 * kv.half_bytes, "total = layers * slots * (K + V)");
    printf("       reserved %.1f MB for %lld layers x %lld slots at ctx %lld\n",
           kv.total_bytes / 1e6, (long long)layers, (long long)slots, (long long)ctx);

    /* the layout the kernels assume: (layer, slot) base + ((head*ctx) + pos)*D*2 */
    const int64_t want = nn_kv_k_off(&kv, 3, 0) + ((1 * ctx) + 1000) * D * 2;
    CHECK(nn_kv_k_ptr_off(&kv, 3, 0, 1, 1000) == want, "K pointer is base + ((head*ctx)+pos)*head_dim*2");
    CHECK(nn_kv_v_off(&kv, 3, 0) == nn_kv_k_off(&kv, 3, 0) + kv.half_bytes, "V follows K in the same (layer, slot)");
    CHECK(nn_kv_k_off(&kv, 4, 0) - nn_kv_k_off(&kv, 3, 0) == kv.layer_bytes, "layer stride");
    CHECK(nn_kv_k_off(&kv, 3, 1) - nn_kv_k_off(&kv, 3, 0) == kv.slot_bytes, "slot stride");

    /* write/read-back through the offsets, with a second slot as a canary */
    uint8_t *buf = calloc(1, (size_t)kv.total_bytes);
    uint16_t *k = (uint16_t *)(buf + nn_kv_k_ptr_off(&kv, 3, 0, 1, 1000));
    for (int i = 0; i < D; i++) k[i] = (uint16_t)(0x3C00 + i);
    int ok = 1;
    for (int i = 0; i < D; i++) if (((uint16_t *)(buf + nn_kv_k_ptr_off(&kv, 3, 0, 1, 1000)))[i] != 0x3C00 + i) ok = 0;
    CHECK(ok, "values round-trip through nn_kv_k_ptr_off");
    int clean = 1;
    for (int64_t i = 0; i < kv.total_bytes; i++) {
        const int64_t base = nn_kv_k_ptr_off(&kv, 3, 0, 1, 1000);
        if ((i < base || i >= base + D * 2) && buf[i]) clean = 0;
    }
    CHECK(clean, "no other layer, slot, head or position was touched");

    /* pos / trim / high */
    nn_kv_advance(&kv, 0, 100);
    CHECK(kv.pos[0] == 100 && kv.high[0] == 100, "advance sets pos and high");
    CHECK(nn_kv_trim(&kv, 0, 20) == 0 && kv.pos[0] == 80, "trim is O(1) and moves pos only");
    CHECK(kv.high[0] == 100, "trim leaves high (written rows) alone");
    nn_kv_advance(&kv, 0, 20);
    CHECK(kv.pos[0] == 100 && kv.high[0] == 100, "re-decoding after trim reuses the same rows");
    CHECK(nn_kv_trim(&kv, 0, 101) != 0 && kv.pos[0] == 100, "trim past the start is refused");
    CHECK(kv.pos[1] == 0, "slot 1 position is independent");
    nn_kv_reset(&kv, 0);
    CHECK(kv.pos[0] == 0, "reset");

    /* touched bytes: only the written rows of every (layer, head) slab, page-rounded.
     * reset moves the position back but pages already written stay resident. */
    nn_kv_advance(&kv, 0, 900);
    nn_kv_reset(&kv, 0);
    CHECK(nn_kv_touched_bytes(&kv, 0, 16384) > 0, "reset does not un-touch resident pages");
    nn_kv_t fresh;
    nn_kv_init(&fresh, layers, slots, kvh, ctx, D);
    nn_kv_advance(&fresh, 0, 16);
    const int64_t page = 16384;
    const int64_t rows = 16 * D * 2;
    const int64_t per_head = ((rows + page - 1) / page) * page;
    CHECK(nn_kv_touched_bytes(&fresh, 0, page) == per_head * kvh * 2 * layers, "touched bytes = page-rounded written rows per slab");
    printf("       16 positions touch %.2f MB of the %.1f MB reservation\n",
           nn_kv_touched_bytes(&fresh, 0, page) / 1e6, fresh.total_bytes / 1e6);
    CHECK(nn_kv_touched_bytes(&fresh, 0, page) <= 2 * 1000 * 1000, "a 16-token prompt touches <= 2 MB");
    CHECK(nn_kv_touched_bytes(&fresh, 1, page) == 0, "an unused slot touches nothing");
    nn_kv_free(&fresh);

    free(buf);
    nn_kv_free(&kv);

    nn_kv_t bad;
    CHECK(nn_kv_init(&bad, 0, 1, 2, 4096, 128) != 0, "zero layers is refused");
    CHECK(nn_kv_init(&bad, 1, 1, 2, 0, 128) != 0, "zero ctx is refused");

    printf(g_fail ? "t_kv: FAILED %d\n" : "t_kv: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
