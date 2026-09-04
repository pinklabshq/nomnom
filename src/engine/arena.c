/* arena.c - one scratch arena, allocated once (Phase F2; arena.h).
 * Zero allocation in steady state: prefill scratch, logits rows and
 * staging buffers live here. Page-aligned single allocation; peak
 * printed at close against the plan (memory plan printed, not
 * discovered - plan SS1.4). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "arena.h"

int nn_arena_init(nn_arena_t *a, size_t bytes) {
    if (!a || bytes == 0) return -1;
    memset(a, 0, sizeof *a);
    a->page = (size_t)sysconf(_SC_PAGESIZE);   /* 16384 on Apple Silicon */
    const size_t aligned = (bytes + a->page - 1) / a->page * a->page;
    a->base = malloc(aligned);
    if (!a->base) return -1;
    a->cap = aligned;
    return 0;
}

void *nn_arena_alloc(nn_arena_t *a, size_t bytes, size_t align) {
    if (!a || align == 0) return NULL;
    size_t base = (a->used + align - 1) / align * align;
    if (base + bytes > a->cap) return NULL;    /* plan was wrong: fail */
    a->used = base + bytes;
    if (a->used > a->peak) a->peak = a->used;
    return a->base + base;
}

void nn_arena_reset(nn_arena_t *a) { if (a) a->used = 0; }

void nn_arena_free(nn_arena_t *a) {
    if (!a) return;
    if (a->peak)
        fprintf(stderr, "arena: peak %zu KiB of %zu KiB plan\n",
                a->peak / 1024, a->cap / 1024);
    free(a->base);
    memset(a, 0, sizeof *a);
}

/* ---- the plan (frozen design arithmetic; F0) --------------------------- */
/* Deterministic bytes for (T_max, ctx, vocab, hidden, ffn, logits_rows).
 * Heads are folded into an 8x safety factor on the score term; the load
 * banner prints the config-exact plan. */
size_t nn_arena_plan(int T_max, int ctx, int vocab,
                     int hidden, int ffn, int logits_rows) {
    if (T_max <= 0 || ctx <= 0 || vocab <= 0 || hidden <= 0 || ffn <= 0)
        return 0;
    size_t act  = (size_t)T_max * (size_t)hidden * 4u * 4u; /* x,xn,q,att  */
    size_t fscr = (size_t)T_max * (size_t)ffn * 3u * 4u;    /* hb1,hb2,hb3 */
    size_t sc   = (size_t)T_max * (size_t)ctx * 4u * 8u;    /* scores x8   */
    size_t rows = logits_rows > 0 ? (size_t)logits_rows : 1u;
    size_t lg   = rows * (size_t)vocab * 4u;                /* logits      */
    return act + fscr + sc + lg;
}
