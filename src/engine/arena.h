/* arena — one scratch arena, allocated once, reused forever (Phase F0).
 *
 * Zero allocation in steady state (plan §2b Memory): prefill scratch,
 * logits rows and staging buffers live here; sized ONCE from the model
 * config by nn_arena_plan() and printed as the memory plan (§1.4 —
 * "memory plan printed, not discovered"). No per-chunk malloc.
 */
#ifndef NN_ENGINE_ARENA_H
#define NN_ENGINE_ARENA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint8_t *base;      /* page-aligned single allocation            */
    size_t   cap;       /* bytes                                     */
    size_t   used;      /* bump cursor                               */
    size_t   peak;      /* high-water mark, printed at close         */
    size_t   page;      /* sysconf(_SC_PAGESIZE); Apple Silicon 16384
                           — never hardcode 4096 (contract #5)       */
} nn_arena_t;

/* Deterministic byte plan for a model config. Pure function of
 * (T_max, ctx, vocab, hidden, ffn, n_layers) — the engine prints it at
 * load and allocates exactly this. Returns total bytes. */
size_t nn_arena_plan(int T_max, int ctx, int vocab,
                     int hidden, int ffn, int logits_rows);

int   nn_arena_init(nn_arena_t *a, size_t bytes);
void *nn_arena_alloc(nn_arena_t *a, size_t bytes, size_t align);
void  nn_arena_reset(nn_arena_t *a);   /* between chunks, NOT tokens   */
void  nn_arena_free(nn_arena_t *a);    /* prints peak vs plan          */

#ifdef __cplusplus
}
#endif
#endif /* NN_ENGINE_ARENA_H */
