/* tokblob - build the embedded tokenizer blob from a plan.
 * Layout documented in pack.h. */
#include "pack.h"

#include <stdlib.h>
#include <string.h>

typedef struct { uint8_t *p; size_t len, cap; } buf_t;

static void put(buf_t *b, const void *d, size_t n) {
    if (b->len + n > b->cap) {
        size_t nc = b->cap * 2; if (nc < b->len + n) nc = b->len + n;
        b->p = realloc(b->p, nc); b->cap = nc;
    }
    memcpy(b->p + b->len, d, n); b->len += n;
}

static void put_u32(buf_t *b, uint32_t v) { put(b, &v, 4); }
static void put_i32(buf_t *b, int32_t v)  { put(b, &v, 4); }

uint8_t *nn_tok_blob_build(const nn_tok_blob_plan_t *plan,
                           const char *const *vocab_strings,
                           const uint32_t *added_ids, const uint32_t *added_special,
                           const char *const *added_strings,
                           const uint32_t *merge_left, const uint32_t *merge_right,
                           size_t *out_len) {
    buf_t b = { NULL, 0, 0 };
    size_t tlen = plan->template_text ? strlen(plan->template_text) : 0;

    /* arena: base strings then added strings */
    size_t arena_cap = 16;
    for (uint32_t i = 0; i < plan->n_vocab; i++) arena_cap += strlen(vocab_strings[i]) + 1;
    for (uint32_t i = 0; i < plan->n_added; i++) arena_cap += strlen(added_strings[i]) + 1;

    put_u32(&b, NN_TOK_BLOB_MAGIC);
    put_u32(&b, 1);                      /* version */
    put_u32(&b, plan->kind);
    put_u32(&b, plan->pre_tokenizer);
    put_u32(&b, plan->byte_level);
    put_u32(&b, plan->chat_template);
    put_i32(&b, plan->bos_id);
    put_u32(&b, plan->n_eos);
    for (uint32_t i = 0; i < plan->n_eos; i++) put_i32(&b, plan->eos_ids[i]);
    put_u32(&b, plan->n_vocab);
    put_u32(&b, plan->n_merges);
    put_u32(&b, plan->n_added);
    put_u32(&b, (uint32_t)tlen);

    /* split arrays: all lefts then all rights (matches the loader's view) */
    for (uint32_t i = 0; i < plan->n_merges; i++) put_u32(&b, merge_left[i]);
    for (uint32_t i = 0; i < plan->n_merges; i++) put_u32(&b, merge_right[i]);

    /* added table: arena offsets computed while laying out */
    buf_t arena = { malloc(arena_cap), 0, arena_cap };
    uint32_t *added_off = malloc((plan->n_added ? plan->n_added : 1) * 4);
    uint32_t *added_len = malloc((plan->n_added ? plan->n_added : 1) * 4);
    for (uint32_t i = 0; i < plan->n_vocab; i++) {
        const char *s = vocab_strings[i];
        put(&arena, s, strlen(s) + 1);
    }
    for (uint32_t i = 0; i < plan->n_added; i++) {
        added_off[i] = (uint32_t)arena.len;
        const char *s = added_strings[i];
        put(&arena, s, strlen(s) + 1);
        added_len[i] = (uint32_t)strlen(s);
    }
    /* split blocks: ids, specials, offsets, lengths (matches the loader) */
    for (uint32_t i = 0; i < plan->n_added; i++) put_u32(&b, added_ids[i]);
    for (uint32_t i = 0; i < plan->n_added; i++) put_u32(&b, added_special[i]);
    for (uint32_t i = 0; i < plan->n_added; i++) put_u32(&b, added_off[i]);
    for (uint32_t i = 0; i < plan->n_added; i++) put_u32(&b, added_len[i]);
    free(added_off); free(added_len);

    put_u32(&b, (uint32_t)arena.len);
    if (tlen) put(&b, plan->template_text, tlen);
    put(&b, arena.p, arena.len);
    free(arena.p);

    *out_len = b.len;
    return b.p;
}
