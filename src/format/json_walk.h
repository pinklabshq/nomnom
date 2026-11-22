/* json_walk - object/array iteration on top of util/json. Every loop either
 * consumes input or fails, so malformed headers cannot spin. Functions return
 * 0 or -1; the jw_object/jw_array callbacks write err themselves. */
#ifndef NN_JSON_WALK_H
#define NN_JSON_WALK_H

#include <stddef.h>
#include <stdint.h>

#include "util/json.h"

#define JW_KEY_MAX 512

/* Called with the cursor on the member's value; must consume exactly that value. */
typedef int (*jw_member_fn)(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen);
typedef int (*jw_item_fn)(jl_cursor *c, size_t idx, void *ctx, char *err, size_t errlen);

int jw_object(jl_cursor *c, jw_member_fn fn, void *ctx, char *err, size_t errlen);
int jw_array(jl_cursor *c, jw_item_fn fn, void *ctx, char *err, size_t errlen);

/* Rejects embedded NULs and strings that do not fit in bufsz. */
int jw_string(jl_cursor *c, char *buf, size_t bufsz);
/* Non-negative integer. */
int jw_u64(jl_cursor *c, uint64_t *out);
/* Finite number, integer or not. */
int jw_f64(jl_cursor *c, double *out);
/* Array of at most max non-negative integers; *n receives the count. */
int jw_u64_array(jl_cursor *c, uint64_t *out, int max, int *n);

/* Formats into err and returns -1. */
int jw_fail(char *err, size_t errlen, const char *fmt, ...) __attribute__((format(printf, 3, 4)));

#endif
