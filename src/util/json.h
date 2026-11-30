/* json - streaming JSON scanning primitives: callers walk the input and pick
 * the keys they need, so required-key checks and error accumulation stay
 * explicit (see tok_build.c). */
#ifndef NN_JSON_H
#define NN_JSON_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char *p, *end;
} jl_cursor;

/* Advance past whitespace. Returns 1 if more input remains, 0 at end. */
int jl_skip_ws(jl_cursor *c);

/* Next character after whitespace, or -1 at end of input. */
int jl_peek(jl_cursor *c);

/* Consume expected char after whitespace. 0 ok, -1 mismatch/end. */
int jl_expect(jl_cursor *c, char ch);

/* Parses a JSON string into buf, NUL-terminated, decoding escapes (a \uXXXX
 * surrogate pair becomes one UTF-8 code point; an unpaired surrogate is
 * malformed). With buf NULL it only measures. Returns 0, -1 malformed, or -2
 * when buf is NULL or bufsz is too small (0 included); *out_len, when
 * out_len is non-NULL, gets the decoded length whenever the string is well
 * formed. */
int jl_parse_string(jl_cursor *c, char *buf, size_t bufsz, size_t *out_len);

/* Skips one JSON value (object, array, string, number, true/false/null).
 * Objects and arrays get a structural skip: strings inside them are validated
 * and brackets must nest and match at any depth, but commas, colons and
 * scalars between them are not checked. 0 ok, -1 malformed or out of memory. */
int jl_skip_value(jl_cursor *c);

/* Parse an int64. Returns 0 ok, -1 malformed/out of range. */
int jl_parse_i64(jl_cursor *c, int64_t *out);

/* Parse a number: sets *i or *d (with *is_int saying which). 0 ok, -1 malformed. */
int jl_parse_num(jl_cursor *c, int64_t *i, double *d, int *is_int);

#endif /* NN_JSON_H */
