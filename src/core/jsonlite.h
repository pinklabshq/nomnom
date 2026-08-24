/* jsonlite - hand-rolled JSON scanning primitives.
 *
 * NO external JSON library, by design:
 *   - safetensors headers can be tens of MB; we stream-scan only the fields
 *     we need instead of building a DOM (see st.c).
 *   - model configs demand exact "refuse-to-guess" semantics with error
 *     accumulation, which is easier to guarantee on our own parser.
 */
#ifndef NN_JSONLITE_H
#define NN_JSONLITE_H

#include <stddef.h>
#include <stdint.h>

typedef struct { const char *p, *end; } jl_cursor;

/* Advance past whitespace. Returns 1 if more input remains, 0 at end. */
int  jl_skip_ws(jl_cursor *c);

/* Next character after whitespace, or -1 at end of input. */
int  jl_peek(jl_cursor *c);

/* Consume expected char after whitespace. 0 ok, -1 mismatch/end. */
int  jl_expect(jl_cursor *c, char ch);

/* Parse a JSON string into buf (NUL-terminated). Handles escapes including
 * \uXXXX (surrogate pairs combined, emitted as UTF-8).
 * Returns 0 ok, -1 malformed, -2 buffer too small (*out_len always set to
 * the required length when computable). */
int  jl_parse_string(jl_cursor *c, char *buf, size_t bufsz, size_t *out_len);

/* Skip a string without materializing it. 0 ok, -1 malformed. */
int  jl_skip_string(jl_cursor *c);

/* Skip any JSON value (object/array/string/number/true/false/null). */
int  jl_skip_value(jl_cursor *c);

/* Parse an integer token (no fraction/exponent). Rejects leading '+',
 * leading zeros like "01", overflow. 0 ok, -1 malformed. */
int  jl_parse_i64(jl_cursor *c, int64_t *out);

/* Parse a number; integers arrive as *is_int=1 with *i set, otherwise the
 * double form. 0 ok, -1 malformed. */
int  jl_parse_num(jl_cursor *c, int64_t *i, double *d, int *is_int);

#endif /* NN_JSONLITE_H */
