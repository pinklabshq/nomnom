#include "format/json_walk.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

int jw_fail(char *err, size_t errlen, const char *fmt, ...) {
    if (err && errlen) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, errlen, fmt, ap);
        va_end(ap);
    }
    return -1;
}

int jw_string(jl_cursor *c, char *buf, size_t bufsz) {
    size_t len = 0;
    if (bufsz == 0 || jl_parse_string(c, buf, bufsz, &len) != 0) return -1;
    return strlen(buf) == len ? 0 : -1;
}

int jw_u64(jl_cursor *c, uint64_t *out) {
    int64_t v;
    if (jl_parse_i64(c, &v) != 0 || v < 0) return -1;
    *out = (uint64_t)v;
    return 0;
}

int jw_f64(jl_cursor *c, double *out) {
    int64_t i;
    double d;
    int is_int;
    if (jl_parse_num(c, &i, &d, &is_int) != 0 || !isfinite(d)) return -1;
    *out = d;
    return 0;
}

int jw_object(jl_cursor *c, jw_member_fn fn, void *ctx, char *err, size_t errlen) {
    char key[JW_KEY_MAX];
    if (jl_expect(c, '{') != 0) return jw_fail(err, errlen, "expected a JSON object");
    if (jl_peek(c) == '}') {
        c->p++;
        return 0;
    }
    for (;;) {
        if (jw_string(c, key, sizeof key) != 0) return jw_fail(err, errlen, "malformed or oversized object key");
        if (jl_expect(c, ':') != 0) return jw_fail(err, errlen, "expected ':' after \"%s\"", key);
        if (fn(c, key, ctx, err, errlen) != 0) return -1;
        const int ch = jl_peek(c);
        if (ch == '}' || ch == ',') c->p++;
        if (ch == '}') return 0;
        if (ch != ',') return jw_fail(err, errlen, "expected ',' or '}' after \"%s\"", key);
    }
}

int jw_array(jl_cursor *c, jw_item_fn fn, void *ctx, char *err, size_t errlen) {
    if (jl_expect(c, '[') != 0) return jw_fail(err, errlen, "expected a JSON array");
    if (jl_peek(c) == ']') {
        c->p++;
        return 0;
    }
    for (size_t i = 0;; i++) {
        if (fn(c, i, ctx, err, errlen) != 0) return -1;
        const int ch = jl_peek(c);
        if (ch == ']' || ch == ',') c->p++;
        if (ch == ']') return 0;
        if (ch != ',') return jw_fail(err, errlen, "expected ',' or ']' after array item %zu", i);
    }
}

int jw_u64_array(jl_cursor *c, uint64_t *out, int max, int *n) {
    *n = 0;
    if (jl_expect(c, '[') != 0) return -1;
    if (jl_peek(c) == ']') {
        c->p++;
        return 0;
    }
    for (;;) {
        if (*n >= max || jw_u64(c, &out[*n]) != 0) return -1;
        (*n)++;
        const int ch = jl_peek(c);
        if (ch == ']' || ch == ',') c->p++;
        if (ch == ']') return 0;
        if (ch != ',') return -1;
    }
}
