#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "util/json.h"

int jl_skip_ws(jl_cursor *c) {
    while (c->p < c->end) {
        const char ch = *c->p;
        if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') c->p++;
        else break;
    }
    return c->p < c->end;
}

int jl_peek(jl_cursor *c) {
    if (jl_skip_ws(c)) return (unsigned char)*c->p;
    return -1;
}

int jl_expect(jl_cursor *c, char ch) {
    if (!jl_skip_ws(c) || *c->p != ch) return -1;
    c->p++;
    return 0;
}

/* Encode one code point as UTF-8 into buf; returns bytes used (1-4),
 * or -1 for invalid code points. */
static int jl_utf8_emit(unsigned char *buf, uint32_t cp) {
    if (cp >= 0xD800u && cp <= 0xDFFFu) return -1; /* lone surrogate */
    if (cp <= 0x7Fu) {
        buf[0] = (unsigned char)cp;
        return 1;
    }
    if (cp <= 0x7FFu) {
        buf[0] = (unsigned char)(0xC0u | (cp >> 6));
        buf[1] = (unsigned char)(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp <= 0xFFFFu) {
        buf[0] = (unsigned char)(0xE0u | (cp >> 12));
        buf[1] = (unsigned char)(0x80u | ((cp >> 6) & 0x3Fu));
        buf[2] = (unsigned char)(0x80u | (cp & 0x3Fu));
        return 3;
    }
    if (cp <= 0x10FFFFu) {
        buf[0] = (unsigned char)(0xF0u | (cp >> 18));
        buf[1] = (unsigned char)(0x80u | ((cp >> 12) & 0x3Fu));
        buf[2] = (unsigned char)(0x80u | ((cp >> 6) & 0x3Fu));
        buf[3] = (unsigned char)(0x80u | (cp & 0x3Fu));
        return 4;
    }
    return -1;
}

static int hex4(jl_cursor *c, uint32_t *out) {
    if (c->end - c->p < 4) return -1;
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        const char h = *c->p++;
        v <<= 4;
        if (h >= '0' && h <= '9') v |= (uint32_t)(h - '0');
        else if (h >= 'a' && h <= 'f') v |= (uint32_t)(h - 'a' + 10);
        else if (h >= 'A' && h <= 'F') v |= (uint32_t)(h - 'A' + 10);
        else return -1;
    }
    *out = v;
    return 0;
}

/* Decodes the body of a \uXXXX escape, c->p at its first hex digit, combining a
 * high surrogate with the \uDC00-\uDFFF escape that must follow it. A high
 * surrogate without a valid low surrogate, or a lone low one, returns -1. */
static int jl_u_body(jl_cursor *c, uint32_t *cp_out) {
    uint32_t cp, lo;
    if (hex4(c, &cp) != 0) return -1;
    if (cp >= 0xDC00u && cp <= 0xDFFFu) return -1;
    if (cp < 0xD800u || cp > 0xDBFFu) {
        *cp_out = cp;
        return 0;
    }
    if (c->end - c->p < 2 || c->p[0] != '\\' || c->p[1] != 'u') return -1;
    c->p += 2;
    if (hex4(c, &lo) != 0 || lo < 0xDC00u || lo > 0xDFFFu) return -1;
    *cp_out = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
    return 0;
}

int jl_parse_string(jl_cursor *c, char *buf, size_t bufsz, size_t *out_len) {
    size_t need = 0;
    if (jl_expect(c, '"') != 0) return -1;
    while (c->p < c->end) {
        const unsigned char ch = (unsigned char)*c->p;
        unsigned char emitted[4];
        size_t nb = 1;
        if (ch == '"') {
            c->p++;
            if (out_len) *out_len = need;
            if (!buf || need + 1 > bufsz) return -2;
            buf[need] = '\0';
            return 0;
        }
        if (ch == '\\') {
            if (c->p + 1 >= c->end) return -1;
            const unsigned char esc = (unsigned char)c->p[1];
            c->p += 2;
            switch (esc) {
            case '"': emitted[0] = '"'; break;
            case '\\': emitted[0] = '\\'; break;
            case '/': emitted[0] = '/'; break;
            case 'b': emitted[0] = '\b'; break;
            case 'f': emitted[0] = '\f'; break;
            case 'n': emitted[0] = '\n'; break;
            case 'r': emitted[0] = '\r'; break;
            case 't': emitted[0] = '\t'; break;
            case 'u': {
                uint32_t cp;
                if (jl_u_body(c, &cp) != 0) return -1;
                const int eb = jl_utf8_emit(emitted, cp);
                if (eb < 0) return -1;
                nb = (size_t)eb;
                break;
            }
            default: return -1;
            }
        } else {
            emitted[0] = ch;
            c->p++;
        }
        if (buf && need + nb < bufsz) memcpy(buf + need, emitted, nb);
        need += nb;
    }
    return -1;
}

static int skip_string(jl_cursor *c) {
    if (jl_expect(c, '"') != 0) return -1;
    while (c->p < c->end) {
        const unsigned char ch = (unsigned char)*c->p++;
        if (ch == '"') return 0;
        if (ch == '\\') {
            if (c->p >= c->end) return -1;
            if (*c->p == 'u') {
                uint32_t cp;
                c->p++;
                if (jl_u_body(c, &cp) != 0) return -1;
            } else {
                c->p++;
            }
        }
    }
    return -1;
}

/* Bit d of the stack says whether nesting level d is an object; the stack grows on the heap past
 * 256 levels, since untrusted input may nest arbitrarily deep. */
static int skip_nested(jl_cursor *c) {
    uint64_t small[4], *bits = small;
    size_t cap = 256, depth = 0;
    int rc = -1;
    while (c->p < c->end) {
        const char d = *c->p;
        if (d == '"') {
            if (skip_string(c) != 0) break;
            continue;
        }
        c->p++;
        if (d == '{' || d == '[') {
            if (depth == cap) {
                uint64_t *nb = bits == small ? malloc(cap / 4) : realloc(bits, cap / 4);
                if (!nb) break;
                if (bits == small) memcpy(nb, small, sizeof small);
                bits = nb;
                cap *= 2;
            }
            const uint64_t bit = 1ull << (depth % 64);
            bits[depth / 64] = d == '{' ? bits[depth / 64] | bit : bits[depth / 64] & ~bit;
            depth++;
        } else if (d == '}' || d == ']') {
            if (depth == 0) break;
            depth--;
            if ((int)(bits[depth / 64] >> (depth % 64) & 1) != (d == '}')) break;
            if (depth == 0) {
                rc = 0;
                break;
            }
        }
    }
    if (bits != small) free(bits);
    return rc;
}

int jl_skip_value(jl_cursor *c) {
    const int ch = jl_peek(c);
    switch (ch) {
    case -1: return -1;
    case '"': return skip_string(c);
    case '{':
    case '[': return skip_nested(c);
    case 't':
        if (c->end - c->p >= 4 && memcmp(c->p, "true", 4) == 0) {
            c->p += 4;
            return 0;
        }
        return -1;
    case 'f':
        if (c->end - c->p >= 5 && memcmp(c->p, "false", 5) == 0) {
            c->p += 5;
            return 0;
        }
        return -1;
    case 'n':
        if (c->end - c->p >= 4 && memcmp(c->p, "null", 4) == 0) {
            c->p += 4;
            return 0;
        }
        return -1;
    default: {
        int64_t iv;
        double dv;
        int is_int;
        return jl_parse_num(c, &iv, &dv, &is_int);
    }
    }
}

int jl_parse_i64(jl_cursor *c, int64_t *out) {
    int neg = 0;
    uint64_t acc = 0;
    if (!jl_skip_ws(c)) return -1;
    if (*c->p == '-') {
        neg = 1;
        c->p++;
    }
    if (c->p >= c->end || *c->p < '0' || *c->p > '9') return -1;
    if (*c->p == '0') {
        c->p++;
        /* "0" alone is valid JSON; "01" is not */
        if (c->p < c->end && *c->p >= '0' && *c->p <= '9') return -1;
    } else {
        while (c->p < c->end && *c->p >= '0' && *c->p <= '9') {
            const uint64_t dig = (uint64_t)(*c->p - '0');
            if (acc > ((uint64_t)INT64_MAX - dig) / 10u) return -1; /* overflow */
            acc = acc * 10u + dig;
            c->p++;
        }
    }
    if (c->p < c->end && (*c->p == '.' || *c->p == 'e' || *c->p == 'E')) return -1;
    if (out) *out = neg ? -(int64_t)acc : (int64_t)acc;
    return 0;
}

int jl_parse_num(jl_cursor *c, int64_t *i, double *d, int *is_int) {
    jl_cursor save = *c;
    int64_t iv;
    if (jl_parse_i64(c, &iv) == 0) {
        if (is_int) *is_int = 1;
        if (i) *i = iv;
        if (d) *d = (double)iv;
        return 0;
    }
    *c = save;
    char tmp[512];
    size_t n = 0;
    char *endp = NULL;
    if (!jl_skip_ws(c)) return -1;
    if (*c->p == '-' || *c->p == '+') tmp[n++] = *c->p++;
    if (c->p >= c->end || *c->p < '0' || *c->p > '9') return -1;
    while (c->p < c->end && n + 1 < sizeof tmp) {
        const char ch2 = *c->p;
        if ((ch2 >= '0' && ch2 <= '9') || ch2 == '.') {
            tmp[n++] = ch2;
            c->p++;
        } else if ((ch2 == 'e' || ch2 == 'E') && !(tmp[n - 1] == 'e' || tmp[n - 1] == 'E')) {
            tmp[n++] = ch2;
            c->p++;
        } else if ((ch2 == '+' || ch2 == '-') && (tmp[n - 1] == 'e' || tmp[n - 1] == 'E')) {
            tmp[n++] = ch2;
            c->p++;
        } else break;
    }
    tmp[n] = '\0';
    if (n == 0) return -1;
    const double dv = strtod(tmp, &endp);
    if (endp == tmp || *endp != '\0') return -1;
    if (is_int) *is_int = 0;
    if (d) *d = dv;
    if (i) *i = dv >= 9223372036854775807.0 ? INT64_MAX : dv <= -9223372036854775808.0 ? INT64_MIN : (int64_t)dv;
    return 0;
}
