/* json_dom - a small ordered JSON tree with Python's json.dumps spelling, for
 * rendering chat-template values in the exact form transformers' tojson
 * filter produces (compact separators, optional sorted keys, raw UTF-8). */
#ifndef NN_JSON_DOM_H
#define NN_JSON_DOM_H

#include <stddef.h>

#define NN_JDOM_MAX_DEPTH 64

typedef enum { NN_JDOM_NULL, NN_JDOM_BOOL, NN_JDOM_NUM, NN_JDOM_STR, NN_JDOM_ARR, NN_JDOM_OBJ } nn_jdom_type;

typedef struct nn_jdom {
    nn_jdom_type type;
    int boolean;
    char *text;      /* NUM: the lexeme; STR: the decoded UTF-8 text */
    size_t text_len; /* STR: bytes, NULs included; NUM: the lexeme's length */
    struct nn_jdom **items;
    char **keys;     /* OBJ */
    size_t *keylens; /* OBJ */
    size_t n, cap;
} nn_jdom_t;

/* Parses one value and requires the rest to be whitespace. 0, or -1 with err
 * set (malformed input, nesting past NN_JDOM_MAX_DEPTH, or out of memory).
 * *out is NULL on failure. */
int nn_jdom_parse(const char *s, size_t len, nn_jdom_t **out, char *err, size_t errsz);
void nn_jdom_free(nn_jdom_t *v);

/* The first member named key, or NULL. */
const nn_jdom_t *nn_jdom_get(const nn_jdom_t *obj, const char *key);

/* Python's truthiness for a JSON value: null, false, 0, "", [], {} are false. */
int nn_jdom_truthy(const nn_jdom_t *v);

/* json.dumps(v, sort_keys=sort_keys, separators=(",", ":"), ensure_ascii=False):
 * numbers in Python's repr, the last value of a duplicate key at its first
 * position. malloc'd with its length and a trailing NUL; NULL with err set. */
char *nn_jdom_dump(const nn_jdom_t *v, int sort_keys, size_t *len, char *err, size_t errsz);

#endif /* NN_JSON_DOM_H */
