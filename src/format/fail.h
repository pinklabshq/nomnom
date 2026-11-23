/* fail - the error helper of the format readers. */
#ifndef NN_FAIL_H
#define NN_FAIL_H

#include <stddef.h>

/* Formats into err (when err and errlen are nonzero) and returns -1. */
int nn_fmt_fail(char *err, size_t errlen, const char *fmt, ...) __attribute__((format(printf, 3, 4)));

#endif
