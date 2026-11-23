#ifndef NN_UNIT_CHECK_H
#define NN_UNIT_CHECK_H

#include <stdarg.h>
#include <stdio.h>

static int g_fail;

/* Prints "ok   - " or "FAIL - " followed by the printf-style message, and counts failures in g_fail. */
#define CHECK(cond, ...)                                                                                               \
    do {                                                                                                               \
        const int check_ok_ = (cond) != 0;                                                                             \
        printf(check_ok_ ? "ok   - " : "FAIL - ");                                                                     \
        printf(__VA_ARGS__);                                                                                           \
        printf("\n");                                                                                                  \
        g_fail += !check_ok_;                                                                                          \
    } while (0)

/* Prints "SKIP: <reason>" and returns 77, the exit status tests/run.sh reports as skipped. */
__attribute__((format(printf, 1, 2))) static inline int test_skip(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    printf("SKIP: ");
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
    return 77;
}

#endif
