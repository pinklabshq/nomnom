/* ubench registry: each tests/ubench/ub_*.m registers one kernel case with
 * NN_UBENCH(name, fn). The driver (tools/ubench.m) runs `build/ubench <name>
 * <args...> <reps>` or the whole threshold table (tests/ubench_thresholds.txt). */
#ifndef NN_UBENCH_H
#define NN_UBENCH_H

#include <stdint.h>

typedef struct {
    double us_per_call;     /* median GPU time per call */
    double gbps;            /* bytes actually read / time, 0 when not meaningful */
    double tflops;          /* 0 when not meaningful */
    double bytes;           /* bytes read per call */
} nn_ub_result_t;

/* argv are the kernel-specific args (without name and reps); reps >= 1 */
typedef int (*nn_ub_fn)(int argc, char **argv, int reps, nn_ub_result_t *out);

typedef struct nn_ub_case {
    const char *name;
    const char *usage;
    nn_ub_fn fn;
    struct nn_ub_case *next;
} nn_ub_case_t;

void nn_ub_register(nn_ub_case_t *c);

#define NN_UBENCH(NAME, USAGE, FN) \
    static nn_ub_case_t nn_ub_case_##FN = { NAME, USAGE, FN, 0 }; \
    __attribute__((constructor)) static void nn_ub_ctor_##FN(void) { nn_ub_register(&nn_ub_case_##FN); }

#endif
