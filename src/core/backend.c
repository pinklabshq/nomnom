#include "nomnom/nomnom.h"

int nn_has_neon(void) {
#if defined(__aarch64__) || defined(_M_ARM64)
    return 1;
#else
    return 0;
#endif
}

const char *nn_backend(void) {
#if defined(__aarch64__) || defined(_M_ARM64)
    return "neon-aarch64";
#else
    return "scalar";
#endif
}

void nn_matmul_bf16(float *y, const float *x, const uint16_t *W,
                    int in, int out) {
#if defined(__aarch64__) || defined(_M_ARM64)
    nn_matmul_bf16_neon(y, x, W, in, out);
#else
    nn_matmul_bf16_scalar(y, x, W, in, out);
#endif
}
