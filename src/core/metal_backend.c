/* Metal backend - skeleton.
 *
 * This is a pure-C stub that compiles on every platform. It registers a
 * backend named "metal" so the dispatcher and command-line selection can
 * be exercised. Operation functions return -1, which makes the dispatcher
 * fall back to the CPU/Accelerate backend.
 *
 * A real Metal implementation will replace this file (or add an Objective-C
 * companion, e.g. metal_backend.m) that creates an MTLDevice, command queue,
 * and compiled Metal compute pipelines.
 */
#include "metal.h"

static int metal_available(void) {
    /* TODO: on macOS, probe MTLCreateSystemDefaultDevice().
     * Until the Metal kernels are implemented, report unavailable so the
     * dispatcher never picks this stub for real work. */
    return 0;
}

static int metal_matmul_bf16(float *y, const float *x, const uint16_t *W,
                             int in, int out) {
    (void)y; (void)x; (void)W; (void)in; (void)out;
    return -1;
}

static int metal_matmul_f32(float *y, const float *x, const float *Wf,
                            int in, int out) {
    (void)y; (void)x; (void)Wf; (void)in; (void)out;
    return -1;
}

static int metal_matmul_f32_T(float *Y, const float *X, const float *Wf,
                              int in, int out, int T) {
    (void)Y; (void)X; (void)Wf; (void)in; (void)out; (void)T;
    return -1;
}

static const nn_backend_t g_metal_backend = {
    .name         = "metal",
    .available    = metal_available,
    .matmul_bf16  = metal_matmul_bf16,
    .matmul_f32   = metal_matmul_f32,
    .matmul_f32_T = metal_matmul_f32_T,
    .rmsnorm      = NULL,
    .softmax      = NULL,
    .rope         = NULL,
    .q8_gemv      = NULL,
};

void nn_metal_backend_register(void) {
    (void)nn_backend_register(&g_metal_backend);
}
