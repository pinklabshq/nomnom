/* Metal backend - portable C stub (non-Apple builds).
 *
 * On Apple platforms the Objective-C implementation in metal_backend.m is
 * compiled instead. This stub is kept for Linux/CI so the same backend
 * name and registry path can be exercised without Metal libraries.
 */
#if !defined(__APPLE__)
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

int nn_metal_shader_ready(void) { return 0; }
void nn_metal_register_region(const void *p, size_t len) { (void)p; (void)len; }
void nn_metal_unregister_region(const void *p) { (void)p; }
double nn_metal_gemm_gpu_seconds(int reset) { (void)reset; return 0.0; }
#endif /* !__APPLE__ */
