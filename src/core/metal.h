/* Metal backend registration.
 *
 * The Metal backend is registered from a portable C stub (metal_backend.c)
 * so it builds on Linux. A real macOS Objective-C/Metal implementation will
 * register the same name and replace the stub operations.
 */
#ifndef NN_METAL_H
#define NN_METAL_H

#include "backend.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Called once during backend initialization. */
void nn_metal_backend_register(void);

/* 1 when the runtime-compiled simdgroup_float8x8 shader pipeline is online
 * (Apple builds only); 0 on the portable stub. Lets tests assert the custom
 * shader path (not just the MPS fallback) actually executed. */
int nn_metal_shader_ready(void);

/* Zero-copy regions: hand the Metal backend a PAGE-ALIGNED, page-padded host
 * allocation (the resident weight blob, the prefill scratch block, ...).
 * Pointers inside a registered region are bound as (buffer, offset) with no
 * copy and no per-call buffer object. Unregister before freeing. Both are
 * no-ops on the portable stub and when Metal is unavailable. */
void nn_metal_register_region(const void *p, size_t len);
void nn_metal_unregister_region(const void *p);

/* Accumulated GPU busy time (GPUEndTime - GPUStartTime) of the bf16 GEMMs
 * since the last reset - separates kernel time from queue/sync wall time in
 * the NN_PROFILE hetero line. 0 on the stub. */
double nn_metal_gemm_gpu_seconds(int reset);

#ifdef __cplusplus
}
#endif

#endif /* NN_METAL_H */
