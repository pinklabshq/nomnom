/* Metal backend registration.
 *
 * The Metal backend is registered from a portable C stub (metal_backend.c)
 * so it builds on Linux. A real macOS Objective-C/Metal implementation will
 * register the same name and replace the stub operations.
 */
#ifndef NN_METAL_H
#define NN_METAL_H

#include "backend.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Called once during backend initialization. */
void nn_metal_backend_register(void);

/* 1 when the runtime-compiled simdgroup_float8x8 shader pipeline is online
 * (Apple builds only); 0 on the portable stub. Lets tests assert the custom
 * shader path (not just the MPS fallback) actually executed. */
int nn_metal_shader_ready(void);

#ifdef __cplusplus
}
#endif

#endif /* NN_METAL_H */
