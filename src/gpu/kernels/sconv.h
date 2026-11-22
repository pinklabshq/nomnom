#ifndef NN_KERNELS_SCONV_H
#define NN_KERNELS_SCONV_H

#include "gpu/kernels/common.h"

/* docs/inkling2.md P7: w.w (tap 3) multiplies the current token x; res is the residual term (x
 * unless a test mutates it). M:392 divides the f32 sum by f32(sqrt 5); the result is bf16 (§6). */
static inline float sconv_p7(float4 w, float xm3, float xm2, float xm1, float x, float res) {
    const float y = w.x * xm3 + w.y * xm2 + w.z * xm1 + w.w * x;
    return bf16_round(precise::divide(y + res, 2.2360679774997896f));
}

#endif
