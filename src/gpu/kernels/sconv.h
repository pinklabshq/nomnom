#ifndef NN_KERNELS_SCONV_H
#define NN_KERNELS_SCONV_H

#include "gpu/kernels/common.h"

/* docs/inkling2.md P7: w.w (tap 3) multiplies the current token x; res is the residual term (x
 * unless a test mutates it). M:392 divides the f32 sum by f32(sqrt 5); the result is bf16 (§6). */
static inline float sconv_p7(float4 w, float xm3, float xm2, float xm1, float x, float res) {
    const float y = w.x * xm3 + w.y * xm2 + w.z * xm1 + w.w * x;
    return bf16_round(precise::divide(y + res, 2.2360679774997896f));
}

/* P8, ambiguities 7-8: the dynamic conv of a global visit, w_l = static tap + delta for lag l (lag 0
 * the current token x), taps shared per kv head, scale 1/3; the result is bf16 (§6) */
static inline float sconv_p8(float w0, float w1, float w2, float w3, float xm3, float xm2, float xm1, float x) {
    return bf16_round(precise::divide(w0 * x + w1 * xm1 + w2 * xm2 + w3 * xm3 + x, 3.0f));
}

#endif
