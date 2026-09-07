#ifndef NN_KERNELS_COMMON_H
#define NN_KERNELS_COMMON_H

#include <metal_stdlib>
#include "../kernel_args.h"
using namespace metal;

/* region B word: low 16 = binary16 scale, high 16 = binary16 bias */
static inline float deq_scale(uint w) { return (float)as_type<half>((ushort)(w & 0xFFFFu)); }
static inline float deq_biasv(uint w) { return (float)as_type<half>((ushort)(w >> 16)); }

static inline float silu_f(float g) { return g / (1.0f + exp(-g)); }
static inline float gelu_tanh_f(float v) {
    const float k = 0.7978845608028654f;
    return 0.5f * v * (1.0f + tanh(k * (v + 0.044715f * v * v * v)));
}

/* bfloat16 round-to-nearest-even from f32 (bit exact with the C reference) */
static inline bfloat f32_to_bf16(float f) { return (bfloat)f; }

#endif
