#ifndef NN_KERNELS_COMMON_H
#define NN_KERNELS_COMMON_H

#include <metal_stdlib>
#include "gpu/abi.h"
using namespace metal;

/* f32 -> nearest bf16 (ties to even), kept in f32; inf passes through, NaN stays a quiet NaN */
static inline float bf16_round(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return as_type<float>((u | 0x400000u) & 0xffff0000u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return as_type<float>(u & 0xffff0000u);
}

static inline float4 bf16_round(float4 v) {
    return float4(bf16_round(v.x), bf16_round(v.y), bf16_round(v.z), bf16_round(v.w));
}

/* 8 packed bf16 (one 16-byte load) -> two float4, memory order */
static inline void bf16x8(uint4 u, thread float4 &a, thread float4 &b) {
    a = float4(as_type<float>(u.x << 16), as_type<float>(u.x & 0xffff0000u), as_type<float>(u.y << 16),
               as_type<float>(u.y & 0xffff0000u));
    b = float4(as_type<float>(u.z << 16), as_type<float>(u.z & 0xffff0000u), as_type<float>(u.w << 16),
               as_type<float>(u.w & 0xffff0000u));
}

#endif
