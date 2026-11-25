/* Pieces of the attention block shared by its decode, fused and prefill kernels (docs/inkling2.md
 * §3.3; layouts in abi.h). */
#ifndef NN_KERNELS_ATTN_H
#define NN_KERNELS_ATTN_H

#include "gpu/kernels/common.h"

constant int attn_head_d [[function_constant(NN_FC_HEAD_D)]];
constant int attn_rel_r [[function_constant(NN_FC_REL_R)]];

/* max / sum-exp seed: fast math assumes no infinities; logits are bounded by the clip (§3.3 notes) */
constant constexpr float attn_low = -1.0e30f;

/* P3: x * min(1, theta / (|x| + 1e-6)) with |x|^2 = ss, as M:183-187 computes it in f32 */
static inline float attn_clip(float x, float ss, float theta) {
    return x * min(precise::divide(theta, precise::sqrt(ss) + 1e-6f), 1.0f);
}

/* P5, M:215-220: f32 math on the query position t */
static inline float attn_tau(int t, float alpha, float n_floor) {
    return 1.0f + alpha * precise::log(max(precise::divide((float)(t + 1), n_floor), 1.0f));
}

/* first key the query at t attends: local keys are t-W+1..t (kv_layout.h nn_attn_first_key) */
static inline int attn_first_key(int t, int window) { return window && t >= window ? t - window + 1 : 0; }

/* cache row of position s: s mod W in a local visit's ring, s in a global visit (kv_layout.h nn_kv_row) */
static inline int attn_cache_row(int s, int window) { return window ? s % window : s; }

constant bool fc_kv_fp8 [[function_constant(NN_FC_KV_FP8)]];
constant bool attn_kv_fp8 = is_function_constant_defined(fc_kv_fp8) && fc_kv_fp8;

/* the nearest e4m3 value of x (ties to even; 448 saturates), exact in bf16 */
static inline float attn_e4m3(float x) {
    const float a = min(fabs(x), 448.0f);
    const int e = a < 0x1p-6f ? -6 : (int)(as_type<uint>(a) >> 23) - 127;
    const float q = as_type<float>((uint)(e - 3 + 127) << 23);
    return copysign(rint(a / q) * q, x);
}

/* the e4m3 code of an e4m3 value v (attn_e4m3); the cache stores it with NN_FC_KV_FP8 */
static inline uint attn_e4m3_code(float v) {
    const uint s = as_type<uint>(v) >> 24 & 0x80u;
    const float a = fabs(v);
    if (a < 0x1p-6f) return s | (uint)(a * 0x1p9f);
    const uint b = as_type<uint>(a);
    return s | ((b >> 23) - 120u) << 3 | (b >> 20 & 7u);
}

/* two e4m3 codes (bytes 0 and 1 of w) as a half2, exactly: each code's sign, exponent and mantissa
 * placed in a half and scaled by 2^8 (e4m3's exponent bias is 7, half's 15), which also turns e4m3
 * subnormals into the right half values */
static inline half2 attn_e4m3x2(uint w) {
    const uint h = (w & 0x80u) << 8 | (w & 0x7fu) << 7 | (w & 0x8000u) << 16 | (w & 0x7f00u) << 15;
    return as_type<half2>(h) * half2(256.0h);
}

/* 8 cache elements, as 8 bf16 in a uint4 (element 2i in the low half of word i): from 16 bf16 bytes,
 * or with NN_FC_KV_FP8 from 8 e4m3 bytes; e is the row's first element, part the 8-element piece */
static inline uint4 attn_kv_load8(device const uchar *c, ulong e, uint part) {
    if (!attn_kv_fp8) return ((device const uint4 *)(c + 2 * e))[part];
    const uint2 w = ((device const uint2 *)(c + e))[part];
    uint4 r;
    for (uint i = 0; i < 4; i++) {
        const float2 f = float2(attn_e4m3x2((i < 2 ? w.x : w.y) >> 16 * (i % 2)));
        r[i] = as_type<uint>(f.x) >> 16 | (as_type<uint>(f.y) & 0xffff0000u);
    }
    return r;
}

/* stores element e of a cache half: the bf16 value v, or with NN_FC_KV_FP8 its e4m3 code */
static inline void attn_kv_store(device uchar *c, ulong e, float v) {
    if (attn_kv_fp8) c[e] = (uchar)attn_e4m3_code(v);
    else ((device ushort *)c)[e] = (ushort)(as_type<uint>(v) >> 16);
}

/* a new K or V element as the cache holds it: bf16, and with NN_FC_KV_FP8 an e4m3 value */
static inline float attn_kv_round(float x) {
    const float b = bf16_round(x);
    return attn_kv_fp8 ? attn_e4m3(b) : b;
}

/* A8, M:541-542: bf16 attention output times an f32 sigmoid gate, rounded to bf16 */
static inline float attn_gate_out(float o, float gate) {
    return bf16_round(bf16_round(o) * precise::divide(1.0f, 1.0f + precise::exp(-gate)));
}

#endif
