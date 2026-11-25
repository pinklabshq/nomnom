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
