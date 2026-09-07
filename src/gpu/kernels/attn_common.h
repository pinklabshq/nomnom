#ifndef NN_KERNELS_ATTN_COMMON_H
#define NN_KERNELS_ATTN_COMMON_H

#include "common.h"

constant int fc_attn_d [[function_constant(NN_FC_ATTN_D)]];
constant int fc_attn_g [[function_constant(NN_FC_ATTN_G)]];
constant bool fc_attn_softcap [[function_constant(NN_FC_ATTN_SOFTCAP)]];
constant int fc_attn_mutate [[function_constant(NN_FC_ATTN_MUTATE)]];

#define ATTN_NEG (-1e30f)
#define UNROLL _Pragma("clang loop unroll(full)")

static inline int attn_mutate(void) { return is_function_constant_defined(fc_attn_mutate) ? fc_attn_mutate : 0; }

/* dims of rotation pair p of a D-wide head; pairs p >= rot/2 are the unrotated tail, copied through */
static inline int2 rope_dims(int p, int mode, int rot, int mutate) {
    const int h = rot / 2;
    if (p >= h) { const int d = rot + 2 * (p - h); return int2(d, d + 1); }
    if (mode == NN_ROPE_GPTJ) return int2(2 * p, 2 * p + 1);
    return int2(p, mutate == 3 ? p + 1 : p + h);
}

static inline float2 rope_rotate(float a, float b, float c, float s) {
    return float2(fma(a, c, -(b * s)), fma(a, s, b * c));
}

static inline float attn_softcap(float sc, float cap) {
    return fc_attn_softcap ? cap * tanh(sc / cap) : sc;
}

#endif
