#include "attn_common.h"

static inline ushort4 bf16_bits4(float4 f) {
    return ushort4(as_type<ushort>((bfloat)f.x), as_type<ushort>((bfloat)f.y),
                   as_type<ushort>((bfloat)f.z), as_type<ushort>((bfloat)f.w));
}

/* NeoX with rot == D: four consecutive pairs per work item, 16-byte loads, 8-byte stores */
static inline void rope_row_neox4(device const float *row, device const float *cs, device half *K, device half *V,
                                  device bfloat *qrow, constant nn_rope_args &a, int pos, uint tid, uint tpg) {
    const int D = a.D, half_d = D / 2, per_head = D / 8;
    for (int i = (int)tid; i < (a.n_heads + a.n_kv) * per_head; i += (int)tpg) {
        const int hh = i / per_head, p = (i - hh * per_head) * 4;
        device const float *src = row + hh * D;
        const float4 x0 = *(device const float4 *)(src + p);
        const float4 x1 = *(device const float4 *)(src + half_d + p);
        const float4 c = *(device const float4 *)(cs + p);
        const float4 s = *(device const float4 *)(cs + half_d + p);
        const float4 r0 = fma(x0, c, -(x1 * s));
        const float4 r1 = fma(x0, s, x1 * c);
        if (hh < a.n_heads) {
            device ushort4 *q = (device ushort4 *)(qrow + hh * D);
            q[p / 4] = bf16_bits4(r0);
            q[(half_d + p) / 4] = bf16_bits4(r1);
        } else {
            device half4 *k = (device half4 *)(K + ((size_t)(hh - a.n_heads) * a.ctx + pos) * D);
            k[p / 4] = half4(r0);
            k[(half_d + p) / 4] = half4(r1);
        }
    }
    for (int i = (int)tid; i < a.n_kv * (D / 4); i += (int)tpg) {
        const int g = i / (D / 4), c4 = (i - g * (D / 4)) * 4;
        const float4 v = *(device const float4 *)(row + (a.n_heads + a.n_kv + g) * D + c4);
        *(device half4 *)(V + ((size_t)g * a.ctx + pos) * D + c4) = half4(v);
    }
}

static inline void rope_row_generic(device const float *row, device const float *cs, device half *K, device half *V,
                                    device bfloat *qrow, constant nn_rope_args &a, int pos, int mutate, uint tid, uint tpg) {
    const int D = a.D, np = D / 2, half_rot = a.rot / 2;
    for (int idx = (int)tid; idx < (a.n_heads + a.n_kv) * np; idx += (int)tpg) {
        const int hh = idx / np, p = idx - hh * np;
        const int2 dd = rope_dims(p, a.rope_mode, a.rot, mutate);
        device const float *src = row + hh * D;
        float2 r = float2(src[dd.x], src[dd.y]);
        if (p < half_rot) r = rope_rotate(r.x, r.y, cs[p], cs[np + p]);
        if (hh < a.n_heads) {
            device bfloat *q = qrow + hh * D;
            q[dd.x] = (bfloat)r.x; q[dd.y] = (bfloat)r.y;
        } else {
            device half *k = K + ((size_t)(hh - a.n_heads) * a.ctx + pos) * D;
            k[dd.x] = (half)r.x; k[dd.y] = (half)r.y;
        }
    }
    for (int idx = (int)tid; idx < a.n_kv * D; idx += (int)tpg) {
        const int g = idx / D, d = idx - g * D;
        V[((size_t)g * a.ctx + pos) * D + d] = (half)row[(a.n_heads + a.n_kv + g) * D + d];
    }
}

kernel void rope_kvstore(
    device const float *qkv [[buffer(0)]],
    device const float *rope [[buffer(1)]],
    device half *K [[buffer(2)]],
    device half *V [[buffer(3)]],
    device bfloat *qout [[buffer(4)]],
    constant nn_rope_args &a [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint t [[threadgroup_position_in_grid]]) {
    const int pos = a.pos0 + (int)t;
    if ((int)t >= a.T || pos < 0 || pos >= a.ctx) return;
    const int mutate = attn_mutate();
    device const float *row = qkv + (size_t)t * (a.n_heads + 2 * a.n_kv) * a.D;
    device const float *cs = rope + (size_t)pos * a.D;
    device bfloat *qrow = qout + (size_t)t * a.n_heads * a.D;
    if (a.rope_mode == NN_ROPE_NEOX && a.rot == a.D && a.D % 8 == 0 && mutate == 0)
        rope_row_neox4(row, cs, K, V, qrow, a, pos, tid, tpg);
    else
        rope_row_generic(row, cs, K, V, qrow, a, pos, mutate, tid, tpg);
}
