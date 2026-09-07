/* ref_attn - attention-side references with a runtime cache ctx, RoPE modes,
 * sliding window and softcap. f64 accumulation; f16 K/V inputs. */
#ifndef NN_REF_ATTN_H
#define NN_REF_ATTN_H

#include <stdint.h>

/* ropes n_heads heads of x [n_heads][D] in place at position pos.
 * table [ctx][D]: D/2 cos then D/2 sin per row. mode 0 = NeoX pairs (i, i+rot/2),
 * 1 = GPT-J pairs (2i, 2i+1); dims >= rot untouched. Same f32 operation order
 * as the kernels: fmaf(a, c, -(b*s)), fmaf(a, s, b*c). */
void nn_ref_rope(float *x, int64_t n_heads, int64_t D, int64_t pos, int mode, int64_t rot,
                 const float *table);

/* q [T][n_heads][D] (roped, unscaled); cache [n_kv][ctx][D] f16; out [T][n_heads][D].
 * Row t attends keys [lo, pos0 + t] with lo = window > 0 ? max(0, pos0+t-window+1) : 0.
 * score = scale * q.k, then softcap * tanh(score / softcap) when softcap > 0. */
void nn_ref_attn(const float *q, int64_t T, int64_t pos0, const uint16_t *kcache,
                 const uint16_t *vcache, int64_t n_heads, int64_t n_kv, int64_t D, int64_t ctx,
                 int64_t window, float scale, float softcap, float *out);

#endif
