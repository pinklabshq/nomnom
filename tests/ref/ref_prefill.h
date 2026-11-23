/* ref_prefill - scalar references for the prefill kernels that have no per-token counterpart in the
 * other refs: router selection from given logits and the expert-token grouping (docs/inkling2.md §3.4,
 * §3.6). The per-token math of the other prefill kernels is checked against ref_kernels, ref_quant and
 * ref_attn token by token. */
#ifndef NN_REF_PREFILL_H
#define NN_REF_PREFILL_H

#include <stdint.h>

/* M1-M3 from logits z [E] (f64 sigmoid): ids ascending, ties to the lower id */
void nn_ref_route_sel(const float *z, const float *bias, int E, int k, float route_scale, int32_t *ids, float *w);

/* the k-th minus the (k+1)-th biased score, f64; INFINITY when E == k */
double nn_ref_route_gap(const float *z, const float *bias, int E, int k);

/* expert lists of entries p = t k + j: off [E + 1], list [T k] (token order within an expert) */
void nn_ref_moe_group(const int32_t *ids, int T, int k, int E, int32_t *off, int32_t *list);

/* A7-A8 for the query at t of a chunk starting at t0 (docs/inkling2.md §3.3, roundings as
 * nn_ref_attn_logits / nn_ref_attn_out): key s < t0 from row nn_kv_row(s, window) of the cache halves
 * kc, vc (bf16 [G][rows][d]), key s >= t0 from row s - t0 of the chunk's kch, vch ([G][crows][d]).
 * q [H d], lrel [H, X], sink [H], gate [H d] of the query; out [H d]. */
void nn_ref_attn_query(const float *q,
                       const float *lrel,
                       const float *sink,
                       const float *gate,
                       const uint16_t *kc,
                       const uint16_t *vc,
                       int64_t rows,
                       const uint16_t *kch,
                       const uint16_t *vch,
                       int64_t crows,
                       int H,
                       int G,
                       int d,
                       int X,
                       int32_t t,
                       int32_t t0,
                       int32_t window,
                       float scale,
                       float *out);

#endif /* NN_REF_PREFILL_H */
