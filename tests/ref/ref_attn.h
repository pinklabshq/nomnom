/* ref_attn - scalar references for the attention-block kernels (docs/inkling2.md §3.3, P7, P8).
 * Sums (dots, norms, conv taps) accumulate in f64, and the clip factor, softmax and gate sigmoid
 * are evaluated in f64 and rounded to f32 once. Scale, tau, the conv divisions and residual adds run
 * in f32 as the reference does. A mismatch therefore means the kernel rounded differently, never a
 * different formula. bf16 rounding points follow §6. */
#ifndef NN_REF_ATTN_H
#define NN_REF_ATTN_H

#include <stdint.h>

/* P5 in f32, as M:215-220 */
float nn_ref_tau(int32_t t, float alpha, float n_floor);

/* A1 + A5: q [H d], r [H R] in place; lrel [H, X]. log_scale applies tau(t) to q and r. */
void nn_ref_qr_post(float *q,
                    float *r,
                    const uint16_t *qscale,
                    const uint16_t *rscale,
                    const uint16_t *proj,
                    int H,
                    int d,
                    int R,
                    int X,
                    int32_t t,
                    int log_scale,
                    float theta_qk,
                    float theta_rel,
                    float alpha,
                    float n_floor,
                    float *lrel);

/* A2/A3 for one of k or v: x [G d] raw projection; w bf16 [G d, 4] (static) or [4, G d] with
 * delta f32 [G, 4] (dynamic); state f32 [3, G d] (updated); out [G d] = the cached row. */
void nn_ref_kv_post(const float *x,
                    const uint16_t *w,
                    const float *delta,
                    float *state,
                    int G,
                    int d,
                    int dynamic,
                    int is_value,
                    float theta,
                    float eps,
                    float *out);

/* A7 logits for keys s0..t: q f32 [H d]; kc bf16 [G][rows][d]; lrel [H, X]; logits [H][n];
 * pre [H][n] (may be NULL) gets bf16(bf16(q . k) * scale), the logit before the bias */
void nn_ref_attn_logits(const float *q,
                        const uint16_t *kc,
                        const float *lrel,
                        int H,
                        int G,
                        int d,
                        int X,
                        int32_t t,
                        int32_t window,
                        int64_t rows,
                        float scale,
                        float *logits,
                        float *pre);

/* A7 softmax with the sink, p . V and the A8 gate, from the logits: out [H d] */
void nn_ref_attn_out(const float *logits,
                     const uint16_t *vc,
                     const float *sink,
                     const float *gate,
                     int H,
                     int G,
                     int d,
                     int32_t t,
                     int32_t window,
                     int64_t rows,
                     float *out);

/* A7-A8 for the query at t of a prefill chunk starting at t0 (nn_ref_attn_logits, then
 * nn_ref_attn_out): key s < t0 from row nn_kv_row(s, window) of the cache halves kc, vc (bf16
 * [G][rows][d]), key s >= t0 from row s - t0 of the chunk's kch, vch ([G][crows][d]). q [H d],
 * lrel [H, X], sink [H], gate [H d] of the query; out [H d]. */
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

/* P7 with residual: out = base + bf16(conv) (base may be NULL), optionally bf16-rounded; state [3, C] */
void nn_ref_sconv_res(
    const float *x, const uint16_t *w, float *state, const float *base, int64_t C, int round, float *out);

#endif /* NN_REF_ATTN_H */
