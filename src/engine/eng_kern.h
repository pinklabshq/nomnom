/* eng_kern.h - internal kernel entry points (engine.c / exec_cpu.c). */
#ifndef NN_ENG_KERN_H
#define NN_ENG_KERN_H

#include "tensor.h"

struct nn_ctx;
int eng_op_chunks_at(struct nn_ctx *cx, int op_idx);
void eng_exec_chunk(struct nn_ctx *cx, int op_idx, int chunk);

typedef float (*eng_act_fn)(float);
eng_act_fn eng_act_get(int activation);

void eng_q8_prep(const float *x, int in, int8_t *x8, float *xsc);
void eng_gemv_i8_rows(const unsigned char *pk, const int8_t *x8,
                      const float *xsc, float *y, int in,
                      int r0, int r1);
void eng_gate_i8_rows(const unsigned char *p1, const unsigned char *p3,
                      const int8_t *x8, const float *xsc, float *y,
                      int in, int r0, int r1, eng_act_fn act);
void eng_rms(float *out, const float *x, const uint16_t *gamma_bf16,
             int n, float eps);
void eng_rope(float *v, int pos, int hd, int n_heads,
              const double *powval, double theta);
void eng_add_bias(float *row, const uint16_t *b_bf16, int n);
void eng_softmax_prefix(float *s, int n);
void eng_attn_dec(const void *k_cache, const void *v_cache, int kv16,
                  int max_ctx, int kvd, int L, int pos,
                  const float *q, float *att, float *scores,
                  int nh, int hd, int kvh, float inv, int h0, int h1);
void eng_kv_store_f16(void *cache, size_t layer, size_t max_ctx,
                      size_t kvd, size_t pos, const float *src);
void eng_kv_store_f32(void *cache, size_t layer, size_t max_ctx,
                      size_t kvd, size_t pos, const float *src);

#endif
