/* macOS Accelerate-backed fast matmul. See mac_accel.h. */
#include "mac_accel.h"

#if defined(__APPLE__)
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <arm_neon.h>
#define ACCELERATE_NEW_LAPACK 1       /* ILP64 CBLAS interface */
#define ACCELERATE_LAPACK_ILP64 1
#include "Accelerate/Accelerate.h"
#include "threadpool.h"
#include "pipeline.h"

/* cached widened weight buffer, grown on demand */
static float  *g_wf = NULL;
static size_t  g_wfcap = 0;

static float b2f(uint16_t h) {
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)h << 16;   /* bf16 -> f32 is an exact left shift */
    return v.f;
}

int nn_matmul_bf16_mac(float *y, const float *x, const uint16_t *W,
                       int in, int out) {
    const size_t need = (size_t)in * (size_t)out;
    if (need > (1u << 28)) return -1;      /* sanity cap */
    if (need > g_wfcap) {
        float *nf = realloc(g_wf, need * sizeof(float));
        if (!nf) return -1;
        g_wf = nf;
        g_wfcap = need;
    }
    for (size_t i = 0; i < need; i++) g_wf[i] = b2f(W[i]);
    /* y = W x with W [out x in] row-major, x a column vector of length in,
     * so it is a gemm with M=out, N=1, K=in. sgemm (not sgemv) is the
     * maintained entry point and is threaded + AMX-backed by Accelerate. */
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                out, 1, in, 1.0f, g_wf, in, x, 1, 0.0f, y, 1);
    return 0;
}

/* T1: caller pre-widened Wf (f32 row-major [out x in]) - no widen per call.
 * Same numerics as nn_matmul_bf16_mac (the two paths differ only in when
 * the widen happens; values identical -> within the same tolerance). */
int nn_matmul_bf16_mac_cached(float *y, const float *x, const float *Wf,
                              int in, int out) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                out, 1, in, 1.0f, Wf, in, x, 1, 0.0f, y, 1);
    return 0;
}

int nn_matmul_bf16_mac_cached_rows(float *y, const float *x,
                                   const float *Wf, int in,
                                   int out_start, int out_n) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                out_n, 1, in, 1.0f, Wf + (size_t)out_start * in, in,
                x, 1, 0.0f, y + out_start, 1);
    return 0;
}

/* Y[T x out] = X[T x in] . Wf^T (Wf row-major [out x in], reused as-is):
 * RowMajor sgemm with B transposed. */
int nn_matmul_bf16_mac_cached_T(float *Y, const float *X, const float *Wf,
                                int in, int out, int T) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                T, out, in, 1.0f, X, in, Wf, in, 0.0f, Y, out);
    return 0;
}

/* P1 (prefill flash attn): generic strided f32 sgemm on opaque buffers.
 * Y[M x N] = A[M x Klda] . B[N x Kldb]^T   (row-major A/B, B transposed,
 * beta=0) — used for chunked Q_h . K_tile^T scores. */
void nn_sgemm_abt_stride(float *Y, const float *A, int lda,
                         const float *B, int ldb, int M, int N, int K) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                M, N, K, 1.0f, A, lda, B, ldb, 0.0f, Y, N);
}
void nn_sgemm_abt_stride_ldc(float *Y, int ldc, const float *A, int lda,
                             const float *B, int ldb, int M, int N, int K) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                M, N, K, 1.0f, A, lda, B, ldb, 0.0f, Y, ldc);
}
/* Y[M x Nldc] += A[M x Klda] . B[Kldb x N]  (beta=1 accumulate) — used for
 * softmax(KQ) . V_tile accumulation into per-head output rows. */
void nn_sgemm_nn_acc_stride(float *Y, int ldc, const float *A, int lda,
                            const float *B, int ldb, int M, int N, int K) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                M, N, K, 1.0f, A, lda, B, ldb, 1.0f, Y, ldc);
}

/* ---- NN_Q8: Q8_0 quant + pooled sdot gemv (opt-in decoder bandwidth
 * lever; contiguous row slices; handshake amortized at out>=~8k rows).
 * Tolerance-correct like the Accelerate backend; NOT bit-identity. ----- */

struct q8_slice_arg {
    const float *x; const int8_t *wq; const float *ws;
    int in, out, nth; int8_t *xq_buf; float *xs_buf; float *y;
};

static void q8_row_slice(size_t p, void *arg) {
    struct q8_slice_arg *a = arg;
    const int nb = a->in / 32;
    const size_t sz = ((size_t)a->out + (size_t)a->nth - 1) / (size_t)a->nth;
    const size_t r0 = p * sz,
                   r1 = r0 + sz < (size_t)a->out ? r0 + sz : (size_t)a->out;
    for (size_t r = r0; r < r1; r++) {
        const int8_t *wr = a->wq + r * (size_t)nb * 32;
        const float  *sc = a->ws + r * (size_t)nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            int32x4_t s = vdupq_n_s32(0);
            s = vdotq_s32(s, vld1q_s8(wr + b * 32),
                          vld1q_s8(a->xq_buf + b * 32));
            s = vdotq_s32(s, vld1q_s8(wr + b * 32 + 16),
                          vld1q_s8(a->xq_buf + b * 32 + 16));
            acc += sc[b] * a->xs_buf[b] * (float)(s[0] + s[1] + s[2] + s[3]);
        }
        a->y[r] = acc;
    }
}

int nn_quant_q8_0(const uint16_t *Wbf16, int in, int out, int8_t *wq,
                  float *ws) {
    if (in % 32) return -1;   /* block grid requires K%%32==0 (all dims) */
    const int nb = in / 32;
    for (int r = 0; r < out; r++)
        for (int b = 0; b < nb; b++) {
            float amax = 0.0f;
            const uint16_t *row = Wbf16 + (size_t)r * in;
            for (int i = 0; i < 32; i++) {
                float f = fabsf(b2f(row[b * 32 + i]));
                if (f > amax) amax = f;
            }
            float d = amax / 127.0f;
            if (d == 0) d = 1e-9f;
            ws[r * (size_t)nb + b] = d;
            for (int i = 0; i < 32; i++)
                wq[(size_t)r * nb * 32 + b * 32 + i] =
                    (int8_t)lrintf(b2f(row[b * 32 + i]) / d);
        }
    return 0;
}

/* shared body: quantize x, then row-slice it over (tp condvar | pw spin |
 * serial). Fails LOUDLY (contract #7) on dims the fixed stack buffers
 * cannot serve - the silent no-write return would leave y stale while
 * callers report success (defect A4). */
static int q8_gemv_common(float *y, const float *x, const int8_t *wq,
                          const float *ws, int in, int out,
                          void *tp, void *pw) {
    const int nb = in / 32;
    int8_t xq[2048];
    float  xs[64];
    if (in <= 0 || in > 2048 || in % 32) {
        fprintf(stderr,
                "mac_accel: q8_gemv_common refused in=%d (require 0<in<=2048"
                " and in%%32==0; block-grid + stack-buffer limit)\n", in);
        return -1;
    }
    for (int b = 0; b < nb; b++) {
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float f = fabsf(x[b * 32 + i]);
            if (f > amax) amax = f;
        }
        float d = amax / 127.0f;
        if (d == 0) d = 1e-9f;
        xs[b] = d;
        for (int i = 0; i < 32; i++)
            xq[b * 32 + i] = (int8_t)lrintf(x[b * 32 + i] / d);
    }
    struct q8_slice_arg arg = { x, wq, ws, in, out, 1, xq, xs, y };
    if (pw) {
        nn_pw_t *p = (nn_pw_t *)pw;
        arg.nth = nn_pw_threads(p);
        if (arg.nth > 1 && (size_t)out >= 2u * arg.nth) {
            nn_pw_begin(p, (size_t)arg.nth, q8_row_slice, &arg);
            nn_pw_wait(p);
            return 0;
        }
    }
    if (tp) {
        arg.nth = nn_tp_threads((nn_tp_t *)tp);
        if (arg.nth > 1 && (size_t)out >= 2u * arg.nth) {
            nn_tp_run((nn_tp_t *)tp, (size_t)arg.nth, q8_row_slice, &arg);
            return 0;
        }
    }
    q8_row_slice(0, &arg);
    return 0;
}

int nn_gemv_q8_pooled(float *y, const float *x, const int8_t *wq,
                      const float *ws, int in, int out, void *tp) {
    return q8_gemv_common(y, x, wq, ws, in, out, tp, NULL);
}

int nn_gemv_q8_spin(float *y, const float *x, const int8_t *wq,
                    const float *ws, int in, int out, void *pw) {
    return q8_gemv_common(y, x, wq, ws, in, out, NULL, pw);
}

/* F1: nn_gemm_q8_pooled + nn_gemv_fp16_spin + their slice helpers were
 * DEAD (zero callers; also carried the R1 1.125MB stack frame and legacy
 * fp16-acc path) - deleted. Quarantine note: if the q8 GEMM prefill work
 * (W4) needs a pooled int8 GEMM it will land as a NEW kernel with the
 * i8mm micro-architecture, not this block-layout one. */

/* ---- tiled bf16: contiguous 4x64 tiles (llama.cpp-style repack).
 * BIT-IDENTICAL reorder of the model's own bf16 weights - the runtime runs
 * the model AT ITS PROVIDED PRECISION (no fp16/q8 conversion in the default
 * path - user-correct: full-capacity means the checkpoint's bf16). ---- */

int nn_repack_fp16_tiles(const uint16_t *src, uint16_t *dst, int in, int out) {
    if (in % NN_F16_KB) return -1;
    const int nkb = in / NN_F16_KB;
    const int nrbs = (out + NN_F16_TILES - 1) / NN_F16_TILES;
    for (int rb = 0; rb < nrbs; rb++)
        for (int kb = 0; kb < nkb; kb++)
            for (int r4 = 0; r4 < NN_F16_TILES; r4++) {
                const int r = rb * NN_F16_TILES + r4;
                if (r >= out) continue;
                const uint16_t *srow = src + (size_t)r * in + kb * NN_F16_KB;
                uint16_t *dt = dst + (((size_t)rb * nkb + kb) * NN_F16_TILES + r4) * NN_F16_KB;
                memcpy(dt, srow, NN_F16_KB * sizeof(uint16_t));  /* EXACT */
            }
    return 0;
}

struct f16t_arg {
    const uint16_t *T; const float *x;
    int in, out, nth; float *y;
};

/* C9: NN_DEBUG was read with getenv() per phase on worker 0 (hot loop);
 * hoisted to a load-once flag (same pattern as model.c nn_debug). */
static int mac_debug_on = -1;
static int mac_debug(void) {
    if (mac_debug_on < 0) mac_debug_on = getenv("NN_DEBUG") != NULL;
    return mac_debug_on;
}

static void f16t_rowblock(size_t p, void *arg) {
    struct f16t_arg *a = arg;
    if (mac_debug() && p == 0)
        fprintf(stderr, "[f16t] y=%p out=%d in=%d\n", (void *)a->y, a->out, a->in);
    const int nkb = a->in / NN_F16_KB;
    const int nrbs = (a->out + NN_F16_TILES - 1) / NN_F16_TILES;
    const size_t sz = ((size_t)nrbs + (size_t)a->nth - 1) / (size_t)a->nth;
    const size_t rb0 = p * sz, rb1 = rb0 + sz < (size_t)nrbs ? rb0 + sz : (size_t)nrbs;
    for (size_t rbp = rb0; rbp < rb1; rbp++) {
        float acc[NN_F16_TILES] = { 0, 0, 0, 0 };
        const int rbase = (int)rbp * NN_F16_TILES;
        for (int kb = 0; kb < nkb; kb++) {
            /* memory-latency hiding: issue the next few tile addresses to
             * the prefetcher NOW (the per-gemv latency, not bandwidth or
             * compute, is the measured 0.5B wall) */
            {
                const size_t tbase = (size_t)rbp * nkb + kb;
                const size_t tmax = (size_t)nrbs * nkb;
                if (tbase + 1 < tmax) {
                    const uint16_t *n1 = a->T + (tbase + 1) * NN_F16_TILES * NN_F16_KB;
                    __builtin_prefetch(n1, 0, 3);
                }
                if (tbase + 2 < tmax) {
                    const uint16_t *n2 = a->T + (tbase + 2) * NN_F16_TILES * NN_F16_KB;
                    __builtin_prefetch(n2, 0, 3);
                }
                if (tbase + 3 < tmax) {
                    const uint16_t *n3 = a->T + (tbase + 3) * NN_F16_TILES * NN_F16_KB;
                    __builtin_prefetch(n3, 0, 3);
                }
                if (tbase + 4 < tmax) {
                    const uint16_t *n4 = a->T + (tbase + 4) * NN_F16_TILES * NN_F16_KB;
                    __builtin_prefetch(n4, 0, 3);
                }
            }
            const uint16_t *tt = a->T + (((size_t)rbp * nkb + kb) * NN_F16_TILES) * NN_F16_KB;
            for (int r4 = 0; r4 < NN_F16_TILES; r4++) {
                const int r = rbase + r4;
                if (r >= a->out) break;
                const uint16_t *wr = tt + (size_t)r4 * NN_F16_KB;
                const float *xs = a->x + (size_t)kb * NN_F16_KB;
                float32x4_t acc4 = vdupq_n_f32(0.0f);
                for (int k = 0; k < NN_F16_KB; k += 4) {
                    /* EXACT bf16->f32: bits << 16 (contract: widening is a
                     * shift; NO fp16 conversion anywhere in the default path) */
                    int16x4_t b = vreinterpret_s16_u16(vld1_u16(wr + k));
                    int32x4_t w32 = vshll_n_s16(b, 16);
                    float32x4_t wf = vreinterpretq_f32_s32(w32);
                    float32x4_t xf = vld1q_f32(xs + k);
                    acc4 = vmlaq_f32(acc4, wf, xf);
                }
                acc[r4] += vaddvq_f32(acc4);
            }
        }
        for (int r4 = 0; r4 < NN_F16_TILES; r4++) {
            const int r = rbase + r4;
            if (r < a->out) a->y[r] = acc[r4];
        }
    }
}

int nn_gemv_fp16_tiled_spin(float *y, const float *x, const void *Tt,
                            int in, int out, void *pw) {
    struct f16t_arg arg = { (const uint16_t *)Tt, x, in, out, 1, y };
    if (pw) {
        nn_pw_t *p = (nn_pw_t *)pw;
        arg.nth = nn_pw_threads(p);
        if (arg.nth > 1 && (size_t)out >= NN_F16_TILES * 2u) {
            nn_pw_begin(p, (size_t)arg.nth, f16t_rowblock, &arg);
            nn_pw_wait(p);
            return 0;
        }
    }
    f16t_rowblock(0, &arg);
    return 0;
}

/* two-column tiled gemv: w1+w3 in ONE pool phase (independent outputs;
   the moe's 3 phases/layer -> 2, halving the barrier count) */
struct f16t2_arg {
    const uint16_t *T1, *T2; const float *x;
    int in, out, nth; float *y1, *y2;
};

static void f16t2_rowblock(size_t p, void *arg) {
    struct f16t2_arg *a = arg;
    const int nkb = a->in / NN_F16_KB;
    const int nrbs = (a->out + NN_F16_TILES - 1) / NN_F16_TILES;
    const size_t sz = ((size_t)nrbs + (size_t)a->nth - 1) / (size_t)a->nth;
    const size_t rb0 = p * sz, rb1 = rb0 + sz < (size_t)nrbs ? rb0 + sz : (size_t)nrbs;
    for (size_t rbp = rb0; rbp < rb1; rbp++) {
        float acc1[NN_F16_TILES] = { 0, 0, 0, 0 }, acc2[NN_F16_TILES] = { 0, 0, 0, 0 };
        const int rbase = (int)rbp * NN_F16_TILES;
        for (int kb = 0; kb < nkb; kb++) {
            const size_t tbase = (size_t)rbp * nkb + kb;
            const uint16_t *t1 = a->T1 + tbase * NN_F16_TILES * NN_F16_KB;
            const uint16_t *t2 = a->T2 + tbase * NN_F16_TILES * NN_F16_KB;
            const float *xs = a->x + (size_t)kb * NN_F16_KB;
            for (int r4 = 0; r4 < NN_F16_TILES; r4++) {
                if (rbase + r4 >= a->out) break;
                const uint16_t *w1 = t1 + (size_t)r4 * NN_F16_KB;
                const uint16_t *w2 = t2 + (size_t)r4 * NN_F16_KB;
                float32x4_t a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0);
                for (int k = 0; k < NN_F16_KB; k += 4) {
                    float32x4_t xf = vld1q_f32(xs + k);
                    int32x4_t w1_32 = vshll_n_s16(vreinterpret_s16_u16(vld1_u16(w1 + k)), 16);
                    int32x4_t w2_32 = vshll_n_s16(vreinterpret_s16_u16(vld1_u16(w2 + k)), 16);
                    a1 = vmlaq_f32(a1, vreinterpretq_f32_s32(w1_32), xf);
                    a2 = vmlaq_f32(a2, vreinterpretq_f32_s32(w2_32), xf);
                }
                acc1[r4] += vaddvq_f32(a1);
                acc2[r4] += vaddvq_f32(a2);
            }
        }
        for (int r4 = 0; r4 < NN_F16_TILES; r4++) {
            const int r = rbase + r4;
            if (r < a->out) { a->y1[r] = acc1[r4]; a->y2[r] = acc2[r4]; }
        }
    }
}

/* two-column tiled gemv: one matrix, two token columns (weights read once -
   the continuous-decode win). Exact per-row order kept for each column. */
struct f16x_arg {
    const uint16_t *T; const float *x0, *x1;
    int in, out, nth; float *y0, *y1;
};
static void f16x_rowblock(size_t p, void *arg) {
    struct f16x_arg *a = arg;
    const int nkb = a->in / NN_F16_KB;
    const int nrbs = (a->out + NN_F16_TILES - 1) / NN_F16_TILES;
    const size_t sz = ((size_t)nrbs + (size_t)a->nth - 1) / (size_t)a->nth;
    const size_t rb0 = p * sz, rb1 = rb0 + sz < (size_t)nrbs ? rb0 + sz : (size_t)nrbs;
    for (size_t rbp = rb0; rbp < rb1; rbp++) {
        float acc0[NN_F16_TILES] = { 0, 0, 0, 0 }, acc1[NN_F16_TILES] = { 0, 0, 0, 0 };
        const int rbase = (int)rbp * NN_F16_TILES;
        for (int kb = 0; kb < nkb; kb++) {
            const size_t tbase = (size_t)rbp * nkb + kb;
            const size_t tmax = (size_t)nrbs * nkb;
            if (tbase + 1 < tmax) __builtin_prefetch(a->T + (tbase + 1) * NN_F16_TILES * NN_F16_KB, 0, 3);
            if (tbase + 2 < tmax) __builtin_prefetch(a->T + (tbase + 2) * NN_F16_TILES * NN_F16_KB, 0, 3);
            const uint16_t *t = a->T + tbase * NN_F16_TILES * NN_F16_KB;
            const float *x0 = a->x0 + (size_t)kb * NN_F16_KB;
            const float *x1 = a->x1 + (size_t)kb * NN_F16_KB;
            for (int r4 = 0; r4 < NN_F16_TILES; r4++) {
                if (rbase + r4 >= a->out) break;
                const uint16_t *wr = t + (size_t)r4 * NN_F16_KB;
                float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
                for (int k = 0; k < NN_F16_KB; k += 4) {
                    int16x4_t b = vreinterpret_s16_u16(vld1_u16(wr + k));
                    float32x4_t wf = vreinterpretq_f32_s32(vshll_n_s16(b, 16));
                    c0 = vmlaq_f32(c0, wf, vld1q_f32(x0 + k));
                    c1 = vmlaq_f32(c1, wf, vld1q_f32(x1 + k));
                }
                acc0[r4] += vaddvq_f32(c0);
                acc1[r4] += vaddvq_f32(c1);
            }
        }
        for (int r4 = 0; r4 < NN_F16_TILES; r4++) {
            const int r = rbase + r4;
            if (r < a->out) { a->y0[r] = acc0[r4]; a->y1[r] = acc1[r4]; }
        }
    }
}
int nn_gemv_bf16_tiled_spin2x(float *y0, float *y1,
                              const float *x0, const float *x1,
                              const void *T, int in, int out, void *pw) {
    struct f16x_arg arg = { T, x0, x1, in, out, 1, y0, y1 };
    if (pw) {
        nn_pw_t *p = (nn_pw_t *)pw;
        arg.nth = nn_pw_threads(p);
        if (arg.nth > 1 && (size_t)out >= NN_F16_TILES * 2u) {
            nn_pw_begin(p, (size_t)arg.nth, f16x_rowblock, &arg);
            nn_pw_wait(p);
            return 0;
        }
    }
    f16x_rowblock(0, &arg);
    return 0;
}
/* ---- NN_F16MAC: explicit fp16-accumulate kernels (opt-in; 8-wide fp16
   FMLA ~2x the f32-fmla MAC rate - the compute-bound decode's lever).
   f16-accumulate semantics (llama.cpp-f16-class drift, documented). ---- */
struct f16m_arg { const nn_f16_t *T; const nn_f16_t *x; int in, out, nth; float *y; };
static void f16m_rowblock(size_t p, void *arg) {
    struct f16m_arg *a = arg;
    const int nkb = a->in / NN_F16_KB;
    const int nrbs = (a->out + NN_F16_TILES - 1) / NN_F16_TILES;
    const size_t sz = ((size_t)nrbs + (size_t)a->nth - 1) / (size_t)a->nth;
    const size_t rb0 = p * sz, rb1 = rb0 + sz < (size_t)nrbs ? rb0 + sz : (size_t)nrbs;
    float16x8_t acc[NN_F16_TILES];
    for (size_t rbp = rb0; rbp < rb1; rbp++) {
        for (int r4 = 0; r4 < NN_F16_TILES; r4++) acc[r4] = vdupq_n_f16(0.0f);
        const int rbase = (int)rbp * NN_F16_TILES;
        for (int kb = 0; kb < nkb; kb++) {
            const size_t tbase = (size_t)rbp * nkb + kb;
            if (tbase + 1 < (size_t)nrbs * nkb)
                __builtin_prefetch(a->T + (tbase + 1) * NN_F16_TILES * NN_F16_KB, 0, 3);
            const nn_f16_t *t = a->T + tbase * NN_F16_TILES * NN_F16_KB;
            const nn_f16_t *xh = a->x + (size_t)kb * NN_F16_KB;
            for (int r4 = 0; r4 < NN_F16_TILES; r4++) {
                if (rbase + r4 >= a->out) break;
                const nn_f16_t *wr = t + (size_t)r4 * NN_F16_KB;
                for (int k = 0; k < NN_F16_KB; k += 8)
                    acc[r4] = vfmaq_f16(acc[r4],
                        vld1q_f16((const float16_t *)(wr + k)),
                        vld1q_f16((const float16_t *)(xh + k)));
            }
        }
        for (int r4 = 0; r4 < NN_F16_TILES; r4++) {
            const int r = rbase + r4;
            if (r < a->out) {
                float32x4_t f = vaddq_f32(vcvt_f32_f16(vget_low_f16(acc[r4])),
                                          vcvt_f32_f16(vget_high_f16(acc[r4])));
                a->y[r] = vaddvq_f32(f);
            }
        }
    }
}
/* F16MAC 2x: fp16-accumulate, one matrix, two token columns (the dual's
   compute+traffic lever: 8-wide f16 FMA x2 columns). */
struct f16mx_arg { const nn_f16_t *T; const nn_f16_t *x0, *x1;
                    int in, out, nth; float *y0, *y1; };
static void f16mx_rowblock(size_t p, void *arg) {
    struct f16mx_arg *a = arg;
    const int nkb = a->in / NN_F16_KB;
    const int nrbs = (a->out + NN_F16_TILES - 1) / NN_F16_TILES;
    const size_t sz = ((size_t)nrbs + (size_t)a->nth - 1) / (size_t)a->nth;
    const size_t rb0 = p * sz, rb1 = rb0 + sz < (size_t)nrbs ? rb0 + sz : (size_t)nrbs;
    float16x8_t acc0[NN_F16_TILES], acc1[NN_F16_TILES];
    for (size_t rbp = rb0; rbp < rb1; rbp++) {
        for (int r4 = 0; r4 < NN_F16_TILES; r4++) { acc0[r4] = vdupq_n_f16(0.0f); acc1[r4] = vdupq_n_f16(0.0f); }
        const int rbase = (int)rbp * NN_F16_TILES;
        for (int kb = 0; kb < nkb; kb++) {
            const size_t tbase = (size_t)rbp * nkb + kb;
            if (tbase + 1 < (size_t)nrbs * nkb)
                __builtin_prefetch(a->T + (tbase + 1) * NN_F16_TILES * NN_F16_KB, 0, 3);
            const nn_f16_t *t = a->T + tbase * NN_F16_TILES * NN_F16_KB;
            const nn_f16_t *xh0 = a->x0 + (size_t)kb * NN_F16_KB;
            const nn_f16_t *xh1 = a->x1 + (size_t)kb * NN_F16_KB;
            for (int r4 = 0; r4 < NN_F16_TILES; r4++) {
                if (rbase + r4 >= a->out) break;
                const nn_f16_t *wr = t + (size_t)r4 * NN_F16_KB;
                for (int k = 0; k < NN_F16_KB; k += 8) {
                    float16x8_t w = vld1q_f16((const float16_t *)(wr + k));
                    acc0[r4] = vfmaq_f16(acc0[r4], w, vld1q_f16((const float16_t *)(xh0 + k)));
                    acc1[r4] = vfmaq_f16(acc1[r4], w, vld1q_f16((const float16_t *)(xh1 + k)));
                }
            }
        }
        for (int r4 = 0; r4 < NN_F16_TILES; r4++) {
            const int r = rbase + r4;
            if (r < a->out) {
                float32x4_t f0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(acc0[r4])),
                                            vcvt_f32_f16(vget_high_f16(acc0[r4])));
                float32x4_t f1 = vaddq_f32(vcvt_f32_f16(vget_low_f16(acc1[r4])),
                                            vcvt_f32_f16(vget_high_f16(acc1[r4])));
                a->y0[r] = vaddvq_f32(f0);
                a->y1[r] = vaddvq_f32(f1);
            }
        }
    }
}
int nn_gemv_f16mac_spin2x(float *y0, float *y1,
                          const nn_f16_t *x0, const nn_f16_t *x1,
                          const void *T, int in, int out, void *pw) {
    struct f16mx_arg arg = { (const nn_f16_t *)T, x0, x1, in, out, 1, y0, y1 };
    if (pw) {
        nn_pw_t *p = (nn_pw_t *)pw;
        arg.nth = nn_pw_threads(p);
        if (arg.nth > 1 && (size_t)out >= NN_F16_TILES * 2u) {
            nn_pw_begin(p, (size_t)arg.nth, f16mx_rowblock, &arg);
            nn_pw_wait(p);
            return 0;
        }
    }
    f16mx_rowblock(0, &arg);
    return 0;
}
/* TILED-Q8 (NN_Q8 fast path, iter 42): int8 4x64 tiles + per-block f32
   scales; sdot row-split kernel on the spin pool. Traffic 2.78GB ->
   0.58GB per 1.5B token (explicit opt-in - the single-stream DRAM wall).
   The activation x is block-quantized per call; the per-row accumulation
   is sequential over kb (per-row order preserved: acc += sw*sx*sdot). */
struct q8t_arg { const int8_t *T; const float *S; const int8_t *x8;
                 const float *xsc; int in, out, nkb, nth; float *y; };
static void q8t_rowblock(size_t p, void *arg) {
    struct q8t_arg *a = arg;
    const int nkb = a->nkb;
    const int nrbs = (a->out + 3) / 4;
    const size_t sz = ((size_t)nrbs + (size_t)a->nth - 1) / (size_t)a->nth;
    const size_t rb0 = p * sz, rb1 = rb0 + sz < (size_t)nrbs ? rb0 + sz : (size_t)nrbs;
    for (size_t rbp = rb0; rbp < rb1; rbp++) {
        float acc[4] = { 0, 0, 0, 0 };
        const int rbase = (int)rbp * 4;
        for (int kb = 0; kb < nkb; kb++) {
            const int8_t *t = a->T + ((size_t)rbp * nkb + kb) * 128;
            const float *s4 = a->S + ((size_t)rbp * nkb + kb) * 4;
            const int8_t *x8 = a->x8 + (size_t)kb * 32;
            const float sx = a->xsc[kb];
            for (int r4 = 0; r4 < 4; r4++) {
                if (rbase + r4 >= a->out) break;
                const int8_t *wr = t + r4 * 32;
                int32x4_t k0 = vdupq_n_s32(0), k1 = vdupq_n_s32(0);
                k0 = vdotq_s32(k0, vld1q_s8(wr), vld1q_s8(x8));
                k1 = vdotq_s32(k1, vld1q_s8(wr + 16), vld1q_s8(x8 + 16));
                const int32_t s = k0[0] + k0[1] + k0[2] + k0[3] + k1[0] + k1[1] + k1[2] + k1[3];
                acc[r4] += s4[r4] * sx * (float)s;
            }
        }
        for (int r4 = 0; r4 < 4; r4++) {
            const int r = rbase + r4;
            if (r < a->out) a->y[r] = acc[r4];
        }
    }
}
static void f32_to_q8block(const float *x, int n, int8_t *x8, float *xsc) {
    const int nb = n / 32;
    for (int kb = 0; kb < nb; kb++) {
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) { float f = fabsf(x[kb*32+i]); if (f > amax) amax = f; }
        float d = amax / 127.0f; if (d == 0) d = 1e-12f;
        xsc[kb] = d;
        for (int i = 0; i < 32; i++) {
            float v = x[kb*32+i] / d;
            int q = (int)lrintf(v); if (q > 127) q = 127; if (q < -128) q = -128;
            x8[kb*32+i] = (int8_t)q;
        }
    }
}
int nn_repack_q8_tiles(const uint16_t *src, int8_t *tq, float *qs,
                       int in, int out) {
    const int nb = in / 32;
    const int nrbs = (out + 3) / 4;
    for (int rb = 0; rb < nrbs; rb++)
        for (int kb = 0; kb < nb; kb++)
            for (int r4 = 0; r4 < 4; r4++) {
                const int r = rb * 4 + r4;
                if (r >= out) continue;
                const uint16_t *row = src + (size_t)r * in + kb * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) {
                    union { uint32_t u; float f; } v;
                    v.u = (uint32_t)row[i] << 16;
                    float f = fabsf(v.f); if (f > amax) amax = f;
                }
                float d = amax / 127.0f; if (d == 0) d = 1e-12f;
                qs[((size_t)rb * nb + kb) * 4 + r4] = d;
                int8_t *tt = tq + (((size_t)rb * nb + kb) * 4 + r4) * 32;
                for (int i = 0; i < 32; i++) {
                    union { uint32_t u; float f; } v;
                    v.u = (uint32_t)row[i] << 16;
                    float f = v.f / d;
                    int q = (int)lrintf(f); if (q > 127) q = 127; if (q < -128) q = -128;
                    tt[i] = (int8_t)q;
                }
            }
    return 0;
}
/* W1: k_attn_decode_f16kv - f32-accumulated NEON dot over f16 KV rows.
 * Scores for one (q-head x KV range): q is f32, k row is f16 (KV cache
 * stored f16 = 2x traffic saving at long ctx, llama's default class).
 * f16->f32 widening is exact (bit-shift), the dot accumulates in f32 with
 * 4x unrolled NEON FMAs - TOLERANCE-class (re-pins the decode gate cases
 * that use NN_KV16; the f32-KV contract path stays the authority).
 * NN_KV16 is opt-in at this stage (W1 first step); d1800 is the play. */

/* s = dot(q_f32[hd], k_f16[hd]) in f32 (4x NEON unroll + scalar tail). */
/* C1/W3-lite: f32 x f32 NEON dot with 4-wide FMA accumulation -
 * TOLERANCE-class attention score kernel (the contract path keeps
 * nn_dot4's f64 lanes; this one trades the 4 FLOP/cycle f64 dot for the
 * 16 FLOP/cycle f32 FMA, same per-lane iteration order => deterministic). */
float nn_dot_f32(const float *x, const float *w, int n) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t xv = vld1q_f32(x + i);
        float32x4_t wv = vld1q_f32(w + i);
        acc = vmlaq_f32(acc, xv, wv);
    }
    float s = vaddvq_f32(acc);
    for (; i < n; i++) s += x[i] * w[i];
    return s;
}

float nn_dot_f32_f16(const float *q, const uint16_t *k, int hd) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= hd; i += 4) {
        float32x4_t qf = vld1q_f32(q + i);
        uint16x4_t kh = vld1_u16(k + i);
        float32x4_t kf = vcvt_f32_f16(vreinterpret_f16_u16(kh));
        acc = vmlaq_f32(acc, qf, kf);
    }
    float s = vaddvq_f32(acc);
    /* f16 -> f32 is an exact bit expansion (IEEE half -> single) */
    for (; i < hd; i++) {
        const uint32_t u = (uint32_t)k[i];
        const uint32_t sign = (u & 0x8000u) << 16;
        const uint32_t exp = (u >> 10) & 0x1Fu;
        const uint32_t man = u & 0x3FFu;
        uint32_t f;
        if (exp == 0) {
            if (man == 0) f = sign;                       /* +/-0 */
            else {                                        /* subnormal */
                uint32_t m = man;
                int e = -14;
                while ((m & 0x400u) == 0) { m <<= 1; e--; }
                m &= 0x3FFu;
                f = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
            }
        } else if (exp == 0x1F) f = sign | 0x7F800000u | (man << 13);
        else f = sign | ((exp + 112u) << 23) | (man << 13);
        float v;
        memcpy(&v, &f, sizeof v);
        s += q[i] * v;
    }
    return s;
}

/* q8t 2x: one int8 matrix, two token columns (dual's read-once + the
   Q8 traffic) - system-level push after iter 43's single parity-ahead. */
struct q8t2_arg { const int8_t *T; const float *S; const int8_t *x80, *x81;
                  const float *xs0, *xs1; int in, out, nkb, nth; float *y0, *y1; };
static void q8t2_rowblock(size_t p, void *arg) {
    struct q8t2_arg *a = arg;
    const int nkb = a->nkb;
    const int nrbs = (a->out + 3) / 4;
    const size_t sz = ((size_t)nrbs + (size_t)a->nth - 1) / (size_t)a->nth;
    const size_t rb0 = p * sz, rb1 = rb0 + sz < (size_t)nrbs ? rb0 + sz : (size_t)nrbs;
    for (size_t rbp = rb0; rbp < rb1; rbp++) {
        float acc0[4] = { 0, 0, 0, 0 }, acc1[4] = { 0, 0, 0, 0 };
        const int rbase = (int)rbp * 4;
        for (int kb = 0; kb < nkb; kb++) {
            const int8_t *t = a->T + ((size_t)rbp * nkb + kb) * 128;
            const float *s4 = a->S + ((size_t)rbp * nkb + kb) * 4;
            const int8_t *x0 = a->x80 + (size_t)kb * 32;
            const int8_t *x1 = a->x81 + (size_t)kb * 32;
            const float sx0 = a->xs0[kb], sx1 = a->xs1[kb];
            for (int r4 = 0; r4 < 4; r4++) {
                if (rbase + r4 >= a->out) break;
                const int8_t *wr = t + r4 * 32;
                int32x4_t k0 = vdupq_n_s32(0), k1 = vdupq_n_s32(0);
                int32x4_t m0 = vdupq_n_s32(0), m1 = vdupq_n_s32(0);
                k0 = vdotq_s32(k0, vld1q_s8(wr), vld1q_s8(x0));
                k1 = vdotq_s32(k1, vld1q_s8(wr + 16), vld1q_s8(x0 + 16));
                m0 = vdotq_s32(m0, vld1q_s8(wr), vld1q_s8(x1));
                m1 = vdotq_s32(m1, vld1q_s8(wr + 16), vld1q_s8(x1 + 16));
                const int32_t s0 = k0[0]+k0[1]+k0[2]+k0[3]+k1[0]+k1[1]+k1[2]+k1[3];
                const int32_t s1 = m0[0]+m0[1]+m0[2]+m0[3]+m1[0]+m1[1]+m1[2]+m1[3];
                acc0[r4] += s4[r4] * sx0 * (float)s0;
                acc1[r4] += s4[r4] * sx1 * (float)s1;
            }
        }
        for (int r4 = 0; r4 < 4; r4++) {
            const int r = rbase + r4;
            if (r < a->out) { a->y0[r] = acc0[r4]; a->y1[r] = acc1[r4]; }
        }
    }
}
/* A5: nn_gemv_q8t_* quantize the input into FIXED stack buffers
 * (x8[16384] = in<=16384, xsc[512] = in/32<=512). Any model with a
 * projection input dim > 16384 (e.g. Qwen2.5-7B FF=18944 feeding w2)
 * used to smash the stack. Now: refuse %32!=0 loudly (block grid), and
 * heap-allocate the scratch for big dims (in > 16384). */
#define NN_Q8T_MAX_IN 16384
static int q8t_prep(const float *x, int in, int8_t **x8, float **xsc,
                    int8_t *x8stk, float *xscstk) {
    if (in <= 0 || in % 32) {
        fprintf(stderr,
                "mac_accel: q8t gemv refused in=%d (require in%%32==0)"
                "\n", in);
        return -1;
    }
    if (in > NN_Q8T_MAX_IN) {
        *x8 = malloc((size_t)in);
        *xsc = malloc((size_t)(in / 32) * sizeof(float));
        if (!*x8 || !*xsc) {
            fprintf(stderr, "mac_accel: q8t gemv oom scratch in=%d\n", in);
            free(*x8); free(*xsc);
            return -1;
        }
    } else {
        *x8 = x8stk;
        *xsc = xscstk;
    }
    f32_to_q8block(x, in, *x8, *xsc);
    return 0;
}
static void q8t_release(int8_t *x8, float *xsc, int in) {
    if (in > NN_Q8T_MAX_IN) { free(x8); free(xsc); }
}


/* W5a: f32 x, quantized ONCE, applied to q|k|v tiles in ONE pool phase.
 * Output layout: y0 = q [out0], y1 = k [out1], y2 = v [out2]; the three
 * matrices share the SAME activation row x. Each worker takes a contiguous
 * run of 4-row blocks across the CONCATENATED output (out0+out1+out2),
 * so the row-slicing is uniform (same per-row kb order -> bit-identical
 * to the 3-phase sequence, gates must not move). */
typedef struct {
    const int8_t *Tq, *Tk, *Tv; const float *Sq, *Sk, *Sv;
    const int8_t *x8; const float *xsc;
    int in, out0, out1, out2, nkb, nth;
    float *y0, *y1, *y2;
} q8t3_arg;

static void q8t3_rowblock(size_t p, void *arg) {
    const q8t3_arg *a = arg;
    const int tot = a->out0 + a->out1 + a->out2;
    const int nrbs = (tot + 3) / 4;
    const size_t sz = ((size_t)nrbs + (size_t)a->nth - 1) / (size_t)a->nth;
    const size_t rb0 = p * sz, rb1 = rb0 + sz < (size_t)nrbs ? rb0 + sz : (size_t)nrbs;
    for (size_t rbp = rb0; rbp < rb1; rbp++) {
        const int rbase = (int)rbp * 4;
        for (int rr = 0; rr < 4; rr++) {
            const int r = rbase + rr;
            if (r >= tot) break;
            /* select the matrix segment for output row r */
            const int8_t *T; const float *S; float *y;
            int orow = r;                    /* row within its segment */
            if (r < a->out0) { T = a->Tq; S = a->Sq; y = a->y0; }
            else if (r < a->out0 + a->out1) {
                T = a->Tk; S = a->Sk; y = a->y1; orow = r - a->out0;
            } else {
                T = a->Tv; S = a->Sv; y = a->y2; orow = r - a->out0 - a->out1;
            }
            const int rb = orow / 4, r4 = orow % 4;
            const int nb = a->nkb;
            float acc = 0.0f;
            for (int kb = 0; kb < nb; kb++) {
                const int8_t *t = T + ((size_t)rb * nb + kb) * 128 + r4 * 32;
                const float s4 = S[((size_t)rb * nb + kb) * 4 + r4];
                const int8_t *x8 = a->x8 + (size_t)kb * 32;
                int32x4_t k0 = vdupq_n_s32(0), k1 = vdupq_n_s32(0);
                k0 = vdotq_s32(k0, vld1q_s8(t), vld1q_s8(x8));
                k1 = vdotq_s32(k1, vld1q_s8(t + 16), vld1q_s8(x8 + 16));
                const int32_t s = k0[0]+k0[1]+k0[2]+k0[3]+k1[0]+k1[1]+k1[2]+k1[3];
                acc += s4 * a->xsc[kb] * (float)s;
            }
            y[orow] = acc;
        }
    }
}

int nn_gemv_q8t3_spin(float *y0, float *y1, float *y2, const float *x,
                      const void *Tq, const void *Sq,
                      const void *Tk, const void *Sk,
                      const void *Tv, const void *Sv,
                      int in, int out0, int out1, int out2, void *pw) {
    if (in <= 0 || in % 32 || out0 % 4 || out1 % 4 || out2 % 4) return -1;
    const int nb = in / 32;
    int8_t *x8 = malloc((size_t)nb * 32);
    float *xsc = malloc((size_t)nb * sizeof(float));
    if (!x8 || !xsc) { free(x8); free(xsc); return -1; }
    f32_to_q8block(x, in, x8, xsc);
    q8t3_arg arg = { (const int8_t *)Tq, (const int8_t *)Tk, (const int8_t *)Tv,
                     (const float *)Sq, (const float *)Sk, (const float *)Sv,
                     x8, xsc, in, out0, out1, out2, nb, 1, y0, y1, y2 };
    if (pw) {
        nn_pw_t *p = (nn_pw_t *)pw;
        arg.nth = nn_pw_threads(p);
        if (arg.nth > 1 && (size_t)(out0 + out1 + out2) >= 4u * arg.nth) {
            nn_pw_begin(p, (size_t)arg.nth, q8t3_rowblock, &arg);
            nn_pw_wait(p);
            free(x8); free(xsc);
            return 0;
        }
    }
    q8t3_rowblock(0, &arg);
    free(x8); free(xsc);
    return 0;
}

/* W4: k_gemm_q8_i8mm - prefill/GEMM int8 path on the RESIDENT 4-row q8
 * tiles, using i8mm SMMLA (vmmlaq_s32, available on M4). Layout per tile
 * (rb,kb): 4 rows x KB=32 columns: tq[((rb*nb+kb)*4+r4)*32 + i], with
 * f32 block scales qs[((rb*nb+kb)*4+r4)]. The activation X (T x in) is
 * quantized per 32-block once per call - same contract as f32_to_q8block.
 *
 * SMMLA tile: vmmlaq_s32(acc, a, b) accumulates a 2x2 (rows0|1 x cols0|1)
 * int8 dot per 8-element chunk, using a = 2 rows of 8 and b = 2 cols of 8.
 * For one 4-row x 32-kb output tile we do:
 *   for kb: load xq[kb*32..+31] as two 16-byte halves (c0=cols0..7, c1=8..15,
 *   c2=16..23, c3=24..31);
 *   acc0 = SMMLA(row0,row1 x c0,c1) -> [r0c0 r1c0 r0c1 r1c1]
 *   acc1 = SMMLA(row2,row3 x c0,c1)
 *   acc2 = SMMLA(row0,row1 x c2,c3)
 *   acc3 = SMMLA(row2,row3 x c2,c3)
 *   acc[4] += scale[row] * xscale[kb] * int(accX lane)
 * ACROSS KBs, accumulation order per output row is kb-major (0..nb), and
 * within a kb the 4 lanes of SMMLA reduce in hardware order - the same
 * per-row block order as the q8t gemv (tolerance-class; same re-pin). */
#if defined(__ARM_NEON) && defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
int nn_gemm_q8t_i8mm(float *Y, const float *X, const void *Tq, const void *Sq,
                     int in, int out, int T) {
    if (in <= 0 || in % 32 || out <= 0 || out % 4 || T <= 0) return -1;
    const int nb = in / 32;
    const int nrbs = out / 4;
    /* activation quant scratch: per token per kb one block of 32 int8 + f32
     * scale; two tokens buffered for the pair-SMMLA (N=2 output cols). */
    int8_t *xq = malloc(2u * (size_t)nb * 32 * sizeof(int8_t));
    float *xsc = malloc(2u * (size_t)nb * sizeof(float));
    if (!xq || !xsc) { free(xq); free(xsc); return -1; }
    for (int t = 0; t < T; t += 2) {
        const int tn = (t + 1 < T) ? 2 : 1;   /* 2 or 1 tokens this pass */
        const float *xt = X + (size_t)t * in;
        const float *xtp = tn == 2 ? X + (size_t)(t + 1) * in : NULL;
        int8_t *xqa = xq, *xqb = xq + (size_t)nb * 32;
        float *xsa = xsc, *xsb = xsc + (size_t)nb;
        for (int kb = 0; kb < nb; kb++) {
            for (int ti = 0; ti < tn; ti++) {
                const float *xp = ti == 0 ? xt : xtp;
                int8_t *xqo = ti == 0 ? xqa : xqb;
                float *xso = ti == 0 ? xsa : xsb;
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) {
                    float f = fabsf(xp[kb * 32 + i]);
                    if (f > amax) amax = f;
                }
                float d = amax / 127.0f;
                if (d == 0) d = 1e-12f;
                xso[kb] = d;
                for (int i = 0; i < 32; i++) {
                    float v = xp[kb * 32 + i] / d;
                    int q = (int)lrintf(v);
                    if (q > 127) q = 127;
                    if (q < -128) q = -128;
                    xqo[kb * 32 + i] = (int8_t)q;
                }
            }
        }
        for (int rb = 0; rb < nrbs; rb++) {
            float accA[4] = { 0, 0, 0, 0 }, accB[4] = { 0, 0, 0, 0 };
            for (int kb = 0; kb < nb; kb++) {
                const int8_t *tile = (const int8_t *)Tq
                    + (((size_t)rb * nb + kb) * 4) * 32;
                const float *sc = (const float *)Sq
                    + (((size_t)rb * nb + kb) * 4);
                /* b-vector holds 8 k of token A in low, token B in high:
                 * SMMLA lanes = [rA.cA(t), rA.cB(t+1), rB.cA(t), rB.cB(t+1)] */
                for (int c = 0; c < 4; c++) {
                    int8x16_t xv = tn == 2
                        ? vcombine_s8(vld1_s8(xqa + kb * 32 + c * 8),
                                      vld1_s8(xqb + kb * 32 + c * 8))
                        : vcombine_s8(vld1_s8(xqa + kb * 32 + c * 8),
                                      vld1_s8(xqa + kb * 32 + c * 8));
                    /* rows 0,1 (tile octets 0,1 at offset c*8) */
                    int8x16_t a01 = vcombine_s8(vld1_s8(tile + c * 8),
                                                vld1_s8(tile + 32 + c * 8));
                    /* rows 2,3 */
                    int8x16_t a23 = vcombine_s8(vld1_s8(tile + 64 + c * 8),
                                                vld1_s8(tile + 96 + c * 8));
                    int32x4_t q01 = vmmlaq_s32(vdupq_n_s32(0), a01, xv);
                    int32x4_t q23 = vmmlaq_s32(vdupq_n_s32(0), a23, xv);
                    const float sxA = xsa[kb], sxB = xsb[kb];
                    accA[0] += sc[0] * sxA * (float)vgetq_lane_s32(q01, 0);
                    accB[0] += sc[0] * sxB * (float)vgetq_lane_s32(q01, 1);
                    accA[1] += sc[1] * sxA * (float)vgetq_lane_s32(q01, 2);
                    accB[1] += sc[1] * sxB * (float)vgetq_lane_s32(q01, 3);
                    accA[2] += sc[2] * sxA * (float)vgetq_lane_s32(q23, 0);
                    accB[2] += sc[2] * sxB * (float)vgetq_lane_s32(q23, 1);
                    accA[3] += sc[3] * sxA * (float)vgetq_lane_s32(q23, 2);
                    accB[3] += sc[3] * sxB * (float)vgetq_lane_s32(q23, 3);
                }
            }
            float *yA = Y + ((size_t)t + 0) * out + (size_t)rb * 4;
            float *yB = Y + ((size_t)t + 1) * out + (size_t)rb * 4;
            for (int r4 = 0; r4 < 4; r4++) {
                yA[r4] = accA[r4];
                if (tn == 2) yB[r4] = accB[r4];
            }
        }
    }
    free(xq); free(xsc);
    return 0;
}

/* W4-real: block_q8_0x4 INTERLEAVED 4x8 tiles (llama's layout) + i8mm GEMM.
 * Layout per (rb,kb): qs[(c*32)+(r*8)+i] = k-chunk c, row r, elem i; scales
 * d[4] f32 (same d=amax/127, lrintf block math as nn_repack_q8_tiles). */
int nn_repack_q8_tiles_4x8(const uint16_t *src, int8_t *tq, float *qs,
                           int in, int out) {
    if (in % 32 || out % 4) return -1;
    const int nb = in / 32;
    const int nrbs = out / 4;
    for (int rb = 0; rb < nrbs; rb++) {
        for (int kb = 0; kb < nb; kb++) {
            const int8_t *base = tq + ((size_t)rb * nb + kb) * 128;
            float *sbase = qs + ((size_t)rb * nb + kb) * 4;
            for (int r4 = 0; r4 < 4; r4++) {
                const int r = rb * 4 + r4;
                const uint16_t *row = src + (size_t)r * in + kb * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) {
                    union { uint32_t u; float f; } v;
                    v.u = (uint32_t)row[i] << 16;
                    float f = fabsf(v.f);
                    if (f > amax) amax = f;
                }
                float d = amax / 127.0f;
                if (d == 0) d = 1e-12f;
                sbase[r4] = d;
            }
            for (int c = 0; c < 4; c++)
                for (int r4 = 0; r4 < 4; r4++) {
                    const int r = rb * 4 + r4;
                    const uint16_t *row = src + (size_t)r * in + kb * 32;
                    const float inv = 1.0f / sbase[r4];
                    int8_t *dst = (int8_t *)(void *)(base + c * 32 + r4 * 8);
                    for (int i = 0; i < 8; i++) {
                        union { uint32_t u; float f; } v;
                        v.u = (uint32_t)row[c * 8 + i] << 16;
                        const float qv = v.f * inv;
                        int q = (int)lrintf(qv);
                        if (q > 127) q = 127;
                        if (q < -128) q = -128;
                        dst[i] = (int8_t)q;
                    }
                }
        }
    }
    return 0;
}

int nn_gemm_q8t_i8x8(float *Y, const float *X, const void *Tq, const void *Sq,
                     int in, int out, int T) {
    if (in <= 0 || in % 32 || out <= 0 || out % 4 || T <= 0) return -1;
    const int nb = in / 32;
    const int nrbs = out / 4;
    int8_t *xq = malloc((size_t)nb * 32);
    float *xsc = malloc((size_t)nb * sizeof(float));
    if (!xq || !xsc) { free(xq); free(xsc); return -1; }
    for (int t = 0; t < T; t++) {
        const float *xt = X + (size_t)t * in;
        for (int kb = 0; kb < nb; kb++) {
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                float f = fabsf(xt[kb * 32 + i]);
                if (f > amax) amax = f;
            }
            float d = amax / 127.0f;
            if (d == 0) d = 1e-12f;
            xsc[kb] = d;
            for (int i = 0; i < 32; i++) {
                float v = xt[kb * 32 + i] / d;
                int q = (int)lrintf(v);
                if (q > 127) q = 127;
                if (q < -128) q = -128;
                xq[kb * 32 + i] = (int8_t)q;
            }
        }
        float *yt = Y + (size_t)t * out;
        for (int rb = 0; rb < nrbs; rb++) {
            float acc[4] = { 0, 0, 0, 0 };
            for (int kb = 0; kb < nb; kb++) {
                const int8_t *base = (const int8_t *)Tq
                    + ((size_t)rb * nb + kb) * 128;
                const float *sc = (const float *)Sq
                    + ((size_t)rb * nb + kb) * 4;
                const int8_t *xr = xq + kb * 32;
                int32x4_t s01 = vdupq_n_s32(0), s23 = vdupq_n_s32(0);
                for (int c = 0; c < 4; c++) {
                    int8x16_t a01 = vcombine_s8(vld1_s8(base + c * 32),
                                                vld1_s8(base + c * 32 + 8));
                    int8x16_t a23 = vcombine_s8(vld1_s8(base + c * 32 + 16),
                                                vld1_s8(base + c * 32 + 24));
                    int8x16_t xv = vcombine_s8(vld1_s8(xr + c * 8),
                                               vld1_s8(xr + c * 8));
                    s01 = vmmlaq_s32(s01, a01, xv);
                    s23 = vmmlaq_s32(s23, a23, xv);
                }
                /* b-halves duplicate the SAME x -> lanes [r0k, r0k, r1k, r1k]
                 * for s01 and [r2k, r2k, r3k, r3k] for s23: use ONE lane each. */
                const float sx = xsc[kb];
                acc[0] += sc[0] * sx * (float)vgetq_lane_s32(s01, 0);
                acc[1] += sc[1] * sx * (float)vgetq_lane_s32(s01, 2);
                acc[2] += sc[2] * sx * (float)vgetq_lane_s32(s23, 0);
                acc[3] += sc[3] * sx * (float)vgetq_lane_s32(s23, 2);
            }
            for (int r4 = 0; r4 < 4; r4++) yt[(size_t)rb * 4 + r4] = acc[r4];
        }
    }
    free(xq); free(xsc);
    return 0;
}
/* P5 (llama sdot-lane pattern, verified vs scalar q8 ref): 4x4 q8 GEMM with
 * BOTH operands repacked SMMLA-ready: per (4-row/col tile, 32-k block):
 * 8 vecs of [r0: k(vc*4..vc*4+3) | r1: .. | r2 | r3]  (128B) + 4 f32
 * scales per (row, block). Kernel: vdotq_laneq_s32, lane = output col.
 * Throughput ~310 GMAC/s @1 thread on M4 (vs ~60 for the old i8mm path). */
int nn_repack_q8_tiles_sdot(const uint16_t *src, int8_t *tq, float *qs,
                            int in, int out) {
    if (in % 32 || out % 4) return -1;
    const int nb = in / 32;
    for (int rb = 0; rb < out / 4; rb++)
        for (int kb = 0; kb < nb; kb++) {
            int8_t *base = tq + ((size_t)rb * nb + kb) * 128;
            float *sbase = qs + ((size_t)rb * nb + kb) * 4;
            for (int r4 = 0; r4 < 4; r4++) {
                const int r = rb * 4 + r4;
                const uint16_t *row = src + (size_t)r * in + kb * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) {
                    union { uint32_t u; float f; } v;
                    v.u = (uint32_t)row[i] << 16;
                    float f = fabsf(v.f);
                    if (f > amax) amax = f;
                }
                float d = amax / 127.0f;
                if (d == 0) d = 1e-12f;
                sbase[r4] = d;
                const float inv = 1.0f / d;
                for (int vc = 0; vc < 8; vc++) {
                    int8_t *v = base + vc * 16 + r4 * 4;
                    for (int ki = 0; ki < 4; ki++) {
                        union { uint32_t u; float f; } w;
                        w.u = (uint32_t)row[vc * 4 + ki] << 16;
                        int q = (int)lrintf(w.f * inv);
                        if (q > 127) q = 127;
                        if (q < -128) q = -128;
                        v[ki] = (int8_t)q;
                    }
                }
            }
        }
    return 0;
}

int nn_gemm_q8t_sdot4x4(float *Y, const float *X, const void *Tq,
                        const void *Sq, int in, int out, int T) {
    if (in % 32 || out % 4 || T % 4 || T <= 0) return -1;
    const int nb = in / 32;
    const int tiles = T / 4;
    /* activation scratch: AQ4 (tiles*nb*128) + xsc (T*nb) */
    int8_t *Aq4 = malloc((size_t)tiles * nb * 128);
    float *xsc = malloc((size_t)T * nb * sizeof(float));
    if (!Aq4 || !xsc) { free(Aq4); free(xsc); return -1; }
    for (int mt = 0; mt < tiles; mt++)
        for (int kb = 0; kb < nb; kb++) {
            int8_t *abase = Aq4 + ((size_t)mt * nb + kb) * 128;
            for (int r = 0; r < 4; r++) {
                const float *xt = X + (size_t)(mt * 4 + r) * in + kb * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) {
                    float f = fabsf(xt[i]);
                    if (f > amax) amax = f;
                }
                float d = amax / 127.0f;
                if (d == 0) d = 1e-12f;
                xsc[(size_t)(mt * 4 + r) * nb + kb] = d;
                const float inv = 1.0f / d;
                for (int vc = 0; vc < 8; vc++) {
                    int8_t *v = abase + vc * 16 + r * 4;
                    for (int ki = 0; ki < 4; ki++) {
                        int q = (int)lrintf(xt[vc * 4 + ki] * inv);
                        if (q > 127) q = 127;
                        if (q < -128) q = -128;
                        v[ki] = (int8_t)q;
                    }
                }
            }
        }
    const int8_t *Tq8 = (const int8_t *)Tq;
    const float *Sqf = (const float *)Sq;
    for (int mt = 0; mt < tiles; mt++)
        for (int jt = 0; jt < out / 4; jt++) {
            float out4[4][4]; memset(out4, 0, sizeof(out4));
            for (int kb = 0; kb < nb; kb++) {
                int32x4_t acc[4] = { vdupq_n_s32(0), vdupq_n_s32(0),
                                     vdupq_n_s32(0), vdupq_n_s32(0) };
                const int8_t *a = Aq4 + ((size_t)mt * nb + kb) * 128;
                const int8_t *b = Tq8 + ((size_t)jt * nb + kb) * 128;
                for (int vc = 0; vc < 8; vc++) {
                    int8x16_t av = vld1q_s8(a + vc * 16);
                    int8x16_t bv = vld1q_s8(b + vc * 16);
                    acc[0] = vdotq_laneq_s32(acc[0], av, bv, 0);
                    acc[1] = vdotq_laneq_s32(acc[1], av, bv, 1);
                    acc[2] = vdotq_laneq_s32(acc[2], av, bv, 2);
                    acc[3] = vdotq_laneq_s32(acc[3], av, bv, 3);
                }
                const float *sb = Sqf + ((size_t)jt * nb + kb) * 4;
                for (int m = 0; m < 4; m++) {
                    int32x4_t vm = acc[m];
                    float sx = xsc[(size_t)(mt * 4 + m) * nb + kb];
                    out4[m][0] += (float)vgetq_lane_s32(vm, 0) * sx * sb[0];
                    out4[m][1] += (float)vgetq_lane_s32(vm, 1) * sx * sb[1];
                    out4[m][2] += (float)vgetq_lane_s32(vm, 2) * sx * sb[2];
                    out4[m][3] += (float)vgetq_lane_s32(vm, 3) * sx * sb[3];
                }
            }
            for (int m = 0; m < 4; m++)
                for (int j = 0; j < 4; j++)
                    Y[(size_t)(mt * 4 + m) * out + jt * 4 + j] = out4[m][j];
        }
    free(Aq4); free(xsc);
    return 0;
}

#else
int nn_gemm_q8t_i8mm(float *Y, const float *X, const void *Tq, const void *Sq,
                     int in, int out, int T) {
    (void)Y; (void)X; (void)Tq; (void)Sq; (void)in; (void)out; (void)T;
    return -1;   /* no i8mm on this build */
}
#endif

int nn_gemv_q8t_spin2x(float *y0, float *y1, const float *x0, const float *x1,
                       const void *Tq, const void *Sq, int in, int out, void *pw) {
    int8_t x80stk[16384], x81stk[16384];
    float xs0stk[512], xs1stk[512];
    int8_t *x80, *x81; float *xs0, *xs1;
    if (q8t_prep(x0, in, &x80, &xs0, x80stk, xs0stk) != 0) return -1;
    if (q8t_prep(x1, in, &x81, &xs1, x81stk, xs1stk) != 0) {
        q8t_release(x80, xs0, in);
        return -1;
    }
    struct q8t2_arg arg = { (const int8_t *)Tq, (const float *)Sq,
                            x80, x81, xs0, xs1, in, out, in / 32, 1, y0, y1 };
    if (pw) {
        nn_pw_t *p = (nn_pw_t *)pw;
        arg.nth = nn_pw_threads(p);
        if (arg.nth > 1 && (size_t)out >= 8) {
            nn_pw_begin(p, (size_t)arg.nth, q8t2_rowblock, &arg);
            nn_pw_wait(p);
            q8t_release(x80, xs0, in);
            q8t_release(x81, xs1, in);
            return 0;
        }
    }
    q8t2_rowblock(0, &arg);
    q8t_release(x80, xs0, in);
    q8t_release(x81, xs1, in);
    return 0;
}
/* G4: SWiGLU gate fused in ONE spin phase - hb[r] = act(w1[r]-x)*(w3[r]-x).
 * Same per-row kb order as the separate kernels + the model's own act fn
 * pointer => BIT-IDENTICAL to the previous 3-phase sequence, with one
 * x-quant and one barrier instead of two of each plus a serial elementwise
 * pass. (First try measured +4.6% under an 8-12% floor and was reverted;
 * re-tried after G2b collapsed the floor to 0.6%.) */
struct q8tg_arg { const int8_t *T1, *T3; const float *S1, *S3;
                  const int8_t *x8; const float *xsc;
                  float (*act)(float);
                  int in, out, nkb, nth; float *y; };
static void q8tg_rowblock(size_t p, void *arg) {
    struct q8tg_arg *a = arg;
    const int nkb = a->nkb;
    const int nrbs = (a->out + 3) / 4;
    const size_t sz = ((size_t)nrbs + (size_t)a->nth - 1) / (size_t)a->nth;
    const size_t rb0 = p * sz, rb1 = rb0 + sz < (size_t)nrbs ? rb0 + sz : (size_t)nrbs;
    for (size_t rbp = rb0; rbp < rb1; rbp++) {
        float acc1[4] = { 0, 0, 0, 0 }, acc3[4] = { 0, 0, 0, 0 };
        const int rbase = (int)rbp * 4;
        for (int kb = 0; kb < nkb; kb++) {
            const int8_t *t1 = a->T1 + ((size_t)rbp * nkb + kb) * 128;
            const int8_t *t3 = a->T3 + ((size_t)rbp * nkb + kb) * 128;
            const float *s1 = a->S1 + ((size_t)rbp * nkb + kb) * 4;
            const float *s3 = a->S3 + ((size_t)rbp * nkb + kb) * 4;
            const int8_t *x8 = a->x8 + (size_t)kb * 32;
            const float sx = a->xsc[kb];
            for (int r4 = 0; r4 < 4; r4++) {
                if (rbase + r4 >= a->out) break;
                const int8_t *w1 = t1 + r4 * 32;
                const int8_t *w3 = t3 + r4 * 32;
                int32x4_t k0 = vdupq_n_s32(0), k1 = vdupq_n_s32(0);
                int32x4_t m0 = vdupq_n_s32(0), m1 = vdupq_n_s32(0);
                k0 = vdotq_s32(k0, vld1q_s8(w1), vld1q_s8(x8));
                k1 = vdotq_s32(k1, vld1q_s8(w1 + 16), vld1q_s8(x8 + 16));
                m0 = vdotq_s32(m0, vld1q_s8(w3), vld1q_s8(x8));
                m1 = vdotq_s32(m1, vld1q_s8(w3 + 16), vld1q_s8(x8 + 16));
                const int32_t s1i = k0[0]+k0[1]+k0[2]+k0[3]+k1[0]+k1[1]+k1[2]+k1[3];
                const int32_t s3i = m0[0]+m0[1]+m0[2]+m0[3]+m1[0]+m1[1]+m1[2]+m1[3];
                acc1[r4] += s1[r4] * sx * (float)s1i;
                acc3[r4] += s3[r4] * sx * (float)s3i;
            }
        }
        for (int r4 = 0; r4 < 4; r4++) {
            const int r = rbase + r4;
            if (r < a->out) a->y[r] = a->act(acc1[r4]) * acc3[r4];
        }
    }
}
int nn_gemv_q8t_gate_spin(float *y, const float *x,
                          const void *T1, const void *S1,
                          const void *T3, const void *S3,
                          float (*act)(float),
                          int in, int out, void *pw) {
    int8_t x8stk[16384];
    float xscstk[512];
    int8_t *x8; float *xsc;
    if (q8t_prep(x, in, &x8, &xsc, x8stk, xscstk) != 0) return -1;
    struct q8tg_arg arg = { (const int8_t *)T1, (const int8_t *)T3,
                            (const float *)S1, (const float *)S3,
                            x8, xsc, act, in, out, in / 32, 1, y };
    if (pw) {
        nn_pw_t *p = (nn_pw_t *)pw;
        arg.nth = nn_pw_threads(p);
        if (arg.nth > 1 && (size_t)out >= 8) {
            nn_pw_begin(p, (size_t)arg.nth, q8tg_rowblock, &arg);
            nn_pw_wait(p);
            q8t_release(x8, xsc, in);
            return 0;
        }
    }
    q8tg_rowblock(0, &arg);
    q8t_release(x8, xsc, in);
    return 0;
}
int nn_gemv_q8t_spin(float *y, const float *x, const void *Tq, const void *Sq,
                     int in, int out, void *pw) {
    int8_t x8stk[16384];
    float xscstk[512];
    int8_t *x8; float *xsc;
    if (q8t_prep(x, in, &x8, &xsc, x8stk, xscstk) != 0) return -1;
    struct q8t_arg arg = { (const int8_t *)Tq, (const float *)Sq, x8, xsc,
                           in, out, in / 32, 1, y };
    if (pw) {
        nn_pw_t *p = (nn_pw_t *)pw;
        arg.nth = nn_pw_threads(p);
        if (arg.nth > 1 && (size_t)out >= 8) {
            nn_pw_begin(p, (size_t)arg.nth, q8t_rowblock, &arg);
            nn_pw_wait(p);
            q8t_release(x8, xsc, in);
            return 0;
        }
    }
    q8t_rowblock(0, &arg);
    q8t_release(x8, xsc, in);
    return 0;
}int nn_gemv_f16mac_spin(float *y, const nn_f16_t *x, const void *T,
                        int in, int out, void *pw) {
    struct f16m_arg arg = { (const nn_f16_t *)T, x, in, out, 1, y };
    if (pw) {
        nn_pw_t *p = (nn_pw_t *)pw;
        arg.nth = nn_pw_threads(p);
        if (arg.nth > 1 && (size_t)out >= NN_F16_TILES * 2u) {
            nn_pw_begin(p, (size_t)arg.nth, f16m_rowblock, &arg);
            nn_pw_wait(p);
            return 0;
        }
    }
    f16m_rowblock(0, &arg);
    return 0;
}
int nn_gemv_fp16_tiled_spin2(float *y1, float *y2, const float *x,
                             const void *T1, const void *T2,
                             int in, int out, void *pw) {
    struct f16t2_arg arg = { T1, T2, x, in, out, 1, y1, y2 };
    if (pw) {
        nn_pw_t *p = (nn_pw_t *)pw;
        arg.nth = nn_pw_threads(p);
        if (arg.nth > 1 && (size_t)out >= NN_F16_TILES * 2u) {
            nn_pw_begin(p, (size_t)arg.nth, f16t2_rowblock, &arg);
            nn_pw_wait(p);
            return 0;
        }
    }
    f16t2_rowblock(0, &arg);
    return 0;
}

#else
/* portable stub: must never be called on non-Apple builds */
int nn_matmul_bf16_mac(float *y, const float *x, const uint16_t *W,
                       int in, int out) { (void)y; (void)x; (void)W; (void)in; (void)out; return -1; }
int nn_matmul_bf16_mac_cached(float *y, const float *x, const float *Wf,
                              int in, int out) { (void)y; (void)x; (void)Wf; (void)in; (void)out; return -1; }
int nn_matmul_bf16_mac_cached_T(float *Y, const float *X, const float *Wf,
                                int in, int out, int T) { (void)Y; (void)X; (void)Wf; (void)in; (void)out; (void)T; return -1; }
int nn_matmul_bf16_mac_cached_rows(float *y, const float *x, const float *Wf,
                                   int in, int os, int on) { (void)y; (void)x; (void)Wf; (void)in; (void)os; (void)on; return -1; }
int nn_quant_q8_0(const uint16_t *W, int in, int out, int8_t *wq, float *ws) { (void)W; (void)in; (void)out; (void)wq; (void)ws; return -1; }
int nn_gemv_q8_pooled(float *y, const float *x, const int8_t *wq, const float *ws,
                      int in, int out, void *tp) { (void)y; (void)x; (void)wq; (void)ws; (void)in; (void)out; (void)tp; return -1; }
int nn_gemv_q8_spin(float *y, const float *x, const int8_t *wq, const float *ws,
                    int in, int out, void *pw) { (void)y; (void)x; (void)wq; (void)ws; (void)in; (void)out; (void)pw; return -1; }
int nn_repack_fp16_tiles(const uint16_t *s, uint16_t *d, int in, int out) { (void)s; (void)d; (void)in; (void)out; return -1; }
int nn_gemv_fp16_tiled_spin(float *y, const float *x, const void *Tt,
                            int in, int out, void *pw) { (void)y; (void)x; (void)Tt; (void)in; (void)out; (void)pw; return -1; }
int nn_gemv_fp16_tiled_spin2(float *y1, float *y2, const float *x,
                             const void *T1, const void *T2,
                             int in, int out, void *pw) { (void)y1; (void)y2; (void)x; (void)T1; (void)T2; (void)in; (void)out; (void)pw; return -1; }
int nn_gemv_bf16_tiled_spin2x(float *y0, float *y1, const float *x0,
                              const float *x1, const void *T,
                              int in, int out, void *pw) { (void)y0; (void)y1; (void)x0; (void)x1; (void)T; (void)in; (void)out; (void)pw; return -1; }
int nn_gemv_f16mac_spin(float *y, const nn_f16_t *x, const void *T,
                        int in, int out, void *pw) { (void)y; (void)x; (void)T; (void)in; (void)out; (void)pw; return -1; }
int nn_gemv_f16mac_spin2x(float *y0, float *y1, const nn_f16_t *x0,
                          const nn_f16_t *x1, const void *T,
                          int in, int out, void *pw) { (void)y0; (void)y1; (void)x0; (void)x1; (void)T; (void)in; (void)out; (void)pw; return -1; }
int nn_gemv_q8t_gate_spin(float *y, const float *x, const void *T1, const void *S1,
                          const void *T3, const void *S3, float (*act)(float),
                          int in, int out, void *pw) { (void)y; (void)x; (void)T1; (void)S1; (void)T3; (void)S3; (void)act; (void)in; (void)out; (void)pw; return -1; }

/* ---- portable implementations for non-Apple builds (x86_64 CI parity) ----
 *
 * nn_dot_f32 / nn_dot_f32_f16 / nn_sgemm_*_stride sit on the DEFAULT
 * decode/prefill paths (kv16 and flash-attn), so they are REAL kernels
 * here: same 4-lane f32 accumulation structure and lane order as the NEON
 * originals (the NEON lanes use fused FMA; the scalar lanes round per op -
 * both are tolerance-class kernels and the gates re-pin on this platform).
 *
 * The q8t set below is the Apple-M4 sdot/i8mm fast path, reachable only
 * behind NN_Q8 / NN_GEMM_* opt-in flags. Non-Apple builds refuse loudly
 * instead of returning success with unwritten outputs (contract #7:
 * never silent numeric corruption). */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* exact IEEE half -> single bit expansion (same math as the NEON scalar
 * tail in the Apple build; copied so this TU stays self-contained) */
static float mac_half_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) {
            f = sign;                                /* +/-0 */
        } else {                                     /* subnormal */
            uint32_t m = man;
            int e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            f = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 0x1F) {
        f = sign | 0x7F800000u | (man << 13);        /* inf/NaN */
    } else {
        f = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float v;
    memcpy(&v, &f, sizeof v);
    return v;
}

float nn_dot_f32(const float *x, const float *w, int n) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        a0 += x[i + 0] * w[i + 0];
        a1 += x[i + 1] * w[i + 1];
        a2 += x[i + 2] * w[i + 2];
        a3 += x[i + 3] * w[i + 3];
    }
    float s = (a0 + a1) + (a2 + a3);
    for (; i < n; i++) s += x[i] * w[i];
    return s;
}

float nn_dot_f32_f16(const float *q, const uint16_t *k, int hd) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int i = 0;
    for (; i + 4 <= hd; i += 4) {
        a0 += q[i + 0] * mac_half_to_f32(k[i + 0]);
        a1 += q[i + 1] * mac_half_to_f32(k[i + 1]);
        a2 += q[i + 2] * mac_half_to_f32(k[i + 2]);
        a3 += q[i + 3] * mac_half_to_f32(k[i + 3]);
    }
    float s = (a0 + a1) + (a2 + a3);
    for (; i < hd; i++) s += q[i] * mac_half_to_f32(k[i]);
    return s;
}

/* Y[M x N] = A[M x lda] . B[N x ldb]^T (beta = 0): chunked Q.K^T scores */
void nn_sgemm_abt_stride(float *Y, const float *A, int lda,
                         const float *B, int ldb, int M, int N, int K) {
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++)
                s += A[(size_t)m * lda + k] * B[(size_t)n * ldb + k];
            Y[(size_t)m * N + n] = s;
        }
}
void nn_sgemm_abt_stride_ldc(float *Y, int ldc, const float *A, int lda,
                             const float *B, int ldb, int M, int N, int K) {
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++)
                s += A[(size_t)m * lda + k] * B[(size_t)n * ldb + k];
            Y[(size_t)m * ldc + n] = s;
        }
}

/* Y[M x ldc] += A[M x lda] . B[ldb x N] (beta = 1): softmax(QK).V_tile */
void nn_sgemm_nn_acc_stride(float *Y, int ldc, const float *A, int lda,
                            const float *B, int ldb, int M, int N, int K) {
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++)
                s += A[(size_t)m * lda + k] * B[(size_t)k * ldb + n];
            Y[(size_t)m * ldc + n] += s;
        }
}

static void mac_refuse(const char *fn) {
    fprintf(stderr,
            "nomnom: %s is an Apple-Silicon M4 sdot/i8mm fast path and is "
            "not built on this platform. Refusing loudly instead of "
            "returning unwritten outputs (contract #7). Unset "
            "NN_Q8/NN_GEMM_* on this build.\n", fn);
    exit(1);
}

int nn_repack_q8_tiles(const uint16_t *src, int8_t *tq, float *qs,
                       int in, int out) { (void)src; (void)tq; (void)qs; (void)in; (void)out; mac_refuse("nn_repack_q8_tiles"); return -1; }
int nn_repack_q8_tiles_sdot(const uint16_t *src, int8_t *tq, float *qs,
                            int in, int out) { (void)src; (void)tq; (void)qs; (void)in; (void)out; mac_refuse("nn_repack_q8_tiles_sdot"); return -1; }
int nn_gemm_q8t_i8mm(float *Y, const float *X, const void *Tq, const void *Sq,
                     int in, int out, int T) { (void)Y; (void)X; (void)Tq; (void)Sq; (void)in; (void)out; (void)T; mac_refuse("nn_gemm_q8t_i8mm"); return -1; }
int nn_gemm_q8t_sdot4x4(float *Y, const float *X, const void *Tq,
                        const void *Sq, int in, int out, int T) { (void)Y; (void)X; (void)Tq; (void)Sq; (void)in; (void)out; (void)T; mac_refuse("nn_gemm_q8t_sdot4x4"); return -1; }
int nn_gemv_q8t_spin(float *y, const float *x, const void *Tq, const void *Sq,
                     int in, int out, void *pw) { (void)y; (void)x; (void)Tq; (void)Sq; (void)in; (void)out; (void)pw; mac_refuse("nn_gemv_q8t_spin"); return -1; }
int nn_gemv_q8t_spin2x(float *y0, float *y1, const float *x0, const float *x1,
                       const void *Tq, const void *Sq, int in, int out, void *pw) { (void)y0; (void)y1; (void)x0; (void)x1; (void)Tq; (void)Sq; (void)in; (void)out; (void)pw; mac_refuse("nn_gemv_q8t_spin2x"); return -1; }
int nn_gemv_q8t3_spin(float *y0, float *y1, float *y2, const float *x,
                      const void *Tq, const void *Sq, const void *Tk,
                      const void *Sk, const void *Tv, const void *Sv,
                      int in, int out0, int out1, int out2, void *pw) { (void)y0; (void)y1; (void)y2; (void)x; (void)Tq; (void)Sq; (void)Tk; (void)Sk; (void)Tv; (void)Sv; (void)in; (void)out0; (void)out1; (void)out2; (void)pw; mac_refuse("nn_gemv_q8t3_spin"); return -1; }
#endif
