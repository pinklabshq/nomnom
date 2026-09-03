/* Metal backend registration.
 *
 * The Metal backend is registered from a portable C stub (metal_backend.c)
 * so it builds on Linux. A real macOS Objective-C/Metal implementation will
 * register the same name and replace the stub operations.
 */
#ifndef NN_METAL_H
#define NN_METAL_H

#include "backend.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Called once during backend initialization. */
void nn_metal_backend_register(void);

/* 1 when the runtime-compiled simdgroup_float8x8 shader pipeline is online
 * (Apple builds only); 0 on the portable stub. Lets tests assert the custom
 * shader path (not just the MPS fallback) actually executed. */
int nn_metal_shader_ready(void);

/* Zero-copy regions: hand the Metal backend a PAGE-ALIGNED, page-padded host
 * allocation (the resident weight blob, the prefill scratch block, ...).
 * Pointers inside a registered region are bound as (buffer, offset) with no
 * copy and no per-call buffer object. Unregister before freeing. Both are
 * no-ops on the portable stub and when Metal is unavailable. */
void nn_metal_register_region(const void *p, size_t len);
void nn_metal_unregister_region(const void *p);

/* Accumulated GPU busy time (GPUEndTime - GPUStartTime) of the bf16 GEMMs
 * since the last reset - separates kernel time from queue/sync wall time in
 * the NN_PROFILE hetero line. 0 on the stub. */
double nn_metal_gemm_gpu_seconds(int reset);

/* ---------------- B2: one-command-buffer-per-layer sequence ----------------
 *
 * A sequence groups every GPU op of a layer chunk (stage+GEMMs, RMSNorm,
 * RoPE, silu*mul, residual) into ONE command buffer: all ops are encoded,
 * then a single commit+wait at seq_end - no per-op round trips. Ops execute
 * in encode order on the one queue. Every op returns -1 on a declined shape;
 * callers fall back to their CPU path for the whole layer. All entry points
 * are -1 stubs on non-Apple builds, so the engine keeps its portable path. */
typedef struct nn_metal_seq nn_metal_seq_t;

/* 1 when the full sequence-library (stage+GEMM+rms+rope+act/resid) is online. */
int nn_metal_seq_available(void);
int nn_metal_seq_begin(nn_metal_seq_t **out);

/* Y[T][H] = rms(X[T][H]) * gamma (gamma bf16, or NULL for identity): the
 * CPU rms_g contract (two rounding steps) in one workgroup-reduce kernel. */
int nn_metal_seq_rmsnorm(nn_metal_seq_t *s, float *Y, const float *X,
                         const uint16_t *gamma, int T, int H, float eps);
/* Y[T][out] = X[T][in] . W[out][in]^T with W bf16 in the natural layout;
 * stages X to bf16 hi/lo inside the sequence (a repeated identical X is
 * staged once per sequence). ldy >= out; dense Y if not zero-copy. */
int nn_metal_seq_stage_gemm(nn_metal_seq_t *s, float *Y, int ldy,
                            const float *X, const uint16_t *W,
                            int in, int out, int T);
/* RoPE in place over v[T][n_heads][head_dim] with the prebuilt per-position
 * cos/sin table cs[T][2][half] - the CPU rope_apply_cs expression order,
 * bit-identical. */
int nn_metal_seq_rope(nn_metal_seq_t *s, float *v, const float *cs,
                      int n_heads, int head_dim, int half, int T);
/* in-place act: hb[i] = act(hb[i]) * hb3[i] (f3) or act(hb[i]); silu=1 uses
 * the silu formula, else relu. Y == X is required. */
int nn_metal_seq_act(nn_metal_seq_t *s, float *hb, const float *hb3,
                     int T, int FF, int silu, int f3);
/* dest[i] += src[i] over T*n floats, in place on dest. */
int nn_metal_seq_resid(nn_metal_seq_t *s, float *dest, const float *src,
                       int T, int n);
/* Y[t*n + i] += b2f(bias[i]) (bf16 bias vector broadcast per row;
 * n % 4 == 0) - the exact per-element add of the attention-projection
 * biases, so the GPU RoPE can keep the CPU's bias-then-rotate order. */
int nn_metal_seq_addbias(nn_metal_seq_t *s, float *Y, const uint16_t *bias,
                         int T, int n);
/* Commit the whole sequence, wait, release it. -1 on command-buffer error. */
int nn_metal_seq_end(nn_metal_seq_t *s);
/* B3: causal flash attention over the shared KV cache (f16 or f32, zero-copy):
 * Y[T][H] per head = softmax((Q . K[:, g]^T) * inv, causal to start+i) . V[:, g].
 * kcache/vcache must be registered regions; layer slice taken from L.
 * -1 on declined shapes / unregistered caches (caller falls back to CPU). */
int nn_metal_seq_flash_attn(nn_metal_seq_t *s, float *Y, const float *Q,
                            const void *kcache, const void *vcache,
                            int L, int T, int S, int start,
                            int nh, int hd, int kvh, int H, int kvd,
                            int max_ctx, int kv16, float inv);
/* B4: argmax of a float vector (decode): writes the winning index to
 * *out_idx. logits must be a registered region; out_idx a registered
 * uint32. Ties break to the smallest index - the CPU nn_argmax order.
 * -1 on declined inputs (caller falls back to the CPU argmax). */
int nn_metal_seq_argmax(nn_metal_seq_t *s, uint32_t *out_idx,
                        const float *logits, int N);

#ifdef __cplusplus
}
#endif

#endif /* NN_METAL_H */
