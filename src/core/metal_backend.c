/* Metal backend - portable C stub (non-Apple builds).
 *
 * On Apple platforms the Objective-C implementation in metal_backend.m is
 * compiled instead. This stub is kept for Linux/CI so the same backend
 * name and registry path can be exercised without Metal libraries.
 */
#if !defined(__APPLE__)
#include "metal.h"

static int metal_available(void) {
    /* TODO: on macOS, probe MTLCreateSystemDefaultDevice().
     * Until the Metal kernels are implemented, report unavailable so the
     * dispatcher never picks this stub for real work. */
    return 0;
}

static int metal_matmul_bf16(float *y, const float *x, const uint16_t *W,
                             int in, int out) {
    (void)y; (void)x; (void)W; (void)in; (void)out;
    return -1;
}

static int metal_matmul_f32(float *y, const float *x, const float *Wf,
                            int in, int out) {
    (void)y; (void)x; (void)Wf; (void)in; (void)out;
    return -1;
}

static int metal_matmul_f32_T(float *Y, const float *X, const float *Wf,
                              int in, int out, int T) {
    (void)Y; (void)X; (void)Wf; (void)in; (void)out; (void)T;
    return -1;
}

static const nn_backend_t g_metal_backend = {
    .name         = "metal",
    .available    = metal_available,
    .matmul_bf16  = metal_matmul_bf16,
    .matmul_f32   = metal_matmul_f32,
    .matmul_f32_T = metal_matmul_f32_T,
    .rmsnorm      = NULL,
    .softmax      = NULL,
    .rope         = NULL,
    .q8_gemv      = NULL,
};

void nn_metal_backend_register(void) {
    (void)nn_backend_register(&g_metal_backend);
}

int nn_metal_shader_ready(void) { return 0; }
void nn_metal_register_region(const void *p, size_t len) { (void)p; (void)len; }
void nn_metal_unregister_region(const void *p) { (void)p; }
double nn_metal_gemm_gpu_seconds(int reset) { (void)reset; return 0.0; }

/* B2 sequence API: -1 stubs so the engine keeps its portable path. */
int nn_metal_seq_available(void) { return 0; }
int nn_metal_seq_begin(nn_metal_seq_t **out) { (void)out; return -1; }
int nn_metal_seq_rmsnorm(nn_metal_seq_t *s, float *Y, const float *X,
                         const uint16_t *gamma, int T, int H, float eps) {
    (void)s; (void)Y; (void)X; (void)gamma; (void)T; (void)H; (void)eps;
    return -1;
}
int nn_metal_seq_stage_gemm(nn_metal_seq_t *s, float *Y, int ldy,
                            const float *X, const uint16_t *W,
                            int in, int out, int T) {
    (void)s; (void)Y; (void)ldy; (void)X; (void)W; (void)in; (void)out; (void)T;
    return -1;
}
int nn_metal_seq_rope(nn_metal_seq_t *s, float *v, const float *cs,
                      int n_heads, int head_dim, int half, int T) {
    (void)s; (void)v; (void)cs; (void)n_heads; (void)head_dim; (void)half; (void)T;
    return -1;
}
int nn_metal_seq_act(nn_metal_seq_t *s, float *hb, const float *hb3,
                     int T, int FF, int silu, int f3) {
    (void)s; (void)hb; (void)hb3; (void)T; (void)FF; (void)silu; (void)f3;
    return -1;
}
int nn_metal_seq_resid(nn_metal_seq_t *s, float *dest, const float *src,
                       int T, int n) {
    (void)s; (void)dest; (void)src; (void)T; (void)n;
    return -1;
}
int nn_metal_seq_end(nn_metal_seq_t *s) { (void)s; return -1; }

int nn_metal_seq_flash_attn(nn_metal_seq_t *s, float *Y, const float *Q,
                            const void *kcache, const void *vcache,
                            int L, int T, int S, int start,
                            int nh, int hd, int kvh, int H, int kvd,
                            int max_ctx, int kv16, float inv) {
    (void)s; (void)Y; (void)Q; (void)kcache; (void)vcache; (void)L;
    (void)T; (void)S; (void)start; (void)nh; (void)hd; (void)kvh; (void)H;
    (void)kvd; (void)max_ctx; (void)kv16; (void)inv;
    return -1;   /* portable: seq ops are Metal-only */
}

int nn_metal_seq_argmax(nn_metal_seq_t *s, uint32_t *out_idx,
                        const float *logits, int N) {
    (void)s; (void)out_idx; (void)logits; (void)N;
    return -1;   /* portable: seq ops are Metal-only */
}
int nn_metal_seq_addbias(nn_metal_seq_t *s, float *Y, const uint16_t *bias,
                         int T, int n) {
    (void)s; (void)Y; (void)bias; (void)T; (void)n;
    return -1;
}
#endif /* !__APPLE__ */
