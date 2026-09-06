/* t_gpu_kernels - every Metal kernel against the scalar references on tiny,
 * bounded shapes. Run with MTL_SHADER_VALIDATION=1 to also catch OOB access. */
#import <Metal/Metal.h>
#include "gpu/device.h"
#include "nnq/quant.h"
#include "ref/ref_kernels.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KV_CTX 4096

static nn_gpu_t *g;
static int fails;
static uint64_t rng = 0x9E3779B97F4A7C15ull;

static float frand(void) {
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((rng >> 40) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f;
}

static id<MTLBuffer> mk(const void *src, size_t n) {
    id<MTLBuffer> b = [g->dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (src) memcpy(b.contents, src, n); else memset(b.contents, 0, n);
    return b;
}

static float *fill(int64_t n) {
    float *p = malloc((size_t)n * 4);
    for (int64_t i = 0; i < n; i++) p[i] = frand();
    return p;
}

static id<MTLCommandBuffer> begin(const char *fn, id<MTLComputeCommandEncoder> *enc) {
    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    *enc = [cb computeCommandEncoder];
    id<MTLComputePipelineState> p = nn_gpu_pipeline(g, fn);
    if (!p) { fprintf(stderr, "missing kernel %s\n", fn); exit(1); }
    [*enc setComputePipelineState:p];
    return cb;
}

static void finish(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc, NSUInteger tgs, NSUInteger tg) {
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String);
        exit(1);
    }
}

static void check(const char *name, const float *got, const float *want, int64_t n, double tol) {
    double worst = 0, scale = 1e-6;
    int64_t wi = 0;
    for (int64_t i = 0; i < n; i++) if (fabs((double)want[i]) > scale) scale = fabs((double)want[i]);
    for (int64_t i = 0; i < n; i++) {
        double d = fabs((double)got[i] - (double)want[i]);
        if (d != d) d = INFINITY;
        if (d > worst) { worst = d; wi = i; }
    }
    double rel = worst / scale;
    int ok = rel <= tol;
    printf("%-22s %s  max_abs_err=%.3e (rel %.3e) at %lld  got=%g want=%g\n", name,
           ok ? "ok  " : "FAIL", worst, rel, (long long)wi, (double)got[wi], (double)want[wi]);
    if (!ok) fails++;
}

static void quantize(int64_t N, int64_t K, float **w, id<MTLBuffer> *A, id<MTLBuffer> *B) {
    *w = fill(N * K);
    size_t ab = nn_quant_region_a_bytes(4, N, K), bb = nn_quant_region_b_bytes(N, K);
    void *ra = malloc(ab), *rb = malloc(bb);
    if (nn_quant_affine(*w, N, K, 4, ra, rb) != 0) { fprintf(stderr, "quant failed\n"); exit(1); }
    *A = mk(ra, ab); *B = mk(rb, bb);
    free(ra); free(rb);
}

static void t_gemv(int with_bias, int64_t N, int64_t K) {
    float *w; id<MTLBuffer> A, B;
    quantize(N, K, &w, &A, &B);
    float *x = fill(K), *bias = fill(N), *want = malloc((size_t)N * 4);
    nn_ref_gemv_q4(A.contents, B.contents, N, K, x, with_bias ? bias : NULL, want);
    id<MTLBuffer> xb = mk(x, (size_t)K * 4), bb = mk(bias, (size_t)N * 4), yb = mk(NULL, (size_t)N * 4);
    id<MTLComputeCommandEncoder> enc;
    id<MTLCommandBuffer> cb = begin(with_bias ? "gemv_q4" : "gemv_q4_nb", &enc);
    [enc setBuffer:A offset:0 atIndex:0];
    [enc setBuffer:B offset:0 atIndex:1];
    [enc setBuffer:xb offset:0 atIndex:2];
    int idx = 3;
    if (with_bias) [enc setBuffer:bb offset:0 atIndex:idx++];
    [enc setBuffer:yb offset:0 atIndex:idx++];
    [enc setBytes:&N length:8 atIndex:idx++];
    [enc setBytes:&K length:8 atIndex:idx++];
    finish(cb, enc, (NSUInteger)((N + 127) / 128), 128);
    char nm[64]; snprintf(nm, sizeof nm, "%s N=%lld K=%lld", with_bias ? "gemv_q4" : "gemv_q4_nb", (long long)N, (long long)K);
    check(nm, yb.contents, want, N, 2e-4);
    free(w); free(x); free(bias); free(want);
}

static void t_embed(void) {
    const int64_t V = 5, H = 1536, tok = 3;
    float *w; id<MTLBuffer> A, B;
    quantize(V, H, &w, &A, &B);
    float *deq = malloc((size_t)V * H * 4);
    nn_ref_dequant_q4(A.contents, B.contents, V, H, deq);
    int32_t t32 = (int32_t)tok;
    id<MTLBuffer> tb = mk(&t32, 4), xb = mk(NULL, (size_t)H * 4);
    id<MTLComputeCommandEncoder> enc;
    id<MTLCommandBuffer> cb = begin("embed_gather", &enc);
    [enc setBuffer:A offset:0 atIndex:0];
    [enc setBuffer:B offset:0 atIndex:1];
    [enc setBuffer:tb offset:0 atIndex:2];
    [enc setBuffer:xb offset:0 atIndex:3];
    [enc setBytes:&H length:8 atIndex:4];
    [enc setBytes:&V length:8 atIndex:5];
    finish(cb, enc, 1, 256);
    check("embed_gather", xb.contents, deq + tok * H, H, 1e-6);
    free(w); free(deq);
}

static void t_silu(void) {
    const int64_t ffn = 256;
    float *raw = fill(2 * ffn), *want = malloc((size_t)ffn * 4), *gate = malloc((size_t)ffn * 4);
    for (int64_t j = 0; j < ffn; j++) gate[j] = raw[128 * (j / 64) + j % 64];
    nn_ref_silu(gate, ffn, want);
    for (int64_t j = 0; j < ffn; j++) want[j] *= raw[128 * (j / 64) + 64 + j % 64];
    id<MTLBuffer> rb = mk(raw, (size_t)ffn * 8), hb = mk(NULL, (size_t)ffn * 4 + 4096);
    memset(hb.contents, 0x7f, (size_t)ffn * 4 + 4096);
    id<MTLComputeCommandEncoder> enc;
    id<MTLCommandBuffer> cb = begin("silu_mul_interleave", &enc);
    [enc setBuffer:rb offset:0 atIndex:0];
    [enc setBuffer:hb offset:0 atIndex:1];
    [enc setBytes:&ffn length:8 atIndex:2];
    finish(cb, enc, (NSUInteger)(ffn / 64) + 3, 64);
    check("silu_mul_interleave", hb.contents, want, ffn, 1e-5);
    const uint8_t *tail = (const uint8_t *)hb.contents + ffn * 4;
    int clean = 1;
    for (int i = 0; i < 4096; i++) if (tail[i] != 0x7f) clean = 0;
    printf("%-22s %s\n", "silu guard", clean ? "ok  " : "FAIL");
    if (!clean) fails++;
    free(raw); free(want); free(gate);
}

static void t_rms(void) {
    const int64_t H = 1536;
    float eps = 1e-6f;
    float *y = fill(H), *x = fill(H), *gamma = fill(H), *xr = malloc((size_t)H * 4), *xn = malloc((size_t)H * 4);
    memcpy(xr, x, (size_t)H * 4);
    nn_ref_resid_rms(y, xr, gamma, H, eps, 0, 0, xn);
    id<MTLBuffer> yb = mk(y, (size_t)H * 4), xb = mk(x, (size_t)H * 4), gb = mk(gamma, (size_t)H * 4), nb = mk(NULL, (size_t)H * 4);
    id<MTLComputeCommandEncoder> enc;
    id<MTLCommandBuffer> cb = begin("resid_rms", &enc);
    [enc setBuffer:yb offset:0 atIndex:0];
    [enc setBuffer:xb offset:0 atIndex:1];
    [enc setBuffer:gb offset:0 atIndex:2];
    [enc setBuffer:nb offset:0 atIndex:3];
    [enc setBytes:&eps length:4 atIndex:4];
    [enc setBytes:&H length:8 atIndex:5];
    finish(cb, enc, 1, 256);
    check("resid_rms x", xb.contents, xr, H, 1e-6);
    check("resid_rms xn", nb.contents, xn, H, 1e-5);
    free(y); free(x); free(gamma); free(xr); free(xn);
}

static float *cos_sin_table(int64_t rows, int64_t D) {
    float *t = malloc((size_t)rows * D * 4);
    for (int64_t p = 0; p < rows; p++)
        for (int64_t i = 0; i < D / 2; i++) {
            double ang = (double)p * pow(1e6, -2.0 * (double)i / (double)D);
            t[p * D + i] = (float)cos(ang);
            t[p * D + D / 2 + i] = (float)sin(ang);
        }
    return t;
}

static void t_rope(int64_t pos, int expect_store) {
    const int64_t nh = 12, nk = 2, D = 128, rows = (nh + 2 * nk) * D;
    float *qkv = fill(rows), *ref = malloc((size_t)rows * 4);
    memcpy(ref, qkv, (size_t)rows * 4);
    float *table = cos_sin_table(KV_CTX, D);
    if (expect_store) nn_ref_rope_neox(ref, ref + nh * D, nh, nk, D, pos, table);
    size_t cache_bytes = (size_t)nk * KV_CTX * D * 2;
    id<MTLBuffer> qb = mk(qkv, (size_t)rows * 4), tb = mk(table, (size_t)KV_CTX * D * 4);
    id<MTLBuffer> kc = mk(NULL, cache_bytes), vc = mk(NULL, cache_bytes);
    int32_t p32 = (int32_t)pos;
    id<MTLBuffer> pb = mk(&p32, 4);
    id<MTLComputeCommandEncoder> enc;
    id<MTLCommandBuffer> cb = begin("rope_qkv_store", &enc);
    [enc setBuffer:qb offset:0 atIndex:0];
    [enc setBuffer:tb offset:0 atIndex:1];
    [enc setBuffer:pb offset:0 atIndex:2];
    [enc setBuffer:kc offset:0 atIndex:3];
    [enc setBuffer:vc offset:0 atIndex:4];
    [enc setBytes:&nh length:8 atIndex:5];
    [enc setBytes:&nk length:8 atIndex:6];
    [enc setBytes:&D length:8 atIndex:7];
    finish(cb, enc, 1, 128);
    char nm[64];
    snprintf(nm, sizeof nm, "rope q/k pos=%lld", (long long)pos);
    check(nm, qb.contents, ref, (nh + nk) * D, 1e-6);
    const uint16_t *kh = kc.contents, *vh = vc.contents;
    int bad = 0;
    for (int64_t gk = 0; gk < nk; gk++)
        for (int64_t p = 0; p < KV_CTX; p++)
            for (int64_t d = 0; d < D; d++) {
                uint16_t wk = 0, wv = 0;
                if (expect_store && p == pos) {
                    wk = nn_f32_to_f16(ref[(nh + gk) * D + d]);
                    wv = nn_f32_to_f16(qkv[(nh + nk + gk) * D + d]);
                }
                if (kh[(gk * KV_CTX + p) * D + d] != wk || vh[(gk * KV_CTX + p) * D + d] != wv) bad++;
            }
    snprintf(nm, sizeof nm, "rope kv store pos=%lld", (long long)pos);
    printf("%-22s %s  mismatched cache halves=%d\n", nm, bad ? "FAIL" : "ok  ", bad);
    if (bad) fails++;
    free(qkv); free(ref); free(table);
}

static void t_attn(void) {
    const int64_t nh = 12, nk = 2, D = 128, pos = 5;
    float *q = fill(nh * D);
    size_t cache_n = (size_t)nk * KV_CTX * D;
    uint16_t *kh = calloc(cache_n, 2), *vh = calloc(cache_n, 2);
    for (int64_t gk = 0; gk < nk; gk++)
        for (int64_t p = 0; p <= pos; p++)
            for (int64_t d = 0; d < D; d++) {
                kh[(gk * KV_CTX + p) * D + d] = nn_f32_to_f16(frand());
                vh[(gk * KV_CTX + p) * D + d] = nn_f32_to_f16(frand());
            }
    float *want = malloc((size_t)nh * D * 4);
    nn_ref_attn_dec(q, kh, vh, nh, nk, D, pos, want);
    id<MTLBuffer> qb = mk(q, (size_t)nh * D * 4), kc = mk(kh, cache_n * 2), vc = mk(vh, cache_n * 2);
    id<MTLBuffer> sc = mk(NULL, (size_t)nh * KV_CTX * 4), ab = mk(NULL, (size_t)nh * D * 4);
    int32_t p32 = (int32_t)pos;
    id<MTLBuffer> pb = mk(&p32, 4);
    id<MTLComputeCommandEncoder> enc;
    id<MTLCommandBuffer> cb = begin("attn_dec", &enc);
    [enc setBuffer:qb offset:0 atIndex:0];
    [enc setBuffer:kc offset:0 atIndex:1];
    [enc setBuffer:vc offset:0 atIndex:2];
    [enc setBuffer:sc offset:0 atIndex:3];
    [enc setBuffer:ab offset:0 atIndex:4];
    [enc setBuffer:pb offset:0 atIndex:5];
    [enc setBytes:&nh length:8 atIndex:6];
    [enc setBytes:&nk length:8 atIndex:7];
    [enc setBytes:&D length:8 atIndex:8];
    finish(cb, enc, (NSUInteger)nh, 128);
    check("attn_dec pos=5", ab.contents, want, nh * D, 1e-4);
    free(q); free(kh); free(vh); free(want);
}

static void t_argmax(void) {
    const int64_t V = 151936;
    float *l = fill(V);
    l[77777] = 5.0f; l[3] = 5.0f;
    int64_t want = nn_ref_argmax(l, V);
    id<MTLBuffer> lb = mk(l, (size_t)V * 4), ob = mk(NULL, 64);
    id<MTLComputeCommandEncoder> enc;
    id<MTLCommandBuffer> cb = begin("argmax", &enc);
    id<MTLComputePipelineState> p = nn_gpu_pipeline(g, "argmax");
    NSUInteger tg = 1;
    while (tg * 2 <= p.maxTotalThreadsPerThreadgroup && tg < 1024) tg *= 2;
    [enc setBuffer:lb offset:0 atIndex:0];
    [enc setBuffer:ob offset:0 atIndex:1];
    [enc setBytes:&V length:8 atIndex:2];
    finish(cb, enc, 1, tg);
    int32_t got = *(int32_t *)ob.contents;
    printf("%-22s %s  got=%d want=%lld (tg=%lu)\n", "argmax", got == want ? "ok  " : "FAIL", got, (long long)want, (unsigned long)tg);
    if (got != want) fails++;
    free(l);
}

int main(void) {
    char err[512];
    if (nn_gpu_init(&g, err, sizeof err) != 0) { fprintf(stderr, "gpu init: %s\n", err); return 1; }
    t_embed();
    t_gemv(1, 96, 192);
    t_gemv(1, 2048, 1536);
    t_gemv(0, 130, 640);
    t_gemv(0, 1536, 8960);
    t_silu();
    t_rms();
    t_rope(7, 1);
    t_rope(5000, 0);
    t_attn();
    t_argmax();
    printf("%s\n", fails ? "FAILED" : "all kernels match references");
    return fails ? 1 : 0;
}
