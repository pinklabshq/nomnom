/* t_attn - attn_dec (+ attn_merge) against the f64 reference on the ctx-4096 layout.
 *   t_attn                              all fixtures
 *   t_attn --mutate causal|gqa|rope     build the kernel with a planted bug; must fail */
#include "gpu_test.h"
#include "ref/ref_attn.h"
#include "ref/ref_kernels.h"

#define CTX 4096
#define NKV 2

static int g_mutate;

typedef struct {
    int D, G, n_heads, pos;
    float *qkv, *rope;
    uint16_t *K, *V;
    id<MTLBuffer> bqkv, brope, bK, bV, bpart, batt;
} fixture_t;

static float *rope_table(int D) {
    float *t = malloc((size_t)CTX * D * 4);
    for (int p = 0; p < CTX; p++)
        for (int i = 0; i < D / 2; i++) {
            const double ang = (double)p * pow(10000.0, -2.0 * i / (double)D);
            t[p * D + i] = (float)cos(ang);
            t[p * D + D / 2 + i] = (float)sin(ang);
        }
    return t;
}

static int host_split(int pos) {
    const int n = (pos + 1 + 255) / 256;
    return n < 1 ? 1 : n > NN_ATTN_MAX_SPLIT ? NN_ATTN_MAX_SPLIT : n;
}

static id<MTLComputePipelineState> dec_pipe(int D, int G) {
    nn_fc_t fc[4] = { { NN_FC_ATTN_D, 0, D }, { NN_FC_ATTN_G, 0, G }, { NN_FC_ATTN_SOFTCAP, 1, 0 },
                      { NN_FC_ATTN_MUTATE, 0, g_mutate } };
    return gt_pipeline("attn_dec", fc, g_mutate ? 4 : 3);
}

static nn_attn_dec_args dec_args(const fixture_t *f, int n_split) {
    nn_attn_dec_args a = { f->n_heads, NKV, f->D, CTX, f->pos, n_split, NN_ROPE_NEOX, f->D,
                           1.0f / sqrtf((float)f->D), 0.0f };
    return a;
}

static void run_dec(fixture_t *f, int n_split) {
    nn_attn_dec_args a = dec_args(f, n_split);
    id<MTLCommandBuffer> cb = [gt_gpu->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:dec_pipe(f->D, f->G)];
    [enc setBuffer:f->bqkv offset:0 atIndex:0];
    [enc setBuffer:f->brope offset:0 atIndex:1];
    [enc setBuffer:f->bK offset:0 atIndex:2];
    [enc setBuffer:f->bV offset:0 atIndex:3];
    [enc setBuffer:f->bpart offset:0 atIndex:4];
    [enc setBuffer:f->batt offset:0 atIndex:5];
    [enc setBytes:&a length:sizeof a atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(NKV, (NSUInteger)n_split, 1) threadsPerThreadgroup:MTLSizeMake(NN_ATTN_TG, 1, 1)];
    if (n_split > 1) {
        [enc setComputePipelineState:gt_pipeline("attn_merge", NULL, 0)];
        [enc setBuffer:f->bpart offset:0 atIndex:0];
        [enc setBuffer:f->batt offset:0 atIndex:1];
        [enc setBytes:&a length:sizeof a atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)f->n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(NN_ATTN_TG, 1, 1)];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String);
        exit(1);
    }
}

/* poison: 0 none; 1 K = V = 1e4 above pos; 2 K = 0, V = 1e4 above pos */
static fixture_t make_fixture(int D, int G, int pos, int poison) {
    fixture_t f = { D, G, NKV * G, pos, NULL, NULL, NULL, NULL, nil, nil, nil, nil, nil, nil };
    const int64_t nq = (int64_t)(f.n_heads + 2 * NKV) * D, slab = (int64_t)NKV * CTX * D;
    f.qkv = gt_fill(nq);
    f.rope = rope_table(D);
    f.K = gt_fill_f16(slab, NULL);
    f.V = gt_fill_f16(slab, NULL);
    if (poison) {
        const uint16_t big = nn_f32_to_f16(1e4f);
        for (int g = 0; g < NKV; g++)
            for (int p = pos + 1; p < CTX; p++)
                for (int d = 0; d < D; d++) {
                    f.K[((int64_t)g * CTX + p) * D + d] = poison == 1 ? big : 0;
                    f.V[((int64_t)g * CTX + p) * D + d] = big;
                }
    }
    f.bqkv = gt_buf(f.qkv, (size_t)nq * 4);
    f.brope = gt_buf(f.rope, (size_t)CTX * D * 4);
    f.bK = gt_buf(f.K, (size_t)slab * 2);
    f.bV = gt_buf(f.V, (size_t)slab * 2);
    f.bpart = gt_buf(NULL, (size_t)NN_ATTN_MAX_SPLIT * f.n_heads * (2 + D) * 4);
    f.batt = gt_buf(NULL, (size_t)f.n_heads * D * 2);
    return f;
}

static void free_fixture(fixture_t *f) { free(f->qkv); free(f->rope); free(f->K); free(f->V); }

/* f64 reference: rope q/k, store k/v at pos into cache copies, attend */
static float *reference(const fixture_t *f) {
    const int D = f->D, H = f->n_heads;
    const int64_t slab = (int64_t)NKV * CTX * D;
    float *qr = malloc((size_t)H * D * 4), *kr = malloc((size_t)NKV * D * 4);
    memcpy(qr, f->qkv, (size_t)H * D * 4);
    memcpy(kr, f->qkv + H * D, (size_t)NKV * D * 4);
    nn_ref_rope_neox(qr, kr, H, NKV, D, f->pos, f->rope);
    uint16_t *kc = malloc((size_t)slab * 2), *vc = malloc((size_t)slab * 2);
    memcpy(kc, f->K, (size_t)slab * 2);
    memcpy(vc, f->V, (size_t)slab * 2);
    for (int g = 0; g < NKV; g++)
        for (int d = 0; d < D; d++) {
            const int64_t o = ((int64_t)g * CTX + f->pos) * D + d;
            kc[o] = nn_f32_to_f16(kr[g * D + d]);
            vc[o] = nn_f32_to_f16(f->qkv[(H + NKV + g) * D + d]);
        }
    float *want = malloc((size_t)H * D * 4);
    nn_ref_attn_dec(qr, kc, vc, H, NKV, D, f->pos, want);
    free(qr); free(kr); free(kc); free(vc);
    return want;
}

/* the cache must hold exactly half(roped k), half(v) at pos and be untouched elsewhere */
static void check_cache(const fixture_t *f, const char *nm) {
    const int D = f->D, H = f->n_heads;
    float *kx = malloc((size_t)NKV * D * 4);
    memcpy(kx, f->qkv + H * D, (size_t)NKV * D * 4);
    nn_ref_rope(kx, NKV, D, f->pos, NN_ROPE_NEOX, D, f->rope);
    const uint16_t *K = f->bK.contents, *V = f->bV.contents;
    int64_t bad_k = 0, bad_v = 0;
    for (int g = 0; g < NKV; g++)
        for (int p = 0; p < CTX; p++)
            for (int d = 0; d < D; d++) {
                const int64_t o = ((int64_t)g * CTX + p) * D + d;
                const uint16_t wk = p == f->pos ? nn_f32_to_f16(kx[g * D + d]) : f->K[o];
                const uint16_t wv = p == f->pos ? nn_f32_to_f16(f->qkv[(H + NKV + g) * D + d]) : f->V[o];
                bad_k += K[o] != wk;
                bad_v += V[o] != wv;
            }
    char n2[128];
    snprintf(n2, sizeof n2, "%s cache K exact", nm);
    gt_expect(n2, bad_k == 0);
    snprintf(n2, sizeof n2, "%s cache V exact", nm);
    gt_expect(n2, bad_v == 0);
    free(kx);
}

static float *cpu_merge(const float *part, int n_split, int H, int D) {
    float *out = malloc((size_t)H * D * 4);
    const int stride = 2 + D;
    for (int h = 0; h < H; h++) {
        double M = -1e300;
        for (int s = 0; s < n_split; s++) M = fmax(M, part[(s * H + h) * stride]);
        double L = 0;
        for (int s = 0; s < n_split; s++) L += part[(s * H + h) * stride + 1] * exp(part[(s * H + h) * stride] - M);
        for (int d = 0; d < D; d++) {
            double o = 0;
            for (int s = 0; s < n_split; s++) {
                const float *p = part + (s * H + h) * stride;
                o += (double)p[2 + d] * exp(p[0] - M);
            }
            out[h * D + d] = (float)(o / L);
        }
    }
    return out;
}

static void case_dec(int D, int G, int pos, int n_split, int poison) {
    fixture_t f = make_fixture(D, G, pos, poison);
    float *want = reference(&f);
    run_dec(&f, n_split);
    float *got = gt_f16_to_f32(f.batt.contents, (int64_t)f.n_heads * D);
    char nm[96];
    snprintf(nm, sizeof nm, "attn_dec D=%d G=%d pos=%d ns=%d poison=%d", D, G, pos, n_split, poison);
    gt_check_abs(nm, got, want, (int64_t)f.n_heads * D, 2e-3);
    check_cache(&f, nm);
    free(got); free(want);
    free_fixture(&f);
}

static void case_split(void) {
    const int D = 128, G = 6, pos = 1800, H = NKV * G;
    const int splits[4] = { 1, 2, 7, 32 };
    fixture_t f = make_fixture(D, G, pos, 0);
    float *want = reference(&f);
    float *half_out[4], *f32_out[4] = { NULL, NULL, NULL, NULL };
    for (int i = 0; i < 4; i++) {
        run_dec(&f, splits[i]);
        half_out[i] = gt_f16_to_f32(f.batt.contents, (int64_t)H * D);
        if (splits[i] > 1) f32_out[i] = cpu_merge(f.bpart.contents, splits[i], H, D);
        char nm[96];
        snprintf(nm, sizeof nm, "attn_dec split pos=1800 ns=%d vs ref", splits[i]);
        gt_check_abs(nm, half_out[i], want, (int64_t)H * D, 2e-3);
    }
    gt_check_abs("split invariance f32 ns=2 vs ns=7", f32_out[2], f32_out[1], (int64_t)H * D, 1e-4);
    gt_check_abs("split invariance f32 ns=2 vs ns=32", f32_out[3], f32_out[1], (int64_t)H * D, 1e-4);
    gt_check_abs("split invariance half ns=1 vs ns=2", half_out[1], half_out[0], (int64_t)H * D, 5e-4);
    gt_check_abs("split invariance half ns=1 vs ns=7", half_out[2], half_out[0], (int64_t)H * D, 5e-4);
    gt_check_abs("split invariance half ns=1 vs ns=32", half_out[3], half_out[0], (int64_t)H * D, 5e-4);
    for (int i = 0; i < 4; i++) { free(half_out[i]); free(f32_out[i]); }
    free(want);
    free_fixture(&f);
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--mutate") == 0) {
        if (strcmp(argv[2], "causal") == 0) g_mutate = 1;
        else if (strcmp(argv[2], "gqa") == 0) g_mutate = 2;
        else if (strcmp(argv[2], "rope") == 0) g_mutate = 3;
    }
    if ((argc != 1 && argc != 3) || (argc == 3 && !g_mutate)) {
        fprintf(stderr, "usage: t_attn [--mutate causal|gqa|rope]\n");
        return 2;
    }
    gt_init();
    const int shapes[5][2] = { { 64, 1 }, { 128, 6 }, { 128, 8 }, { 256, 1 }, { 96, 2 } };
    const int poss[9] = { 0, 1, 31, 32, 255, 256, 257, 1800, 4095 };
    for (int s = 0; s < 5; s++)
        for (int p = 0; p < 9; p++) case_dec(shapes[s][0], shapes[s][1], poss[p], host_split(poss[p]), 0);
    case_dec(128, 6, 256, host_split(256), 1);
    case_dec(128, 6, 256, host_split(256), 2);
    case_dec(128, 6, 7, 32, 0);
    case_dec(64, 2, 100, 32, 0);
    case_split();
    return gt_finish(g_mutate ? "t_attn (mutated: expected to fail)" : "t_attn");
}
