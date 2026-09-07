/* ubench: attn_dec <pos> [n_split] | attn_merge <n_split> | rope_kvstore <T> | attn_prefill <T> <pos0>
 * Qwen2.5-1.5B attention shape: 12 heads, 2 kv heads, D 128, f16 cache. attn_dec rotates
 * through several KV-cache copies so the SLC does not serve repeats. */
#include "gpu_test.h"
#include "ubench/ubench.h"

#define UB_WARMUP 5
#define UB_H 12
#define UB_KV 2
#define UB_D 128
#define UB_MAX_COPIES 64
#define UB_KV_BUDGET (256ull << 20)

static int cmp_double(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static double median_sec(double *t, int n) {
    qsort(t, (size_t)n, sizeof *t, cmp_double);
    return t[n / 2];
}

static float *rope_table(int ctx, int D) {
    float *t = malloc((size_t)ctx * D * 4);
    for (int p = 0; p < ctx; p++)
        for (int i = 0; i < D / 2; i++) {
            const double ang = (double)p * pow(10000.0, -2.0 * i / (double)D);
            t[p * D + i] = (float)cos(ang);
            t[p * D + D / 2 + i] = (float)sin(ang);
        }
    return t;
}

static double finish_cb(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String);
        exit(1);
    }
    return cb.GPUEndTime - cb.GPUStartTime;
}

static int ub_attn_dec(int argc, char **argv, int reps, nn_ub_result_t *out) {
    if (argc < 1 || argc > 2) return -1;
    const int pos = atoi(argv[0]);
    if (pos < 0) return -1;
    const int ctx = pos + 1 > 4096 ? pos + 1 : 4096;
    int n_split = argc == 2 ? atoi(argv[1]) : (pos + 1 + 255) / 256;
    n_split = n_split < 1 ? 1 : n_split > NN_ATTN_MAX_SPLIT ? NN_ATTN_MAX_SPLIT : n_split;
    if (!gt_gpu) gt_init();

    const size_t slab = (size_t)UB_KV * ctx * UB_D * 2;
    int ncopies = (int)(UB_KV_BUDGET / (2 * slab));
    ncopies = ncopies < 1 ? 1 : ncopies > UB_MAX_COPIES ? UB_MAX_COPIES : ncopies;
    uint16_t *kv = gt_fill_f16((int64_t)slab / 2, NULL);
    id<MTLBuffer> K[UB_MAX_COPIES], V[UB_MAX_COPIES];
    for (int i = 0; i < ncopies; i++) { K[i] = gt_buf(kv, slab); V[i] = gt_buf(kv, slab); }
    free(kv);
    float *qkv = gt_fill((UB_H + 2 * UB_KV) * UB_D), *rope = rope_table(ctx, UB_D);
    id<MTLBuffer> bqkv = gt_buf(qkv, (size_t)(UB_H + 2 * UB_KV) * UB_D * 4);
    id<MTLBuffer> brope = gt_buf(rope, (size_t)ctx * UB_D * 4);
    id<MTLBuffer> bpart = gt_buf(NULL, (size_t)NN_ATTN_MAX_SPLIT * UB_H * (2 + UB_D) * 4);
    id<MTLBuffer> batt = gt_buf(NULL, (size_t)UB_H * UB_D * 2);
    free(qkv); free(rope);
    nn_fc_t fc[3] = { { NN_FC_ATTN_D, 0, UB_D }, { NN_FC_ATTN_G, 0, UB_H / UB_KV }, { NN_FC_ATTN_SOFTCAP, 1, 0 } };
    id<MTLComputePipelineState> dec = gt_pipeline("attn_dec", fc, 3);
    id<MTLComputePipelineState> merge = gt_pipeline("attn_merge", NULL, 0);
    nn_attn_dec_args a = { UB_H, UB_KV, UB_D, ctx, pos, n_split, NN_ROPE_NEOX, UB_D, 1.0f / sqrtf((float)UB_D), 0.0f };

    double *t = malloc((size_t)reps * sizeof *t);
    for (int i = 0; i < UB_WARMUP + reps; i++) {
        const int c = i % ncopies;
        id<MTLCommandBuffer> cb = [gt_gpu->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:dec];
        [enc setBuffer:bqkv offset:0 atIndex:0];
        [enc setBuffer:brope offset:0 atIndex:1];
        [enc setBuffer:K[c] offset:0 atIndex:2];
        [enc setBuffer:V[c] offset:0 atIndex:3];
        [enc setBuffer:bpart offset:0 atIndex:4];
        [enc setBuffer:batt offset:0 atIndex:5];
        [enc setBytes:&a length:sizeof a atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(UB_KV, (NSUInteger)n_split, 1) threadsPerThreadgroup:MTLSizeMake(NN_ATTN_TG, 1, 1)];
        if (n_split > 1) {
            [enc setComputePipelineState:merge];
            [enc setBuffer:bpart offset:0 atIndex:0];
            [enc setBuffer:batt offset:0 atIndex:1];
            [enc setBytes:&a length:sizeof a atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(UB_H, 1, 1) threadsPerThreadgroup:MTLSizeMake(NN_ATTN_TG, 1, 1)];
        }
        [enc endEncoding];
        const double s = finish_cb(cb);
        if (i >= UB_WARMUP) t[i - UB_WARMUP] = s;
    }
    const double sec = median_sec(t, reps);
    free(t);
    out->bytes = (double)pos * UB_KV * UB_D * 2 * 2;
    out->us_per_call = sec * 1e6;
    out->gbps = out->bytes / sec * 1e-9;
    return 0;
}

static int ub_attn_merge(int argc, char **argv, int reps, nn_ub_result_t *out) {
    if (argc != 1) return -1;
    const int n_split = atoi(argv[0]);
    if (n_split < 1 || n_split > NN_ATTN_MAX_SPLIT) return -1;
    if (!gt_gpu) gt_init();
    const int64_t n = (int64_t)n_split * UB_H * (2 + UB_D);
    float *part = gt_fill(n);
    for (int s = 0; s < n_split; s++)
        for (int h = 0; h < UB_H; h++) part[(s * UB_H + h) * (2 + UB_D) + 1] = 1.5f + part[(s * UB_H + h) * (2 + UB_D) + 1] * 0.25f;
    id<MTLBuffer> bpart = gt_buf(part, (size_t)n * 4), batt = gt_buf(NULL, (size_t)UB_H * UB_D * 2);
    free(part);
    nn_attn_dec_args a = { UB_H, UB_KV, UB_D, 4096, 0, n_split, NN_ROPE_NEOX, UB_D, 1.0f, 0.0f };
    id<MTLComputePipelineState> merge = gt_pipeline("attn_merge", NULL, 0);
    double *t = malloc((size_t)reps * sizeof *t);
    for (int i = 0; i < UB_WARMUP + reps; i++) {
        gt_dispatch_t d = gt_begin(merge);
        [d.enc setBuffer:bpart offset:0 atIndex:0];
        [d.enc setBuffer:batt offset:0 atIndex:1];
        [d.enc setBytes:&a length:sizeof a atIndex:2];
        const double s = gt_run(d, UB_H, 1, NN_ATTN_TG);
        if (i >= UB_WARMUP) t[i - UB_WARMUP] = s;
    }
    const double sec = median_sec(t, reps);
    free(t);
    out->bytes = (double)n * 4;
    out->us_per_call = sec * 1e6;
    out->gbps = out->bytes / sec * 1e-9;
    return 0;
}

static int ub_rope_kvstore(int argc, char **argv, int reps, nn_ub_result_t *out) {
    if (argc != 1) return -1;
    const int T = atoi(argv[0]);
    if (T < 1 || T > 4096) return -1;
    if (!gt_gpu) gt_init();
    const int ctx = 4096, row = (UB_H + 2 * UB_KV) * UB_D;
    float *qkv = gt_fill((int64_t)T * row), *rope = rope_table(ctx, UB_D);
    id<MTLBuffer> bqkv = gt_buf(qkv, (size_t)T * row * 4), brope = gt_buf(rope, (size_t)ctx * UB_D * 4);
    id<MTLBuffer> K = gt_buf(NULL, (size_t)UB_KV * ctx * UB_D * 2), V = gt_buf(NULL, (size_t)UB_KV * ctx * UB_D * 2);
    id<MTLBuffer> qout = gt_buf(NULL, (size_t)T * UB_H * UB_D * 2);
    free(qkv); free(rope);
    nn_rope_args a = { T, 0, UB_H, UB_KV, UB_D, ctx, NN_ROPE_NEOX, UB_D };
    id<MTLComputePipelineState> p = gt_pipeline("rope_kvstore", NULL, 0);
    double *t = malloc((size_t)reps * sizeof *t);
    for (int i = 0; i < UB_WARMUP + reps; i++) {
        gt_dispatch_t d = gt_begin(p);
        [d.enc setBuffer:bqkv offset:0 atIndex:0];
        [d.enc setBuffer:brope offset:0 atIndex:1];
        [d.enc setBuffer:K offset:0 atIndex:2];
        [d.enc setBuffer:V offset:0 atIndex:3];
        [d.enc setBuffer:qout offset:0 atIndex:4];
        [d.enc setBytes:&a length:sizeof a atIndex:5];
        const double s = gt_run(d, (NSUInteger)T, 1, 256);
        if (i >= UB_WARMUP) t[i - UB_WARMUP] = s;
    }
    const double sec = median_sec(t, reps);
    free(t);
    out->bytes = (double)T * row * 4 + (double)T * (UB_H + 2 * UB_KV) * UB_D * 2;
    out->us_per_call = sec * 1e6;
    out->gbps = out->bytes / sec * 1e-9;
    return 0;
}

static int ub_attn_prefill(int argc, char **argv, int reps, nn_ub_result_t *out) {
    if (argc != 2) return -1;
    const int T = atoi(argv[0]), pos0 = atoi(argv[1]);
    if (T < 1 || pos0 < 0) return -1;
    const int ctx = pos0 + T > 4096 ? pos0 + T : 4096;
    if (!gt_gpu) gt_init();
    const int64_t slab = (int64_t)UB_KV * ctx * UB_D, nq = (int64_t)T * UB_H * UB_D;
    uint16_t *kv = gt_fill_f16(slab, NULL);
    id<MTLBuffer> K = gt_buf(kv, (size_t)slab * 2), V = gt_buf(kv, (size_t)slab * 2);
    free(kv);
    uint16_t *q = malloc((size_t)nq * 2);
    for (int64_t i = 0; i < nq; i++) q[i] = gt_f32_to_bf16(gt_frand());
    id<MTLBuffer> bq = gt_buf(q, (size_t)nq * 2), batt = gt_buf(NULL, (size_t)nq * 2);
    free(q);
    nn_attn_prefill_args a = { T, pos0, UB_H, UB_KV, UB_D, ctx, 0, 1.0f / sqrtf((float)UB_D), 0.0f };
    nn_fc_t fc[2] = { { NN_FC_ATTN_D, 0, UB_D }, { NN_FC_ATTN_SOFTCAP, 1, 0 } };
    id<MTLComputePipelineState> p = gt_pipeline("attn_prefill", fc, 2);
    double *t = malloc((size_t)reps * sizeof *t);
    for (int i = 0; i < UB_WARMUP + reps; i++) {
        gt_dispatch_t d = gt_begin(p);
        [d.enc setBuffer:bq offset:0 atIndex:0];
        [d.enc setBuffer:K offset:0 atIndex:1];
        [d.enc setBuffer:V offset:0 atIndex:2];
        [d.enc setBuffer:batt offset:0 atIndex:3];
        [d.enc setBytes:&a length:sizeof a atIndex:4];
        const double s = gt_run(d, (NSUInteger)((T + 31) / 32), UB_H, 128);
        if (i >= UB_WARMUP) t[i - UB_WARMUP] = s;
    }
    const double sec = median_sec(t, reps);
    free(t);
    const double keys = (double)T * pos0 + (double)T * (T + 1) / 2;
    out->bytes = (double)nq * 2 + (double)(pos0 + T) * UB_KV * UB_D * 2 * 2;
    out->us_per_call = sec * 1e6;
    out->tflops = 4.0 * UB_D * UB_H * keys / sec * 1e-12;
    return 0;
}

NN_UBENCH("attn_dec", "<pos> [n_split]", ub_attn_dec)
NN_UBENCH("attn_merge", "<n_split>", ub_attn_merge)
NN_UBENCH("rope_kvstore", "<T>", ub_rope_kvstore)
NN_UBENCH("attn_prefill", "<T> <pos0>", ub_attn_prefill)
