/* t_rope - rope_kvstore: the prefill store must be bit-identical to attn_dec's
 * decode store, q out must be the bf16 rounding of the reference roped q, and
 * GPT-J / partial-rotation modes must match the reference. */
#include "gpu_test.h"
#include "ref/ref_attn.h"
#include "ref/ref_kernels.h"

#define CTX 4096

static float *rope_table(int D, int rot) {
    float *t = malloc((size_t)CTX * D * 4);
    for (int p = 0; p < CTX; p++)
        for (int i = 0; i < D / 2; i++) {
            const double ang = (double)p * pow(10000.0, -2.0 * i / (double)rot);
            t[p * D + i] = (float)cos(ang);
            t[p * D + D / 2 + i] = (float)sin(ang);
        }
    return t;
}

typedef struct {
    int T, pos0, n_heads, n_kv, D, mode, rot;
    float *qkv, *rope;
    id<MTLBuffer> bqkv, brope, bqout, bpart, batt;
} shape_t;

static shape_t make_shape(int T, int pos0, int n_heads, int n_kv, int D, int mode, int rot) {
    shape_t s = { T, pos0, n_heads, n_kv, D, mode, rot, NULL, NULL, nil, nil, nil, nil, nil };
    const int64_t row = (int64_t)(n_heads + 2 * n_kv) * D;
    s.qkv = gt_fill(row * T);
    s.rope = rope_table(D, rot);
    s.bqkv = gt_buf(s.qkv, (size_t)row * T * 4);
    s.brope = gt_buf(s.rope, (size_t)CTX * D * 4);
    s.bqout = gt_buf(NULL, (size_t)T * n_heads * D * 2);
    s.bpart = gt_buf(NULL, (size_t)n_heads * (2 + D) * 4);
    s.batt = gt_buf(NULL, (size_t)n_heads * D * 2);
    return s;
}

static void run_rope(const shape_t *s, id<MTLBuffer> K, id<MTLBuffer> V) {
    nn_rope_args a = { s->T, s->pos0, s->n_heads, s->n_kv, s->D, CTX, s->mode, s->rot };
    gt_dispatch_t d = gt_begin(gt_pipeline("rope_kvstore", NULL, 0));
    [d.enc setBuffer:s->bqkv offset:0 atIndex:0];
    [d.enc setBuffer:s->brope offset:0 atIndex:1];
    [d.enc setBuffer:K offset:0 atIndex:2];
    [d.enc setBuffer:V offset:0 atIndex:3];
    [d.enc setBuffer:s->bqout offset:0 atIndex:4];
    [d.enc setBytes:&a length:sizeof a atIndex:5];
    gt_run(d, (NSUInteger)s->T, 1, 256);
}

/* decode path: one attn_dec (n_split 1) per row, in order, into K/V; att holds the last row's output */
static void run_dec_rows(const shape_t *s, id<MTLBuffer> K, id<MTLBuffer> V) {
    const int G = s->n_heads / s->n_kv;
    nn_fc_t fc[3] = { { NN_FC_ATTN_D, 0, s->D }, { NN_FC_ATTN_G, 0, G }, { NN_FC_ATTN_SOFTCAP, 1, 0 } };
    id<MTLComputePipelineState> p = gt_pipeline("attn_dec", fc, 3);
    const size_t row_bytes = (size_t)(s->n_heads + 2 * s->n_kv) * s->D * 4;
    id<MTLCommandBuffer> cb = [gt_gpu->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p];
    for (int t = 0; t < s->T; t++) {
        nn_attn_dec_args a = { s->n_heads, s->n_kv, s->D, CTX, s->pos0 + t, 1, s->mode, s->rot,
                               1.0f / sqrtf((float)s->D), 0.0f };
        [enc setBuffer:s->bqkv offset:row_bytes * (size_t)t atIndex:0];
        [enc setBuffer:s->brope offset:0 atIndex:1];
        [enc setBuffer:K offset:0 atIndex:2];
        [enc setBuffer:V offset:0 atIndex:3];
        [enc setBuffer:s->bpart offset:0 atIndex:4];
        [enc setBuffer:s->batt offset:0 atIndex:5];
        [enc setBytes:&a length:sizeof a atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)s->n_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(NN_ATTN_TG, 1, 1)];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String);
        exit(1);
    }
}

/* reference roped q/k rows (nn_ref_rope order) -> expected q out bits and K bits */
static void check_exact(const shape_t *s, id<MTLBuffer> K, id<MTLBuffer> V, const char *nm) {
    const int H = s->n_heads, D = s->D, row = (H + 2 * s->n_kv) * D;
    const uint16_t *qo = s->bqout.contents, *Kc = K.contents, *Vc = V.contents;
    int64_t bad_q = 0, bad_k = 0, bad_v = 0, neox_diff = 0;
    float *tmp = malloc((size_t)row * 4), *tmp2 = malloc((size_t)row * 4);
    for (int t = 0; t < s->T; t++) {
        const int pos = s->pos0 + t;
        memcpy(tmp, s->qkv + (int64_t)t * row, (size_t)row * 4);
        nn_ref_rope(tmp, H + s->n_kv, D, pos, s->mode, s->rot, s->rope);
        if (s->mode == NN_ROPE_NEOX && s->rot == D) {
            memcpy(tmp2, s->qkv + (int64_t)t * row, (size_t)row * 4);
            nn_ref_rope_neox(tmp2, tmp2 + H * D, H, s->n_kv, D, pos, s->rope);
            for (int i = 0; i < (H + s->n_kv) * D; i++) neox_diff += memcmp(&tmp[i], &tmp2[i], 4) != 0;
        }
        for (int h = 0; h < H; h++)
            for (int d = 0; d < D; d++)
                bad_q += qo[((int64_t)t * H + h) * D + d] != gt_f32_to_bf16(tmp[h * D + d]);
        for (int g = 0; g < s->n_kv; g++)
            for (int d = 0; d < D; d++) {
                const int64_t o = ((int64_t)g * CTX + pos) * D + d;
                bad_k += Kc[o] != nn_f32_to_f16(tmp[(H + g) * D + d]);
                bad_v += Vc[o] != nn_f32_to_f16(s->qkv[(int64_t)t * row + (H + s->n_kv + g) * D + d]);
            }
    }
    char n2[128];
    snprintf(n2, sizeof n2, "%s q out == bf16(ref roped q)", nm);
    gt_expect(n2, bad_q == 0);
    snprintf(n2, sizeof n2, "%s K == half(ref roped k)", nm);
    gt_expect(n2, bad_k == 0);
    snprintf(n2, sizeof n2, "%s V == half(v)", nm);
    gt_expect(n2, bad_v == 0);
    if (s->mode == NN_ROPE_NEOX && s->rot == D)
        printf("%-40s info  nn_ref_rope vs nn_ref_rope_neox: %lld of %lld values differ\n", nm,
               (long long)neox_diff, (long long)(s->T * (H + s->n_kv) * D));
    free(tmp); free(tmp2);
}

static void case_prefill_eq_decode(int T, int pos0, int prefilled) {
    const int H = 12, KV = 2, D = 128;
    shape_t s = make_shape(T, pos0, H, KV, D, NN_ROPE_NEOX, D);
    const int64_t slab = (int64_t)KV * CTX * D;
    uint16_t *init = prefilled ? gt_fill_f16(slab, NULL) : calloc((size_t)slab, 2);
    id<MTLBuffer> KA = gt_buf(init, (size_t)slab * 2), VA = gt_buf(init, (size_t)slab * 2);
    id<MTLBuffer> KB = gt_buf(init, (size_t)slab * 2), VB = gt_buf(init, (size_t)slab * 2);
    run_rope(&s, KA, VA);
    run_dec_rows(&s, KB, VB);
    char nm[96];
    snprintf(nm, sizeof nm, "rope T=%d pos0=%d", T, pos0);
    char n2[128];
    snprintf(n2, sizeof n2, "%s K slab prefill == decode", nm);
    gt_expect(n2, memcmp(KA.contents, KB.contents, (size_t)slab * 2) == 0);
    snprintf(n2, sizeof n2, "%s V slab prefill == decode", nm);
    gt_expect(n2, memcmp(VA.contents, VB.contents, (size_t)slab * 2) == 0);
    int64_t touched = 0;
    const uint16_t *Kc = KA.contents, *Vc = VA.contents;
    for (int g = 0; g < KV; g++)
        for (int p = 0; p < CTX; p++) {
            if (p >= pos0 && p < pos0 + T) continue;
            for (int d = 0; d < D; d++) {
                const int64_t o = ((int64_t)g * CTX + p) * D + d;
                touched += Kc[o] != init[o] || Vc[o] != init[o];
            }
        }
    snprintf(n2, sizeof n2, "%s positions outside [pos0, pos0+T) untouched", nm);
    gt_expect(n2, touched == 0);
    check_exact(&s, KA, VA, nm);
    free(init); free(s.qkv); free(s.rope);
}

static void case_mode(int mode, int rot, const char *label) {
    const int H = 2, KV = 1, D = 64, T = 3;
    shape_t s = make_shape(T, 0, H, KV, D, mode, rot);
    const int64_t slab = (int64_t)KV * CTX * D;
    id<MTLBuffer> KA = gt_buf(NULL, (size_t)slab * 2), VA = gt_buf(NULL, (size_t)slab * 2);
    id<MTLBuffer> KB = gt_buf(NULL, (size_t)slab * 2), VB = gt_buf(NULL, (size_t)slab * 2);
    run_rope(&s, KA, VA);
    run_dec_rows(&s, KB, VB);
    char nm[96], n2[128];
    snprintf(nm, sizeof nm, "rope %s rot=%d", label, rot);
    snprintf(n2, sizeof n2, "%s K slab prefill == decode", nm);
    gt_expect(n2, memcmp(KA.contents, KB.contents, (size_t)slab * 2) == 0);
    check_exact(&s, KA, VA, nm);

    const int row = (H + 2 * KV) * D, last = T - 1;
    float *qr = malloc((size_t)H * D * 4);
    memcpy(qr, s.qkv + (int64_t)last * row, (size_t)H * D * 4);
    nn_ref_rope(qr, H, D, last, mode, rot, s.rope);
    float *want = malloc((size_t)H * D * 4);
    nn_ref_attn(qr, 1, last, KA.contents, VA.contents, H, KV, D, CTX, 0, 1.0f / sqrtf((float)D), 0.0f, want);
    float *got = gt_f16_to_f32(s.batt.contents, (int64_t)H * D);
    snprintf(n2, sizeof n2, "%s attn_dec pos=%d vs ref", nm, last);
    gt_check_abs(n2, got, want, (int64_t)H * D, 2e-3);
    free(qr); free(want); free(got); free(s.qkv); free(s.rope);
}

int main(void) {
    gt_init();
    case_prefill_eq_decode(300, 0, 0);
    case_prefill_eq_decode(37, 5, 1);
    case_mode(NN_ROPE_GPTJ, 64, "gptj");
    case_mode(NN_ROPE_NEOX, 32, "neox-partial");
    case_mode(NN_ROPE_GPTJ, 32, "gptj-partial");
    return gt_finish("t_rope");
}
