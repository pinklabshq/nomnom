/* exec - model load + per-token GPU executor. */
#import <Metal/Metal.h>
#include "exec.h"
#include "device.h"
#include "nnq/nnq.h"
#include "nnq/quant.h"
#include "tok/tokenizer.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CTX 4096
#define MAX_LAYERS 64
#define GPU_TIMEOUT_NS (30ull * 1000000000ull)

/* region A (nibbles) and region B (scale/bias words) file offsets */
typedef struct { uint64_t a, b; } qw_t;

struct nn_exec {
    nnq_file_t *f;
    nn_tok_t *tok;
    nn_gpu_t *gpu;
    nn_gpu_buf_t wbuf, kv, scratch, zeros;
    int64_t hidden, layers, ffn, heads, kv_heads, head_dim, vocab;
    int64_t qkv_rows;
    qw_t embed;
    qw_t qkv[MAX_LAYERS], o[MAX_LAYERS], gate_up[MAX_LAYERS], down[MAX_LAYERS];
    uint64_t qkv_bias[MAX_LAYERS], norm_in[MAX_LAYERS], norm_post[MAX_LAYERS], final_norm;
    int64_t kv_layer_bytes, kv_half_bytes;
    int64_t x, xn, qkv_act, att, gate_raw, hb, logits, scores, ring, cossin, sz;
    id<MTLComputePipelineState> p_embed, p_gemv, p_gemv_nb, p_silu, p_rms, p_rope, p_attn, p_argmax;
    NSUInteger argmax_tg;
    int32_t cur_token;
    int64_t pos;
};

/* ring slots (bytes from e->ring) */
enum { RING_TOKEN = 32, RING_POS = 36, RING_OUT = 40 };

static int find_off(nn_exec_t *e, const char *nm, uint64_t *off, char *err, size_t errsz) {
    const nnq_tensor_t *t = nnq_find(e->f, nm);
    if (!t) { snprintf(err, errsz, "missing %s", nm); return -1; }
    *off = t->offset;
    return 0;
}

static int find_q4(nn_exec_t *e, const char *nm, qw_t *q, int64_t N, int64_t K,
                   char *err, size_t errsz) {
    const nnq_tensor_t *t = nnq_find(e->f, nm);
    if (!t) { snprintf(err, errsz, "missing %s", nm); return -1; }
    if (t->cls != NNQ_CLASS_Q4A_G64 || t->shape[0] != N || t->shape[1] != K) {
        snprintf(err, errsz, "%s: expected Q4A_G64 [%lld,%lld], got %s [%lld,%lld]", nm,
                 (long long)N, (long long)K, nnq_class_name(t->cls),
                 (long long)t->shape[0], (long long)t->shape[1]);
        return -1;
    }
    uint64_t a_bytes = nn_quant_region_a_bytes(4, N, K);
    uint64_t a_pad = (64 - a_bytes % 64) % 64;
    q->a = t->offset;
    q->b = t->offset + a_bytes + a_pad;
    if (a_bytes + a_pad + nn_quant_region_b_bytes(N, K) > t->nbytes) {
        snprintf(err, errsz, "%s: payload smaller than regions A+B", nm);
        return -1;
    }
    return 0;
}

static int pipeline(nn_exec_t *e, const char *fn, id<MTLComputePipelineState> __strong *out,
                    char *err, size_t errsz) {
    *out = nn_gpu_pipeline(e->gpu, fn);
    if (!*out) { snprintf(err, errsz, "kernel %s: pipeline creation failed", fn); return -1; }
    return 0;
}

int nn_exec_open(nn_exec_t **out, const char *path, int64_t ctx,
                 char *err, size_t errsz) {
    (void)ctx;
    *out = NULL;
    nn_exec_t *e = calloc(1, sizeof *e);
    if (nnq_open(&e->f, path, err, errsz) != 0) return -1;
    e->hidden = e->f->hidden; e->layers = e->f->layers; e->ffn = e->f->ffn;
    e->heads = e->f->heads; e->kv_heads = e->f->kv_heads; e->head_dim = e->f->head_dim;
    e->vocab = e->f->vocab;
    e->qkv_rows = (e->heads + 2 * e->kv_heads) * e->head_dim;
    if (e->layers > MAX_LAYERS) { snprintf(err, errsz, "too many layers (%lld)", (long long)e->layers); return -1; }
    if (e->hidden % 64 || e->ffn % 64 || e->heads % e->kv_heads || e->head_dim % 2) {
        snprintf(err, errsz, "unsupported dims hidden=%lld ffn=%lld heads=%lld kv=%lld D=%lld",
                 (long long)e->hidden, (long long)e->ffn, (long long)e->heads,
                 (long long)e->kv_heads, (long long)e->head_dim);
        return -1;
    }

    uint64_t blen = 0;
    const void *bl = nnq_tokenizer(e->f, &blen);
    if (nn_tok_load(&e->tok, bl, blen, err, errsz) != 0) return -1;
    if (nn_gpu_init(&e->gpu, err, errsz) != 0) return -1;

    if (pipeline(e, "embed_gather", &e->p_embed, err, errsz) ||
        pipeline(e, "gemv_q4", &e->p_gemv, err, errsz) ||
        pipeline(e, "gemv_q4_nb", &e->p_gemv_nb, err, errsz) ||
        pipeline(e, "silu_mul_interleave", &e->p_silu, err, errsz) ||
        pipeline(e, "resid_rms", &e->p_rms, err, errsz) ||
        pipeline(e, "rope_qkv_store", &e->p_rope, err, errsz) ||
        pipeline(e, "attn_dec", &e->p_attn, err, errsz) ||
        pipeline(e, "argmax", &e->p_argmax, err, errsz))
        return -1;
    NSUInteger tg = 1, mx = e->p_argmax.maxTotalThreadsPerThreadgroup;
    while (tg * 2 <= mx && tg < 1024) tg *= 2;
    e->argmax_tg = tg;

    /* weights buffer */
    size_t flen = e->f->map_size;
    e->wbuf.size = flen;
    e->wbuf.buf = [e->gpu->dev newBufferWithLength:flen options:MTLResourceStorageModeShared];
    if (!e->wbuf.buf) { snprintf(err, errsz, "weights alloc failed"); return -1; }
    if (pread(e->f->fd, [e->wbuf.buf contents], flen, 0) != (ssize_t)flen) {
        snprintf(err, errsz, "weights read failed"); return -1;
    }

    /* tensor offsets */
    const int64_t H = e->hidden, D = e->head_dim;
    char nm[128];
    if (find_q4(e, "embed", &e->embed, e->vocab, H, err, errsz)) return -1;
    for (int i = 0; i < e->layers; i++) {
        snprintf(nm, sizeof nm, "blk.%d.qkv", i);
        if (find_q4(e, nm, &e->qkv[i], e->qkv_rows, H, err, errsz)) return -1;
        snprintf(nm, sizeof nm, "blk.%d.qkv_bias", i);
        if (find_off(e, nm, &e->qkv_bias[i], err, errsz)) return -1;
        snprintf(nm, sizeof nm, "blk.%d.o", i);
        if (find_q4(e, nm, &e->o[i], H, e->heads * D, err, errsz)) return -1;
        snprintf(nm, sizeof nm, "blk.%d.gate_up", i);
        if (find_q4(e, nm, &e->gate_up[i], 2 * e->ffn, H, err, errsz)) return -1;
        snprintf(nm, sizeof nm, "blk.%d.down", i);
        if (find_q4(e, nm, &e->down[i], H, e->ffn, err, errsz)) return -1;
        snprintf(nm, sizeof nm, "blk.%d.input_norm", i);
        if (find_off(e, nm, &e->norm_in[i], err, errsz)) return -1;
        snprintf(nm, sizeof nm, "blk.%d.post_norm", i);
        if (find_off(e, nm, &e->norm_post[i], err, errsz)) return -1;
    }
    if (find_off(e, "final_norm", &e->final_norm, err, errsz)) return -1;

    /* kv: per layer K[kv_heads][CTX][D] f16 then V[kv_heads][CTX][D] f16 */
    e->kv_half_bytes = e->kv_heads * CTX * D * 2;
    e->kv_layer_bytes = 2 * e->kv_half_bytes;
    int64_t kvb = e->kv_layer_bytes * e->layers;
    e->kv.size = kvb;
    e->kv.buf = [e->gpu->dev newBufferWithLength:kvb options:MTLResourceStorageModeShared];
    if (!e->kv.buf) { snprintf(err, errsz, "kv alloc failed"); return -1; }

    int64_t o = 0;
    e->x = o; o += H * 4;
    e->xn = o; o += H * 4;
    e->qkv_act = o; o += e->qkv_rows * 4;
    e->att = o; o += e->heads * D * 4;
    e->gate_raw = o; o += e->ffn * 2 * 4;
    e->hb = o; o += e->ffn * 4;
    e->logits = o; o += e->vocab * 4;
    e->scores = o; o += e->heads * CTX * 4;
    e->ring = o; o += 64;
    e->cossin = o; o += CTX * (D / 2) * 8;
    e->sz = o;

    e->scratch.size = e->sz;
    e->scratch.buf = [e->gpu->dev newBufferWithLength:e->sz options:MTLResourceStorageModeShared];
    if (!e->scratch.buf) { snprintf(err, errsz, "scratch alloc failed"); return -1; }
    e->zeros.size = H * 4;
    e->zeros.buf = [e->gpu->dev newBufferWithLength:H * 4 options:MTLResourceStorageModeShared];
    if (!e->zeros.buf) { snprintf(err, errsz, "zeros alloc failed"); return -1; }
    memset([e->zeros.buf contents], 0, H * 4);

    /* cos/sin table [CTX][D/2 cos | D/2 sin] */
    {
        const int64_t halfd = D / 2;
        float *table = (float *)((char *)e->scratch.buf.contents + e->cossin);
        const double theta = e->f->rope_theta > 0 ? e->f->rope_theta : 10000.0;
        for (int64_t p2 = 0; p2 < CTX; p2++)
            for (int64_t i2 = 0; i2 < halfd; i2++) {
                double freq = pow(theta, -2.0 * (double)i2 / (double)D);
                double ang = (double)p2 * freq;
                table[p2 * D + i2] = (float)cos(ang);
                table[p2 * D + halfd + i2] = (float)sin(ang);
            }
    }

    e->cur_token = -1;
    e->pos = 0;
    *out = e;
    return 0;
}

void nn_exec_close(nn_exec_t *e) {
    if (!e) return;
    nn_tok_free(e->tok);
    nn_gpu_free(e->gpu);
    nnq_close(e->f);
    free(e);
}

const nn_tok_t *nn_exec_tok(const nn_exec_t *e) { return e->tok; }
const float *nn_exec_logits(nn_exec_t *e, int64_t *n) { *n = e->vocab; return (const float *)((const char *)e->scratch.buf.contents + e->logits); }
void nn_exec_kv_reset(nn_exec_t *e) { e->pos = 0; }

static NSUInteger tgs(int64_t n, NSUInteger per) { return (NSUInteger)((n + (int64_t)per - 1) / (int64_t)per); }

static void gemv_nb(nn_exec_t *e, id<MTLComputeCommandEncoder> enc, qw_t w,
                    int64_t N, int64_t K, int64_t x_off, int64_t y_off) {
    [enc setComputePipelineState:e->p_gemv_nb];
    [enc setBuffer:e->wbuf.buf offset:w.a atIndex:0];
    [enc setBuffer:e->wbuf.buf offset:w.b atIndex:1];
    [enc setBuffer:e->scratch.buf offset:x_off atIndex:2];
    [enc setBuffer:e->scratch.buf offset:y_off atIndex:3];
    [enc setBytes:&N length:8 atIndex:4];
    [enc setBytes:&K length:8 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(tgs(N, 128), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void resid_rms(nn_exec_t *e, id<MTLComputeCommandEncoder> enc,
                      id<MTLBuffer> ybuf, int64_t y_off, uint64_t gamma_off) {
    float eps = (float)e->f->eps;
    [enc setComputePipelineState:e->p_rms];
    [enc setBuffer:ybuf offset:y_off atIndex:0];
    [enc setBuffer:e->scratch.buf offset:e->x atIndex:1];
    [enc setBuffer:e->wbuf.buf offset:gamma_off atIndex:2];
    [enc setBuffer:e->scratch.buf offset:e->xn atIndex:3];
    [enc setBytes:&eps length:4 atIndex:4];
    [enc setBytes:&e->hidden length:8 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void run_forward(nn_exec_t *e, id<MTLCommandBuffer> cb) {
    const int64_t H = e->hidden, D = e->head_dim, nh = e->heads, nk = e->kv_heads;
    id<MTLBuffer> sb = e->scratch.buf;
    int32_t tok = e->cur_token, p32 = (int32_t)e->pos;
    memcpy((char *)sb.contents + e->ring + RING_TOKEN, &tok, 4);
    memcpy((char *)sb.contents + e->ring + RING_POS, &p32, 4);

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    [enc setComputePipelineState:e->p_embed];
    [enc setBuffer:e->wbuf.buf offset:e->embed.a atIndex:0];
    [enc setBuffer:e->wbuf.buf offset:e->embed.b atIndex:1];
    [enc setBuffer:sb offset:e->ring + RING_TOKEN atIndex:2];
    [enc setBuffer:sb offset:e->x atIndex:3];
    [enc setBytes:&e->hidden length:8 atIndex:4];
    [enc setBytes:&e->vocab length:8 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    resid_rms(e, enc, e->zeros.buf, 0, e->norm_in[0]);

    for (int i = 0; i < e->layers; i++) {
        [enc setComputePipelineState:e->p_gemv];
        [enc setBuffer:e->wbuf.buf offset:e->qkv[i].a atIndex:0];
        [enc setBuffer:e->wbuf.buf offset:e->qkv[i].b atIndex:1];
        [enc setBuffer:sb offset:e->xn atIndex:2];
        [enc setBuffer:e->wbuf.buf offset:e->qkv_bias[i] atIndex:3];
        [enc setBuffer:sb offset:e->qkv_act atIndex:4];
        [enc setBytes:&e->qkv_rows length:8 atIndex:5];
        [enc setBytes:&H length:8 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(tgs(e->qkv_rows, 128), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        const NSUInteger k_off = (NSUInteger)(i * e->kv_layer_bytes);
        const NSUInteger v_off = k_off + (NSUInteger)e->kv_half_bytes;

        [enc setComputePipelineState:e->p_rope];
        [enc setBuffer:sb offset:e->qkv_act atIndex:0];
        [enc setBuffer:sb offset:e->cossin atIndex:1];
        [enc setBuffer:sb offset:e->ring + RING_POS atIndex:2];
        [enc setBuffer:e->kv.buf offset:k_off atIndex:3];
        [enc setBuffer:e->kv.buf offset:v_off atIndex:4];
        [enc setBytes:&nh length:8 atIndex:5];
        [enc setBytes:&nk length:8 atIndex:6];
        [enc setBytes:&D length:8 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:e->p_attn];
        [enc setBuffer:sb offset:e->qkv_act atIndex:0];
        [enc setBuffer:e->kv.buf offset:k_off atIndex:1];
        [enc setBuffer:e->kv.buf offset:v_off atIndex:2];
        [enc setBuffer:sb offset:e->scores atIndex:3];
        [enc setBuffer:sb offset:e->att atIndex:4];
        [enc setBuffer:sb offset:e->ring + RING_POS atIndex:5];
        [enc setBytes:&nh length:8 atIndex:6];
        [enc setBytes:&nk length:8 atIndex:7];
        [enc setBytes:&D length:8 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nh, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        gemv_nb(e, enc, e->o[i], H, nh * D, e->att, e->gate_raw);
        resid_rms(e, enc, sb, e->gate_raw, e->norm_post[i]);

        gemv_nb(e, enc, e->gate_up[i], 2 * e->ffn, H, e->xn, e->gate_raw);

        [enc setComputePipelineState:e->p_silu];
        [enc setBuffer:sb offset:e->gate_raw atIndex:0];
        [enc setBuffer:sb offset:e->hb atIndex:1];
        [enc setBytes:&e->ffn length:8 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(tgs(e->ffn, 64), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        gemv_nb(e, enc, e->down[i], H, e->ffn, e->hb, e->qkv_act);
        resid_rms(e, enc, sb, e->qkv_act, (i + 1 < e->layers) ? e->norm_in[i + 1] : e->final_norm);
    }

    gemv_nb(e, enc, e->embed, e->vocab, H, e->xn, e->logits);

    [enc setComputePipelineState:e->p_argmax];
    [enc setBuffer:sb offset:e->logits atIndex:0];
    [enc setBuffer:sb offset:e->ring + RING_OUT atIndex:1];
    [enc setBytes:&e->vocab length:8 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(e->argmax_tg, 1, 1)];

    [enc endEncoding];
}

/* one forward on the GPU; returns the argmax id, or -1 with err set */
static int32_t run_token(nn_exec_t *e, char *err, size_t errsz) {
    if (e->pos >= CTX) { snprintf(err, errsz, "context full (%d)", CTX); return -1; }
    if (e->cur_token < 0 || e->cur_token >= e->vocab) {
        snprintf(err, errsz, "token id %d out of range", e->cur_token); return -1;
    }
    id<MTLCommandBuffer> cb = [e->gpu->queue commandBuffer];
    run_forward(e, cb);
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    [cb addCompletedHandler:^(id<MTLCommandBuffer> c) { (void)c; dispatch_semaphore_signal(done); }];
    [cb commit];
    if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, (int64_t)GPU_TIMEOUT_NS)) != 0) {
        fprintf(stderr, "nomnom: GPU command buffer did not complete within %llu s (pos=%lld token=%d), aborting\n",
                GPU_TIMEOUT_NS / 1000000000ull, (long long)e->pos, e->cur_token);
        _exit(3);
    }
    if (cb.status != MTLCommandBufferStatusCompleted) {
        snprintf(err, errsz, "GPU command buffer failed (status %ld): %s", (long)cb.status,
                 cb.error ? cb.error.localizedDescription.UTF8String : "no error object");
        return -1;
    }
    int32_t next;
    memcpy(&next, (char *)e->scratch.buf.contents + e->ring + RING_OUT, 4);
    return next;
}

int32_t nn_exec_prefill(nn_exec_t *e, const int32_t *ids, size_t n, char *err, size_t errsz) {
    e->pos = 0;
    int32_t next = -1;
    for (size_t i = 0; i < n; i++) {
        e->cur_token = ids[i];
        next = run_token(e, err, errsz);
        if (next < 0) return -1;
        e->pos++;
    }
    e->cur_token = next;
    return next;
}

int32_t nn_exec_decode_step(nn_exec_t *e) {
    char err[512];
    int32_t next = run_token(e, err, sizeof err);
    if (next < 0) { fprintf(stderr, "nomnom: decode failed: %s\n", err); return -1; }
    e->cur_token = next;
    e->pos++;
    return next;
}
