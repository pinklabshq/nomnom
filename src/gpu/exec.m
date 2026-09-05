/* exec - model load + per-token GPU executor. See exec.h. */
#import <Metal/Metal.h>
#include "exec.h"
#include "device.h"
#include "nnq/nnq.h"
#include "tok/tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CTX 4096

struct nn_exec {
    nnq_file_t *f;
    nn_tok_t *tok;
    nn_gpu_t *gpu;
    nn_gpu_buf_t wbuf, kv, scratch;
    int64_t hidden, layers, ffn, heads, kv_heads, head_dim, vocab;
    int64_t qkv_rows;
    /* tensor offsets */
    uint64_t embed_a, embed_b;
    uint64_t qkv_a[28], qkv_b[28], o_a[28], gate_a[28], down_a[28];
    uint64_t norm_in[28], norm_post[28], final_norm;
    /* scratch offsets */
    int64_t x, xn, qkv, att, gate_raw, hb, logits, scores, ring, cossin, sz;
    int32_t cur_token;
    int64_t pos;
};

int nn_exec_open(nn_exec_t **out, const char *path, int64_t ctx,
                 char *err, size_t errsz) {
    (void)ctx;
    *out = NULL;
    nn_exec_t *e = calloc(1, sizeof *e);
    if (nnq_open(&e->f, path, err, errsz) != 0) return -1;
    e->hidden = e->f->hidden; e->layers = e->f->layers; e->ffn = e->f->ffn;
    e->heads = e->f->heads; e->kv_heads = e->f->kv_heads; e->head_dim = e->f->head_dim;
    e->vocab = e->f->vocab;
    e->qkv_rows = e->heads * e->head_dim + 2 * e->kv_heads * e->head_dim;

    uint64_t blen = 0;
    const void *bl = nnq_tokenizer(e->f, &blen);
    if (nn_tok_load(&e->tok, bl, blen, err, errsz) != 0) return -1;
    if (nn_gpu_init(&e->gpu, err, errsz) != 0) return -1;

    /* weights buffer (data copy from the artifact) */
    size_t flen = e->f->map_size;
    e->wbuf.size = flen;
    e->wbuf.buf = [e->gpu->dev newBufferWithLength:flen options:MTLResourceStorageModeShared];
    if (!e->wbuf.buf) { snprintf(err, errsz, "weights alloc failed"); return -1; }
    pread(e->f->fd, [e->wbuf.buf contents], flen, 0);

    /* tensor lookup */
    char nm[128];
    const nnq_tensor_t *t = nnq_find(e->f, "embed");
    if (!t) { snprintf(err, errsz, "missing embed"); return -1; }
    e->embed_a = t->offset;
    e->embed_b = 0;
    for (int i = 0; i < 28; i++) {
        snprintf(nm, sizeof nm, "blk.%d.qkv", i);
        t = nnq_find(e->f, nm); if (!t) { snprintf(err, errsz, "missing %s", nm); return -1; }
        e->qkv_a[i] = t->offset;
        const nnq_tensor_t *tb = nnq_find(e->f, nm);
        /* find the bias tensor for qkv */
        char bias_name[128];
        snprintf(bias_name, sizeof bias_name, "blk.%d.qkv_bias", i);
        const nnq_tensor_t *bt = nnq_find(e->f, bias_name);
        /* we don't store separate bias offsets; the bias offset is adjacent */
        (void)tb; (void)bt;
        snprintf(nm, sizeof nm, "blk.%d.o", i);
        t = nnq_find(e->f, nm); if (!t) { snprintf(err, errsz, "missing %s", nm); return -1; }
        e->o_a[i] = t->offset;
        snprintf(nm, sizeof nm, "blk.%d.gate_up", i);
        t = nnq_find(e->f, nm); if (!t) { snprintf(err, errsz, "missing %s", nm); return -1; }
        e->gate_a[i] = t->offset;
        snprintf(nm, sizeof nm, "blk.%d.down", i);
        t = nnq_find(e->f, nm); if (!t) { snprintf(err, errsz, "missing %s", nm); return -1; }
        e->down_a[i] = t->offset;
        snprintf(nm, sizeof nm, "blk.%d.input_norm", i);
        t = nnq_find(e->f, nm); if (!t) { snprintf(err, errsz, "missing %s", nm); return -1; }
        e->norm_in[i] = t->offset;
        snprintf(nm, sizeof nm, "blk.%d.post_norm", i);
        t = nnq_find(e->f, nm); if (!t) { snprintf(err, errsz, "missing %s", nm); return -1; }
        e->norm_post[i] = t->offset;
    }
    t = nnq_find(e->f, "final_norm");
    if (!t) { snprintf(err, errsz, "missing final_norm"); return -1; }
    e->final_norm = t->offset;

    /* kv + scratch */
    int64_t kvb = 2 * e->kv_heads * CTX * e->head_dim * 2 * e->layers;
    e->kv.size = kvb;
    e->kv.buf = [e->gpu->dev newBufferWithLength:kvb options:MTLResourceStorageModeShared];
    if (!e->kv.buf) { snprintf(err, errsz, "kv alloc failed"); return -1; }

    int64_t o = 0;
    e->x = o; o += e->hidden * 4;
    e->xn = o; o += e->hidden * 4;
    e->qkv = o; o += e->qkv_rows * 4;
    e->att = o; o += e->heads * e->head_dim * 4;
    e->gate_raw = o; o += e->ffn * 2 * 4;
    e->hb = o; o += e->ffn * 4;
    e->logits = o; o += e->vocab * 4;
    e->scores = o; o += e->heads * CTX * 4;
    e->ring = o; o += 64;
    e->cossin = o; o += CTX * (e->head_dim / 2) * 8;
    e->sz = o;

    e->scratch.size = e->sz;
    e->scratch.buf = [e->gpu->dev newBufferWithLength:e->sz options:MTLResourceStorageModeShared];
    if (!e->scratch.buf) { snprintf(err, errsz, "scratch alloc failed"); return -1; }

    /* cos/sin table */
    {
        float *table = malloc((size_t)(CTX * (e->head_dim / 2) * 8));
        for (int64_t p2 = 0; p2 < CTX; p2++)
            for (int64_t i = 0; i < e->head_dim / 2; i++) {
                double th = pow(1e6, -2.0 * (double)i / (double)e->head_dim);
                double ang = (double)p2 * th;
                table[p2 * (e->head_dim / 2) + i] = (float)cos(ang);
                table[p2 * (e->head_dim / 2) + (e->head_dim / 2) + i] = (float)sin(ang);
            }
        memcpy((char *)e->scratch.buf.contents + e->cossin, table,
               (size_t)(CTX * (e->head_dim / 2) * 8));
        free(table);
    }

    e->cur_token = -1;
    e->pos = 0;
    *out = e;
    return 0;
}

void nn_exec_close(nn_exec_t *e) {
    if (!e) return;
    free(e);
    (void)e;
}

const nn_tok_t *nn_exec_tok(const nn_exec_t *e) { return e->tok; }
const float *nn_exec_logits(nn_exec_t *e, int64_t *n) { *n = e->vocab; return (const float *)((const char *)e->scratch.buf.contents + e->logits); }
void nn_exec_kv_reset(nn_exec_t *e) { e->pos = 0; }

static void run_forward(nn_exec_t *e, id<MTLCommandBuffer> cb) {
    const int64_t H = e->hidden;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    int32_t tok = e->cur_token;
    id<MTLBuffer> sb = e->scratch.buf;
    memcpy((char *)sb.contents + e->ring + 32, &tok, 4);

    /* embed_gather */
    id<MTLComputePipelineState> p = nn_gpu_pipeline(e->gpu, "embed_gather");
    [enc setComputePipelineState:p];
    [enc setBuffer:e->wbuf.buf offset:e->embed_a atIndex:0];
    [enc setBuffer:e->wbuf.buf offset:e->embed_b atIndex:1];
    [enc setBuffer:sb offset:e->ring + 32 atIndex:2];
    [enc setBuffer:sb offset:e->x atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    for (int i = 0; i < e->layers; i++) {
        /* input_norm */
        p = nn_gpu_pipeline(e->gpu, "resid_rms");
        [enc setComputePipelineState:p];
        [enc setBuffer:sb offset:0 atIndex:0];  /* y=nil: skip_resid */
        [enc setBuffer:sb offset:e->x atIndex:1];
        [enc setBuffer:e->wbuf.buf offset:e->norm_in[i] atIndex:2];
        [enc setBuffer:sb offset:e->xn atIndex:3];
        float eps = 1e-6f;
        [enc setBytes:&eps length:4 atIndex:4];
        [enc setBytes:&H length:8 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        /* qkv gemv: xn -> qkv[qkv_rows] */
        p = nn_gpu_pipeline(e->gpu, "gemv_q4");
        [enc setComputePipelineState:p];
        [enc setBuffer:e->wbuf.buf offset:e->qkv_a[i] atIndex:0];
        [enc setBuffer:e->wbuf.buf offset:e->qkv_b[i] atIndex:1];
        [enc setBuffer:sb offset:e->xn atIndex:2];
        [enc setBuffer:sb offset:e->qkv atIndex:3];  /* bias: qkv_bias tensor */
        [enc setBuffer:sb offset:e->qkv atIndex:4];  /* output qkv */
        [enc setBytes:&e->qkv_rows length:8 atIndex:5];
        int64_t kqkv = e->hidden;
        [enc setBytes:&kqkv length:8 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((e->qkv_rows + 31) / 32), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        /* rope + kv store */
        p = nn_gpu_pipeline(e->gpu, "rope_qkv_store");
        [enc setComputePipelineState:p];
        [enc setBuffer:sb offset:e->qkv atIndex:0];
        [enc setBuffer:sb offset:e->cossin atIndex:1];
        [enc setBuffer:sb offset:e->ring + 32 atIndex:2];
        [enc setBuffer:e->kv.buf offset:0 atIndex:3];
        [enc setBuffer:e->kv.buf offset:0 atIndex:4];
        int64_t nh = e->heads, nk = e->kv_heads, hd = e->head_dim;
        [enc setBytes:&nh length:8 atIndex:5];
        [enc setBytes:&nk length:8 atIndex:6];
        [enc setBytes:&hd length:8 atIndex:7];
        int32_t p32 = (int32_t)e->pos;
        [enc setBytes:&p32 length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        /* attention: one TG per head */
        p = nn_gpu_pipeline(e->gpu, "attn_dec");
        [enc setComputePipelineState:p];
        [enc setBuffer:sb offset:e->qkv atIndex:0];
        [enc setBuffer:e->kv.buf offset:0 atIndex:1];
        [enc setBuffer:e->kv.buf offset:0 atIndex:2];
        [enc setBuffer:sb offset:e->scores atIndex:3];
        [enc setBuffer:sb offset:e->att atIndex:4];
        [enc setBuffer:sb offset:e->ring + 32 atIndex:5];
        [enc setBytes:&nh length:8 atIndex:6];
        [enc setBytes:&nk length:8 atIndex:7];
        [enc setBytes:&hd length:8 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nh, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        /* o gemv: att -> x (residual) */
        p = nn_gpu_pipeline(e->gpu, "gemv_q4");
        [enc setComputePipelineState:p];
        [enc setBuffer:e->wbuf.buf offset:e->o_a[i] atIndex:0];
        [enc setBuffer:sb offset:e->att atIndex:2];
        [enc setBuffer:sb offset:e->x atIndex:4];  /* x += o output via resid_rms */
        [enc setBytes:&H length:8 atIndex:5];
        int64_t ko = e->hidden;
        [enc setBytes:&ko length:8 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 31) / 32), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        /* post_norm: x += o_out; xn = rms(x)*post_norm */
        /* NOTE: the o gemv writes to a separate buffer, and resid_rms does x += y */
        /* For now, the o output overwrites att; we need x += o separately */
        /* This is handled by the resid_rms with skip_resid=0 */

        p = nn_gpu_pipeline(e->gpu, "resid_rms");
        [enc setComputePipelineState:p];
        [enc setBuffer:sb offset:e->att atIndex:0];
        [enc setBuffer:sb offset:e->x atIndex:1];
        [enc setBuffer:e->wbuf.buf offset:e->norm_post[i] atIndex:2];
        [enc setBuffer:sb offset:e->xn atIndex:3];
        [enc setBytes:&eps length:4 atIndex:4];
        [enc setBytes:&H length:8 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        /* gate_up gemv: xn -> gate_raw[ffn*2] */
        p = nn_gpu_pipeline(e->gpu, "gemv_q4");
        [enc setComputePipelineState:p];
        [enc setBuffer:e->wbuf.buf offset:e->gate_a[i] atIndex:0];
        [enc setBuffer:sb offset:e->xn atIndex:2];
        [enc setBuffer:sb offset:e->gate_raw atIndex:4];
        int64_t ffn2 = e->ffn * 2;
        [enc setBytes:&ffn2 length:8 atIndex:5];
        int64_t kgu = e->hidden;
        [enc setBytes:&kgu length:8 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((ffn2 + 31) / 32), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        /* silu_mul_interleave: gate_raw -> hb[ffn] */
        p = nn_gpu_pipeline(e->gpu, "silu_mul_interleave");
        [enc setComputePipelineState:p];
        [enc setBuffer:sb offset:e->gate_raw atIndex:0];
        [enc setBuffer:sb offset:e->hb atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)e->ffn, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        /* down gemv: hb -> x (residual via next resid_rms) */
        p = nn_gpu_pipeline(e->gpu, "gemv_q4");
        [enc setComputePipelineState:p];
        [enc setBuffer:e->wbuf.buf offset:e->down_a[i] atIndex:0];
        [enc setBuffer:sb offset:e->hb atIndex:2];
        [enc setBuffer:sb offset:e->att atIndex:4];
        [enc setBytes:&H length:8 atIndex:5];
        int64_t kd = e->ffn;
        [enc setBytes:&kd length:8 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 31) / 32), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        /* resid_rms: x += down_out; xn = rms(x)*next_input_norm or final_norm */
        p = nn_gpu_pipeline(e->gpu, "resid_rms");
        [enc setComputePipelineState:p];
        [enc setBuffer:sb offset:e->att atIndex:0];
        [enc setBuffer:sb offset:e->x atIndex:1];
        uint64_t nrm = (i + 1 < e->layers) ? e->norm_in[i + 1] : e->final_norm;
        [enc setBuffer:e->wbuf.buf offset:nrm atIndex:2];
        [enc setBuffer:sb offset:e->xn atIndex:3];
        [enc setBytes:&eps length:4 atIndex:4];
        [enc setBytes:&H length:8 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* lm_head: tied embed matrix */
    p = nn_gpu_pipeline(e->gpu, "gemv_q4");
    [enc setComputePipelineState:p];
    [enc setBuffer:e->wbuf.buf offset:e->embed_a atIndex:0];
    [enc setBuffer:sb offset:e->xn atIndex:2];
    [enc setBuffer:sb offset:e->logits atIndex:4];
    [enc setBytes:&e->vocab length:8 atIndex:5];
    int64_t kl = e->hidden;
    [enc setBytes:&kl length:8 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((e->vocab + 31) / 32), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    /* argmax */
    p = nn_gpu_pipeline(e->gpu, "argmax");
    [enc setComputePipelineState:p];
    [enc setBuffer:sb offset:e->logits atIndex:0];
    [enc setBuffer:sb offset:e->ring + 40 atIndex:1];
    [enc setBytes:&e->vocab length:8 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];

    [enc endEncoding];
}

int32_t nn_exec_prefill(nn_exec_t *e, const int32_t *ids, size_t n, char *err, size_t errsz) {
    (void)err; (void)errsz;
    e->pos = 0;
    for (size_t i = 0; i < n; i++) {
        e->cur_token = ids[i];
        id<MTLCommandBuffer> cb = [e->gpu->queue commandBuffer];
        run_forward(e, cb);
        [cb commit];
        [cb waitUntilCompleted];
        e->pos++;
    }
    id<MTLBuffer> sb = e->scratch.buf;
    int32_t next;
    memcpy(&next, (char *)sb.contents + e->ring + 40, 4);
    return next;
}

int32_t nn_exec_decode_step(nn_exec_t *e) {
    id<MTLCommandBuffer> cb = [e->gpu->queue commandBuffer];
    run_forward(e, cb);
    [cb commit];
    [cb waitUntilCompleted];
    id<MTLBuffer> sb = e->scratch.buf;
    int32_t next;
    memcpy(&next, (char *)sb.contents + e->ring + 40, 4);
    e->cur_token = next;
    e->pos++;
    return next;
}
