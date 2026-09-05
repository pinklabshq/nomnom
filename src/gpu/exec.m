/* exec - model load + per-token GPU executor. See exec.h. */
#import <Metal/Metal.h>
#include "exec.h"
#include "device.h"
#include "nnq/nnq.h"
#include "tok/tokenizer.h"
#include "ref/ref_kernels.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CTX 4096

struct nn_exec {
    nnq_file_t *f;
    nn_tok_t *tok;
    nn_gpu_t *gpu;
    nn_gpu_buf_t wbuf;         /* whole artifact */
    nn_gpu_buf_t kv;           /* [kv_heads][ctx][D] half, both k and v */
    nn_gpu_buf_t scratch;      /* x, xn, qkv, att, gate_raw, hb, logits, scores, ring */

    /* model config */
    int64_t hidden, layers, ffn, heads, kv_heads, head_dim, vocab;
    int64_t n_kv_bytes;        /* per-layer kv bytes (k + v) */
    int64_t qkv_rows;

    /* tensor offsets (artifact-relative) */
    struct { uint64_t a, b; } t_embed;
    struct { uint64_t a, b, bias; } *t_qkv;
    struct { uint64_t a, b; } *t_o;
    struct { uint64_t a, b; } *t_gate_up;
    struct { uint64_t a, b; } *t_down;
    struct { uint64_t off; } *t_in_norm, *t_post_norm;
    uint64_t final_norm_off;

    /* scratch offsets in the arena */
    int64_t off_x, off_xn, off_qkv, off_att, off_gate_raw, off_hb, off_logits, off_scores, off_ring, off_cossin;
    int64_t scratch_size;

    int32_t token;             /* current token fed to the GPU */
    int32_t ring_read;         /* last argmax id read back */
    int64_t pos;               /* sequence->position */
};

/* tensor lookup helpers: roles -> offsets */
static const nnq_tensor_t *find_t(const nnq_file_t *f, const char *name) {
    return nnq_find(f, name);
}

int nn_exec_open(nn_exec_t **out, const char *artifact_path, int64_t ctx,
                 char *err, size_t errsz) {
    (void)ctx;   /* M1: KV sized CTX=4096 */
    *out = NULL;
    nn_exec_t *e = calloc(1, sizeof *e);

    if (nnq_open(&e->f, artifact_path, err, errsz) != 0) return -1;
    e->hidden = e->f->hidden; e->layers = e->f->layers; e->ffn = e->f->ffn;
    e->heads = e->f->heads; e->kv_heads = e->f->kv_heads; e->head_dim = e->f->head_dim;
    e->vocab = e->f->vocab;
    e->qkv_rows = e->heads * e->head_dim + 2 * e->kv_heads * e->head_dim;

        uint64_t blob_len = 0;
    const void *blob = nnq_tokenizer(e->f, &blob_len);
    if (nn_tok_load(&e->tok, blob, blob_len, err, errsz) != 0) return -1;

    if (nn_gpu_init(&e->gpu, err, errsz) != 0) return -1;

    /* weights: regular Metal buffer with a data copy */
    size_t flen = e->f->map_size;
    e->wbuf.size = flen;
    e->wbuf.buf = [e->gpu->dev newBufferWithLength:flen options:MTLResourceStorageModeShared];
    if (!e->wbuf.buf) { snprintf(err, errsz, "weights alloc failed"); return -1; }
    pread(e->f->fd, e->wbuf.buf.contents, flen, 0);

    fprintf(stderr, "DBG tensor offsets, layers=%lld\n", (long long)e->layers);
    /* tensor offsets */
    e->t_qkv = calloc(e->layers, sizeof *e->t_qkv);
    e->t_o = calloc(e->layers, sizeof *e->t_o);
    e->t_gate_up = calloc(e->layers, sizeof *e->t_gate_up);
    e->t_down = calloc(e->layers, sizeof *e->t_down);
    e->t_in_norm = calloc(e->layers, sizeof *e->t_in_norm);
    e->t_post_norm = calloc(e->layers, sizeof *e->t_post_norm);
    char nm[128];
    for (int64_t i = 0; i < e->layers; i++) {
        snprintf(nm, sizeof nm, "blk.%lld.qkv", (long long)i);
        const nnq_tensor_t *t = find_t(e->f, nm); if (!t) { snprintf(err, errsz, "missing %s", nm); return -1; }
        e->t_qkv[i].a = t->offset;
        snprintf(nm, sizeof nm, "blk.%lld.o", (long long)i);
        t = find_t(e->f, nm); e->t_o[i].a = t->offset;
        snprintf(nm, sizeof nm, "blk.%lld.gate_up", (long long)i);
        t = find_t(e->f, nm); e->t_gate_up[i].a = t->offset;
        snprintf(nm, sizeof nm, "blk.%lld.down", (long long)i);
        t = find_t(e->f, nm); e->t_down[i].a = t->offset;
        snprintf(nm, sizeof nm, "blk.%lld.input_norm", (long long)i);
        t = find_t(e->f, nm); e->t_in_norm[i].off = t->offset;
        snprintf(nm, sizeof nm, "blk.%lld.post_norm", (long long)i);
        t = find_t(e->f, nm); e->t_post_norm[i].off = t->offset;
    }
    const nnq_tensor_t *t = find_t(e->f, "embed");
    if (!t) { snprintf(err, errsz, "missing embed"); return -1; }
    e->t_embed.a = t->offset;
    t = find_t(e->f, "final_norm"); if (!t) { snprintf(err, errsz, "missing final_norm"); return -1; }
    e->final_norm_off = t->offset;

    fprintf(stderr, "DBG tensor offsets done\n");
    fprintf(stderr, "DBG embed+final found\n");
    /* kv + scratch arena */
    e->n_kv_bytes = (int64_t)2 * e->kv_heads * CTX * e->head_dim * 2 * e->layers;
    int kvrc = nn_gpu_buffer_alloc(e->gpu, &e->kv, (size_t)e->n_kv_bytes, "kv");
    fprintf(stderr, "DBG kv alloc rc=%d size=%lld\n", kvrc, (long long)e->n_kv_bytes);
    if (kvrc != 0) { snprintf(err, errsz, "kv alloc failed"); return -1; }

    const int64_t H = e->hidden;
    int64_t o = 0;
    e->off_x = o; o += H * 4;                       /* f32 x */
    e->off_xn = o; o += H * 4;                      /* f32 xn */
    e->off_qkv = o; o += e->qkv_rows * 4;           /* f32 qkv */
    e->off_att = o; o += e->heads * e->head_dim * 4;
    e->off_gate_raw = o; o += e->ffn * 2 * 4;       /* gate_up raw rows */
    e->off_hb = o; o += e->ffn * 4;
    e->off_logits = o; o += e->vocab * 4;
    e->off_scores = o; o += e->heads * CTX * 4;
    e->off_ring = o; o += 64;
    e->off_cossin = o; o += CTX * (e->head_dim / 2) * 8;   /* cos+sin f32 */
    e->scratch_size = o;

    fprintf(stderr, "DBG kv alloc done\n");
    if (nn_gpu_buffer_alloc(e->gpu, &e->scratch, (size_t)e->scratch_size, "scratch") != 0) {
        snprintf(err, errsz, "scratch alloc failed"); return -1;
    }

    fprintf(stderr, "DBG scratch alloc done, size=%lld\n", (long long)e->scratch_size);
    /* build the cos/sin table on the CPU (neox, theta 1e6) */
    {
        float *table = malloc((size_t)(CTX * (e->head_dim / 2) * 8));
        for (int64_t p = 0; p < CTX; p++) {
            for (int64_t i = 0; i < e->head_dim / 2; i++) {
                const double theta = pow(1e6, -2.0 * (double)i / (double)e->head_dim);
                const double ang = (double)p * theta;
                table[p * (e->head_dim / 2) + i] = (float)cos(ang);
                table[p * (e->head_dim / 2) + (e->head_dim / 2) + i] = (float)sin(ang);
            }
        }
        /* upload into the->scratch.arena at off_cossin */
        id<MTLBuffer> sb = e->scratch.buf;
        memcpy((char *)sb.contents + e->off_cossin, table, (size_t)(CTX * (e->head_dim / 2) * 8));
        free(table);
    }

    e->token = -1;
    e->pos = 0;
    *out = e;
    return 0;
}

void nn_exec_close(nn_exec_t *e) {
    if (!e) return;
    free(e->t_qkv); free(e->t_o); free(e->t_gate_up); free(e->t_down);
    free(e->t_in_norm); free(e->t_post_norm);
    nn_tok_free(e->tok);
    nn_gpu_free(e->gpu);
    nnq_close(e->f);
    free(e);
}

const nn_tok_t *nn_exec_tok(const nn_exec_t *e) { return e->tok; }
const float *nn_exec_logits(nn_exec_t *e, int64_t *n) { *n = e->vocab; return (const float *)((const char *)e->scratch.buf.contents + e->off_logits); }
void nn_exec_kv_reset(nn_exec_t *e) { e->pos = 0; }

/* ---- per-token encode ----------------------------------------------------- */


static void run_forward(nn_exec_t *e, id<MTLCommandBuffer> cb) {
    const int64_t H = e->hidden;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    int32_t tok = e->token;
    id<MTLBuffer> sb = e->scratch.buf;
    memcpy((char *)sb.contents + e->off_ring + 32, &tok, 4);

    id<MTLComputePipelineState> p = nn_gpu_pipeline(e->gpu, "embed_gather");
    [enc setComputePipelineState:p];
    [enc setBuffer:e->wbuf.buf offset:e->t_embed.a atIndex:0];
    [enc setBuffer:e->wbuf.buf offset:e->t_embed.b atIndex:1];
    [enc setBuffer:sb offset:e->off_ring + 32 atIndex:2];
    [enc setBuffer:sb offset:e->off_x atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    for (int64_t l = 0; l < e->layers; l++) {
        p = nn_gpu_pipeline(e->gpu, "resid_rms");
        [enc setComputePipelineState:p];
        [enc setBuffer:sb offset:e->off_x atIndex:0];
        [enc setBuffer:sb offset:e->off_x atIndex:1];
        [enc setBuffer:e->wbuf.buf offset:e->t_in_norm[l].off atIndex:2];
        [enc setBuffer:sb offset:e->off_xn atIndex:3];
        float eps = 1e-6f;
        [enc setBytes:&eps length:4 atIndex:4];
        [enc setBytes:&H length:8 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        p = nn_gpu_pipeline(e->gpu, "gemv_q4");
        [enc setComputePipelineState:p];
        [enc setBuffer:e->wbuf.buf offset:e->t_qkv[l].a atIndex:0];
        [enc setBuffer:e->wbuf.buf offset:e->t_qkv[l].b atIndex:1];
        [enc setBuffer:sb offset:e->off_xn atIndex:2];
        [enc setBuffer:e->wbuf.buf offset:e->t_qkv[l].bias atIndex:3];
        [enc setBuffer:sb offset:e->off_qkv atIndex:4];
        [enc setBytes:&e->qkv_rows length:8 atIndex:5];
        int64_t kqkv = e->hidden;
        [enc setBytes:&kqkv length:8 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((e->qkv_rows + 31) / 32), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        p = nn_gpu_pipeline(e->gpu, "rope_qkv_store");
        [enc setComputePipelineState:p];
        [enc setBuffer:sb offset:e->off_qkv atIndex:0];
        [enc setBuffer:sb offset:e->off_cossin atIndex:1];
        [enc setBuffer:sb offset:e->off_ring + 32 atIndex:2];
        [enc setBuffer:e->kv.buf offset:0 atIndex:3];
        [enc setBuffer:e->kv.buf offset:0 atIndex:4];
        [enc setBytes:&e->heads length:8 atIndex:5];
        [enc setBytes:&e->kv_heads length:8 atIndex:6];
        [enc setBytes:&e->head_dim length:8 atIndex:7];
        int32_t pos32 = (int32_t)e->pos;
        [enc setBytes:&pos32 length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        p = nn_gpu_pipeline(e->gpu, "attn_dec");
        [enc setComputePipelineState:p];
        [enc setBuffer:sb offset:e->off_qkv atIndex:0];
        [enc setBuffer:e->kv.buf offset:0 atIndex:1];
        [enc setBuffer:e->kv.buf offset:0 atIndex:2];
        [enc setBuffer:sb offset:e->off_scores atIndex:3];
        [enc setBuffer:sb offset:e->off_att atIndex:4];
        [enc setBuffer:sb offset:e->off_ring + 32 atIndex:5];
        [enc setBytes:&e->heads length:8 atIndex:6];
        [enc setBytes:&e->kv_heads length:8 atIndex:7];
        [enc setBytes:&e->head_dim length:8 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)e->heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        p = nn_gpu_pipeline(e->gpu, "gemv_q4");
        [enc setComputePipelineState:p];
        [enc setBuffer:e->wbuf.buf offset:e->t_o[l].a atIndex:0];
        [enc setBuffer:e->wbuf.buf offset:e->t_o[l].b atIndex:1];
        [enc setBuffer:sb offset:e->off_att atIndex:2];
        [enc setBuffer:sb offset:e->off_x atIndex:4];
        [enc setBytes:&H length:8 atIndex:5];
        int64_t ko = e->hidden;
        [enc setBytes:&ko length:8 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 31) / 32), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        float eps_p = 1e-6f;
        p = nn_gpu_pipeline(e->gpu, "resid_rms");
        [enc setComputePipelineState:p];
        [enc setBuffer:sb offset:e->off_att atIndex:0];
        [enc setBuffer:sb offset:e->off_x atIndex:1];
        [enc setBuffer:e->wbuf.buf offset:e->t_post_norm[l].off atIndex:2];
        [enc setBuffer:sb offset:e->off_xn atIndex:3];
        float eps_unused = 0; (void)eps_unused;
        [enc setBytes:&eps_p length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        p = nn_gpu_pipeline(e->gpu, "gemv_q4");
        [enc setComputePipelineState:p];
        [enc setBuffer:e->wbuf.buf offset:e->t_gate_up[l].a atIndex:0];
        [enc setBuffer:e->wbuf.buf offset:e->t_gate_up[l].b atIndex:1];
        [enc setBuffer:sb offset:e->off_xn atIndex:2];
        [enc setBuffer:sb offset:e->off_gate_raw atIndex:4];
        int64_t ffn2 = e->ffn * 2;
        [enc setBytes:&ffn2 length:8 atIndex:5];
        int64_t kg = e->hidden;
        [enc setBytes:&kg length:8 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((ffn2 + 31) / 32), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        p = nn_gpu_pipeline(e->gpu, "silu_mul_interleave");
        [enc setComputePipelineState:p];
        [enc setBuffer:sb offset:e->off_gate_raw atIndex:0];
        [enc setBuffer:sb offset:e->off_hb atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)e->ffn, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        p = nn_gpu_pipeline(e->gpu, "gemv_q4");
        [enc setComputePipelineState:p];
        [enc setBuffer:e->wbuf.buf offset:e->t_down[l].a atIndex:0];
        [enc setBuffer:e->wbuf.buf offset:e->t_down[l].b atIndex:1];
        [enc setBuffer:sb offset:e->off_hb atIndex:2];
        [enc setBuffer:sb offset:e->off_att atIndex:4];
        [enc setBytes:&H length:8 atIndex:5];
        int64_t kd = e->ffn;
        [enc setBytes:&kd length:8 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 31) / 32), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        p = nn_gpu_pipeline(e->gpu, "resid_rms");
        [enc setComputePipelineState:p];
        [enc setBuffer:sb offset:e->off_att atIndex:0];
        [enc setBuffer:sb offset:e->off_x atIndex:1];
        uint64_t norm_off = (l + 1 < e->layers) ? e->t_in_norm[l + 1].off : e->final_norm_off;
        [enc setBuffer:e->wbuf.buf offset:norm_off atIndex:2];
        [enc setBuffer:sb offset:e->off_xn atIndex:3];
        float eps2 = 1e-6f;
        [enc setBytes:&eps2 length:4 atIndex:4];
        [enc setBytes:&H length:8 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    p = nn_gpu_pipeline(e->gpu, "gemv_q4");
    [enc setComputePipelineState:p];
    [enc setBuffer:e->wbuf.buf offset:e->t_embed.a atIndex:0];
    [enc setBuffer:e->wbuf.buf offset:e->t_embed.b atIndex:1];
    [enc setBuffer:sb offset:e->off_xn atIndex:2];
    [enc setBuffer:sb offset:e->off_logits atIndex:4];
    [enc setBytes:&e->vocab length:8 atIndex:5];
    int64_t kl = e->hidden;
    [enc setBytes:&kl length:8 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((e->vocab + 31) / 32), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    p = nn_gpu_pipeline(e->gpu, "argmax");
    [enc setComputePipelineState:p];
    [enc setBuffer:sb offset:e->off_logits atIndex:0];
    [enc setBuffer:sb offset:e->off_ring + 40 atIndex:1];
    [enc setBytes:&e->vocab length:8 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];

    [enc endEncoding];
}

int32_t nn_exec_prefill(nn_exec_t *e, const int32_t *ids, size_t n, char *err, size_t errsz) {
    (void)err; (void)errsz;
    e->pos = 0;
    for (size_t i = 0; i < n; i++) {
        e->token = ids[i];
        id<MTLCommandBuffer> cb = [e->gpu->queue commandBuffer];
        run_forward(e, cb);
        [cb commit];
        [cb waitUntilCompleted];
        e->pos++;
    }
    id<MTLBuffer> sb = e->scratch.buf;
    int32_t next;
    memcpy(&next, (char *)sb.contents + e->off_ring + 40, 4);
    return next;
}

int32_t nn_exec_decode_step(nn_exec_t *e) {
    id<MTLCommandBuffer> cb = [e->gpu->queue commandBuffer];
    run_forward(e, cb);
    [cb commit];
    [cb waitUntilCompleted];
    id<MTLBuffer> sb = e->scratch.buf;
    int32_t next;
    memcpy(&next, (char *)sb.contents + e->off_ring + 40, 4);
    e->token = next;
    e->pos++;
    return next;
}
