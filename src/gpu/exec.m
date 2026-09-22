#import <Metal/Metal.h>
#include "exec.h"
#include "device.h"
#include "kernel_args.h"
#include "model/kv.h"
#include "nnq/quant.h"

#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#define MAX_LAYERS 256
#define ALIGN256(x) (((x) + 255) & ~(int64_t)255)
#define SPIN_NS 200000ull
#define GPU_TIMEOUT_S 30

typedef struct { uint64_t a, b; } qw_t;

typedef struct {
    qw_t qkv, o, gate_up, down;
    uint64_t qkv_bias, norm_in, norm_post;
} layer_w_t;

struct nn_model {
    nnq_file_t *f;
    nn_arch_t arch;
    nn_tok_t *tok;
    nn_gpu_t *gpu;
    nn_open_opts_t opts;
    nn_gpu_buf_t wbuf, rope, kvbuf;
    nn_kv_t kv;
    qw_t embed, lm_head;
    int embed_class;
    uint64_t final_norm;
    layer_w_t *L;
    id<MTLComputePipelineState> p_embed, p_embed_pre, p_gemv_qkv, p_gemv, p_gemv_mul,
        p_attn_dec, p_attn_merge, p_rms, p_rms_pre, p_rms_last, p_argmax,
        p_gemm_qkv, p_gemm_resid, p_gemm_mul, p_gemm_lm, p_rope, p_attn_prefill;
    id<MTLComputePipelineState> p_gemv_2r;
    int prefill_gemm;
    int n_ctx;
    int weight_class;
    double load_ms;
};

typedef struct {
    id<MTLCommandBuffer> cb;
    dispatch_semaphore_t done;
    uint32_t seq;
    int used;
} cbrec_t;

struct nn_ctx {
    nn_model_t *m;
    int slot;
    nn_gpu_buf_t arena, logits_all;
    int64_t off_x, off_xn, off_s, off_qkv, off_partials, off_att, off_hb, off_y, off_logits[2],
            off_ring, off_seq, off_ids;
    int64_t off_qkvT, off_qT, off_attT, off_hbT;
    int64_t logits_rows;
    int64_t pos;
    uint32_t seq_next;
    cbrec_t cbs[4];
    int cb_next;
    nn_stats_t st;
    double gpu_ns_acc, gpu_prev_end, idle_ns_acc;
    int64_t gpu_tokens;
    double kernel_us[NN_KERNEL_COUNT];
};

static double now_s(void) { return (double)clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) * 1e-9; }

/* ---- weights ------------------------------------------------------------- */

static int find_off(nn_model_t *m, const char *fmt, int layer, uint64_t *off, char *err, size_t errsz) {
    char nm[128];
    snprintf(nm, sizeof nm, fmt, layer);
    const nnq_tensor_t *t = nnq_find(m->f, nm);
    if (!t) { snprintf(err, errsz, "missing tensor %s", nm); return -1; }
    *off = t->offset;
    return 0;
}

static int find_q(nn_model_t *m, const char *fmt, int layer, qw_t *q, int64_t N, int64_t K, int *cls,
                  char *err, size_t errsz) {
    char nm[128];
    snprintf(nm, sizeof nm, fmt, layer);
    const nnq_tensor_t *t = nnq_find(m->f, nm);
    if (!t) { snprintf(err, errsz, "missing tensor %s", nm); return -1; }
    if (t->shape[0] != N || t->shape[1] != K) {
        snprintf(err, errsz, "%s: expected [%lld,%lld], got [%lld,%lld]", nm, (long long)N, (long long)K,
                 (long long)t->shape[0], (long long)t->shape[1]);
        return -1;
    }
    if (t->cls == NNQ_CLASS_BF16 && cls) { *cls = 2; q->a = t->offset; q->b = t->offset; return 0; }
    if (t->cls != NNQ_CLASS_Q4A_G64 && t->cls != NNQ_CLASS_Q8A_G64) {
        snprintf(err, errsz, "%s: class %s not supported by the executor yet", nm, nnq_class_name(t->cls));
        return -1;
    }
    int bits = t->cls == NNQ_CLASS_Q8A_G64 ? 8 : 4;
    if (cls) *cls = bits == 8 ? 1 : 0;
    uint64_t a_bytes = nn_quant_region_a_bytes(bits, N, K);
    a_bytes += (64 - a_bytes % 64) % 64;
    q->a = t->offset;
    q->b = t->offset + a_bytes;
    return 0;
}

/* ---- pipelines ----------------------------------------------------------- */

static id<MTLComputePipelineState> mkpipe(nn_model_t *m, const char *fn, const nn_fc_t *fcs, int n) {
    return nn_gpu_pipeline_fc(m->gpu, fn, fcs, n);
}

static int build_pipelines(nn_model_t *m, char *err, size_t errsz) {
    const nn_arch_t *a = &m->arch;
    const int G = (int)(a->heads / a->kv_heads), D = (int)a->head_dim;
    const int mul_epi = a->act == NN_ACT_GELU_TANH ? NN_EPI_GELU_MUL : NN_EPI_SILU_MUL;
    const int gemm_mul = a->act == NN_ACT_GELU_TANH ? NN_GEMM_EPI_GELU_MUL : NN_GEMM_EPI_SILU_MUL;

    nn_fc_t e1[3] = { { NN_FC_EMBED_CLASS, 0, m->embed_class }, { NN_FC_EMBED_GAMMA_PLUS_ONE, 1, a->norm_offset_one }, { NN_FC_EMBED_OUT, 0, NN_RMS_OUT_F16 } };
    if (m->opts.verbose) fprintf(stderr, "nomnom: embed_class=%d\n", m->embed_class);
    m->p_embed = mkpipe(m, "embed_gather", e1, 3);
    e1[2].value = NN_RMS_OUT_BF16;
    m->p_embed_pre = mkpipe(m, "embed_gather", e1, 3);

    const char *gemv_fn = m->weight_class == 1 ? "gemv_q8" : "gemv_q4";
    const char *gemm_fn = m->weight_class == 1 ? "gemm_q8_bf16" : "gemm_q4_bf16";
    if (m->opts.verbose) fprintf(stderr, "nomnom: gemv_fn=%s gemm_fn=%s\n", gemv_fn, gemm_fn);
    const int fc_gemv_bias_i = m->weight_class == 1 ? NN_FC_GEMV_Q8_BIAS : NN_FC_GEMV_BIAS;
    const int fc_gemv_epi_i = m->weight_class == 1 ? NN_FC_GEMV_Q8_EPI : NN_FC_GEMV_EPI;
    nn_fc_t g1[2] = { { fc_gemv_bias_i, 1, a->attn_bias }, { fc_gemv_epi_i, 0, NN_EPI_STORE_F32 } };
    m->p_gemv_qkv = mkpipe(m, gemv_fn, g1, 2);
    g1[0].value = 0;
    m->p_gemv = mkpipe(m, gemv_fn, g1, 2);
    g1[1].value = mul_epi;
    m->p_gemv_mul = mkpipe(m, gemv_fn, g1, 2);
    g1[0].value = a->attn_bias; g1[1].value = NN_EPI_STORE_F32;
    m->p_gemv_2r = mkpipe(m, "gemv_q4_2r", g1, 2);

    nn_fc_t at[3] = { { NN_FC_ATTN_D, 0, D }, { NN_FC_ATTN_G, 0, G }, { NN_FC_ATTN_SOFTCAP, 1, a->attn_softcap > 0 } };
    m->p_attn_dec = mkpipe(m, "attn_dec", at, 3);
    m->p_attn_merge = mkpipe(m, "attn_merge", at, 3);

    nn_fc_t r1[3] = { { NN_FC_RMS_SKIP_RESID, 1, 0 }, { NN_FC_RMS_GAMMA_PLUS_ONE, 1, a->norm_offset_one }, { NN_FC_RMS_OUT, 0, NN_RMS_OUT_F16 } };
    m->p_rms = mkpipe(m, "resid_rms", r1, 3);
    r1[0].value = 1; r1[2].value = NN_RMS_OUT_BF16;
    m->p_rms_pre = mkpipe(m, "resid_rms", r1, 3);
    r1[2].value = NN_RMS_OUT_F16;
    m->p_rms_last = mkpipe(m, "resid_rms", r1, 3);

    m->p_argmax = mkpipe(m, "argmax", NULL, 0);

    if (!m->p_embed || !m->p_embed_pre || !m->p_gemv_qkv || !m->p_gemv || !m->p_gemv_mul || !m->p_attn_dec ||
        !m->p_attn_merge || !m->p_rms || !m->p_rms_pre || !m->p_rms_last || !m->p_argmax) {
        snprintf(err, errsz, "decode pipelines failed to build (see kernel errors above)");
        return -1;
    }

    nn_fc_t gm[3] = { { NN_FC_GEMM_BIAS, 1, a->attn_bias }, { NN_FC_GEMM_EPI, 0, NN_GEMM_EPI_STORE_F32 }, { NN_FC_GEMM_TILE, 0, NN_GEMM_TILE_32x64 } };
    m->p_gemm_qkv = mkpipe(m, gemm_fn, gm, 3);
    gm[0].value = 0; gm[1].value = NN_GEMM_EPI_RESID_F32;
    m->p_gemm_resid = mkpipe(m, gemm_fn, gm, 3);
    gm[1].value = gemm_mul; gm[2].value = NN_GEMM_TILE_64x128;
    m->p_gemm_mul = mkpipe(m, gemm_fn, gm, 3);
    gm[1].value = NN_GEMM_EPI_STORE_F32;
    m->p_gemm_lm = mkpipe(m, gemm_fn, gm, 3);
    m->p_rope = mkpipe(m, "rope_kvstore", NULL, 0);
    nn_fc_t ap[2] = { { NN_FC_ATTN_D, 0, D }, { NN_FC_ATTN_SOFTCAP, 1, a->attn_softcap > 0 } };
    m->p_attn_prefill = mkpipe(m, "attn_prefill", ap, 2);
    m->prefill_gemm = m->p_gemm_qkv && m->p_gemm_resid && m->p_gemm_mul && m->p_gemm_lm && m->p_rope && m->p_attn_prefill;
    return 0;
}

/* ---- open / close -------------------------------------------------------- */

int nn_exec_open(nn_model_t **out, const char *path, const nn_open_opts_t *opts, char *err, size_t errsz) {
    *out = NULL;
    const double t0 = now_s();
    nn_model_t *m = calloc(1, sizeof *m);
    if (opts) m->opts = *opts;
    if (m->opts.ctx <= 0) m->opts.ctx = 4096;
    if (m->opts.n_slots <= 0) m->opts.n_slots = 1;
    if (m->opts.chunk <= 0) m->opts.chunk = 512;
    if (m->opts.chunk > 1024) m->opts.chunk = 1024;
    m->opts.chunk = (m->opts.chunk + 31) & ~31;

    if (nnq_open(&m->f, path, err, errsz) != 0) { free(m); return NN_E_FORMAT; }
    if (nn_arch_from_nnq(m->f, &m->arch, err, errsz) != 0) { nn_exec_close(m); return NN_E_UNSUPPORTED; }
    if (m->opts.ctx > m->arch.max_ctx) m->opts.ctx = m->arch.max_ctx;
    const nn_arch_t *a = &m->arch;

    uint64_t blen = 0;
    const void *bl = nnq_tokenizer(m->f, &blen);
    if (nn_tok_load(&m->tok, bl, blen, err, errsz) != 0) { nn_exec_close(m); return NN_E_FORMAT; }
    if (nn_gpu_init(&m->gpu, err, errsz) != 0) { nn_exec_close(m); return NN_E_GPU; }
    if (err[0] && m->opts.verbose) fprintf(stderr, "nomnom: %s\n", err);
    err[0] = 0;

    if (m->opts.prefetch) madvise(m->f->map, m->f->map_size, MADV_WILLNEED);
    if (nn_gpu_buffer_from_mmap(m->gpu, &m->wbuf, m->f->map, m->f->map_size) != 0) {
        snprintf(err, errsz, "cannot wrap the %zu-byte mapping as a Metal buffer", m->f->map_size);
        nn_exec_close(m); return NN_E_GPU;
    }

    nn_arch_names_t nm;
    nn_arch_names(a, &nm);
    if (find_q(m, nm.embed, 0, &m->embed, a->vocab, a->hidden, &m->embed_class, err, errsz)) { nn_exec_close(m); return NN_E_FORMAT; }
    if (nm.lm_head) {
        if (find_q(m, nm.lm_head, 0, &m->lm_head, a->vocab, a->hidden, NULL, err, errsz)) { nn_exec_close(m); return NN_E_FORMAT; }
    } else {
        if (m->embed_class > 1) { snprintf(err, errsz, "tied lm_head: embedding class %d not supported", m->embed_class); nn_exec_close(m); return NN_E_UNSUPPORTED; }
        m->lm_head = m->embed;
    }
    if (find_off(m, nm.final_norm, 0, &m->final_norm, err, errsz)) { nn_exec_close(m); return NN_E_FORMAT; }
    int qkv_cls = 0;
    m->L = calloc((size_t)a->layers, sizeof *m->L);
    for (int i = 0; i < a->layers; i++) {
        layer_w_t *L = &m->L[i];
        if (find_q(m, nm.qkv, i, &L->qkv, a->qkv_rows, a->hidden, &qkv_cls, err, errsz) ||
            find_q(m, nm.o, i, &L->o, a->hidden, a->heads * a->head_dim, NULL, err, errsz) ||
            find_q(m, nm.gate_up, i, &L->gate_up, 2 * a->ffn, a->hidden, NULL, err, errsz) ||
            find_q(m, nm.down, i, &L->down, a->hidden, a->ffn, NULL, err, errsz) ||
            find_off(m, nm.input_norm, i, &L->norm_in, err, errsz) ||
            find_off(m, nm.post_norm, i, &L->norm_post, err, errsz) ||
            (nm.qkv_bias && find_off(m, nm.qkv_bias, i, &L->qkv_bias, err, errsz))) {
            nn_exec_close(m); return NN_E_FORMAT;
        }
    }
    m->weight_class = qkv_cls;
    if (m->opts.verbose) fprintf(stderr, "nomnom: weight_class=%d (%s)\n", m->weight_class, m->weight_class == 1 ? "Q8" : "Q4");

    if (build_pipelines(m, err, errsz) != 0) { nn_exec_close(m); return NN_E_GPU; }

    const int64_t D = a->head_dim, ctx = m->opts.ctx;
    if (nn_gpu_buffer_alloc(m->gpu, &m->rope, (size_t)(ctx * D * 4), "rope table") != 0) {
        snprintf(err, errsz, "rope table alloc failed"); nn_exec_close(m); return NN_E_GPU;
    }
    nn_arch_rope_table(a, ctx, (float *)m->rope.buf.contents);

    if (nn_kv_init(&m->kv, a->layers, m->opts.n_slots, a->kv_heads, ctx, D) != 0 ||
        nn_gpu_buffer_alloc(m->gpu, &m->kvbuf, (size_t)m->kv.total_bytes, "kv") != 0) {
        snprintf(err, errsz, "kv alloc failed (%lld bytes)", (long long)m->kv.total_bytes); nn_exec_close(m); return NN_E_GPU;
    }
    nn_gpu_residency_commit(m->gpu);
    m->load_ms = (now_s() - t0) * 1e3;

    if (m->opts.verbose) {
        fprintf(stderr, "nomnom: %s %s | hidden %lld layers %lld ffn %lld heads %lld/%lld D %lld vocab %lld | ctx %lld slots %d chunk %d | %s encoder | kernels %s\n",
                a->family, path, (long long)a->hidden, (long long)a->layers, (long long)a->ffn, (long long)a->heads,
                (long long)a->kv_heads, (long long)D, (long long)a->vocab, (long long)ctx, m->opts.n_slots, m->opts.chunk,
                m->opts.gpu_serial ? "serial" : "concurrent", m->gpu->lib_from_source ? "from source" : "metallib");
        fprintf(stderr, "nomnom: memory plan: weights %.1f MB (mmap) | kv %.1f MB reserved | rope %.1f MB | prefill %s | load %.1f ms (gpu init %.1f)\n",
                m->f->map_size / 1e6, m->kv.total_bytes / 1e6, m->rope.size / 1e6,
                m->prefill_gemm ? "gemm" : "token-by-token", m->load_ms, m->gpu->init_ms);
    }
    *out = m;
    return NN_OK;
}

void nn_exec_close(nn_model_t *m) {
    if (!m) return;
    nn_kv_free(&m->kv);
    free(m->L);
    m->wbuf.buf = nil; m->rope.buf = nil; m->kvbuf.buf = nil;
    m->p_embed = m->p_embed_pre = m->p_gemv_qkv = m->p_gemv = m->p_gemv_mul = m->p_attn_dec = m->p_attn_merge = nil;
    m->p_rms = m->p_rms_pre = m->p_rms_last = m->p_argmax = m->p_gemm_qkv = m->p_gemm_resid = m->p_gemm_mul = nil;
    m->p_gemm_lm = m->p_rope = m->p_attn_prefill = nil;
    nn_gpu_free(m->gpu);
    nn_tok_free(m->tok);
    nnq_close(m->f);
    free(m);
}

const nn_arch_t *nn_exec_arch(const nn_model_t *m) { return &m->arch; }
nn_tok_t *nn_exec_tok(nn_model_t *m) { return m->tok; }
double nn_exec_load_ms(const nn_model_t *m) { return m->load_ms; }
int nn_exec_cpu_argmax(const nn_model_t *m) { return m->opts.cpu_argmax; }
int nn_exec_prefill_is_gemm(const nn_model_t *m) { return m->prefill_gemm; }

/* ---- context ------------------------------------------------------------- */

nn_ctx_t *nn_exec_ctx_new(nn_model_t *m, int slot, char *err, size_t errsz) {
    if (slot < 0 || slot >= m->opts.n_slots) { snprintf(err, errsz, "slot %d out of range (%d slots)", slot, m->opts.n_slots); return NULL; }
    const nn_arch_t *a = &m->arch;
    const int64_t H = a->hidden, C = m->opts.chunk, D = a->head_dim;
    nn_ctx_t *c = calloc(1, sizeof *c);
    c->m = m; c->slot = slot;

    int64_t o = 0;
    c->off_x = o;        o = ALIGN256(o + C * H * 4);
    c->off_xn = o;       o = ALIGN256(o + C * H * 2);
    c->off_qkv = o;      o = ALIGN256(o + a->qkv_rows * 4);
    c->off_partials = o; o = ALIGN256(o + NN_ATTN_MAX_SPLIT * a->heads * (2 + D) * 4);
    c->off_att = o;      o = ALIGN256(o + a->heads * D * 2);
    c->off_hb = o;       o = ALIGN256(o + a->ffn * 2);
    c->off_y = o;        o = ALIGN256(o + H * 4);
    c->off_logits[0] = o; o = ALIGN256(o + a->vocab * 4);
    c->off_logits[1] = o; o = ALIGN256(o + a->vocab * 4);
    c->off_ring = o;     o = ALIGN256(o + NN_RING_SLOTS * 4);
    c->off_seq = o;      o = ALIGN256(o + 256);
    c->off_ids = o;      o = ALIGN256(o + C * 4);
    c->off_s = o;
    int64_t s_attn = ALIGN256(C * a->qkv_rows * 4) + ALIGN256(C * a->heads * D * 2) + ALIGN256(C * a->heads * D * 2);
    int64_t s_ffn = ALIGN256(C * a->ffn * 2);
    c->off_qkvT = c->off_s;
    c->off_qT = c->off_qkvT + ALIGN256(C * a->qkv_rows * 4);
    c->off_attT = c->off_qT + ALIGN256(C * a->heads * D * 2);
    c->off_hbT = c->off_s;
    o += s_attn > s_ffn ? s_attn : s_ffn;

    if (nn_gpu_buffer_alloc(m->gpu, &c->arena, (size_t)o, "arena") != 0) {
        snprintf(err, errsz, "arena alloc failed (%lld bytes)", (long long)o); free(c); return NULL;
    }
    nn_gpu_residency_commit(m->gpu);
    for (int i = 0; i < 4; i++) c->cbs[i].done = dispatch_semaphore_create(0);
    c->st.arena_bytes = (int64_t)c->arena.size;
    c->st.weights_bytes = (int64_t)m->f->map_size;
    c->st.kv_reserved_bytes = m->kv.total_bytes;
    c->st.load_ms = m->load_ms;
    c->st.cb_per_token = 1;
    m->n_ctx++;
    if (m->opts.verbose)
        fprintf(stderr, "nomnom: slot %d arena %.1f MB (chunk %lld rows)\n", slot, c->arena.size / 1e6, (long long)C);
    return c;
}

void nn_exec_ctx_free(nn_ctx_t *c) {
    if (!c) return;
    for (int i = 0; i < 4; i++) if (c->cbs[i].used && c->cbs[i].cb) [c->cbs[i].cb waitUntilCompleted];
    c->arena.buf = nil; c->logits_all.buf = nil;
    for (int i = 0; i < 4; i++) { c->cbs[i].cb = nil; c->cbs[i].done = nil; }
    c->m->n_ctx--;
    free(c);
}

int64_t nn_exec_pos(const nn_ctx_t *c) { return c->pos; }

int nn_exec_trim(nn_ctx_t *c, int64_t n, char *err, size_t errsz) {
    if (n < 0 || n > c->pos) { snprintf(err, errsz, "trim %lld exceeds position %lld", (long long)n, (long long)c->pos); return NN_E_ARG; }
    c->pos -= n;
    nn_kv_trim(&c->m->kv, c->slot, n);
    return NN_OK;
}

void nn_exec_reset(nn_ctx_t *c) { c->pos = 0; nn_kv_reset(&c->m->kv, c->slot); }

static int32_t *ring_ptr(nn_ctx_t *c) { return (int32_t *)((char *)c->arena.buf.contents + c->off_ring); }
static _Atomic uint32_t *seq_ptr(nn_ctx_t *c) { return (_Atomic uint32_t *)((char *)c->arena.buf.contents + c->off_seq); }
const float *nn_exec_logits(nn_ctx_t *c) { return (const float *)((const char *)c->arena.buf.contents + c->off_logits[0]); }
const float *nn_exec_logits_row(nn_ctx_t *c, size_t row) {
    if (!c->logits_all.buf || (int64_t)row >= c->logits_rows) return NULL;
    return (const float *)c->logits_all.buf.contents + (int64_t)row * c->m->arch.vocab;
}
int32_t nn_exec_ring_id(nn_ctx_t *c, int slot) { return ring_ptr(c)[slot % NN_RING_SLOTS]; }
const nn_stats_t *nn_exec_stats(nn_ctx_t *c) {
    c->st.pos = c->pos;
    c->st.kv_touched_bytes = nn_kv_touched_bytes(&c->m->kv, c->slot, nn_gpu_page_size());
    if (c->gpu_tokens) {
        c->st.gpu_ms_per_token = c->gpu_ns_acc / (double)c->gpu_tokens * 1e-6;
        c->st.gpu_idle_us_per_token = c->gpu_tokens > 1 ? c->idle_ns_acc / (double)(c->gpu_tokens - 1) * 1e-3 : 0;
    }
    return &c->st;
}

/* ---- encoding ------------------------------------------------------------ */

typedef struct {
    id<MTLComputeCommandEncoder> enc;
    int serial, n_dispatch, n_barrier;
} enc_t;

static void op_begin(enc_t *e, id<MTLComputePipelineState> p) {
    static int nobarrier = -1;
    if (nobarrier < 0) nobarrier = getenv("NN_NOBARRIER") != NULL;
    if (e->n_dispatch > 0 && !e->serial && !nobarrier) { [e->enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; e->n_barrier++; }
    [e->enc setComputePipelineState:p];
}

static void op_end(enc_t *e, NSUInteger gx, NSUInteger gy, NSUInteger tg) {
    [e->enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    e->n_dispatch++;
}

#define SB(i, buf, off) [e->enc setBuffer:(buf) offset:(NSUInteger)(off) atIndex:(i)]
#define SBY(i, v) [e->enc setBytes:&(v) length:sizeof(v) atIndex:(i)]

static NSUInteger cdiv(int64_t n, int64_t d) { return (NSUInteger)((n + d - 1) / d); }

static void op_embed(nn_ctx_t *c, enc_t *e, id<MTLComputePipelineState> p, int64_t ids_off, int tok_off, int T, int64_t xn_off) {
    nn_model_t *m = c->m; const nn_arch_t *a = &m->arch;
    op_begin(e, p);
    SB(0, m->wbuf.buf, m->embed.a); SB(1, m->wbuf.buf, m->embed.b);
    SB(2, c->arena.buf, ids_off); SB(3, c->arena.buf, c->off_x);
    SB(4, m->wbuf.buf, m->L[0].norm_in); SB(5, c->arena.buf, xn_off);
    nn_embed_args args = { (int32_t)a->hidden, (int32_t)a->vocab, tok_off, T, a->eps, a->embed_scale };
    SBY(6, args);
    op_end(e, (NSUInteger)T, 1, NN_RMS_TG);
}

static void op_gemv_r(nn_ctx_t *c, enc_t *e, id<MTLComputePipelineState> p, qw_t w, uint64_t bias_off,
                      int64_t N, int64_t K, int64_t x_off, int64_t y_off, int mul, int64_t rptg) {
    nn_model_t *m = c->m;
    op_begin(e, p);
    SB(0, m->wbuf.buf, w.a); SB(1, m->wbuf.buf, w.b);
    SB(2, c->arena.buf, x_off); SB(3, m->wbuf.buf, bias_off); SB(4, c->arena.buf, y_off);
    nn_gemv_args args = { (int32_t)N, (int32_t)K, 1, 0, 0 };
    SBY(5, args);
    op_end(e, mul ? cdiv(N / 2, NN_GEMV_MUL_OUT_PER_TG) : cdiv(N, rptg), 1, NN_GEMV_TG);
}

static void op_gemv(nn_ctx_t *c, enc_t *e, id<MTLComputePipelineState> p, qw_t w, uint64_t bias_off,
                    int64_t N, int64_t K, int64_t x_off, int64_t y_off, int mul) {
    op_gemv_r(c, e, p, w, bias_off, N, K, x_off, y_off, mul, NN_GEMV_ROWS_PER_TG);
}

static int attn_splits(int64_t pos) {
    static int keys = -1;
    if (keys < 0) { const char *v = getenv("NN_ATTN_KEYS"); keys = v ? atoi(v) : 0; if (keys < 32) keys = 256; }
    if (pos >= 1024 && keys > 128) keys = 128;
    int64_t s = (pos + 1 + keys - 1) / keys;
    if (pos < 128) return 1;
    return (int)(s < 1 ? 1 : (s > NN_ATTN_MAX_SPLIT ? NN_ATTN_MAX_SPLIT : s));
}

static void op_attn_dec(nn_ctx_t *c, enc_t *e, int layer, int64_t pos) {
    nn_model_t *m = c->m; const nn_arch_t *a = &m->arch;
    const int n_split = attn_splits(pos);
    nn_attn_dec_args args = { (int32_t)a->heads, (int32_t)a->kv_heads, (int32_t)a->head_dim, (int32_t)m->opts.ctx,
                              (int32_t)pos, n_split, a->rope_mode, a->rot, a->attn_scale, a->attn_softcap };
    op_begin(e, m->p_attn_dec);
    SB(0, c->arena.buf, c->off_qkv); SB(1, m->rope.buf, 0);
    SB(2, m->kvbuf.buf, nn_kv_k_off(&m->kv, layer, c->slot)); SB(3, m->kvbuf.buf, nn_kv_v_off(&m->kv, layer, c->slot));
    SB(4, c->arena.buf, c->off_partials); SB(5, c->arena.buf, c->off_att);
    SBY(6, args);
    op_end(e, (NSUInteger)a->kv_heads, (NSUInteger)n_split, NN_ATTN_TG);
    static int nomerge = -1;
    if (nomerge < 0) nomerge = getenv("NN_NOMERGE") != NULL;
    if (n_split > 1 && !nomerge) {
        op_begin(e, m->p_attn_merge);
        SB(0, c->arena.buf, c->off_partials); SB(1, c->arena.buf, c->off_att);
        SBY(2, args);
        op_end(e, (NSUInteger)a->heads, 1, NN_ATTN_MERGE_TG);
    }
}

static void op_rms(nn_ctx_t *c, enc_t *e, id<MTLComputePipelineState> p, int64_t y_off, int64_t x_off,
                   uint64_t gamma_off, int64_t xn_off, int T) {
    nn_model_t *m = c->m; const nn_arch_t *a = &m->arch;
    op_begin(e, p);
    SB(0, c->arena.buf, y_off); SB(1, c->arena.buf, x_off); SB(2, m->wbuf.buf, gamma_off); SB(3, c->arena.buf, xn_off);
    nn_rms_args args = { (int32_t)a->hidden, T, (int32_t)a->hidden, a->eps };
    SBY(4, args);
    op_end(e, (NSUInteger)T, 1, NN_RMS_TG);
}

static void op_argmax(nn_ctx_t *c, enc_t *e, int64_t logits_off, int out_slot, uint32_t seq) {
    nn_model_t *m = c->m;
    op_begin(e, m->p_argmax);
    SB(0, c->arena.buf, logits_off); SB(1, c->arena.buf, c->off_ring); SB(2, c->arena.buf, c->off_seq);
    nn_argmax_args args = { (int32_t)m->arch.vocab, out_slot, seq };
    SBY(3, args);
    op_end(e, 1, 1, NN_ARGMAX_TG);
}

/* one decode token: ring[in_slot] at position pos -> logits[lidx], ring[out_slot], seq */
static void encode_decode(nn_ctx_t *c, enc_t *e, int in_slot, int out_slot, int64_t pos, uint32_t seq, int lidx) {
    nn_model_t *m = c->m; const nn_arch_t *a = &m->arch;
    const int64_t H = a->hidden;
    op_embed(c, e, m->p_embed, c->off_ring, in_slot, 1, c->off_xn);
    for (int i = 0; i < a->layers; i++) {
        layer_w_t *L = &m->L[i];
        op_gemv(c, e, m->p_gemv_qkv, L->qkv, L->qkv_bias, a->qkv_rows, H, c->off_xn, c->off_qkv, 0);
        op_attn_dec(c, e, i, pos);
        op_gemv(c, e, m->p_gemv, L->o, 0, H, a->heads * a->head_dim, c->off_att, c->off_y, 0);
        op_rms(c, e, m->p_rms, c->off_y, c->off_x, L->norm_post, c->off_xn, 1);
        op_gemv(c, e, m->p_gemv_mul, L->gate_up, 0, 2 * a->ffn, H, c->off_xn, c->off_hb, 1);
        op_gemv(c, e, m->p_gemv, L->down, 0, H, a->ffn, c->off_hb, c->off_y, 0);
        op_rms(c, e, m->p_rms, c->off_y, c->off_x, i + 1 < a->layers ? m->L[i + 1].norm_in : m->final_norm, c->off_xn, 1);
    }
    op_gemv(c, e, m->p_gemv, m->lm_head, 0, a->vocab, H, c->off_xn, c->off_logits[lidx], 0);
    op_argmax(c, e, c->off_logits[lidx], out_slot, seq);
}

static void op_gemm(nn_ctx_t *c, enc_t *e, id<MTLComputePipelineState> p, qw_t w, uint64_t bias_off, int64_t T,
                    int64_t N, int64_t K, int64_t x_off, int64_t ldx, int64_t y_off, int64_t ldy, int tile64, int mul) {
    nn_model_t *m = c->m;
    op_begin(e, p);
    SB(0, m->wbuf.buf, w.a); SB(1, m->wbuf.buf, w.b);
    SB(2, c->arena.buf, x_off); SB(3, m->wbuf.buf, bias_off); SB(4, c->arena.buf, y_off);
    nn_gemm_args args = { (int32_t)T, (int32_t)N, (int32_t)K, (int32_t)ldx, (int32_t)ldy };
    SBY(5, args);
    (void)mul;
    if (tile64) op_end(e, cdiv(N, 128), cdiv(T, 64), NN_GEMM_TG_64x128);
    else op_end(e, cdiv(N, 64), cdiv(T, 32), NN_GEMM_TG_32x64);
}

/* one prefill chunk of T prompt rows starting at position pos0 */
static void encode_prefill_chunk(nn_ctx_t *c, enc_t *e, int T, int64_t pos0, int last, int all_rows, int64_t row0) {
    nn_model_t *m = c->m; const nn_arch_t *a = &m->arch;
    const int64_t H = a->hidden, D = a->head_dim, QR = a->qkv_rows, HD = a->heads * D;
    op_embed(c, e, m->p_embed_pre, c->off_ids, 0, T, c->off_xn);
    for (int i = 0; i < a->layers; i++) {
        layer_w_t *L = &m->L[i];
        op_gemm(c, e, m->p_gemm_qkv, L->qkv, L->qkv_bias, T, QR, H, c->off_xn, H, c->off_qkvT, QR, 0, 0);

        nn_rope_args ra = { T, (int32_t)pos0, (int32_t)a->heads, (int32_t)a->kv_heads, (int32_t)D, (int32_t)m->opts.ctx, a->rope_mode, a->rot };
        op_begin(e, m->p_rope);
        SB(0, c->arena.buf, c->off_qkvT); SB(1, m->rope.buf, 0);
        SB(2, m->kvbuf.buf, nn_kv_k_off(&m->kv, i, c->slot)); SB(3, m->kvbuf.buf, nn_kv_v_off(&m->kv, i, c->slot));
        SB(4, c->arena.buf, c->off_qT);
        SBY(5, ra);
        op_end(e, (NSUInteger)T, 1, NN_ROPE_TG);

        nn_attn_prefill_args pa = { T, (int32_t)pos0, (int32_t)a->heads, (int32_t)a->kv_heads, (int32_t)D, (int32_t)m->opts.ctx,
                                    a->sliding_window, a->attn_scale, a->attn_softcap };
        op_begin(e, m->p_attn_prefill);
        SB(0, c->arena.buf, c->off_qT);
        SB(1, m->kvbuf.buf, nn_kv_k_off(&m->kv, i, c->slot)); SB(2, m->kvbuf.buf, nn_kv_v_off(&m->kv, i, c->slot));
        SB(3, c->arena.buf, c->off_attT);
        SBY(4, pa);
        op_end(e, cdiv(T, 32), (NSUInteger)a->heads, NN_ATTN_PREFILL_TG);

        op_gemm(c, e, m->p_gemm_resid, L->o, 0, T, H, HD, c->off_attT, HD, c->off_x, H, 0, 0);
        op_rms(c, e, m->p_rms_pre, c->off_y, c->off_x, L->norm_post, c->off_xn, T);
        op_gemm(c, e, m->p_gemm_mul, L->gate_up, 0, T, 2 * a->ffn, H, c->off_xn, H, c->off_hbT, a->ffn, 1, 1);
        op_gemm(c, e, m->p_gemm_resid, L->down, 0, T, H, a->ffn, c->off_hbT, a->ffn, c->off_x, H, 0, 0);
        if (i + 1 < a->layers) op_rms(c, e, m->p_rms_pre, c->off_y, c->off_x, m->L[i + 1].norm_in, c->off_xn, T);
    }
    if (all_rows) {
        op_rms(c, e, m->p_rms_pre, c->off_y, c->off_x, m->final_norm, c->off_xn, T);
        op_begin(e, m->p_gemm_lm);
        SB(0, m->wbuf.buf, m->lm_head.a); SB(1, m->wbuf.buf, m->lm_head.b);
        SB(2, c->arena.buf, c->off_xn); SB(3, m->wbuf.buf, 0);
        SB(4, c->logits_all.buf, row0 * a->vocab * 4);
        nn_gemm_args ga = { T, (int32_t)a->vocab, (int32_t)H, (int32_t)H, (int32_t)a->vocab };
        SBY(5, ga);
        op_end(e, cdiv(a->vocab, 128), cdiv(T, 64), NN_GEMM_TG_64x128);
    }
    if (last) {
        op_rms(c, e, m->p_rms_last, c->off_y, c->off_x + (int64_t)(T - 1) * H * 4, m->final_norm, c->off_xn, 1);
        op_gemv(c, e, m->p_gemv, m->lm_head, 0, a->vocab, H, c->off_xn, c->off_logits[0], 0);
        op_argmax(c, e, c->off_logits[0], 0, c->seq_next);
    }
}

/* ---- command buffers ----------------------------------------------------- */

static cbrec_t *cb_begin(nn_ctx_t *c, enc_t *e, uint32_t seq, uint64_t wait_event) {
    cbrec_t *r = &c->cbs[c->cb_next];
    c->cb_next = (c->cb_next + 1) % 4;
    if (r->used) [r->cb waitUntilCompleted];
    r->cb = [c->m->gpu->queue commandBufferWithUnretainedReferences];
    r->seq = seq; r->used = 1;
    dispatch_semaphore_t done = r->done;
    [r->cb addCompletedHandler:^(id<MTLCommandBuffer> cb) { (void)cb; dispatch_semaphore_signal(done); }];
    if (wait_event) [r->cb encodeWaitForEvent:c->m->gpu->event value:wait_event];
    e->enc = nil; e->n_dispatch = 0; e->n_barrier = 0;
    e->serial = c->m->opts.gpu_serial;
    e->enc = e->serial ? [r->cb computeCommandEncoder] : [r->cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    return r;
}

static void cb_commit(cbrec_t *r, enc_t *e) {
    [e->enc endEncoding];
    [r->cb commit];
}

/* spin on the sequence counter, then fall back to the completion handler */
static int cb_wait(nn_ctx_t *c, cbrec_t *r, char *err, size_t errsz) {
    _Atomic uint32_t *seq = seq_ptr(c);
    const uint64_t t0 = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    int seen = 0;
    while (clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - t0 < SPIN_NS) {
        if ((int32_t)(atomic_load_explicit(seq, memory_order_acquire) - r->seq) >= 0) { seen = 1; break; }
    }
    if (!seen) {
        int waited = 0;
        while (dispatch_semaphore_wait(r->done, dispatch_time(DISPATCH_TIME_NOW, 1000000000ll)) != 0) {
            if (++waited >= GPU_TIMEOUT_S) {
                fprintf(stderr, "nomnom: GPU command buffer did not complete within %d s (pos %lld), aborting\n", GPU_TIMEOUT_S, (long long)c->pos);
                _exit(3);
            }
        }
    } else {
        dispatch_semaphore_wait(r->done, DISPATCH_TIME_FOREVER);
    }
    r->used = 0;
    if (r->cb.status != MTLCommandBufferStatusCompleted) {
        snprintf(err, errsz, "GPU command buffer failed (status %ld): %s", (long)r->cb.status,
                 r->cb.error ? r->cb.error.localizedDescription.UTF8String : "no error object");
        return NN_E_GPU;
    }
    const double gs = r->cb.GPUStartTime, ge = r->cb.GPUEndTime;
    if (c->gpu_prev_end > 0 && gs > c->gpu_prev_end) c->idle_ns_acc += (gs - c->gpu_prev_end) * 1e9;
    c->gpu_prev_end = ge;
    c->gpu_ns_acc += (ge - gs) * 1e9;
    c->gpu_tokens++;
    return NN_OK;
}

static void stats_dispatches(nn_ctx_t *c, const enc_t *e) {
    c->st.dispatches_per_token = e->n_dispatch;
    c->st.barriers_per_token = e->n_barrier;
}

/* ---- prefill / decode ---------------------------------------------------- */

static int ensure_logits_all(nn_ctx_t *c, int64_t rows) {
    const int64_t need = rows * c->m->arch.vocab * 4;
    if (c->logits_all.buf && (int64_t)c->logits_all.size >= need) { c->logits_rows = rows; return 0; }
    c->logits_all.buf = nil;
    if (nn_gpu_buffer_alloc(c->m->gpu, &c->logits_all, (size_t)need, "logits (all rows)") != 0) return -1;
    nn_gpu_residency_commit(c->m->gpu);
    c->logits_rows = rows;
    return 0;
}

static int prefill_serial(nn_ctx_t *c, const int32_t *ids, size_t n, int all_rows, char *err, size_t errsz) {
    int32_t *ring = ring_ptr(c);
    for (size_t i = 0; i < n; i++) {
        ring[NN_RING_SLOTS - 1] = ids[i];
        enc_t e;
        cbrec_t *r = cb_begin(c, &e, ++c->seq_next, 0);
        encode_decode(c, &e, NN_RING_SLOTS - 1, 0, c->pos, c->seq_next, 0);
        cb_commit(r, &e);
        int rc = cb_wait(c, r, err, errsz);
        if (rc) return rc;
        if (all_rows) memcpy((float *)c->logits_all.buf.contents + (int64_t)i * c->m->arch.vocab, nn_exec_logits(c), (size_t)c->m->arch.vocab * 4);
        c->pos++;
        nn_kv_advance(&c->m->kv, c->slot, 1);
        stats_dispatches(c, &e);
    }
    c->gpu_tokens -= (int64_t)n;
    return NN_OK;
}

static int prefill_chunked(nn_ctx_t *c, const int32_t *ids, size_t n, int all_rows, char *err, size_t errsz) {
    const int C = c->m->opts.chunk;
    int32_t *dst = (int32_t *)((char *)c->arena.buf.contents + c->off_ids);
    size_t done = 0;
    while (done < n) {
        const int T = (int)((n - done) < (size_t)C ? (n - done) : (size_t)C);
        const int last = done + (size_t)T == n;
        memcpy(dst, ids + done, (size_t)T * 4);
        enc_t e;
        cbrec_t *r = cb_begin(c, &e, ++c->seq_next, 0);
        encode_prefill_chunk(c, &e, T, c->pos, last, all_rows, (int64_t)done);
        cb_commit(r, &e);
        int rc = cb_wait(c, r, err, errsz);
        if (rc) return rc;
        c->pos += T;
        nn_kv_advance(&c->m->kv, c->slot, T);
        done += (size_t)T;
        c->gpu_tokens--;
    }
    if (all_rows) {
        const float *lastrow = (const float *)c->logits_all.buf.contents + (int64_t)(n - 1) * c->m->arch.vocab;
        memcpy((void *)nn_exec_logits(c), lastrow, (size_t)c->m->arch.vocab * 4);
        ring_ptr(c)[0] = nn_argmax(lastrow, c->m->arch.vocab);
    }
    return NN_OK;
}

int nn_exec_prefill(nn_ctx_t *c, const int32_t *ids, size_t n, int want_rows, char *err, size_t errsz) {
    const int64_t free_pos = c->m->opts.ctx - c->pos;
    if (n == 0) { snprintf(err, errsz, "empty prompt"); return NN_E_ARG; }
    if ((int64_t)n > free_pos) {
        snprintf(err, errsz, "prompt needs %zu positions, slot has %lld - %lld free", n, (long long)c->m->opts.ctx, (long long)c->pos);
        return NN_E_CTX;
    }
    for (size_t i = 0; i < n; i++)
        if (ids[i] < 0 || ids[i] >= c->m->arch.vocab) { snprintf(err, errsz, "token id %d out of range", ids[i]); return NN_E_ARG; }
    const int all_rows = want_rows < 0;
    if (all_rows && ensure_logits_all(c, (int64_t)n) != 0) { snprintf(err, errsz, "logits buffer alloc failed"); return NN_E_GPU; }
    const double t0 = now_s();
    c->gpu_prev_end = 0;
    int rc = (c->m->prefill_gemm && !c->m->opts.prefill_serial)
                 ? prefill_chunked(c, ids, n, all_rows, err, errsz)
                 : prefill_serial(c, ids, n, all_rows, err, errsz);
    if (rc) return rc;
    c->st.prompt_tokens += (int64_t)n;
    c->st.prefill_ms += (now_s() - t0) * 1e3;
    c->gpu_prev_end = 0;
    return NN_OK;
}

int nn_exec_decode_step(nn_ctx_t *c, int32_t id, char *err, size_t errsz) {
    if (c->pos >= c->m->opts.ctx) { snprintf(err, errsz, "context full (%lld positions)", (long long)c->m->opts.ctx); return NN_E_CTX; }
    if (id < 0 || id >= c->m->arch.vocab) { snprintf(err, errsz, "token id %d out of range", id); return NN_E_ARG; }
    const double t0 = now_s();
    ring_ptr(c)[NN_RING_SLOTS - 1] = id;
    enc_t e;
    cbrec_t *r = cb_begin(c, &e, ++c->seq_next, 0);
    encode_decode(c, &e, NN_RING_SLOTS - 1, 0, c->pos, c->seq_next, 0);
    cb_commit(r, &e);
    int rc = cb_wait(c, r, err, errsz);
    if (rc) return rc;
    stats_dispatches(c, &e);
    c->pos++;
    nn_kv_advance(&c->m->kv, c->slot, 1);
    c->st.gen_tokens++;
    c->st.decode_ms += (now_s() - t0) * 1e3;
    return NN_OK;
}

/* ---- pipelined generation ------------------------------------------------ */

int nn_exec_generate(nn_ctx_t *c, int32_t max_tokens, nn_exec_sample_fn sample, nn_exec_emit_fn emit,
                     void *user, char *err, size_t errsz) {
    nn_model_t *m = c->m;
    const int64_t pos0 = c->pos, ctx = m->opts.ctx, V = m->arch.vocab;
    int32_t *ring = ring_ptr(c);
    id<MTLSharedEvent> ev = m->gpu->event;
    const uint64_t ev_base = ev.signaledValue;
    const double t0 = now_s();
    c->gpu_prev_end = 0;

    int32_t tok = sample ? sample(user, (float *)nn_exec_logits(c), V) : ring[0];
    if (tok < 0) return NN_OK;
    if (sample) ring[0] = tok;
    c->st.ttft_ms = (now_s() - t0) * 1e3 + c->st.prefill_ms;
    int64_t j = 0;
    cbrec_t *inflight[2] = { NULL, NULL };
    enc_t last_e = { 0 };
    int stop = emit(user, tok);
    if (max_tokens > 0 && j + 1 >= max_tokens) stop = 1;
    c->st.gen_tokens++;

    /* CB_k reads ring[(k-1)%R] at position pos0+k-1 and writes ring[k%R], logits[k%2] */
    int64_t committed = 0;
    #define CAN_COMMIT(k) (pos0 + (k) - 1 < ctx)
    #define COMMIT(k) do { \
        enc_t e; \
        cbrec_t *r = cb_begin(c, &e, ++c->seq_next, sample ? ev_base + (uint64_t)(k) : 0); \
        encode_decode(c, &e, (int)(((k) - 1) % NN_RING_SLOTS), (int)((k) % NN_RING_SLOTS), pos0 + (k) - 1, c->seq_next, (int)((k) % 2)); \
        cb_commit(r, &e); last_e = e; inflight[(k) % 2] = r; committed = (k); } while (0)

    if (!stop) {
        if (CAN_COMMIT(1)) COMMIT(1);
        if (CAN_COMMIT(2)) COMMIT(2);
        if (sample) [ev setSignaledValue:ev_base + 1];
    }
    int rc = NN_OK;
    while (!stop) {
        @autoreleasepool {
            j++;
            if (committed < j) { rc = NN_E_CTX; snprintf(err, errsz, "context full (%lld positions)", (long long)ctx); break; }
            rc = cb_wait(c, inflight[j % 2], err, errsz);
            inflight[j % 2] = NULL;
            if (rc) break;
            if (sample) {
                tok = sample(user, (float *)((char *)c->arena.buf.contents + c->off_logits[j % 2]), V);
                if (tok < 0) { stop = 1; tok = ring[j % NN_RING_SLOTS]; }
                ring[j % NN_RING_SLOTS] = tok;
                [ev setSignaledValue:ev_base + (uint64_t)j + 1];
            } else {
                tok = ring[j % NN_RING_SLOTS];
            }
            c->st.gen_tokens++;
            if (emit(user, tok)) stop = 1;
            if (max_tokens > 0 && j + 1 >= max_tokens) stop = 1;
            if (!stop && CAN_COMMIT(j + 2)) COMMIT(j + 2);
        }
    }
    #undef COMMIT
    #undef CAN_COMMIT
    for (int k = 0; k < 2; k++) {
        if (!inflight[k]) continue;
        char e2[256];
        if (cb_wait(c, inflight[k], e2, sizeof e2) != NN_OK && rc == NN_OK) { rc = NN_E_GPU; snprintf(err, errsz, "%s", e2); }
        inflight[k] = NULL;
    }
    /* CB_k fed token k-1 at position pos0+k-1, so j fed tokens leave pos0+j;
     * command buffers committed past the stop wrote further rows that the next
     * call overwrites (only `high` records them, for the touched-bytes stat). */
    c->pos = pos0 + j;
    m->kv.pos[c->slot] = c->pos;
    if (m->kv.high[c->slot] < pos0 + committed) m->kv.high[c->slot] = pos0 + committed;
    stats_dispatches(c, &last_e);
    c->st.decode_ms += (now_s() - t0) * 1e3;
    return rc;
}

/* ---- per-kernel GPU timeline (task 2.3) ---------------------------------- */

const char *nn_kernel_name(int k) {
    static const char *names[NN_KERNEL_COUNT] = {
        "embed_gather", "gemv_qkv", "attn_dec", "attn_merge", "gemv_o",
        "resid_rms(post-o)", "gemv_gate_up", "gemv_down", "resid_rms(post-down)",
        "gemv_lm_head", "argmax",
    };
    return names[k];
}

/* Runs one decode step with each kernel dispatch in its own command buffer and
 * accumulates GPU time per kernel type. This is a profiling-only path; it is
 * much slower than the real one-CB-per-token executor. */
void nn_exec_kernel_timeline(nn_ctx_t *c, double *out_us, int64_t *tokens) {
    nn_model_t *m = c->m;
    const int64_t pos = c->pos;
    int32_t *ring = ring_ptr(c);
    enc_t e;

    #define TIME_OP(idx, BODY) do { \
        cbrec_t *r = cb_begin(c, &(e), ++c->seq_next, 0); \
        BODY; \
        cb_commit(r, &(e)); \
        double _t0 = now_s(); (void)_t0; \
        if (cb_wait(c, r, NULL, 0) == NN_OK) { \
            /* GPU time is in r->cb.GPUEndTime - GPUStartTime, already accumulated
             * by cb_wait into gpu_ns_acc; extract the delta for this dispatch */ \
            c->kernel_us[idx] += (r->cb.GPUEndTime - r->cb.GPUStartTime) * 1e6; \
        } \
    } while (0)

    /* embed + first rms */
    TIME_OP(NN_K_EMBED, {
        op_embed(c, &(e), m->p_embed, c->off_ring, 0, 1, c->off_xn);
    });

    for (int i = 0; i < m->arch.layers; i++) {
        layer_w_t *L = &m->L[i];
        TIME_OP(NN_K_GEMV_QKV, {
            op_gemv(c, &(e), m->p_gemv_qkv, L->qkv, L->qkv_bias, m->arch.qkv_rows,
                    m->arch.hidden, c->off_xn, c->off_qkv, 0);
        });
        TIME_OP(NN_K_ATTN_DEC, {
            op_attn_dec(c, &(e), i, pos);
        });
        TIME_OP(NN_K_GEMV_O, {
            op_gemv(c, &(e), m->p_gemv, L->o, 0, m->arch.hidden,
                    m->arch.heads * m->arch.head_dim, c->off_att, c->off_y, 0);
        });
        TIME_OP(NN_K_RMS_1, {
            op_rms(c, &(e), m->p_rms, c->off_y, c->off_x, L->norm_post, c->off_xn, 1);
        });
        TIME_OP(NN_K_GEMV_GATEUP, {
            op_gemv(c, &(e), m->p_gemv_mul, L->gate_up, 0, 2 * m->arch.ffn,
                    m->arch.hidden, c->off_xn, c->off_hb, 1);
        });
        TIME_OP(NN_K_GEMV_DOWN, {
            op_gemv(c, &(e), m->p_gemv, L->down, 0, m->arch.hidden,
                    m->arch.ffn, c->off_hb, c->off_y, 0);
        });
        TIME_OP(NN_K_RMS_2, {
            op_rms(c, &(e), m->p_rms, c->off_y, c->off_x,
                   i + 1 < m->arch.layers ? m->L[i + 1].norm_in : m->final_norm, c->off_xn, 1);
        });
    }

    TIME_OP(NN_K_LM_HEAD, {
        op_gemv(c, &(e), m->p_gemv, m->lm_head, 0, m->arch.vocab,
                m->arch.hidden, c->off_xn, c->off_logits[0], 0);
    });
    TIME_OP(NN_K_ARGMAX, {
        op_argmax(c, &(e), c->off_logits[0], 0, c->seq_next);
    });

    #undef TIME_OP

    for (int k = 0; k < NN_KERNEL_COUNT; k++) out_us[k] = c->kernel_us[k];
    *tokens = 1;

    /* restore the ring slot that argmax just overwrote */
    (void)ring;
}
