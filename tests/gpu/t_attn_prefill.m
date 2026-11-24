#include "gpu/gpu_test.h"
#include "gpu/kv_layout.h"
#include "ref/ref_attn.h"

#define POISON 0x7fc0 /* NaN: cache rows nobody wrote */

typedef struct {
    int H, G, d, R, X;
    int32_t window;
    int64_t ctx;
    float n_floor;
} dims_t;

static const dims_t REAL_LOCAL = {24, 8, 128, 16, 1024, 1024, 8192, 8192};
static const dims_t TINY_LOCAL = {6, 2, 32, 16, 8, 8, 1100, 4};

static dims_t global_of(dims_t m, int64_t ctx) {
    m.window = 0;
    m.ctx = ctx;
    return m;
}

static id<MTLComputePipelineState> pf_pipe(const char *fn, int mut) {
    nn_fc_t fc[1] = {{NN_FC_PF_MUTATE, 0, mut}};
    return gt_pipeline(fn, fc, 1);
}

/* attn_prefill as the prefill runs it: local visits keep their logits between the passes */
static id<MTLComputePipelineState> apf_pipe(int store, int mut) {
    nn_fc_t fc[2] = {{NN_FC_PF_MUTATE, 0, mut}, {NN_FC_APF_STORE, 1, store}};
    return gt_pipeline("attn_prefill", fc, 2);
}

/* one visit's weights, its cache and conv state before the chunk, and the chunk's inputs */
typedef struct {
    dims_t m;
    int32_t t0, T, crows;
    int64_t rows;
    size_t half;
    int dynamic;
    uint16_t *qs, *rs, *proj, *w[2];
    float *qin, *rin, *x[2], *dl[2], *sink, *gate, *state[2];
    uint16_t *cache0;
} chunk_t;

static chunk_t chunk_new(dims_t m, int32_t t0, int32_t T) {
    chunk_t c = {.m = m, .t0 = t0, .T = T, .crows = T + 3, .rows = nn_kv_rows(m.window, m.ctx)};
    const int H = m.H, G = m.G, d = m.d, R = m.R, C = G * d;
    c.half = nn_kv_half_bytes(G, d, c.rows);
    c.dynamic = m.window == 0;
    c.qs = malloc((size_t)H * d * 2);
    c.rs = malloc((size_t)H * R * 2);
    c.proj = malloc((size_t)R * m.X * 2);
    for (int i = 0; i < H * d; i++) c.qs[i] = nn_ref_f32_to_bf16(1.0f + 0.5f * gt_frand());
    for (int i = 0; i < H * R; i++) c.rs[i] = nn_ref_f32_to_bf16(1.0f + 0.5f * gt_frand());
    gt_fill_bf16(c.proj, (int64_t)R * m.X, 1.0f);
    c.qin = malloc((size_t)T * H * d * 4);
    c.rin = malloc((size_t)T * H * R * 4);
    c.sink = malloc((size_t)T * H * 4);
    c.gate = malloc((size_t)T * H * d * 4);
    for (int t = 0; t < T; t++)
        for (int h = 0; h < H; h++) {
            for (int i = 0; i < d; i++)
                c.qin[(t * H + h) * d + i] = nn_ref_bf16_round(3.0f * gt_frand() * gt_head_mult(h));
            for (int j = 0; j < R; j++)
                c.rin[(t * H + h) * R + j] = nn_ref_bf16_round(4.0f * gt_frand() * gt_head_mult(h + 1));
            c.sink[t * H + h] = nn_ref_bf16_round(2.0f + 4.0f * gt_frand());
            for (int i = 0; i < d; i++) c.gate[(t * H + h) * d + i] = nn_ref_bf16_round(4.0f * gt_frand());
        }
    for (int y = 0; y < 2; y++) {
        c.w[y] = malloc((size_t)C * 8);
        gt_fill_bf16(c.w[y], (int64_t)C * 4, 0.7f);
        c.x[y] = malloc((size_t)T * C * 4);
        c.dl[y] = malloc((size_t)T * G * 16);
        for (int t = 0; t < T; t++) {
            for (int i = 0; i < C; i++) c.x[y][t * C + i] = nn_ref_bf16_round(4.0f * gt_frand() * gt_head_mult(i / d));
            for (int i = 0; i < G * 4; i++) c.dl[y][t * G * 4 + i] = nn_ref_bf16_round(0.5f * gt_frand());
        }
        c.state[y] = calloc((size_t)C * 3, 4);
        if (t0 > 0)
            for (int i = 0; i < 3 * C; i++) c.state[y][i] = nn_ref_bf16_round(4.0f * gt_frand());
    }
    /* positions before t0 that the cache holds: clipped keys of norm ~12, unit-RMS values */
    c.cache0 = malloc(2 * c.half);
    for (size_t i = 0; i < c.half; i++) c.cache0[i] = POISON;
    const int32_t first = m.window ? (t0 > m.window ? t0 - m.window : 0) : 0;
    for (int y = 0; y < 2; y++)
        for (int g = 0; g < G; g++)
            for (int32_t s = first; s < t0; s++) {
                uint16_t *row = c.cache0 + y * c.half / 2 + nn_kv_row_offset(g, nn_kv_row(s, m.window), d, c.rows) / 2;
                for (int i = 0; i < d; i++)
                    row[i] = nn_ref_f32_to_bf16(gt_frand() * (y ? 1.7f : 12.0f / sqrtf((float)d / 3.0f)));
            }
    return c;
}

static void chunk_free(chunk_t *c) {
    free(c->qs);
    free(c->rs);
    free(c->proj);
    free(c->qin);
    free(c->rin);
    free(c->sink);
    free(c->gate);
    free(c->cache0);
    for (int y = 0; y < 2; y++) {
        free(c->w[y]);
        free(c->x[y]);
        free(c->dl[y]);
        free(c->state[y]);
    }
}

typedef struct {
    id<MTLBuffer> qs, rs, proj, qin, rin, sink, gate, w[2], x[2], dl[2], st[2], kv, kc, vc, q, r, lb, lgs, out;
} gpu_t;

static gpu_t gpu_new(const chunk_t *c) {
    const dims_t *m = &c->m;
    const int H = m->H, G = m->G, d = m->d, R = m->R, C = G * d, T = c->T;
    gpu_t b;
    b.qs = gt_buf(c->qs, (size_t)H * d * 2);
    b.rs = gt_buf(c->rs, (size_t)H * R * 2);
    b.proj = gt_buf(c->proj, (size_t)R * m->X * 2);
    b.qin = gt_buf(c->qin, (size_t)T * H * d * 4);
    b.rin = gt_buf(c->rin, (size_t)T * H * R * 4);
    b.sink = gt_buf(c->sink, (size_t)T * H * 4);
    b.gate = gt_buf(c->gate, (size_t)T * H * d * 4);
    for (int y = 0; y < 2; y++) {
        b.w[y] = gt_buf(c->w[y], (size_t)C * 8);
        b.x[y] = gt_buf(c->x[y], (size_t)T * C * 4);
        b.dl[y] = gt_buf(c->dl[y], (size_t)T * G * 16);
        b.st[y] = gt_buf(c->state[y], (size_t)C * 12);
    }
    b.kv = gt_buf(c->cache0, 2 * c->half);
    const size_t cb = nn_kv_half_bytes(G, d, c->crows);
    b.kc = gt_buf(NULL, cb);
    b.vc = gt_buf(NULL, cb);
    for (size_t i = 0; i < cb / 2; i++) ((uint16_t *)b.kc.contents)[i] = ((uint16_t *)b.vc.contents)[i] = POISON;
    b.q = gt_buf(NULL, (size_t)T * H * d * 4);
    b.r = gt_buf(NULL, (size_t)T * H * R * 4);
    b.lb = gt_buf(NULL, (size_t)T * H * m->X * 2);
    b.lgs = gt_buf(NULL, (size_t)T * H * nn_apf_keys(m->window) * 2);
    b.out = gt_buf(NULL, (size_t)T * H * d * 4);
    return b;
}

enum { ST_QR = 1, ST_KV = 2, ST_ATTN = 4, ST_COMMIT = 8, ST_LREL = 16, ST_ALL = 31 };

static void encode_chunk(id<MTLComputeCommandEncoder> enc, const chunk_t *c, const gpu_t *b, int mut, int stages) {
    const dims_t *m = &c->m;
    const int H = m->H, G = m->G, d = m->d, R = m->R, C = G * d, T = c->T;
    if (stages & ST_QR) {
        const nn_qrt_args qa = {d,     R,     c->t0,       m->window == 0, H * d,    H * R,
                                H * d, H * R, GT_THETA_QK, GT_THETA_REL,   GT_ALPHA, m->n_floor};
        [enc setComputePipelineState:pf_pipe("qr_post_T", mut)];
        [enc setBuffer:b->qin offset:0 atIndex:NN_QR_BUF_QIN];
        [enc setBuffer:b->rin offset:0 atIndex:NN_QR_BUF_RIN];
        [enc setBuffer:b->qs offset:0 atIndex:NN_QR_BUF_QSCALE];
        [enc setBuffer:b->rs offset:0 atIndex:NN_QR_BUF_RSCALE];
        [enc setBuffer:b->q offset:0 atIndex:NN_QRT_BUF_Q];
        [enc setBuffer:b->r offset:0 atIndex:NN_QRT_BUF_R];
        [enc setBytes:&qa length:sizeof qa atIndex:NN_QRT_BUF_ARGS];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)H, (NSUInteger)T, 1)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)d, 1, 1)];
    }
    if (stages & ST_LREL) {
        const int nx = c->t0 + T < m->X ? (c->t0 + T + 1) / 2 * 2 : m->X;
        const nn_lrelt_args la = {H, R, m->X, nx, T, H * R};
        [enc setComputePipelineState:pf_pipe("lrel_T", mut)];
        [enc setBuffer:b->r offset:0 atIndex:NN_LRT_BUF_R];
        [enc setBuffer:b->proj offset:0 atIndex:NN_LRT_BUF_PROJ];
        [enc setBuffer:b->lb offset:0 atIndex:NN_LRT_BUF_LB];
        [enc setBytes:&la length:sizeof la atIndex:NN_LRT_BUF_ARGS];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(nx + 2 * NN_LRT_TG - 1) / (2 * NN_LRT_TG), (NSUInteger)H,
                                              (NSUInteger)(T + NN_LRT_TOK - 1) / NN_LRT_TOK)
            threadsPerThreadgroup:MTLSizeMake(NN_LRT_TG, 1, 1)];
    }
    if (stages & ST_KV) {
        const nn_kvt_args ka = {G, d, T, c->crows, c->dynamic, C, G * 4, GT_THETA_QK, GT_EPS};
        [enc setComputePipelineState:pf_pipe("kv_post_T", mut)];
        [enc setBuffer:b->x[0] offset:0 atIndex:NN_KV_BUF_XK];
        [enc setBuffer:b->x[1] offset:0 atIndex:NN_KV_BUF_XV];
        [enc setBuffer:b->w[0] offset:0 atIndex:NN_KV_BUF_WK];
        [enc setBuffer:b->w[1] offset:0 atIndex:NN_KV_BUF_WV];
        [enc setBuffer:b->dl[0] offset:0 atIndex:NN_KV_BUF_DK];
        [enc setBuffer:b->dl[1] offset:0 atIndex:NN_KV_BUF_DV];
        [enc setBuffer:b->st[0] offset:0 atIndex:NN_KV_BUF_SK];
        [enc setBuffer:b->st[1] offset:0 atIndex:NN_KV_BUF_SV];
        [enc setBuffer:b->kc offset:0 atIndex:NN_KV_BUF_K];
        [enc setBuffer:b->vc offset:0 atIndex:NN_KV_BUF_V];
        [enc setBytes:&ka length:sizeof ka atIndex:NN_KV_BUF_ARGS];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)G, 2, (NSUInteger)(T + NN_KVT_TOK - 1) / NN_KVT_TOK)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)d, 1, 1)];
    }
    if (stages & ST_ATTN) {
        const nn_apf_args aa = {d,
                                H,
                                m->X,
                                T,
                                c->t0,
                                m->window,
                                (int32_t)c->rows,
                                c->crows,
                                H * d,
                                H,
                                H * d,
                                H * d,
                                nn_apf_keys(m->window),
                                (float)(1.0 / sqrt(d))};
        [enc setComputePipelineState:apf_pipe(m->window != 0, mut)];
        [enc setBuffer:b->lgs offset:0 atIndex:NN_APF_BUF_LGS];
        [enc setBuffer:b->q offset:0 atIndex:NN_APF_BUF_Q];
        [enc setBuffer:b->lb offset:0 atIndex:NN_APF_BUF_LB];
        [enc setBuffer:b->sink offset:0 atIndex:NN_APF_BUF_SINK];
        [enc setBuffer:b->gate offset:0 atIndex:NN_APF_BUF_GATE];
        [enc setBuffer:b->kv offset:0 atIndex:NN_APF_BUF_K];
        [enc setBuffer:b->kv offset:c->half atIndex:NN_APF_BUF_V];
        [enc setBuffer:b->kc offset:0 atIndex:NN_APF_BUF_KC];
        [enc setBuffer:b->vc offset:0 atIndex:NN_APF_BUF_VC];
        [enc setBuffer:b->out offset:0 atIndex:NN_APF_BUF_OUT];
        [enc setBytes:&aa length:sizeof aa atIndex:NN_APF_BUF_ARGS];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(T + NN_APF_QB - 1) / NN_APF_QB, (NSUInteger)G, 1)
            threadsPerThreadgroup:MTLSizeMake(NN_APF_TG, 1, 1)];
    }
    if (stages & ST_COMMIT) {
        const nn_kvc_args ca = {d, T, c->t0, m->window, (int32_t)c->rows, c->crows};
        const int64_t n = T < c->rows ? T : c->rows;
        [enc setComputePipelineState:pf_pipe("kv_commit", mut)];
        [enc setBuffer:b->kc offset:0 atIndex:NN_KVC_BUF_KC];
        [enc setBuffer:b->vc offset:0 atIndex:NN_KVC_BUF_VC];
        [enc setBuffer:b->kv offset:0 atIndex:NN_KVC_BUF_K];
        [enc setBuffer:b->kv offset:c->half atIndex:NN_KVC_BUF_V];
        [enc setBytes:&ca length:sizeof ca atIndex:NN_KVC_BUF_ARGS];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n * d / 8 + NN_KVC_TG - 1) / NN_KVC_TG), (NSUInteger)G, 2)
            threadsPerThreadgroup:MTLSizeMake(NN_KVC_TG, 1, 1)];
    }
}

/* queries whose attention is recomputed by the f64 reference */
static int checked_query(int32_t i, const chunk_t *c) {
    const int64_t keys = c->m.window ? c->m.window : c->t0 + c->T;
    if ((int64_t)c->T * keys * c->m.H * c->m.d <= ((int64_t)1 << 31)) return 1;
    return i % 13 == 0 || i % NN_APF_QB == 0 || i % NN_APF_QB == NN_APF_QB - 1 || i == c->T - 1;
}

/* the decode kernels over the same tokens, one at a time from the same cache and state */
static void run_decode(const chunk_t *c, id<MTLBuffer> kv, id<MTLBuffer> sk, id<MTLBuffer> sv, float *out) {
    const dims_t *m = &c->m;
    const int H = m->H, G = m->G, d = m->d, R = m->R, C = G * d, T = c->T;
    id<MTLBuffer> qb = gt_buf(NULL, (size_t)H * d * 4), lb = gt_buf(NULL, (size_t)H * m->X * 4);
    id<MTLBuffer> ob = gt_buf(NULL, (size_t)T * H * d * 4);
    id<MTLBuffer> lg = gt_buf(NULL, nn_attn_logits_bytes(H, c->rows)), stb = gt_buf(NULL, nn_attn_stats_bytes(H));
    id<MTLBuffer> pb = gt_buf(NULL, nn_attn_part_bytes(H, d));
    id<MTLBuffer> qin = gt_buf(c->qin, (size_t)T * H * d * 4), rin = gt_buf(c->rin, (size_t)T * H * R * 4);
    id<MTLBuffer> qs = gt_buf(c->qs, (size_t)H * d * 2), rs = gt_buf(c->rs, (size_t)H * R * 2);
    id<MTLBuffer> proj = gt_buf(c->proj, (size_t)R * m->X * 2), sink = gt_buf(c->sink, (size_t)T * H * 4);
    id<MTLBuffer> gate = gt_buf(c->gate, (size_t)T * H * d * 4);
    id<MTLBuffer> w[2] = {gt_buf(c->w[0], (size_t)C * 8), gt_buf(c->w[1], (size_t)C * 8)};
    id<MTLBuffer> x[2] = {gt_buf(c->x[0], (size_t)T * C * 4), gt_buf(c->x[1], (size_t)T * C * 4)};
    id<MTLBuffer> dl[2] = {gt_buf(c->dl[0], (size_t)T * G * 16), gt_buf(c->dl[1], (size_t)T * G * 16)};
    nn_fc_t dims[2] = {{NN_FC_HEAD_D, 0, d}, {NN_FC_REL_R, 0, R}};
    gt_dispatch_t g = gt_begin(gt_pipeline("qr_post", dims, 2));
    for (int32_t i = 0; i < T; i++) {
        const int32_t t = c->t0 + i;
        const nn_qr_args qa = {m->X, t, m->window == 0, GT_THETA_QK, GT_THETA_REL, GT_ALPHA, m->n_floor};
        [g.enc setComputePipelineState:gt_pipeline("qr_post", dims, 2)];
        [g.enc setBuffer:qin offset:(NSUInteger)i * H * d * 4 atIndex:NN_QR_BUF_QIN];
        [g.enc setBuffer:rin offset:(NSUInteger)i * H * R * 4 atIndex:NN_QR_BUF_RIN];
        [g.enc setBuffer:qs offset:0 atIndex:NN_QR_BUF_QSCALE];
        [g.enc setBuffer:rs offset:0 atIndex:NN_QR_BUF_RSCALE];
        [g.enc setBuffer:proj offset:0 atIndex:NN_QR_BUF_PROJ];
        [g.enc setBuffer:qb offset:0 atIndex:NN_QR_BUF_Q];
        [g.enc setBuffer:lb offset:0 atIndex:NN_QR_BUF_LREL];
        [g.enc setBytes:&qa length:sizeof qa atIndex:NN_QR_BUF_ARGS];
        [g.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)H, 1, 1) threadsPerThreadgroup:MTLSizeMake(NN_QR_TG, 1, 1)];
        const nn_kv_args ka = {G,     (int32_t)c->rows, (int32_t)nn_kv_row(t, m->window), m->window == 0, GT_THETA_QK,
                               GT_EPS};
        [g.enc setComputePipelineState:gt_pipeline("kv_post", dims, 2)];
        [g.enc setBuffer:x[0] offset:(NSUInteger)i * C * 4 atIndex:NN_KV_BUF_XK];
        [g.enc setBuffer:x[1] offset:(NSUInteger)i * C * 4 atIndex:NN_KV_BUF_XV];
        [g.enc setBuffer:w[0] offset:0 atIndex:NN_KV_BUF_WK];
        [g.enc setBuffer:w[1] offset:0 atIndex:NN_KV_BUF_WV];
        [g.enc setBuffer:dl[0] offset:(NSUInteger)i * G * 16 atIndex:NN_KV_BUF_DK];
        [g.enc setBuffer:dl[1] offset:(NSUInteger)i * G * 16 atIndex:NN_KV_BUF_DV];
        [g.enc setBuffer:sk offset:0 atIndex:NN_KV_BUF_SK];
        [g.enc setBuffer:sv offset:0 atIndex:NN_KV_BUF_SV];
        [g.enc setBuffer:kv offset:0 atIndex:NN_KV_BUF_K];
        [g.enc setBuffer:kv offset:c->half atIndex:NN_KV_BUF_V];
        [g.enc setBytes:&ka length:sizeof ka atIndex:NN_KV_BUF_ARGS];
        [g.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)G, 2, 1)
              threadsPerThreadgroup:MTLSizeMake((NSUInteger)d, 1, 1)];
        nn_attn_args aa = {H, m->X, t, m->window, (int32_t)c->rows, 0, 0, (float)(1.0 / sqrt(d))};
        nn_attn_split(t - nn_attn_first_key(t, m->window) + 1, &aa.chunk, &aa.nsplit);
        [g.enc setBuffer:qb offset:0 atIndex:NN_ATTN_BUF_Q];
        [g.enc setBuffer:kv offset:0 atIndex:NN_ATTN_BUF_K];
        [g.enc setBuffer:kv offset:c->half atIndex:NN_ATTN_BUF_V];
        [g.enc setBuffer:lb offset:0 atIndex:NN_ATTN_BUF_LREL];
        [g.enc setBuffer:sink offset:(NSUInteger)i * H * 4 atIndex:NN_ATTN_BUF_SINK];
        [g.enc setBuffer:gate offset:(NSUInteger)i * H * d * 4 atIndex:NN_ATTN_BUF_GATE];
        [g.enc setBuffer:lg offset:0 atIndex:NN_ATTN_BUF_LOGITS];
        [g.enc setBuffer:stb offset:0 atIndex:NN_ATTN_BUF_STATS];
        [g.enc setBuffer:pb offset:0 atIndex:NN_ATTN_BUF_PART];
        [g.enc setBuffer:ob offset:(NSUInteger)i * H * d * 4 atIndex:NN_ATTN_BUF_OUT];
        [g.enc setBytes:&aa length:sizeof aa atIndex:NN_ATTN_BUF_ARGS];
        const MTLSize grid = MTLSizeMake((NSUInteger)aa.nsplit, (NSUInteger)G, 1);
        [g.enc setComputePipelineState:gt_pipeline("attn_dec_qk", dims, 2)];
        [g.enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(NN_ATTN_TG, 1, 1)];
        [g.enc setComputePipelineState:gt_pipeline("attn_dec_pv", dims, 2)];
        [g.enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(NN_ATTN_TG, 1, 1)];
        [g.enc setComputePipelineState:gt_pipeline("attn_dec_out", dims, 2)];
        [g.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)H, 1, 1)
              threadsPerThreadgroup:MTLSizeMake((NSUInteger)d, 1, 1)];
    }
    gt_run_encoded(g);
    memcpy(out, ob.contents, (size_t)T * H * d * 4);
}

static void case_chunk(const char *what, dims_t m, int32_t t0, int32_t T, int mut) {
    chunk_t c = chunk_new(m, t0, T);
    gpu_t b = gpu_new(&c);
    gt_dispatch_t dp = gt_begin(pf_pipe("qr_post_T", mut));
    encode_chunk(dp.enc, &c, &b, mut, ST_ALL);
    gt_run_encoded(dp);

    const int H = m.H, G = m.G, d = m.d, R = m.R, X = m.X, C = G * d;
    char nm[192];
    /* qr_post_T against qr_post's reference per token */
    float *qw = malloc((size_t)T * H * d * 4), *rw = malloc((size_t)T * H * R * 4), *lrel = malloc((size_t)H * X * 4);
    memcpy(qw, c.qin, (size_t)T * H * d * 4);
    memcpy(rw, c.rin, (size_t)T * H * R * 4);
    for (int32_t i = 0; i < T; i++)
        nn_ref_qr_post(qw + i * H * d, rw + i * H * R, c.qs, c.rs, c.proj, H, d, R, X, t0 + i, m.window == 0,
                       GT_THETA_QK, GT_THETA_REL, GT_ALPHA, m.n_floor, lrel);
    snprintf(nm, sizeof nm, "qr_post_T q %s t0=%d T=%d", what, t0, T);
    gt_check_bf16(nm, b.q.contents, qw, (int64_t)T * H * d, 0.01);
    snprintf(nm, sizeof nm, "qr_post_T r %s", what);
    gt_check_bf16(nm, b.r.contents, rw, (int64_t)T * H * R, 0.01);

    /* kv_post_T against kv_post's reference, token by token from the same state */
    float *want = malloc((size_t)T * C * 4), *got = malloc((size_t)T * C * 4);
    float *rst[2] = {malloc((size_t)C * 12), malloc((size_t)C * 12)};
    for (int y = 0; y < 2; y++) {
        memcpy(rst[y], c.state[y], (size_t)C * 12);
        const uint16_t *ch = (y ? b.vc : b.kc).contents;
        for (int32_t i = 0; i < T; i++) {
            nn_ref_kv_post(c.x[y] + i * C, c.w[y], c.dl[y] + i * G * 4, rst[y], G, d, c.dynamic, y, GT_THETA_QK, GT_EPS,
                           want + i * C);
            for (int g = 0; g < G; g++)
                for (int j = 0; j < d; j++)
                    got[i * C + g * d + j] = nn_ref_bf16_to_f32(ch[((int64_t)g * c.crows + i) * d + j]);
        }
        snprintf(nm, sizeof nm, "kv_post_T %s %s %s", y ? "v" : "k", c.dynamic ? "dyn" : "static", what);
        gt_check_bf16(nm, got, want, (int64_t)T * C, 0.01);
    }
    snprintf(nm, sizeof nm, "kv_post_T %s conv states", what);
    gt_expect(nm,
              !memcmp(b.st[0].contents, rst[0], (size_t)C * 12) && !memcmp(b.st[1].contents, rst[1], (size_t)C * 12));

    /* lrel_T and attn_prefill on the GPU's q, r and chunk rows; lrel as the kernels form it (f32, j in
     * order) */
    const float *gq = b.q.contents, *gr = b.r.contents, *go = b.out.contents;
    const uint16_t *glb = b.lb.contents;
    float *aw = malloc((size_t)T * H * d * 4), *ag = malloc((size_t)T * H * d * 4);
    float *lw = malloc((size_t)T * H * X * 4), *lg = malloc((size_t)T * H * X * 4);
    int64_t n = 0, nl = 0;
    for (int32_t i = 0; i < T; i++) {
        if (!checked_query(i, &c)) continue;
        for (int h = 0; h < H; h++)
            for (int x = 0; x < X; x++) {
                float acc = 0;
                for (int j = 0; j < R; j++) acc += gr[(i * H + h) * R + j] * nn_ref_bf16_to_f32(c.proj[j * X + x]);
                lrel[h * X + x] = nn_ref_bf16_round(acc);
                if (x > t0 + i) continue; /* distances the query has */
                lw[nl] = lrel[h * X + x];
                lg[nl++] = nn_ref_bf16_to_f32(glb[((int64_t)i * H + h) * X + x]);
            }
        nn_ref_attn_query(gq + i * H * d, lrel, c.sink + i * H, c.gate + i * H * d, c.cache0, c.cache0 + c.half / 2,
                          c.rows, b.kc.contents, b.vc.contents, c.crows, H, G, d, X, t0 + i, t0, m.window,
                          (float)(1.0 / sqrt(d)), aw + n);
        memcpy(ag + n, go + i * H * d, (size_t)H * d * 4);
        n += H * d;
    }
    snprintf(nm, sizeof nm, "lrel_T %s t0=%d T=%d", what, t0, T);
    gt_check_bf16(nm, lg, lw, nl, 0.001);
    snprintf(nm, sizeof nm, "attn_prefill %s t0=%d T=%d", what, t0, T);
    gt_check_out(nm, ag, aw, n, 0.05, 1.0 / 256);

    /* kv_commit: the chunk's last min(T, rows) positions in the cache, every other row as before */
    const uint16_t *kv = b.kv.contents;
    int ok = 1;
    for (int y = 0; y < 2; y++)
        for (int g = 0; g < G; g++)
            for (int64_t row = 0; row < c.rows; row++) {
                int32_t src = -1;
                for (int32_t i = T - 1; i >= 0 && src < 0; i--)
                    if (nn_kv_row(t0 + i, m.window) == row && T - i <= c.rows) src = i;
                const uint16_t *cr = kv + y * c.half / 2 + nn_kv_row_offset(g, row, d, c.rows) / 2;
                const uint16_t *w0 =
                    src >= 0 ? (const uint16_t *)(y ? b.vc : b.kc).contents + ((int64_t)g * c.crows + src) * d
                             : c.cache0 + y * c.half / 2 + nn_kv_row_offset(g, row, d, c.rows) / 2;
                ok &= !memcmp(cr, w0, (size_t)d * 2);
            }
    snprintf(nm, sizeof nm, "kv_commit %s: cache rows", what);
    gt_expect(nm, ok);

    /* prefill = decode: the same tokens through qr_post, kv_post and attn_dec one at a time */
    if (!mut && (int64_t)T * (m.window ? m.window : t0 + T) <= 200000) {
        id<MTLBuffer> kvd = gt_buf(c.cache0, 2 * c.half);
        float *od = malloc((size_t)T * H * d * 4);
        run_decode(&c, kvd, gt_buf(c.state[0], (size_t)C * 12), gt_buf(c.state[1], (size_t)C * 12), od);
        snprintf(nm, sizeof nm, "attn %s t0=%d T=%d = decode per token", what, t0, T);
        gt_check_out(nm, go, od, (int64_t)T * H * d, 0.05, 1.0 / 256);
        const uint16_t *a1 = b.kv.contents, *a2 = kvd.contents;
        int64_t far = 0, differ = 0;
        for (size_t i = 0; i < c.half; i++) {
            if (a1[i] == a2[i]) continue;
            differ++;
            far += gt_bf16_ulps(nn_ref_bf16_to_f32(a1[i]), nn_ref_bf16_to_f32(a2[i])) > 1;
        }
        snprintf(nm, sizeof nm, "kv cache %s = decode's (differ %lld/%zu)", what, (long long)differ, c.half);
        gt_expect(nm, far == 0 && differ * 100 <= (int64_t)c.half);
        free(od);
    }
    free(qw);
    free(rw);
    free(lrel);
    free(want);
    free(got);
    free(rst[0]);
    free(rst[1]);
    free(aw);
    free(ag);
    free(lw);
    free(lg);
    chunk_free(&c);
}

static int suite(int mut) {
    gt_fails = 0;
    /* Inkling-2-Mini: H 24, G 8, d 128, R 16, W = X = 1024, n_floor 8192 */
    case_chunk("real local", REAL_LOCAL, 0, 512, mut);
    case_chunk("real local", REAL_LOCAL, 0, 1, mut);
    case_chunk("real local wrap", REAL_LOCAL, 700, 512, mut);
    case_chunk("real local full", REAL_LOCAL, 1500, 64, mut);
    case_chunk("real local", REAL_LOCAL, 1020, 7, mut);
    case_chunk("real global", global_of(REAL_LOCAL, 2048), 0, 512, mut);
    case_chunk("real global", global_of(REAL_LOCAL, 2048), 1000, 64, mut);
    case_chunk("real global log", global_of(REAL_LOCAL, 9100), 9000, 7, mut);
    /* tiny: H 6, G 2, d 32, W = X = 8, n_floor 4 */
    const int32_t tt[] = {1, 7, 64, 512};
    for (int i = 0; i < 4; i++) case_chunk("tiny local", TINY_LOCAL, 0, tt[i], mut);
    case_chunk("tiny local", TINY_LOCAL, 13, 7, mut);
    case_chunk("tiny local", TINY_LOCAL, 5, 2, mut);
    for (int i = 0; i < 4; i++) case_chunk("tiny global", global_of(TINY_LOCAL, 1100), 0, tt[i], mut);
    case_chunk("tiny global log", global_of(TINY_LOCAL, 1100), 300, 64, mut);
    /* long contexts: full local windows far into the sequence, global keys past several split sizes */
    case_chunk("real local far", REAL_LOCAL, 4000, 100, mut);
    case_chunk("real global", global_of(REAL_LOCAL, 3072), 2972, 100, mut);
    case_chunk("real global log", global_of(REAL_LOCAL, 9216), 9116, 100, mut);
    return gt_fails;
}

#define BENCH_RUNS 5

/* per stage, best of BENCH_RUNS command buffers of 10 launches; attention FLOPs 4 H d per (query, key) */
static void bench_chunk(const char *what, dims_t m, int32_t t0, int32_t T) {
    chunk_t c = chunk_new(m, t0, T);
    gpu_t b = gpu_new(&c);
    const int stages[5] = {ST_QR, ST_KV, ST_ATTN, ST_COMMIT, ST_LREL};
    double best[5];
    for (int s = 0; s < 5; s++) {
        best[s] = INFINITY;
        for (int it = -2; it < BENCH_RUNS; it++) {
            gt_dispatch_t dp = gt_begin(pf_pipe("qr_post_T", 0));
            for (int r = 0; r < 10; r++) encode_chunk(dp.enc, &c, &b, 0, stages[s]);
            gt_run_encoded(dp);
            if (it >= 0) best[s] = fmin(best[s], (dp.cb.GPUEndTime - dp.cb.GPUStartTime) / 10);
        }
    }
    double pairs = 0;
    for (int32_t i = 0; i < T; i++) {
        const int32_t t = t0 + i;
        pairs += t - nn_attn_first_key(t, m.window) + 1;
    }
    const double flop = 4.0 * m.H * m.d * pairs;
    printf("bench attn chunk %-12s t0=%5d T=%d  attn %8.1f us %5.2f TFLOP/s  qr %6.1f lrel %6.1f kv %6.1f commit %5.1f "
           "us  total %.1f us/token\n",
           what, t0, T, best[2] * 1e6, flop / best[2] / 1e12, best[0] * 1e6, best[4] * 1e6, best[1] * 1e6,
           best[3] * 1e6, (best[0] + best[1] + best[2] + best[3] + best[4]) * 1e6 / T);
    chunk_free(&c);
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    if (gt_bench) {
        bench_chunk("local", REAL_LOCAL, 0, 512);
        bench_chunk("local", REAL_LOCAL, 1024, 512);
        bench_chunk("global", global_of(REAL_LOCAL, 1024), 0, 512);
        bench_chunk("global", global_of(REAL_LOCAL, 8704), 8192, 512);
        bench_chunk("global", global_of(REAL_LOCAL, 32768), 32256, 512);
        return 0;
    }
    const int muts[5] = {NN_PFM_QR, NN_PFM_KV, NN_PFM_ATTN, NN_PFM_KV_COMMIT, NN_PFM_LREL};
    const char *const what[5] = {"qr_post_T", "kv_post_T", "attn_prefill", "kv_commit", "lrel_T"};
    return gt_suites("t_attn_prefill", suite, NN_PFM_NONE, 5, muts, what);
}
