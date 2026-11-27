/* profile - GPU time per kernel group of the real model: decode steps at given positions and one prefill
 * chunk. Built by `make profile` against graph.m and prefill.m compiled with NN_PROFILE (model/prof.h);
 * the library itself is untouched.
 *
 * Each measured step runs twice, interleaved: once as the library encodes it (GPU and CPU encode time),
 * once with a separate compute encoder per run of same-group dispatches, whose start and end are
 * timestamped (MTLCounterSamplingPointAtStageBoundary; Apple GPUs do not sample at dispatch boundaries).
 * The split adds a few microseconds per encoder; the difference between the two GPU totals shows it.
 * Bytes per group are unique bytes read: weights, KV rows and AttnRes sources, each counted once. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#include "gpu/abi.h"
#include "gpu/device.h"
#include "gpu/kv_layout.h"
#include "model/ctx.h"
#include "model/exec.h"
#include "model/graph.h"
#include "model/prefill.h"
#include "model/prof.h"
#include "model/rows.h"
#include "model/weights.h"
#include "nomnom/nomnom.h"
#include "tok/tokenizer.h"

#define MAX_ENC 2048
#define MAX_POS 8
#define MAX_RUNS 256

static const char *const group_name[NN_PG_COUNT] = {
    "embed + norm",       "attn_res (+norm)",  "message gates", "q/k/v projections", "attention",
    "attention (> 1024)", "wo + conv",         "router",        "moe_group",         "moe w13 + act",
    "moe w2 + acc",       "unembed + softcap", "argmax",
};

#define MAX_KERNELS 128

static struct {
    int on, n, overflow, cur;
    id<MTLCounterSampleBuffer> sb;
    const void *enc;
    unsigned char grp[MAX_ENC];
    int census, nk, kgrp[MAX_KERNELS], kn[MAX_KERNELS], gn[NN_PG_COUNT];
    const void *kps[MAX_KERNELS];
} P;

void nn_prof_dispatch(id<MTLComputePipelineState> ps) {
    if (!P.census || P.cur < 0) return;
    const void *k = (__bridge const void *)ps;
    int i = 0;
    while (i < P.nk && (P.kps[i] != k || P.kgrp[i] != P.cur)) i++;
    if (i == MAX_KERNELS) return;
    if (i == P.nk) P.kps[P.nk] = k, P.kgrp[P.nk] = P.cur, P.kn[P.nk++] = 0;
    P.kn[i]++;
    P.gn[P.cur]++;
}

/* the kernel name and function-constant values of a pipeline, from the device's pipeline cache */
static NSString *pipe_name(nn_gpu_t *g, const void *ps) {
    for (NSString *key in g->pipes)
        if ((__bridge const void *)g->pipes[key] == ps) return key;
    return @"?";
}

id<MTLComputeCommandEncoder> nn_prof_group(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> e, int g) {
    if (!P.on || ((__bridge const void *)e == P.enc && g == P.cur)) return e;
    if (P.n == MAX_ENC) {
        P.overflow = 1;
        return e;
    }
    [e endEncoding];
    MTLComputePassDescriptor *d = [MTLComputePassDescriptor computePassDescriptor];
    d.dispatchType = MTLDispatchTypeSerial;
    d.sampleBufferAttachments[0].sampleBuffer = P.sb;
    d.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger)(2 * P.n);
    d.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)(2 * P.n + 1);
    id<MTLComputeCommandEncoder> ne = [cb computeCommandEncoderWithDescriptor:d];
    P.grp[P.n++] = (unsigned char)g;
    P.enc = (__bridge const void *)ne;
    P.cur = g;
    return ne;
}

static double now_ms(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-6; }

static double median(double *v, int n) {
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && v[j - 1] > v[j]; j--) {
            const double t = v[j];
            v[j] = v[j - 1];
            v[j - 1] = t;
        }
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* GPU timestamp ticks to ns, against the uptime clock over 200 ms */
static double ns_per_tick(id<MTLDevice> dev) {
    MTLTimestamp c0, g0, c1, g1;
    [dev sampleTimestamps:&c0 gpuTimestamp:&g0];
    const uint64_t w0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    usleep(200000);
    [dev sampleTimestamps:&c1 gpuTimestamp:&g1];
    const uint64_t w1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    return g1 > g0 ? (double)(w1 - w0) / (double)(g1 - g0) : 1.0;
}

/* One encoded step: GPU span of its command buffer and, when profiled, ms per group. */
typedef struct {
    double gpu_ms, cpu_ms, wall_ms, grp_ms[NN_PG_COUNT];
} step_t;

typedef struct {
    nn_gpu_t *g;
    nn_weights_t *w;
    nn_pipes_t pipes;
    nn_ctx_bufs_t c;
    id<MTLBuffer> scratch, rows_scratch;
    nn_exp_t exp;
    double tick;
} prof_t;

static int finish(prof_t *p, id<MTLCommandBuffer> cb, int profiled, step_t *s) {
    [cb commit];
    [cb waitUntilCompleted];
    P.on = 0;
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "profile: command buffer failed: %s\n",
                cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
        return -1;
    }
    s->gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
    if (!profiled) return 0;
    if (P.overflow) {
        fprintf(stderr, "profile: more than %d group encoders in one command buffer\n", MAX_ENC);
        return -1;
    }
    NSData *d = [P.sb resolveCounterRange:NSMakeRange(0, (NSUInteger)(2 * P.n))];
    const MTLCounterResultTimestamp *ts = d.bytes;
    for (int i = 0; i < P.n; i++) {
        if (ts[2 * i].timestamp == MTLCounterErrorValue || ts[2 * i + 1].timestamp == MTLCounterErrorValue) {
            fprintf(stderr, "profile: GPU timestamp %d missing\n", i);
            return -1;
        }
        s->grp_ms[P.grp[i]] += (double)(ts[2 * i + 1].timestamp - ts[2 * i].timestamp) * p->tick * 1e-6;
    }
    return 0;
}

static void arm(int profiled) {
    P.on = profiled;
    P.n = P.overflow = 0;
    P.enc = NULL;
    P.cur = -1;
}

static int decode_step(prof_t *p, int32_t tok, int profiled, step_t *s) {
    memset(s, 0, sizeof *s);
    id<MTLCommandBuffer> cb = [p->g->queue commandBufferWithUnretainedReferences];
    arm(profiled);
    const double t0 = now_ms();
    nn_graph_encode(cb, &p->pipes, p->w, &p->c, tok, NN_GRAPH_LOGITS | NN_GRAPH_PICK);
    s->cpu_ms = now_ms() - t0;
    return finish(p, cb, profiled, s);
}

static int prefill_chunk(prof_t *p, nn_ctx_bufs_t *c, const int32_t *ids, int T, int flags, int profiled, step_t *s) {
    memset(s, 0, sizeof *s);
    id<MTLCommandBuffer> cb = [p->g->queue commandBufferWithUnretainedReferences];
    arm(profiled);
    const double t0 = now_ms();
    nn_pf_encode(cb, &p->pipes, p->w, c, p->scratch, ids, T, flags);
    s->cpu_ms = now_ms() - t0;
    return finish(p, cb, profiled, s);
}

static double wt_bytes(const nn_wt_t *t) {
    const double n = (double)t->rows * (double)t->cols;
    switch (t->fmt) {
    case NNQ_BF16: return 2 * n;
    case NNQ_F32: return 4 * n;
    case NNQ_NVFP4: return n * 9 / 16;
    case NNQ_MXFP8: return n * 33 / 32;
    default: return 0;
    }
}

static double wt_params(const nn_wt_t *t) { return (double)t->rows * (double)t->cols; }

static double expert_bytes(const nn_layer_wt_t *L, double params) {
    return params * (L->xfmt == NN_QFMT_NVFP4 ? 9.0 / 16 : 33.0 / 32);
}

/* Unique bytes (b) and FLOPs (f) per group for tokens at positions ts[0 .. T) run together: a decode
 * step, a multi-row step or (chunk, consecutive positions) a prefill chunk. Each weight is read once and
 * each of the `experts` distinct experts a visit selects (a long chunk selects every one); `heads`
 * tokens run the unembedding. A chunk reads its cached keys once; a step's rows each read their own.
 * AttnRes sources are f32 D-vectors per token. Follows nn_graph_encode, nn_rows_encode, nn_pf_encode. */
static void count(const nn_weights_t *w,
                  const int32_t *ts,
                  int T,
                  int chunk,
                  double experts,
                  int heads,
                  double b[NN_PG_COUNT],
                  double f[NN_PG_COUNT]) {
    const nn_dims_t *m = &w->dm;
    const double row = (double)m->D * 4 * T, k = (double)m->k, D = (double)m->D, I = (double)m->I;
    memset(b, 0, NN_PG_COUNT * sizeof *b);
    memset(f, 0, NN_PG_COUNT * sizeof *f);
    b[NN_PG_EMBED] = (wt_bytes(&w->embed) / (double)w->embed.rows) * T + wt_bytes(&w->embed_norm);
    int nb = 0;
    for (int v = 0; v < NN_VISITS; v++) {
        const int j = nn_visit_loop_index(v), l = nn_visit_layer(v);
        const nn_layer_wt_t *L = &w->layer[l];
        if (j == 0) {
            b[NN_PG_ATTN_RES] += (nb - 1) * row;
            nb = 1;
        }
        b[NN_PG_ATTN_RES] += (l ? (nb + 1) * row + wt_bytes(&L->attn_query) : row) + wt_bytes(&L->in_norm[0]);
        for (int c = 0; j >= 0 && c < 4; c++) {
            const double pb = wt_bytes(&L->ctl_down[c]) + wt_bytes(&L->ctl_forget[c]) + wt_bytes(&L->ctl_gain[c]);
            b[NN_PG_MSG] += pb;
            f[NN_PG_MSG] +=
                2.0 * T * (wt_params(&L->ctl_down[c]) + wt_params(&L->ctl_forget[c]) + wt_params(&L->ctl_gain[c]));
        }
        if (l % NN_BLOCK == 0) nb++;
        const nn_wt_t *proj[5] = {&L->uq, &L->wk, &L->wv, &L->k_dyn, &L->v_dyn};
        for (int i = 0; i < (L->global ? 5 : 3); i++) {
            b[NN_PG_PROJ] += wt_bytes(proj[i]);
            f[NN_PG_PROJ] += 2.0 * T * wt_params(proj[i]);
        }
        const int32_t window = L->global ? 0 : (int32_t)m->W;
        const double key_bytes = (double)(m->G * m->d) * 2 * (L->global && m->kv_esize == 1 ? 1 : 2);
        double keys = 0;
        int ag = NN_PG_ATTN;
        if (chunk && ts[T - 1] + 1 > NN_AF_MAX_KEYS && !window) ag = NN_PG_ATTN_SPLIT;
        for (int i = 0; i < T; i++) {
            const double n = ts[i] - nn_attn_first_key(ts[i], window) + 1;
            keys += n;
            if (chunk) continue;
            const int g = n > NN_AF_MAX_KEYS ? NN_PG_ATTN_SPLIT : NN_PG_ATTN;
            b[g] += n * key_bytes;
            if (g == NN_PG_ATTN_SPLIT) ag = g;
        }
        if (chunk) b[ag] += (ts[0] - nn_attn_first_key(ts[0], window)) * key_bytes; /* cached rows a chunk reads */
        b[ag] += wt_bytes(&L->q_scale) + wt_bytes(&L->rel_scale) + wt_bytes(&L->rel_proj) + wt_bytes(&L->k_conv) +
                 wt_bytes(&L->v_conv);
        f[ag] += 4.0 * (double)(m->H * m->d) * keys;
        b[NN_PG_WO] += wt_bytes(&L->wo) + wt_bytes(&L->attn_sconv);
        f[NN_PG_WO] += 2.0 * T * wt_params(&L->wo);
        b[NN_PG_ATTN_RES] += (nb + 1) * row + wt_bytes(&L->mlp_query) + wt_bytes(&L->mlp_norm);
        b[NN_PG_ROUTER] += wt_bytes(&L->router_w) + wt_bytes(&L->router_b);
        f[NN_PG_ROUTER] += 2.0 * T * wt_params(&L->router_w);
        b[NN_PG_W13] += experts * expert_bytes(L, 2 * I * D);
        f[NN_PG_W13] += 2.0 * T * k * 2 * I * D;
        b[NN_PG_W2] += experts * expert_bytes(L, I * D) + wt_bytes(&L->mlp_sconv);
        f[NN_PG_W2] += 2.0 * T * k * I * D;
    }
    b[NN_PG_ATTN_RES] += (nb + 1) * row + wt_bytes(&w->out_query) + wt_bytes(&w->norm);
    b[NN_PG_UNEMBED] += wt_bytes(&w->unembed);
    f[NN_PG_UNEMBED] += 2.0 * heads * wt_params(&w->unembed);
    if (T == 1 && !chunk) b[NN_PG_ARGMAX] += (double)m->Vu * 4;
}

#define MAX_TEXT 4

/* --text: the token ids of each file */
static struct {
    int n;
    int32_t *ids[MAX_TEXT];
    size_t len[MAX_TEXT];
} text;

/* ids from the ordinary-text range, as nomnom bench uses */
static void synth_ids(int32_t *ids, int n, uint64_t seed) {
    uint64_t x = 0x243F6A8885A308D3ull ^ seed;
    for (int i = 0; i < n; i++) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        ids[i] = (int32_t)(1000 + (x >> 33) % 50000);
    }
}

/* tokens at .. at + n - 1 of sequence `seed`: with --text, file seed % n_files from a token offset that
 * differs per seed; else synthetic */
static void seq_ids(int32_t *ids, int n, int64_t at, uint64_t seed) {
    if (!text.n) {
        synth_ids(ids, n, (uint64_t)at ^ seed << 32);
        return;
    }
    const int f = (int)(seed % (uint64_t)text.n);
    const size_t off = (size_t)(seed / (uint64_t)text.n) * 1009;
    for (int i = 0; i < n; i++) ids[i] = text.ids[f][(off + (size_t)at + (size_t)i) % text.len[f]];
}

/* c reset and prefilled with pos tokens of sequence `seed` */
static int prefill_to(prof_t *p, nn_ctx_bufs_t *c, int64_t pos, int chunk, uint64_t seed) {
    nn_ctx_bufs_reset(c);
    int32_t ids[NN_CHUNK_MAX];
    for (int64_t at = 0; at < pos; at += chunk) {
        const int T = pos - at < chunk ? (int)(pos - at) : chunk;
        seq_ids(ids, T, at, seed);
        step_t s;
        if (prefill_chunk(p, c, ids, T, 0, 0, &s)) return -1;
    }
    return 0;
}

/* R tokens at the current position through the batched prefill path with every row's logits: the chunk
 * and the unembedding of its rows in one command buffer */
static int prefill_rows(prof_t *p, const int32_t *ids, int R, id<MTLBuffer> head, int profiled, step_t *s) {
    memset(s, 0, sizeof *s);
    id<MTLCommandBuffer> cb = [p->g->queue commandBufferWithUnretainedReferences];
    arm(profiled);
    const double t0 = now_ms();
    nn_pf_encode(cb, &p->pipes, p->w, &p->c, p->scratch, ids, R, NN_PF_ROWS);
    nn_pf_encode_rows(cb, &p->pipes, p->w, p->scratch, R, 0, R, head);
    s->cpu_ms = now_ms() - t0;
    return finish(p, cb, profiled, s);
}

/* the contexts of a multi-row step, with their states before it */
typedef struct {
    nn_ctx_bufs_t *c[NN_ROWS_MAX];
    int64_t pos[NN_ROWS_MAX];
    void *snap[NN_ROWS_MAX];
} rows_t;

static void rows_save(rows_t *r, int R) {
    for (int i = 0; i < R; i++) {
        if (i && r->c[i] == r->c[i - 1]) continue;
        r->pos[i] = r->c[i]->pos;
        memcpy(r->snap[i], r->c[i]->conv.contents, r->c[i]->conv_bytes);
    }
}

static void rows_restore(rows_t *r, int R) {
    for (int i = 0; i < R; i++) {
        if (i && r->c[i] == r->c[i - 1]) continue;
        r->c[i]->pos = r->pos[i];
        memcpy(r->c[i]->conv.contents, r->snap[i], r->c[i]->conv_bytes);
    }
}

static int
rows_step(prof_t *p, const nn_rows_pipes_t *rp, rows_t *r, const int32_t *ids, int R, int profiled, step_t *s) {
    memset(s, 0, sizeof *s);
    id<MTLCommandBuffer> cb = [p->g->queue commandBufferWithUnretainedReferences];
    arm(profiled);
    const double t0 = now_ms();
    nn_rows_encode(cb, &p->pipes, rp, p->w, r->c, ids, R, 0, p->rows_scratch, nil, -1, 0);
    s->cpu_ms = now_ms() - t0;
    const int rc = finish(p, cb, profiled, s);
    s->wall_ms = now_ms() - t0;
    return rc;
}

/* mean over visits of the distinct experts the step's rows select: each row's decode step, traced and
 * undone (the step routes every row as decode does) */
static double rows_experts(prof_t *p, rows_t *r, const int32_t *ids, int R) {
    const int k = (int)p->w->dm.k;
    int32_t sel[NN_ROWS_MAX][NN_VISITS][NN_MOE_MAX_K];
    rows_save(r, R);
    for (int i = 0; i < R; i++) {
        nn_ctx_bufs_t *c = r->c[i];
        step_t s;
        if (nn_ctx_bufs_trace(c, p->g, &p->w->dm, 1) != NN_OK) return -1;
        id<MTLCommandBuffer> cb = [p->g->queue commandBufferWithUnretainedReferences];
        nn_graph_encode(cb, &p->pipes, p->w, c, ids[i], 0);
        if (finish(p, cb, 0, &s)) return -1;
        const nn_route *rt = c->trace_route.contents;
        for (int v = 0; v < NN_VISITS; v++) memcpy(sel[i][v], rt[v].ids, (size_t)k * 4);
        nn_ctx_bufs_trace(c, p->g, &p->w->dm, 0);
        c->trace_h = c->trace_route = c->trace_ph = c->trace_pr = nil;
    }
    rows_restore(r, R);
    double sum = 0;
    for (int v = 0; v < NN_VISITS; v++) {
        unsigned char seen[NN_ROUTER_MAX_E] = {0};
        for (int i = 0; i < R; i++)
            for (int j = 0; j < k; j++) {
                sum += !seen[sel[i][v][j]];
                seen[sel[i][v][j]] = 1;
            }
    }
    return sum / NN_VISITS;
}

/* mean over visits of the distinct experts that positions at .. at + R - 1 of the prefill trace select */
static double distinct_experts(const prof_t *p, int64_t at, int R) {
    const int k = (int)p->w->dm.k;
    const int32_t *ids = p->c.trace_pr.contents;
    double sum = 0;
    for (int v = 0; v < NN_VISITS; v++) {
        unsigned char seen[NN_ROUTER_MAX_E] = {0};
        for (int r = 0; r < R; r++)
            for (int j = 0; j < k; j++) {
                const int32_t e = ids[((size_t)v * (size_t)p->c.ctx + (size_t)(at + r)) * (size_t)k + (size_t)j];
                sum += !seen[e];
                seen[e] = 1;
            }
    }
    return sum / NN_VISITS;
}

typedef struct {
    double ms[NN_PG_COUNT], sum, gpu_split, gpu, cpu, wall;
} table_t;

/* medians over n runs of each group's ms, of their sum, and of the two GPU spans */
static void reduce(const step_t *plain, const step_t *split, int n, table_t *t) {
    double v[MAX_RUNS];
    for (int g = 0; g < NN_PG_COUNT; g++) {
        for (int i = 0; i < n; i++) v[i] = split[i].grp_ms[g];
        t->ms[g] = median(v, n);
    }
    for (int i = 0; i < n; i++) {
        v[i] = 0;
        for (int g = 0; g < NN_PG_COUNT; g++) v[i] += split[i].grp_ms[g];
    }
    t->sum = median(v, n);
    for (int i = 0; i < n; i++) v[i] = split[i].gpu_ms;
    t->gpu_split = median(v, n);
    for (int i = 0; i < n; i++) v[i] = plain[i].gpu_ms;
    t->gpu = median(v, n);
    for (int i = 0; i < n; i++) v[i] = plain[i].cpu_ms;
    t->cpu = median(v, n);
    for (int i = 0; i < n; i++) v[i] = plain[i].wall_ms;
    t->wall = median(v, n);
}

static void print_table(const table_t *t, const double *b, const double *f, double bw, int decode) {
    double tb = 0;
    if (decode) {
        printf("| group | ms/token | %% | MB read | GB/s | floor ms @ %.0f GB/s | floor / ms |\n", bw);
        printf("|---|---:|---:|---:|---:|---:|---:|\n");
    } else {
        printf("| group | ms/chunk | %% | MB read | GB/s | TFLOP/s |\n");
        printf("|---|---:|---:|---:|---:|---:|\n");
    }
    for (int g = 0; g < NN_PG_COUNT; g++) {
        if (t->ms[g] <= 0 && b[g] <= 0) continue;
        tb += b[g];
        const double gbs = t->ms[g] > 0 ? b[g] / (t->ms[g] * 1e6) : 0, floor = b[g] / (bw * 1e6);
        if (decode)
            printf("| %s | %.3f | %.1f | %.1f | %.0f | %.3f | %.0f%% |\n", group_name[g], t->ms[g],
                   100 * t->ms[g] / t->sum, b[g] / 1e6, gbs, floor, t->ms[g] > 0 ? 100 * floor / t->ms[g] : 0);
        else if (f[g] > 0 && t->ms[g] > 0)
            printf("| %s | %.3f | %.1f | %.1f | %.0f | %.2f |\n", group_name[g], t->ms[g], 100 * t->ms[g] / t->sum,
                   b[g] / 1e6, gbs, f[g] / (t->ms[g] * 1e9));
        else
            printf("| %s | %.3f | %.1f | %.1f | %.0f | |\n", group_name[g], t->ms[g], 100 * t->ms[g] / t->sum,
                   b[g] / 1e6, gbs);
    }
    if (decode)
        printf("| **sum of groups** | **%.3f** | 100 | %.1f | %.0f | %.3f | %.0f%% |\n", t->sum, tb / 1e6,
               tb / (t->sum * 1e6), tb / (bw * 1e6), 100 * tb / (bw * 1e6) / t->sum);
    else printf("| **sum of groups** | **%.3f** | 100 | %.1f | %.0f | |\n", t->sum, tb / 1e6, tb / (t->sum * 1e6));
    printf("\nGPU ms: %.3f as shipped, %.3f split into group encoders (sum of groups %.3f; the rest is encoder "
           "switches and blits). CPU encode ms: %.3f.\n\n",
           t->gpu, t->gpu_split, t->sum, t->cpu);
}

static void print_census(nn_gpu_t *g, const table_t *t) {
    int total = 0;
    for (int c = 0; c < NN_PG_COUNT; c++) total += P.gn[c];
    printf("Dispatches per token: %d.\n\n| group | dispatches | ms/token | us per dispatch |\n|---|---:|---:|---:|\n",
           total);
    for (int c = 0; c < NN_PG_COUNT; c++)
        if (P.gn[c]) printf("| %s | %d | %.3f | %.1f |\n", group_name[c], P.gn[c], t->ms[c], 1e3 * t->ms[c] / P.gn[c]);
    printf("\n| kernel (function constants) | group | dispatches |\n|---|---|---:|\n");
    for (int c = 0; c < NN_PG_COUNT; c++)
        for (int i = 0; i < P.nk; i++)
            if (P.kgrp[i] == c)
                printf("| `%s` | %s | %d |\n", pipe_name(g, P.kps[i]).UTF8String, group_name[c], P.kn[i]);
    printf("\n");
}

static void sysctl_str(const char *name, char *out, size_t n) {
    size_t len = n;
    if (sysctlbyname(name, out, &len, NULL, 0) != 0) snprintf(out, n, "unknown");
}

static void power_source(char *out, size_t n) {
    snprintf(out, n, "unknown");
    FILE *f = popen("pmset -g batt 2>/dev/null", "r");
    if (!f) return;
    char line[256];
    if (fgets(line, sizeof line, f)) {
        char *a = strchr(line, '\''), *b = a ? strchr(a + 1, '\'') : NULL;
        if (b) snprintf(out, n, "%.*s", (int)(b - a - 1), a + 1);
    }
    pclose(f);
}

static void usage(void) {
    fprintf(
        stderr,
        "usage: profile <model.nnq> [--pos P[,P...] (64,2000)] [--tokens N (32)] [--warmup N (8)]\n"
        "               [--chunk T (512)] [--reps R (8)] [--bw GB/s (242)] [--rows R[,R...]] [--text F[,F...]]\n"
        "               [--pf-pos P[,P...] (0)] [--rows-consecutive]\n"
        "Per kernel group GPU time of decode steps from each position P (medians over N tokens) and of one\n"
        "T-token prefill chunk at each --pf-pos position (medians over R runs); with --rows, R tokens at the first P\n"
        "through the prefill path with every row's logits, and as multi-row steps of one and of R sequences. With\n"
        "--text, sequences are the files' tokens (sequence i: file i mod n from its own offset).\n"
        "--rows-consecutive measures only the one-sequence steps (no R independent contexts at P), which fit\n"
        "the GPU's working set at long positions.\n");
}

static int parse_int(const char *s, int lo, int hi, int *out) {
    char *end;
    const long v = strtol(s, &end, 10);
    if (*s == 0 || *end || v < lo || v > hi) return -1;
    *out = (int)v;
    return 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *path = NULL;
        int pos[MAX_POS] = {64, 2000}, npos = 2, ntok = 32, warm = 8, chunk = 512, reps = 8, bad = 0;
        int rows[MAX_POS], nrows = 0, rows_consec = 0, pfpos[MAX_POS] = {0}, npf = 1;
        double bw = 242;
        for (int i = 1; i < argc && !bad; i++) {
            const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
            if (!strcmp(a, "--pos") && v) {
                npos = 0;
                char buf[256];
                snprintf(buf, sizeof buf, "%s", argv[++i]);
                for (char *s = strtok(buf, ","); s && !bad; s = strtok(NULL, ","))
                    bad = npos == MAX_POS || parse_int(s, 0, 30000, &pos[npos++]);
            } else if (!strcmp(a, "--pf-pos") && v) {
                npf = 0;
                char buf[256];
                snprintf(buf, sizeof buf, "%s", argv[++i]);
                for (char *s = strtok(buf, ","); s && !bad; s = strtok(NULL, ","))
                    bad = npf == MAX_POS || parse_int(s, 0, 30000, &pfpos[npf++]);
            } else if (!strcmp(a, "--rows-consecutive")) {
                rows_consec = 1;
            } else if (!strcmp(a, "--rows") && v) {
                char buf[256];
                snprintf(buf, sizeof buf, "%s", argv[++i]);
                for (char *s = strtok(buf, ","); s && !bad; s = strtok(NULL, ","))
                    bad = nrows == MAX_POS || parse_int(s, 1, NN_ROWS_MAX, &rows[nrows++]);
            } else if (!strcmp(a, "--text") && v) {
                char buf[1024];
                snprintf(buf, sizeof buf, "%s", argv[++i]);
                for (char *s = strtok(buf, ","); s && !bad; s = strtok(NULL, ","))
                    bad = text.n == MAX_TEXT || !(text.ids[text.n++] = (int32_t *)strdup(s));
            } else if (!strcmp(a, "--tokens") && v) bad = parse_int(argv[++i], 1, MAX_RUNS, &ntok);
            else if (!strcmp(a, "--warmup") && v) bad = parse_int(argv[++i], 0, 1000, &warm);
            else if (!strcmp(a, "--chunk") && v) bad = parse_int(argv[++i], 2, NN_CHUNK_MAX, &chunk);
            else if (!strcmp(a, "--reps") && v) bad = parse_int(argv[++i], 1, MAX_RUNS, &reps);
            else if (!strcmp(a, "--bw") && v) bad = (bw = atof(argv[++i])) <= 0;
            else if (a[0] != '-' && !path) path = a;
            else bad = 1;
        }
        if (bad || !path) {
            usage();
            return 2;
        }

        char err[512] = {0};
        prof_t p = {0};
        int64_t ctx = chunk;
        for (int i = 0; i < npos; i++)
            if (pos[i] + warm + 2 * ntok + 1 > ctx) ctx = pos[i] + warm + 2 * ntok + 1;
        for (int i = 0; i < npf; i++)
            if (pfpos[i] + chunk > ctx) ctx = pfpos[i] + chunk;
        if (nn_exp_load(&p.exp, err, sizeof err) || nn_gpu_init(&p.g, err, sizeof err) ||
            nn_weights_open(&p.w, p.g, path, 0, err, sizeof err) || ((p.w->dm.kv_esize = p.exp.kv_fp8 ? 1 : 2), 0) ||
            nn_pipes_init(&p.pipes, p.g, &p.w->dm, &p.exp, err, sizeof err) ||
            nn_ctx_bufs_init(&p.c, p.g, &p.w->dm, ctx, err, sizeof err)) {
            fprintf(stderr, "profile: %s\n", err[0] ? err : "GPU init failed");
            return 1;
        }
        p.scratch = nn_gpu_alloc(p.g, nn_pf_layout(&p.w->dm, chunk).total, 1);
        id<MTLDevice> dev = p.g->dev;
        if (![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            fprintf(stderr, "profile: this GPU cannot timestamp encoder boundaries\n");
            return 1;
        }
        MTLCounterSampleBufferDescriptor *sd = [MTLCounterSampleBufferDescriptor new];
        for (id<MTLCounterSet> s in dev.counterSets)
            if ([s.name isEqualToString:MTLCommonCounterSetTimestamp]) sd.counterSet = s;
        sd.storageMode = MTLStorageModeShared;
        sd.sampleCount = 2 * MAX_ENC;
        NSError *ne = nil;
        P.sb = sd.counterSet ? [dev newCounterSampleBufferWithDescriptor:sd error:&ne] : nil;
        if (!P.sb || !p.scratch) {
            fprintf(stderr, "profile: %s\n",
                    !p.scratch ? "prefill scratch allocation failed"
                    : ne       ? ne.localizedDescription.UTF8String
                               : "no timestamp counter set");
            return 1;
        }
        p.tick = ns_per_tick(dev);
        for (int i = 0; i < text.n; i++) {
            const char *path_i = (const char *)text.ids[i];
            FILE *tf = fopen(path_i, "rb");
            char *buf = NULL;
            long tl = 0;
            if (tf && !fseek(tf, 0, SEEK_END) && (tl = ftell(tf)) > 0 && !fseek(tf, 0, SEEK_SET) &&
                (buf = malloc((size_t)tl)) && fread(buf, 1, (size_t)tl, tf) == (size_t)tl) {
                nn_tok_t *tk =
                    nn_tok_open(p.w->f->map + p.w->f->tok_offset, (size_t)p.w->f->tok_nbytes, err, sizeof err);
                size_t n = 0;
                if (!tk || nn_tok_encode(tk, buf, (size_t)tl, &text.ids[i], &n, err, sizeof err) != NN_OK) tl = 0;
                text.len[i] = n;
                nn_tok_close(tk);
            }
            if (tf) fclose(tf);
            free(buf);
            if (tl <= 0 || text.len[i] < 4096) {
                fprintf(stderr, "profile: %s: cannot read or tokenize, or under 4096 tokens %s\n", path_i, err);
                return 1;
            }
            free((void *)path_i);
        }

        char chip[128], os[64], power[64], date[32];
        sysctl_str("machdep.cpu.brand_string", chip, sizeof chip);
        sysctl_str("kern.osproductversion", os, sizeof os);
        power_source(power, sizeof power);
        const time_t now = time(NULL);
        strftime(date, sizeof date, "%Y-%m-%d %H:%M", localtime(&now));
        printf("%s | %s | macOS %s | %s | %s | GPU tick %.4f ns | floor bandwidth %.0f GB/s\n", date, chip, os, power,
               path, p.tick, bw);
        printf("experimental knobs: %s\n\n", p.exp.desc[0] ? p.exp.desc : "none");

        const int prunes = nn_exp_prunes(&p.exp);
        static step_t plain[MAX_RUNS], split[MAX_RUNS];
        double b[NN_PG_COUNT], f[NN_PG_COUNT], bsum[NN_PG_COUNT], fsum[NN_PG_COUNT];
        table_t t;
        double dec_ms = 0;
        for (int k = 0; k < npos; k++) {
            if (prefill_to(&p, &p.c, pos[k], chunk, 0)) return 1;
            int32_t first;
            synth_ids(&first, 1, 7);
            memset(bsum, 0, sizeof bsum);
            double kept = (double)p.w->dm.k;
            for (int i = 0; i < warm + 2 * ntok; i++) {
                const int m = i - warm;
                step_t s;
                const int64_t at = p.c.pos;
                P.census = m == 1;
                if (m == 1) P.nk = 0, memset(P.gn, 0, sizeof P.gn);
                const int traced = prunes && m == -1;
                if (traced && nn_ctx_bufs_trace(&p.c, p.g, &p.w->dm, 1) != NN_OK) return 1;
                if (decode_step(&p, i ? -1 : first, m >= 0 && (m & 1), &s)) return 1;
                P.census = 0;
                if (traced) {
                    const nn_route *rt = p.c.trace_route.contents;
                    int n = 0;
                    for (int v = 0; v < NN_VISITS; v++)
                        for (int j = 0; j < p.w->dm.k; j++) n += rt[v].ids[j] >= 0;
                    kept = (double)n / NN_VISITS;
                    nn_ctx_bufs_trace(&p.c, p.g, &p.w->dm, 0);
                    p.c.trace_h = p.c.trace_route = p.c.trace_ph = p.c.trace_pr = nil;
                }
                if (m < 0) continue;
                if (m & 1) split[m / 2] = s;
                else plain[m / 2] = s;
                if (m & 1) {
                    const int32_t t1 = (int32_t)at;
                    count(p.w, &t1, 1, 0, kept, 1, b, f);
                    for (int g = 0; g < NN_PG_COUNT; g++) bsum[g] += b[g] / ntok;
                }
            }
            reduce(plain, split, ntok, &t);
            printf("## Decode, positions %d-%d (median of %d tokens, greedy)\n\n", pos[k] + warm,
                   pos[k] + warm + 2 * ntok - 1, ntok);
            print_table(&t, bsum, f, bw, 1);
            if (prunes) printf("Experts read per visit (traced warm-up step): %.2f of %d.\n\n", kept, (int)p.w->dm.k);
            print_census(p.g, &t);
            if (k == 0) dec_ms = t.gpu;
        }

        /* --rows: R tokens of one sequence at pos[0] through the prefill path and as a multi-row step, and R
         * independent sequences at mixed positions from pos[0] as one step */
        int rmax = 0;
        for (int k = 0; k < nrows; k++) rmax = rows[k] > rmax ? rows[k] : rmax;
        id<MTLBuffer> head = nil;
        rows_t con = {0}, ind = {0};
        const int64_t ind_ctx = pos[0] + 257;
        if (nrows) {
            head = nn_gpu_alloc(p.g, (size_t)NN_ROWS_MAX * (size_t)p.w->dm.Vu * 4, 0);
            p.rows_scratch = nn_gpu_alloc(p.g, nn_rows_layout(&p.w->dm, NN_ROWS_MAX, ctx > ind_ctx ? ctx : ind_ctx).total, 0);
            con.snap[0] = malloc(p.c.conv_bytes);
            if (!head || !p.rows_scratch || !con.snap[0]) return 1;
            for (int i = 0; i < NN_ROWS_MAX; i++) con.c[i] = &p.c;
        }
        for (int i = 0; i < (rows_consec ? 0 : rmax); i++) {
            ind.c[i] = calloc(1, sizeof(nn_ctx_bufs_t));
            ind.snap[i] = malloc(p.c.conv_bytes);
            if (!ind.c[i] || !ind.snap[i] || nn_ctx_bufs_init(ind.c[i], p.g, &p.w->dm, ind_ctx, err, sizeof err) ||
                prefill_to(&p, ind.c[i], pos[0] + (i * 61) % 256, chunk, (uint64_t)i + 1)) {
                fprintf(stderr, "profile: independent contexts: %s\n", err);
                return 1;
            }
        }
        double sum_ms[2][NN_ROWS_MAX + 1] = {{0}}, sum_wall[2][NN_ROWS_MAX + 1] = {{0}};
        for (int k = 0; k < nrows; k++) {
            const int R = rows[k];
            if (prefill_to(&p, &p.c, pos[0], chunk, 0)) return 1;
            const int64_t at = p.c.pos;
            int32_t ids[NN_ROWS_MAX], ts[NN_ROWS_MAX];
            seq_ids(ids, R, at, 0);
            rows_save(&con, R);
            step_t s;
            double experts = 0;
            /* the prefill-path rows trace every position's state (VISITS x ctx x D floats), which does not fit
             * past about 12,000 positions; --rows-consecutive leaves them out */
            if (!rows_consec) {
                if (nn_ctx_bufs_trace(&p.c, p.g, &p.w->dm, 1) != NN_OK || prefill_rows(&p, ids, R, head, 0, &s)) return 1;
                experts = distinct_experts(&p, at, R);
                nn_ctx_bufs_trace(&p.c, p.g, &p.w->dm, 0);
                p.c.trace_h = p.c.trace_route = p.c.trace_ph = p.c.trace_pr = nil;
                for (int i = 0; i < 1 + 2 * reps; i++) {
                    rows_restore(&con, R);
                    const int m = i - 1;
                    if (prefill_rows(&p, ids, R, head, m >= 0 && (m & 1), &s)) return 1;
                    if (m < 0) continue;
                    if (m & 1) split[m / 2] = s;
                    else plain[m / 2] = s;
                }
                rows_restore(&con, R);
                reduce(plain, split, reps, &t);
                for (int i = 0; i < R; i++) ts[i] = (int32_t)at + i;
                count(p.w, ts, R, 1, experts, R, bsum, fsum);
                printf("## Prefill path, %d rows at positions %lld-%lld with every row's logits (median of %d runs, %.2f "
                       "distinct experts per visit)\n\n",
                       R, (long long)at, (long long)at + R - 1, reps, experts);
                print_table(&t, bsum, fsum, bw, 1);
                printf("%d rows: %.3f ms against %d decode steps %.3f ms (%.2fx), %.1f tok/s.\n\n", R, t.gpu, R, R * dec_ms,
                       t.gpu / (R * dec_ms), R / (t.gpu / 1e3));
            }
            if (R < 2) continue;

            nn_rows_pipes_t rp;
            if (nn_rows_pipes_init(&rp, p.g, p.w, R, err, sizeof err) != NN_OK) {
                fprintf(stderr, "profile: %s\n", err);
                return 1;
            }
            for (int c = 0; c < (rows_consec ? 1 : 2); c++) {
                rows_t *r = c ? &ind : &con;
                for (int i = 0; i < R; i++) ts[i] = c ? (int32_t)r->c[i]->pos : (int32_t)at + i;
                for (int i = 0; c && i < R; i++) seq_ids(&ids[i], 1, ts[i], (uint64_t)i + 1);
                rows_save(r, R);
                if ((experts = rows_experts(&p, r, ids, R)) < 0) return 1;
                for (int i = 0; i < warm + 2 * reps; i++) {
                    rows_restore(r, R);
                    const int m = i - warm;
                    if (rows_step(&p, &rp, r, ids, R, m >= 0 && (m & 1), &s)) return 1;
                    if (m < 0) continue;
                    if (m & 1) split[m / 2] = s;
                    else plain[m / 2] = s;
                }
                rows_restore(r, R);
                reduce(plain, split, reps, &t);
                count(p.w, ts, R, 0, experts, R, bsum, fsum);
                if (c)
                    printf("## Multi-row step, %d independent sequences at positions %d-%d (median of %d runs, %.2f "
                           "distinct experts per visit)\n\n",
                           R, ts[0], ts[R - 1], reps, experts);
                else
                    printf("## Multi-row step, %d consecutive tokens at positions %d-%d (median of %d runs, %.2f "
                           "distinct experts per visit)\n\n",
                           R, ts[0], ts[R - 1], reps, experts);
                print_table(&t, bsum, fsum, bw, 1);
                printf("%d rows: %.3f ms GPU, %.3f ms wall (encode, commit, wait), against %d decode steps %.3f ms "
                       "(%.2fx); %.1f tok/s.\n\n",
                       R, t.gpu, t.wall, R, R * dec_ms, t.gpu / (R * dec_ms), R / (t.gpu / 1e3));
                sum_ms[c][R] = t.gpu;
                sum_wall[c][R] = t.wall;
            }
            rp = (nn_rows_pipes_t){0};
        }
        if (nrows) {
            printf("## Multi-row step summary (GPU ms as shipped; decode %.3f ms at R = 1)\n\n", dec_ms);
            printf("| R | consecutive ms | tok/s | wall ms | independent ms | tok/s | wall ms |\n");
            printf("|---:|---:|---:|---:|---:|---:|---:|\n");
            printf("| 1 | %.3f | %.1f | | %.3f | %.1f | |\n", dec_ms, 1e3 / dec_ms, dec_ms, 1e3 / dec_ms);
            for (int k = 0; k < nrows; k++) {
                const int R = rows[k];
                if (R < 2) continue;
                printf("| %d | %.3f | %.1f | %.3f | %.3f | %.1f | %.3f |\n", R, sum_ms[0][R], R / (sum_ms[0][R] / 1e3),
                       sum_wall[0][R], sum_ms[1][R], R / (sum_ms[1][R] / 1e3), sum_wall[1][R]);
            }
            printf("\n");
        }
        for (int i = 0; i < (rows_consec ? 0 : rmax); i++) {
            nn_ctx_bufs_free(ind.c[i]);
            free(ind.c[i]);
            free(ind.snap[i]);
        }
        free(con.snap[0]);
        head = nil;
        p.rows_scratch = nil;

        int32_t ids[NN_CHUNK_MAX], tchunk[NN_CHUNK_MAX];
        rows_t one = {.c = {&p.c}, .snap = {malloc(p.c.conv_bytes)}};
        if (!one.snap[0]) return 1;
        for (int k = 0; k < npf; k++) {
            if (prefill_to(&p, &p.c, pfpos[k], chunk, 0)) return 1;
            seq_ids(ids, chunk, pfpos[k], 0);
            rows_save(&one, 1);
            for (int i = 0; i < 1 + 2 * reps; i++) {
                rows_restore(&one, 1);
                step_t s;
                const int m = i - 1;
                if (prefill_chunk(&p, &p.c, ids, chunk, NN_PF_LOGITS, m >= 0 && (m & 1), &s)) return 1;
                if (m < 0) continue;
                if (m & 1) split[m / 2] = s;
                else plain[m / 2] = s;
            }
            rows_restore(&one, 1);
            reduce(plain, split, reps, &t);
            for (int i = 0; i < chunk; i++) tchunk[i] = pfpos[k] + i;
            count(p.w, tchunk, chunk, 1, (double)p.w->dm.E, 1, bsum, fsum);
            printf("## Prefill, one %d-token chunk at position %d with the last row's logits (median of %d runs)\n\n",
                   chunk, pfpos[k], reps);
            print_table(&t, bsum, fsum, bw, 0);
            printf("Prefill: %.1f tok/s on the shipped GPU time of one chunk.\n\n", chunk / (t.gpu / 1e3));
        }
        free(one.snap[0]);

        P.sb = nil;
        p.scratch = nil;
        nn_ctx_bufs_free(&p.c);
        nn_pipes_free(&p.pipes);
        nn_weights_free(p.w, p.g);
        nn_gpu_free(p.g);
    }
    return 0;
}
