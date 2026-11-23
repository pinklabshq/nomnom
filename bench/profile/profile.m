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
#include "model/weights.h"
#include "nomnom/nomnom.h"

#define MAX_ENC 2048
#define MAX_POS 8
#define MAX_RUNS 256

static const char *const group_name[NN_PG_COUNT] = {
    "embed + norm",        "attn_res (+norm)",  "message gates", "q/k/v projections", "attention",
    "attention (split-K)", "wo + conv",         "router",        "moe_group",         "moe w13 + act",
    "moe w2 + acc",        "unembed + softcap", "argmax",
};

static struct {
    int on, n, overflow, cur;
    id<MTLCounterSampleBuffer> sb;
    const void *enc;
    unsigned char grp[MAX_ENC];
} P;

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
    double gpu_ms, cpu_ms, grp_ms[NN_PG_COUNT];
} step_t;

typedef struct {
    nn_gpu_t *g;
    nn_weights_t *w;
    nn_pipes_t pipes;
    nn_ctx_bufs_t c;
    id<MTLBuffer> scratch;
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

static int prefill_chunk(prof_t *p, const int32_t *ids, int T, int flags, int profiled, step_t *s) {
    memset(s, 0, sizeof *s);
    id<MTLCommandBuffer> cb = [p->g->queue commandBufferWithUnretainedReferences];
    arm(profiled);
    const double t0 = now_ms();
    nn_pf_encode(cb, &p->pipes, p->w, &p->c, p->scratch, ids, T, flags);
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

/* Unique bytes (b) and FLOPs (f) per group for tokens t0 .. t0 + T - 1 run together: one decode step when
 * T = 1, a prefill chunk otherwise. A chunk reads each weight once and, at 8 of 128 experts per token,
 * every expert. AttnRes sources are f32 D-vectors per token. Follows nn_graph_encode / nn_pf_encode. */
static void count(const nn_weights_t *w, int32_t t0, int T, double b[NN_PG_COUNT], double f[NN_PG_COUNT]) {
    const nn_dims_t *m = &w->dm;
    const double row = (double)m->D * 4 * T, k = (double)m->k, D = (double)m->D, I = (double)m->I;
    const double experts = T == 1 ? k : (double)m->E;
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
        double keys = 0, kv_keys = 0;
        for (int32_t t = t0; t < t0 + T; t++) keys += t - nn_attn_first_key(t, window) + 1;
        kv_keys = T == 1 ? keys : (double)(t0 - nn_attn_first_key(t0, window)); /* cached rows a chunk reads */
        const int split = T == 1 && keys > NN_AF_MAX_KEYS;
        const int ag = split ? NN_PG_ATTN_SPLIT : NN_PG_ATTN;
        b[ag] += kv_keys * (double)(m->G * m->d) * 2 * 2 + wt_bytes(&L->q_scale) + wt_bytes(&L->rel_scale) +
                 wt_bytes(&L->rel_proj) + wt_bytes(&L->k_conv) + wt_bytes(&L->v_conv);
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
    f[NN_PG_UNEMBED] += 2.0 * wt_params(&w->unembed);
    if (T == 1) b[NN_PG_ARGMAX] += (double)m->Vu * 4;
}

/* ids from the ordinary-text range, as nomnom bench uses */
static void synth_ids(int32_t *ids, int n, uint64_t seed) {
    uint64_t x = 0x243F6A8885A308D3ull ^ seed;
    for (int i = 0; i < n; i++) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        ids[i] = (int32_t)(1000 + (x >> 33) % 50000);
    }
}

static int prefill_to(prof_t *p, int64_t pos, int chunk) {
    nn_ctx_bufs_reset(&p->c);
    int32_t ids[NN_CHUNK_MAX];
    for (int64_t at = 0; at < pos; at += chunk) {
        const int T = pos - at < chunk ? (int)(pos - at) : chunk;
        synth_ids(ids, T, (uint64_t)at);
        step_t s;
        if (prefill_chunk(p, ids, T, 0, 0, &s)) return -1;
    }
    return 0;
}

typedef struct {
    double ms[NN_PG_COUNT], sum, gpu_split, gpu, cpu;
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
    fprintf(stderr, "usage: profile <model.nnq> [--pos P[,P...] (64,2000)] [--tokens N (32)] [--warmup N (8)]\n"
                    "               [--chunk T (512)] [--reps R (8)] [--bw GB/s (242)]\n"
                    "Per kernel group GPU time of decode steps from each position P (medians over N tokens) and of "
                    "one T-token prefill chunk at position 0 (medians over R runs).\n");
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
        double bw = 242;
        for (int i = 1; i < argc && !bad; i++) {
            const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
            if (!strcmp(a, "--pos") && v) {
                npos = 0;
                char buf[256];
                snprintf(buf, sizeof buf, "%s", argv[++i]);
                for (char *s = strtok(buf, ","); s && !bad; s = strtok(NULL, ","))
                    bad = npos == MAX_POS || parse_int(s, 0, 30000, &pos[npos++]);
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
        if (nn_gpu_init(&p.g, err, sizeof err) || nn_weights_open(&p.w, p.g, path, 0, err, sizeof err) ||
            nn_pipes_init(&p.pipes, p.g, &p.w->dm, err, sizeof err) ||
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

        char chip[128], os[64], power[64], date[32];
        sysctl_str("machdep.cpu.brand_string", chip, sizeof chip);
        sysctl_str("kern.osproductversion", os, sizeof os);
        power_source(power, sizeof power);
        const time_t now = time(NULL);
        strftime(date, sizeof date, "%Y-%m-%d %H:%M", localtime(&now));
        printf("%s | %s | macOS %s | %s | %s | GPU tick %.4f ns | floor bandwidth %.0f GB/s\n\n", date, chip, os, power,
               path, p.tick, bw);

        static step_t plain[MAX_RUNS], split[MAX_RUNS];
        double b[NN_PG_COUNT], f[NN_PG_COUNT], bsum[NN_PG_COUNT], fsum[NN_PG_COUNT];
        table_t t;
        for (int k = 0; k < npos; k++) {
            if (prefill_to(&p, pos[k], chunk)) return 1;
            int32_t first;
            synth_ids(&first, 1, 7);
            memset(bsum, 0, sizeof bsum);
            for (int i = 0; i < warm + 2 * ntok; i++) {
                const int m = i - warm;
                step_t s;
                const int64_t at = p.c.pos;
                if (decode_step(&p, i ? -1 : first, m >= 0 && (m & 1), &s)) return 1;
                if (m < 0) continue;
                if (m & 1) split[m / 2] = s;
                else plain[m / 2] = s;
                if (m & 1) {
                    count(p.w, (int32_t)at, 1, b, f);
                    for (int g = 0; g < NN_PG_COUNT; g++) bsum[g] += b[g] / ntok;
                }
            }
            reduce(plain, split, ntok, &t);
            printf("## Decode, positions %d-%d (median of %d tokens, greedy)\n\n", pos[k] + warm,
                   pos[k] + warm + 2 * ntok - 1, ntok);
            print_table(&t, bsum, f, bw, 1);
        }

        int32_t ids[NN_CHUNK_MAX];
        synth_ids(ids, chunk, 0);
        for (int i = 0; i < 1 + 2 * reps; i++) {
            nn_ctx_bufs_reset(&p.c);
            step_t s;
            const int m = i - 1;
            if (prefill_chunk(&p, ids, chunk, NN_PF_LOGITS, m >= 0 && (m & 1), &s)) return 1;
            if (m < 0) continue;
            if (m & 1) split[m / 2] = s;
            else plain[m / 2] = s;
        }
        reduce(plain, split, reps, &t);
        count(p.w, 0, chunk, bsum, fsum);
        printf("## Prefill, one %d-token chunk at position 0 with the last row's logits (median of %d runs)\n\n", chunk,
               reps);
        print_table(&t, bsum, fsum, bw, 0);
        printf("Prefill: %.1f tok/s on the shipped GPU time of one chunk.\n", chunk / (t.gpu / 1e3));

        P.sb = nil;
        p.scratch = nil;
        nn_ctx_bufs_free(&p.c);
        nn_pipes_free(&p.pipes);
        nn_weights_free(p.w, p.g);
        nn_gpu_free(p.g);
    }
    return 0;
}
