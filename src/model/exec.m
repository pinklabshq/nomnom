#include "model/exec.h"

#import <IOKit/IOKitLib.h>
#include <mach/mach.h>

#include <errno.h>
#include <stdarg.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "gpu/device.h"
#include "model/ctx.h"
#include "model/graph.h"
#include "model/prefill.h"
#include "model/rows.h"
#include "model/weights.h"
#include "model/xcache.h"
#include "model/xhop.h"

struct nn_exec_model {
    nn_gpu_t *gpu;
    nn_weights_t *w;
    nn_xcache_t *xc;
    nn_xhop_t *xhop;
    uint64_t xcache_bytes;
    int xmode;
    int chunk_max;
    nn_pipes_t pipes;
    nn_exec_info_t info;
    int64_t ctx;
    int live;                              /* contexts not yet freed */
    nn_rows_pipes_t rows[NN_ROWS_MAX + 1]; /* built on a step's first use of R rows */
    id<MTLBuffer> rows_buf;                /* multi-row step scratch for NN_ROWS_MAX rows */
    int rows_n;                            /* rows in the latest successful multi-row step */
    id<MTLBuffer> rb;                      /* rollback capture of the latest consecutive step */
    uint64_t rb_seq;
    id<MTLBuffer> pf;   /* prefill scratch for chunks of pf_T tokens, sized for a request of pf_req */
    id<MTLBuffer> head; /* logits of NN_PF_HEAD_ROWS prompt rows */
    int pf_req, pf_T;
};

struct nn_exec_ctx {
    nn_exec_model_t *m;
    nn_ctx_bufs_t b;
    int failed;
    int lslot;                   /* logits slot of the last token run */
    id<MTLCommandBuffer> fly[2]; /* greedy steps in flight, oldest first */
    int nfly, undoable;          /* undoable: the newest step in flight has its conv states in snap */
    id<MTLBuffer> snap;
    int rb_valid, rb_R, rb_row0, rb_k, rb_lslot, rb_slot;
    int64_t rb_pos;
    uint64_t rb_seq;
    int32_t *hist; /* the token at each position; -1 until a pipelined greedy pick is known */
    size_t n_hist;
};

/* bytes the weights and n contexts hold on the GPU, with the rollback capture reserved before its
 * first use and the multi-row scratch once there are two contexts */
static uint64_t resident_bytes(const nn_exec_model_t *m, int n) {
    const nn_dims_t *dm = &m->w->dm;
    const uint64_t rb = nn_rollback_layout(dm, nn_rows_unsupported(m->w) ? 1 : NN_RB_MAX).total;
    const uint64_t stage = m->xmode && m->w->embed_src.row ? nn_xhop_embed_stage_bytes(dm, m->chunk_max) : 0;
    return (uint64_t)m->w->bytes + m->xcache_bytes + stage + (uint64_t)n * nn_ctx_bytes(dm, m->ctx) + rb +
           (n > 1 ? nn_rows_layout(dm, NN_ROWS_MAX, m->ctx).total : 0);
}

/* Weights, one context and a full prefill chunk's scratch must fit the GPU working set before anything
 * is mapped. The fix names a wired limit that leaves the system NN_OS_RESERVE_MB. */
static int fits(const nn_exec_model_t *m, char *err, size_t errlen) {
    const uint64_t need = resident_bytes(m, 1) + nn_pf_layout(&m->w->dm, m->chunk_max).total;
    const uint64_t have = m->gpu->dev.recommendedMaxWorkingSetSize;
    if (need <= have) return NN_OK;
    const uint64_t mib = 1ull << 20;
    const uint64_t ram_mb = (uint64_t)NSProcessInfo.processInfo.physicalMemory / mib;
    const uint64_t want_mb = (need / mib + NN_WS_HEADROOM_MB + 511) / 512 * 512;
    if (want_mb + NN_OS_RESERVE_MB > ram_mb)
        snprintf(err, errlen,
                 "the model (%.2f GB) plus a context of %lld positions need %.2f GB of GPU memory, more than this "
                 "%llu GB Mac can give the GPU; use a shorter context",
                 (double)m->w->bytes / 1e9, (long long)m->ctx, (double)need / 1e9, (unsigned long long)(ram_mb / 1024));
    else
        snprintf(
            err, errlen,
            "the model (%.2f GB) plus a context of %lld positions need %.2f GB of GPU memory, but macOS lets the "
            "GPU use %.2f GB. Raise the limit until the next reboot with:\n  sudo sysctl iogpu.wired_limit_mb=%llu",
            (double)m->w->bytes / 1e9, (long long)m->ctx, (double)need / 1e9, (double)have / 1e9,
            (unsigned long long)want_mb);
    return NN_E_UNSUPPORTED;
}

/* GPU memory in use by every process, from the accelerators' PerformanceStatistics; 0 when IOKit
 * does not say. It counts against the same wired limit as this model's buffers. */
static uint64_t gpu_in_use(void) {
    io_iterator_t it;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOAccelerator"), &it) != KERN_SUCCESS)
        return 0;
    uint64_t total = 0;
    for (io_object_t s; (s = IOIteratorNext(it)); IOObjectRelease(s)) {
        CFTypeRef ps = IORegistryEntryCreateCFProperty(s, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0);
        if (!ps) continue;
        if (CFGetTypeID(ps) == CFDictionaryGetTypeID()) {
            CFTypeRef n = CFDictionaryGetValue((CFDictionaryRef)ps, CFSTR("In use system memory"));
            int64_t v = 0;
            if (n && CFGetTypeID(n) == CFNumberGetTypeID() &&
                CFNumberGetValue((CFNumberRef)n, kCFNumberSInt64Type, &v) && v > 0)
                total += (uint64_t)v;
        }
        CFRelease(ps);
    }
    IOObjectRelease(it);
    return total;
}

/* RAM wired or occupied by the compressor now, and the anonymous memory apps hold, from the VM
 * statistics; both 0 when they are unavailable */
static void ram_in_use(uint64_t *held, uint64_t *apps) {
    *held = *apps = 0;
    vm_statistics64_data_t vs;
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    const mach_port_t host = mach_host_self();
    const kern_return_t kr = host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vs, &n);
    mach_port_deallocate(mach_task_self(), host);
    if (kr != KERN_SUCCESS) return;
    const uint64_t page = (uint64_t)vm_kernel_page_size;
    *held = ((uint64_t)vs.wire_count + vs.compressor_page_count) * page;
    const uint64_t anon = vs.internal_page_count > vs.purgeable_count ? vs.internal_page_count - vs.purgeable_count : 0;
    *apps = anon * page;
}

int nn_exec_model_plan(const char *path,
                       int64_t ctx,
                       const nn_budget_req_t *req,
                       int precision,
                       nn_budget_t *out,
                       char *err,
                       size_t errlen) {
    nn_weights_t *w = NULL;
    int rc = nn_weights_open(&w, path, 1, 0, precision, err, errlen);
    if (rc != NN_OK) return rc;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
        snprintf(err, errlen, "no Metal device");
        nn_weights_free(w, NULL);
        return NN_E_GPU;
    }
    const uint64_t rb = nn_rollback_layout(&w->dm, nn_rows_unsupported(w) ? 1 : NN_RB_MAX).total;
    /* the cache plan pays the longer chunk's prefill scratch and embedding stage */
    const uint64_t scratch_cached = nn_pf_layout(&w->dm, NN_CHUNK_MAX_CACHED).total + rb;
    /* the IOKit figure is device-wide: leave out what this process already holds, such as another model */
    const uint64_t used = gpu_in_use(), own = (uint64_t)dev.currentAllocatedSize;
    uint64_t held, apps;
    ram_in_use(&held, &apps);
    nn_budget_layer_t xlayers[NN_LAYERS];
    nn_weights_budget_layers(w, xlayers);
    const nn_budget_in_t in = {
        .ws = dev.recommendedMaxWorkingSetSize,
        .ram = (uint64_t)NSProcessInfo.processInfo.physicalMemory,
        .gpu_used = used > own ? used - own : 0,
        .held = held,
        .apps = apps,
        .dense = w->bytes,
        /* compact keeps the embedding quantized and resident, and quantizes the MXFP8 expert layers
         * into dense bytes: neither is paged or streamed any more */
        .embed = w->compact ? 0 : w->embed_bytes,
        .experts = w->expert_bytes,
        .ctx = nn_ctx_bytes(&w->dm, ctx),
        .scratch = nn_pf_layout(&w->dm, NN_CHUNK_MAX).total + rb,
        .scratch_cached = scratch_cached,
        .embed_stage = w->compact ? 0 : nn_xhop_embed_stage_bytes(&w->dm, NN_CHUNK_MAX_CACHED),
        .xlayers = xlayers,
        .n_xlayers = NN_LAYERS,
        .loop_start = NN_LOOP_START,
        .loop_end = NN_LOOP_END,
        .xE = (uint64_t)w->dm.E,
        .compact_saving = w->compact_saving,
    };
    rc = nn_budget_plan(&in, req, out, err, errlen);
    nn_weights_free(w, NULL);
    return rc;
}

static int open_with_weights(
    nn_exec_model_t **out, nn_weights_t *w, int64_t ctx, size_t max_chunk, uint64_t xcache, char *err, size_t errlen) {
    *out = NULL;
    nn_exec_model_t *m = calloc(1, sizeof *m);
    if (!m) {
        nn_weights_free(w, NULL);
        snprintf(err, errlen, "out of memory");
        return NN_E_IO;
    }
    m->ctx = ctx;
    m->xmode = xcache != 0;
    m->xcache_bytes = xcache ? w->xsplit.pool_bytes : 0;
    m->chunk_max = m->xmode && w->xsplit.streamed_bytes ? NN_CHUNK_MAX_CACHED : NN_CHUNK_MAX;
    m->w = w;
    int rc = nn_gpu_init(&m->gpu, err, errlen) == 0 ? NN_OK : NN_E_GPU;
    if (rc == NN_OK) rc = fits(m, err, errlen);
    if (rc == NN_OK) rc = nn_weights_load(m->w, m->gpu, max_chunk, xcache != 0, err, errlen);
    if (rc == NN_OK && xcache) rc = nn_xcache_new(&m->xc, m->w, m->gpu, m->xcache_bytes, err, errlen);
    if (rc == NN_OK && xcache) rc = nn_xhop_new(&m->xhop, m->xc, m->gpu, m->chunk_max, err, errlen);
    if (rc == NN_OK) rc = nn_pipes_init(&m->pipes, m->gpu, &m->w->dm, err, errlen);
    if (rc == NN_OK) {
        const nn_dims_t *dm = &m->w->dm;
        m->info = (nn_exec_info_t){
            .vocab = dm->Vu,
            .n_embed = dm->V,
            .eos = dm->eos,
            .hidden = dm->D,
            .weights_bytes = (int64_t)m->w->bytes,
            .precision = m->w->compact ? NN_PRECISION_COMPACT : NN_PRECISION_OFFICIAL,
            .quant_s = m->w->quant_s,
        };
    }
    if (rc != NN_OK) {
        nn_exec_model_close(m);
        return rc;
    }
    *out = m;
    return NN_OK;
}

int nn_exec_model_open(nn_exec_model_t **out,
                       const char *path,
                       int64_t ctx,
                       size_t max_chunk,
                       uint64_t xcache,
                       int precision,
                       char *err,
                       size_t errlen) {
    nn_weights_t *w = NULL;
    const int rc = nn_weights_open(&w, path, xcache != 0, xcache, precision, err, errlen);
    if (rc != NN_OK) return rc;
    return open_with_weights(out, w, ctx, max_chunk, xcache, err, errlen);
}

void nn_exec_model_close(nn_exec_model_t *m) {
    if (!m) return;
    for (int r = 0; r <= NN_ROWS_MAX; r++) m->rows[r] = (nn_rows_pipes_t){0};
    m->rows_buf = nil;
    m->rb = nil;
    m->pf = nil;
    m->head = nil;
    nn_pipes_free(&m->pipes);
    nn_xhop_free(m->xhop);
    nn_xcache_free(m->xc, m->gpu);
    nn_weights_free(m->w, m->gpu);
    nn_gpu_free(m->gpu);
    free(m);
}

const nn_exec_info_t *nn_exec_model_info(const nn_exec_model_t *m) { return &m->info; }

int nn_exec_model_chunk_max(const nn_exec_model_t *m) { return m ? m->chunk_max : 0; }

void nn_exec_model_xcache_stats(const nn_exec_model_t *m, nn_exec_xcache_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof *out);
    if (!m || !m->xc) return;
    nn_xcache_stats_t st;
    nn_xcache_stats(m->xc, &st);
    out->pool_bytes = st.pool_bytes;
    out->expert_bytes = m->w->expert_bytes;
    out->resident_layers = m->w->xsplit.nresident;
    out->hits = st.hits;
    out->misses = st.misses;
    out->read_bytes = st.bytes_read;
    out->read_ms = st.read_s * 1000.0;
    out->hop_ms = (double)nn_xhop_service_ns(m->xhop) / 1e6;
}

/* a context beyond the first must also leave room for a full prefill chunk's scratch */
static int ctx_room(const nn_exec_model_t *m, char *err, size_t errlen) {
    if (!m->live) return NN_OK;
    const uint64_t have = m->gpu->dev.recommendedMaxWorkingSetSize;
    const uint64_t scratch = nn_pf_layout(&m->w->dm, m->chunk_max).total + (m->head ? m->head.length : 0);
    if (resident_bytes(m, m->live + 1) + scratch <= have) return NN_OK;
    int fit = m->live;
    while (fit > 1 && resident_bytes(m, fit) + scratch > have) fit--;
    snprintf(err, errlen,
             "%d contexts of %lld positions (%.3f GB each) do not fit: with the model (%.2f GB) and the prefill "
             "and multi-row scratch they exceed the GPU's %.2f GB working set; %d fit",
             m->live + 1, (long long)m->ctx, (double)nn_ctx_bytes(&m->w->dm, m->ctx) / 1e9, (double)m->w->bytes / 1e9,
             (double)have / 1e9, fit);
    return NN_E_UNSUPPORTED;
}

int nn_exec_ctx_new(nn_exec_ctx_t **out, nn_exec_model_t *m, char *err, size_t errlen) {
    *out = NULL;
    const int room = ctx_room(m, err, errlen);
    if (room != NN_OK) return room;
    nn_exec_ctx_t *c = calloc(1, sizeof *c);
    if (!c) {
        snprintf(err, errlen, "out of memory");
        return NN_E_IO;
    }
    c->m = m;
    c->hist = malloc((size_t)m->ctx * sizeof *c->hist);
    if (c->hist) memset(c->hist, 0xff, (size_t)m->ctx * sizeof *c->hist);
    const int rc = c->hist ? nn_ctx_bufs_init(&c->b, m->gpu, &m->w->dm, m->ctx, err, errlen) : NN_E_IO;
    if (!c->hist || rc != NN_OK) {
        const int ret = c->hist ? rc : NN_E_IO;
        if (!c->hist) snprintf(err, errlen, "out of memory");
        free(c->hist);
        free(c);
        return ret;
    }
    m->live++;
    *out = c;
    return NN_OK;
}

static void greedy_known(nn_exec_ctx_t *c) {
    if (!c->nfly) return;
    const size_t at = (size_t)(c->b.pos - c->nfly);
    if (at >= c->n_hist || c->hist[at] >= 0) return;
    const int slot = (int)((c->b.pos - 1 - c->nfly) % 2);
    c->hist[at] = ((const int32_t *)((const uint8_t *)c->b.arena.contents + c->b.ar.ids))[slot];
}

static int drain_err(nn_exec_ctx_t *c, char *err, size_t errlen) {
    int rc = NN_OK;
    const int n = c->nfly;
    for (int i = 0; i < n; i++) {
        [c->fly[i] waitUntilCompleted];
        if (c->fly[i].status != MTLCommandBufferStatusCompleted) {
            c->failed = 1;
            NSString *desc = c->fly[i].error.localizedDescription;
            const char *why = desc ? desc.UTF8String : "unknown error";
            nn_xhop_gpu_failed(c->m->xhop, why);
            if (rc == NN_OK) {
                if (errlen) snprintf(err, errlen, "GPU command buffer failed: %s", why);
                rc = NN_E_GPU;
                const int xrc = nn_xhop_error(c->m->xhop, err, errlen);
                if (xrc != NN_OK) rc = xrc;
            }
        } else {
            c->nfly--;
            greedy_known(c);
            if (c->b.pos > 0) c->lslot = (int)((c->b.pos - 1 - c->nfly) % 2);
        }
        c->fly[i] = nil;
    }
    c->nfly = 0;
    const int xrc = nn_xhop_error(c->m->xhop, err, errlen);
    return rc == NN_OK ? xrc : rc;
}

static void drain(nn_exec_ctx_t *c) { (void)drain_err(c, NULL, 0); }

static void hist_push(nn_exec_ctx_t *c, int32_t id) {
    if (c->n_hist < (size_t)c->b.ctx) c->hist[c->n_hist++] = id;
}

static void rb_forget(nn_exec_ctx_t *c) { c->rb_valid = 0; }

void nn_exec_ctx_free(nn_exec_ctx_t *c) {
    if (!c) return;
    drain(c);
    rb_forget(c);
    nn_ctx_bufs_free(&c->b);
    c->snap = nil;
    c->m->live--;
    free(c->hist);
    free(c);
}

static void reset_state(nn_exec_ctx_t *c) {
    rb_forget(c);
    nn_ctx_bufs_reset(&c->b);
    c->failed = 0;
    c->lslot = 0;
    c->n_hist = 0;
}

void nn_exec_ctx_reset(nn_exec_ctx_t *c) {
    drain(c);
    reset_state(c);
}

void nn_exec_ctx_fault(nn_exec_ctx_t *c) {
    drain(c);
    uint8_t *ar = c->b.arena.contents;
    const uint32_t mid = 1u << 30; /* past every grid: no threadgroup would ever be the last */
    for (size_t i = 0; i < c->b.ar.coop_done_bytes; i += 4) memcpy(ar + c->b.ar.coop_done + i, &mid, 4);
    memcpy(ar + c->b.ar.route + offsetof(nn_route, done), &mid, 4);
    memcpy(ar + c->b.ar.amax + offsetof(nn_argmax_part, done), &mid, 4);
    c->failed = 1;
}

int64_t nn_exec_ctx_pos(const nn_exec_ctx_t *c) { return c->b.pos; }
int64_t nn_exec_ctx_capacity(const nn_exec_ctx_t *c) { return c->b.ctx; }
int64_t nn_exec_ctx_rollback_max(const nn_exec_ctx_t *c) { return nn_kv_rows(c->m->w->dm.W, c->b.ctx); }
int64_t nn_exec_ctx_kv_bytes(const nn_exec_ctx_t *c) { return (int64_t)(c->b.kv_bytes + c->b.conv_bytes); }

static int check_cb(nn_exec_ctx_t *c, id<MTLCommandBuffer> cb, char *err, size_t errlen) {
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted) return nn_xhop_error(c->m->xhop, err, errlen);
    NSString *desc = cb.error.localizedDescription;
    const char *why = desc ? desc.UTF8String : "unknown error";
    nn_xhop_gpu_failed(c->m->xhop, why);
    if (!c->failed) snprintf(err, errlen, "GPU command buffer failed: %s", why);
    c->failed = 1;
    const int xrc = nn_xhop_error(c->m->xhop, err, errlen);
    return xrc == NN_OK ? NN_E_GPU : xrc;
}

typedef struct {
    uint64_t off, len;
} nn_kvseg_t;

struct nn_snap {
    id<MTLBuffer> buf; /* shared storage, laid out exactly as the snapshot file */
    uint64_t bytes;
};

/* Segments of the KV buffer a context at pos reads, in visit, half, head order. A row run covers a
 * whole head only when every allocated row is in use; only then are the next head or half contiguous. */
static size_t
kv_active_segments(const nn_dims_t *dm, const nn_ctx_bufs_t *b, int64_t pos, nn_kvseg_t *segs, uint64_t *bytes) {
    size_t n = 0;
    uint64_t total = 0, end = 0;
    int have = 0;
    for (int v = 0; v < NN_VISITS; v++) {
        const int64_t rows = nn_visit_kv_rows(dm, v, b->ctx);
        const int64_t used = pos < rows ? pos : rows;
        if (used <= 0) continue;
        const size_t row = (size_t)dm->d * 2;
        const size_t head = (size_t)rows * row;
        const size_t half = nn_kv_half_bytes((int32_t)dm->G, (int32_t)dm->d, rows);
        for (int h = 0; h < 2; h++)
            for (int g = 0; g < dm->G; g++) {
                const uint64_t off = b->kv_off[v] + (uint64_t)h * half + (uint64_t)g * head;
                const uint64_t len = (uint64_t)used * row;
                if (have && end == off) {
                    if (segs) segs[n - 1].len += len;
                    end += len;
                } else {
                    if (segs) segs[n] = (nn_kvseg_t){off, len};
                    n++;
                    end = off + len;
                    have = 1;
                }
                total += len;
            }
    }
    if (bytes) *bytes = total;
    return n;
}

static uint64_t kv_compact_bytes(const nn_dims_t *dm, const nn_ctx_bufs_t *b, int64_t pos) {
    uint64_t bytes = 0;
    (void)kv_active_segments(dm, b, pos, NULL, &bytes);
    return bytes;
}

int nn_exec_ctx_copy(nn_exec_ctx_t *dst, nn_exec_ctx_t *src, char *err, size_t errlen) {
    drain(src);
    drain(dst);
    rb_forget(dst);
    if (src->failed) {
        snprintf(err, errlen, "an earlier GPU failure left the source context invalid; reset it");
        return NN_E_GPU;
    }
    const nn_dims_t *dm = &src->m->w->dm;
    const size_t cap = 2 * (size_t)dm->G * NN_VISITS;
    nn_kvseg_t *segs = malloc(cap * sizeof *segs);
    if (!segs) {
        snprintf(err, errlen, "out of memory");
        return NN_E_IO;
    }
    const size_t nseg = kv_active_segments(dm, &src->b, src->b.pos, segs, NULL);
    int rc;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dst->m->gpu->queue commandBufferWithUnretainedReferences];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        const size_t v = (size_t)src->m->info.vocab * 4;
        for (size_t i = 0; i < nseg; i++)
            [bl copyFromBuffer:src->b.kv
                     sourceOffset:segs[i].off
                         toBuffer:dst->b.kv
                destinationOffset:segs[i].off
                             size:segs[i].len];
        [bl copyFromBuffer:src->b.conv sourceOffset:0 toBuffer:dst->b.conv destinationOffset:0 size:src->b.conv_bytes];
        [bl copyFromBuffer:src->b.arena
                 sourceOffset:src->b.ar.logits
                     toBuffer:dst->b.arena
            destinationOffset:dst->b.ar.logits
                         size:2 * v];
        [bl endEncoding];
        [cb commit];
        dst->failed = 0;
        rc = check_cb(dst, cb, err, errlen);
    }
    free(segs);
    dst->b.pos = src->b.pos;
    dst->lslot = src->lslot;
    memcpy(dst->hist, src->hist, src->n_hist * sizeof *src->hist);
    dst->n_hist = src->n_hist;
    return rc;
}

const int32_t *nn_exec_ctx_tokens(nn_exec_ctx_t *c, size_t *n, char *err, size_t errlen) {
    if (!c || !n) {
        snprintf(err, errlen, "nn_ctx_tokens: NULL context or count");
        return NULL;
    }
    *n = 0;
    const int rc = drain_err(c, err, errlen);
    if (rc != NN_OK) return NULL;
    if (c->failed) {
        snprintf(err, errlen, "an earlier GPU failure left this context invalid; reset it");
        return NULL;
    }
    if (c->n_hist != (size_t)c->b.pos) {
        snprintf(err, errlen, "the context's token history is incomplete");
        return NULL;
    }
    for (size_t i = 0; i < c->n_hist; i++)
        if (c->hist[i] < 0) {
            snprintf(err, errlen, "the context's token history is incomplete");
            return NULL;
        }
    *n = c->n_hist;
    return c->hist;
}

#define SNAP_MAGIC "NNCTXSP1"
#define SNAP_VERSION 3
#define SNAP_VERSION_LEGACY 2 /* no precision field: an official-precision model only */
#define SNAP_HDR 128
#define SNAP_STAGE_MAX (64u << 20)

enum {
    SH_VERSION = 8,
    SH_HDR = 12,
    SH_MODEL = 16,
    SH_SIZE = 48,
    /* 8 bytes at 56 reserved */
    SH_CTX = 64,
    SH_KV = 72,
    SH_CONV = 80,
    SH_LOGITS = 88,
    SH_POS = 96,
    SH_NIDS = 104,
    SH_LSLOT = 112,
    SH_PRECISION = 116 /* version 3: NN_PRECISION_* of the model that saved it */
};

static void put32le(uint8_t *p, uint32_t x) {
    for (int i = 0; i < 4; i++) p[i] = (uint8_t)(x >> (8 * i));
}

static void put64le(uint8_t *p, uint64_t x) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(x >> (8 * i));
}

static uint32_t get32le(const uint8_t *p) {
    uint32_t x = 0;
    for (int i = 0; i < 4; i++) x |= (uint32_t)p[i] << (8 * i);
    return x;
}

static uint64_t get64le(const uint8_t *p) {
    uint64_t x = 0;
    for (int i = 0; i < 8; i++) x |= (uint64_t)p[i] << (8 * i);
    return x;
}

static int snap_fail(int rc, char *err, size_t errlen, const char *fmt, ...) __attribute__((format(printf, 4, 5)));
static int snap_fail(int rc, char *err, size_t errlen, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
    return rc;
}

static int write_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = buf;
    while (n) {
        const ssize_t k = write(fd, p, n);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return -1;
        p += k;
        n -= (size_t)k;
    }
    return 0;
}

static int read_all(int fd, void *buf, size_t n) {
    uint8_t *p = buf;
    while (n) {
        const ssize_t k = read(fd, p, n);
        if (k < 0 && errno == EINTR) continue;
        if (k == 0) return 1;
        if (k < 0) return -1;
        p += k;
        n -= (size_t)k;
    }
    return 0;
}

static void snap_header(const nn_exec_ctx_t *c, uint64_t kv, uint8_t h[SNAP_HDR]) {
    const hf_model_t *f = c->m->w->hf;
    memset(h, 0, SNAP_HDR);
    memcpy(h, SNAP_MAGIC, 8);
    put32le(h + SH_VERSION, SNAP_VERSION);
    put32le(h + SH_HDR, SNAP_HDR);
    memcpy(h + SH_MODEL, f->identity, 32);
    put64le(h + SH_SIZE, f->total_bytes);
    put64le(h + SH_CTX, (uint64_t)c->b.ctx);
    put64le(h + SH_KV, kv);
    put64le(h + SH_CONV, c->b.conv_bytes);
    put64le(h + SH_LOGITS, 2 * (uint64_t)c->m->info.vocab * 4);
    put64le(h + SH_POS, (uint64_t)c->b.pos);
    put64le(h + SH_NIDS, c->n_hist);
    put32le(h + SH_LSLOT, (uint32_t)c->lslot);
    put32le(h + SH_PRECISION, c->m->w->compact ? NN_PRECISION_COMPACT : NN_PRECISION_OFFICIAL);
}

static int sync_parent(const char *path, char *err, size_t errlen) {
    char dir[4096];
    snprintf(dir, sizeof dir, "%s", path);
    char *slash = strrchr(dir, '/');
    if (!slash) snprintf(dir, sizeof dir, ".");
    else if (slash == dir) dir[1] = 0;
    else *slash = 0;
    const int dfd = open(dir, O_RDONLY);
    if (dfd < 0 || fsync(dfd) != 0) {
        const int e = errno;
        if (dfd >= 0) close(dfd);
        return snap_fail(NN_E_IO, err, errlen, "%s: cannot sync the directory: %s", dir, strerror(e));
    }
    close(dfd);
    return NN_OK;
}

int nn_exec_ctx_snapshot(nn_exec_ctx_t *c, nn_snap_t **out, char *err, size_t errlen) {
    if (!c || !out) return snap_fail(NN_E_ARG, err, errlen, "nn_ctx_snapshot: NULL context or snapshot");
    *out = NULL;
    const int drc = drain_err(c, err, errlen);
    if (drc != NN_OK) return drc;
    if (c->failed)
        return snap_fail(NN_E_GPU, err, errlen, "an earlier GPU failure left this context invalid; reset it");
    if ((int64_t)c->n_hist != c->b.pos)
        return snap_fail(NN_E_ARG, err, errlen, "the context's token history is incomplete");
    for (size_t i = 0; i < c->n_hist; i++)
        if (c->hist[i] < 0) return snap_fail(NN_E_ARG, err, errlen, "the context's token history is incomplete");
    c->lslot = c->b.pos ? (int)((c->b.pos - 1) % 2) : 0;

    const nn_dims_t *dm = &c->m->w->dm;
    const size_t cap = 2 * (size_t)dm->G * NN_VISITS;
    nn_kvseg_t *segs = malloc(cap * sizeof *segs);
    if (!segs) return snap_fail(NN_E_IO, err, errlen, "out of memory");
    uint64_t compact = 0;
    const size_t nseg = kv_active_segments(dm, &c->b, c->b.pos, segs, &compact);
    const uint64_t ids = c->n_hist * sizeof *c->hist;
    const uint64_t conv = c->b.conv_bytes;
    const uint64_t logits = 2 * (uint64_t)c->m->info.vocab * 4;
    if (ids > UINT64_MAX - SNAP_HDR || compact > UINT64_MAX - SNAP_HDR - ids ||
        conv > UINT64_MAX - SNAP_HDR - ids - compact || logits > UINT64_MAX - SNAP_HDR - ids - compact - conv) {
        free(segs);
        return snap_fail(NN_E_ARG, err, errlen, "snapshot size overflows");
    }
    const uint64_t total = SNAP_HDR + ids + compact + conv + logits;
    if (total > SIZE_MAX) {
        free(segs);
        return snap_fail(NN_E_IO, err, errlen, "snapshot is too large for host memory");
    }

    int rc = NN_OK;
    nn_snap_t *s = calloc(1, sizeof *s);
    if (!s) rc = snap_fail(NN_E_IO, err, errlen, "out of memory");
    if (rc == NN_OK) {
        s->buf = total > c->m->gpu->dev.maxBufferLength
                     ? nil
                     : [c->m->gpu->dev newBufferWithLength:(NSUInteger)total options:MTLResourceStorageModeShared];
        s->bytes = total;
        if (!s->buf)
            rc = snap_fail(NN_E_GPU, err, errlen, "snapshot buffer (%llu bytes) could not be allocated",
                           (unsigned long long)total);
    }
    if (rc == NN_OK) {
        uint8_t *p = s->buf.contents;
        snap_header(c, compact, p);
        memcpy(p + SNAP_HDR, c->hist, (size_t)ids);
        const uint64_t kv_at = SNAP_HDR + ids;
        memcpy(p + kv_at + compact, c->b.conv.contents, c->b.conv_bytes);
        memcpy(p + kv_at + compact + conv, (const uint8_t *)c->b.arena.contents + c->b.ar.logits, (size_t)logits);
        if (compact) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [c->m->gpu->queue commandBufferWithUnretainedReferences];
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                uint64_t at = 0;
                for (size_t i = 0; i < nseg; i++) {
                    [bl copyFromBuffer:c->b.kv
                             sourceOffset:segs[i].off
                                 toBuffer:s->buf
                        destinationOffset:kv_at + at
                                     size:segs[i].len];
                    at += segs[i].len;
                }
                [bl endEncoding];
                [cb commit];
                rc = check_cb(c, cb, err, errlen);
            }
        }
    }
    free(segs);
    if (rc != NN_OK) {
        nn_exec_snap_free(s);
        return rc;
    }
    *out = s;
    return NN_OK;
}

int nn_exec_snap_write(const nn_snap_t *s, const char *path, char *err, size_t errlen) {
    if (!s || !path) return snap_fail(NN_E_ARG, err, errlen, "nn_snap_write: NULL snapshot or path");
    char tmp[4096];
    if ((size_t)snprintf(tmp, sizeof tmp, "%s.XXXXXX", path) >= sizeof tmp)
        return snap_fail(NN_E_ARG, err, errlen, "%s: path too long", path);
    const int fd = mkstemp(tmp);
    if (fd < 0) return snap_fail(NN_E_IO, err, errlen, "%s: %s", tmp, strerror(errno));

    int io = 0;
    if (write_all(fd, s->buf.contents, (size_t)s->bytes) != 0 || fsync(fd) != 0) io = errno ? errno : EIO;
    if (close(fd) != 0 && !io) io = errno;
    if (!io && rename(tmp, path) != 0) io = errno;
    if (io) {
        unlink(tmp);
        return snap_fail(NN_E_IO, err, errlen, "%s: %s", path, strerror(io));
    }
    return sync_parent(path, err, errlen);
}

uint64_t nn_exec_snap_bytes(const nn_snap_t *s) { return s ? s->bytes : 0; }

void nn_exec_snap_free(nn_snap_t *s) {
    if (!s) return;
    s->buf = nil;
    free(s);
}

static int snap_read(int fd, void *p, size_t n, const char *what, const char *path, char *err, size_t errlen) {
    const int rc = read_all(fd, p, n);
    if (!rc) return NN_OK;
    if (rc > 0) return snap_fail(NN_E_FORMAT, err, errlen, "%s: truncated snapshot reading %s", path, what);
    return snap_fail(NN_E_IO, err, errlen, "%s: read %s: %s", path, what, strerror(errno));
}

int nn_exec_ctx_load(
    nn_exec_ctx_t *c, const char *path, const int32_t *want_ids, size_t want_n, char *err, size_t errlen) {
    if (!c || !path || (!want_ids && want_n))
        return snap_fail(NN_E_ARG, err, errlen, "nn_ctx_load: NULL context, path or ids");
    const int fd = open(path, O_RDONLY);
    if (fd < 0) return snap_fail(NN_E_IO, err, errlen, "%s: %s", path, strerror(errno));
    int rc = NN_OK, overwrite = 0;
    uint8_t h[SNAP_HDR];
    int32_t *ids = NULL;
    uint8_t *small = NULL;
    nn_kvseg_t *segs = NULL;
    id<MTLBuffer> stage = nil;
    struct stat st;
    if ((rc = snap_read(fd, h, sizeof h, "the header", path, err, errlen)) != NN_OK) goto done;
    const uint32_t version = get32le(h + SH_VERSION);
    if (memcmp(h, SNAP_MAGIC, 8) != 0 || (version != SNAP_VERSION && version != SNAP_VERSION_LEGACY) ||
        get32le(h + SH_HDR) != SNAP_HDR) {
        rc = snap_fail(NN_E_FORMAT, err, errlen, "%s: not a version %d context snapshot", path, SNAP_VERSION);
        goto done;
    }
    const hf_model_t *f = c->m->w->hf;
    const int precision = version >= SNAP_VERSION ? (int)get32le(h + SH_PRECISION) : NN_PRECISION_OFFICIAL;
    if (memcmp(h + SH_MODEL, f->identity, 32) != 0 || get64le(h + SH_SIZE) != f->total_bytes ||
        precision != (c->m->w->compact ? NN_PRECISION_COMPACT : NN_PRECISION_OFFICIAL)) {
        rc = snap_fail(NN_E_FORMAT, err, errlen, "%s: snapshot is for a different model", path);
        goto done;
    }
    const uint64_t ctx = get64le(h + SH_CTX), kv = get64le(h + SH_KV), conv = get64le(h + SH_CONV);
    const uint64_t logits = get64le(h + SH_LOGITS), pos = get64le(h + SH_POS), nids = get64le(h + SH_NIDS);
    const uint32_t lslot = get32le(h + SH_LSLOT);
    if (ctx != (uint64_t)c->b.ctx) {
        rc = snap_fail(NN_E_ARG, err, errlen, "%s: snapshot context has %llu positions; this one has %lld", path,
                       (unsigned long long)ctx, (long long)c->b.ctx);
        goto done;
    }
    if (pos != nids || pos > ctx || lslot > 1 || (pos && lslot != (uint32_t)((pos - 1) % 2)) || (!pos && lslot)) {
        rc = snap_fail(NN_E_FORMAT, err, errlen, "%s: snapshot position or logits slot is malformed", path);
        goto done;
    }
    const uint64_t want_kv = kv_compact_bytes(&c->m->w->dm, &c->b, (int64_t)pos);
    const uint64_t want_logits = 2 * (uint64_t)c->m->info.vocab * 4;
    if (kv != want_kv || conv != c->b.conv_bytes || logits != want_logits) {
        rc = snap_fail(NN_E_FORMAT, err, errlen, "%s: snapshot state sizes do not match this model and context", path);
        goto done;
    }
    const uint64_t bytes = SNAP_HDR + nids * 4 + kv + conv + logits;
    if (fstat(fd, &st) != 0) {
        rc = snap_fail(NN_E_IO, err, errlen, "%s: stat: %s", path, strerror(errno));
        goto done;
    }
    if (st.st_size < 0 || (uint64_t)st.st_size != bytes) {
        rc = snap_fail(NN_E_FORMAT, err, errlen, "%s: snapshot is %lld bytes, expected %llu", path,
                       (long long)st.st_size, (unsigned long long)bytes);
        goto done;
    }
    ids = malloc((size_t)nids * sizeof *ids + (size_t)conv + (size_t)logits);
    if (!ids) {
        rc = snap_fail(NN_E_IO, err, errlen, "out of memory");
        goto done;
    }
    small = (uint8_t *)ids + (size_t)nids * sizeof *ids;
    size_t step = 0, nseg = 0;
    if (kv) {
        step = kv < SNAP_STAGE_MAX ? (size_t)kv : SNAP_STAGE_MAX;
        stage = nn_gpu_alloc(c->m->gpu, step, 0);
        if (!stage) {
            rc = snap_fail(NN_E_GPU, err, errlen, "KV snapshot staging (%zu bytes) could not be allocated", step);
            goto done;
        }
        const size_t cap = 2 * (size_t)c->m->w->dm.G * NN_VISITS;
        segs = malloc(cap * sizeof *segs);
        if (!segs) {
            rc = snap_fail(NN_E_IO, err, errlen, "out of memory");
            goto done;
        }
        nseg = kv_active_segments(&c->m->w->dm, &c->b, (int64_t)pos, segs, NULL);
    }
    if ((rc = snap_read(fd, ids, (size_t)nids * sizeof *ids, "token ids", path, err, errlen)) != NN_OK) goto done;
    const off_t kv_at = (off_t)(SNAP_HDR + nids * 4);
    if (lseek(fd, kv_at + (off_t)kv, SEEK_SET) < 0 ||
        (rc = snap_read(fd, small, (size_t)conv, "the conv states", path, err, errlen)) != NN_OK ||
        (rc = snap_read(fd, small + conv, (size_t)logits, "the logits", path, err, errlen)) != NN_OK ||
        lseek(fd, kv_at, SEEK_SET) < 0) {
        if (rc == NN_OK) rc = snap_fail(NN_E_IO, err, errlen, "%s: seek: %s", path, strerror(errno));
        goto done;
    }
    for (uint64_t i = 0; i < nids; i++)
        if (ids[i] < 0 || ids[i] >= c->m->info.n_embed) {
            rc = snap_fail(NN_E_FORMAT, err, errlen, "%s: token id %d at index %llu is outside the model", path, ids[i],
                           (unsigned long long)i);
            goto done;
        }
    if (want_ids && (want_n != nids || memcmp(want_ids, ids, (size_t)nids * sizeof *ids) != 0)) {
        rc = snap_fail(NN_E_FORMAT, err, errlen, "%s: snapshot token ids do not match the requested prefix", path);
        goto done;
    }

    rc = drain_err(c, err, errlen);
    if (rc != NN_OK) goto done;
    const int was_failed = c->failed;
    c->failed = 0;
    uint64_t done_kv = 0;
    size_t seg = 0, seg_done = 0;
    while (rc == NN_OK && done_kv < kv) {
        const size_t n = kv - done_kv < step ? (size_t)(kv - done_kv) : step;
        rc = snap_read(fd, stage.contents, n, "the KV caches", path, err, errlen);
        if (rc != NN_OK) break;
        overwrite = 1;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [c->m->gpu->queue commandBufferWithUnretainedReferences];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            size_t at = 0;
            while (at < n) {
                while (seg < nseg && seg_done == segs[seg].len) {
                    seg++;
                    seg_done = 0;
                }
                const size_t left = (size_t)(segs[seg].len - seg_done);
                const size_t part = n - at < left ? n - at : left;
                [bl copyFromBuffer:stage
                         sourceOffset:at
                             toBuffer:c->b.kv
                    destinationOffset:segs[seg].off + seg_done
                                 size:part];
                at += part;
                seg_done += part;
            }
            [bl endEncoding];
            [cb commit];
            rc = check_cb(c, cb, err, errlen);
        }
        done_kv += n;
    }
    if (rc != NN_OK) {
        if (overwrite) reset_state(c);
        else c->failed = was_failed;
        goto done;
    }
    rb_forget(c);
    memcpy(c->b.conv.contents, small, c->b.conv_bytes);
    memcpy((uint8_t *)c->b.arena.contents + c->b.ar.logits, small + conv, (size_t)logits);
    memcpy(c->hist, ids, (size_t)nids * sizeof *ids);
    c->n_hist = (size_t)nids;
    c->b.pos = (int64_t)pos;
    c->lslot = (int)lslot;

done:
    stage = nil;
    free(segs);
    free(ids);
    close(fd);
    return rc;
}

/* waits for any greedy step in flight, then checks that n ids fit and are in range */
static int run_check(nn_exec_ctx_t *c, const int32_t *ids, size_t n, char *err, size_t errlen) {
    const nn_exec_model_t *m = c->m;
    const int xrc = nn_xhop_error(m->xhop, err, errlen);
    if (xrc != NN_OK) return xrc;
    drain(c);
    const int xrc2 = nn_xhop_error(m->xhop, err, errlen);
    if (xrc2 != NN_OK) return xrc2;
    rb_forget(c);
    if (c->failed) {
        snprintf(err, errlen, "an earlier GPU failure left this context invalid; reset it");
        return NN_E_GPU;
    }
    if ((int64_t)n > c->b.ctx - c->b.pos) {
        snprintf(err, errlen, "%zu tokens at position %lld exceed the %lld-position context", n, (long long)c->b.pos,
                 (long long)c->b.ctx);
        return NN_E_CTX;
    }
    for (size_t i = 0; i < n; i++)
        if (ids[i] < 0 || ids[i] >= m->info.n_embed) {
            snprintf(err, errlen, "token id %d at index %zu is outside [0, %lld)", ids[i], i,
                     (long long)m->info.n_embed);
            return NN_E_ARG;
        }
    return NN_OK;
}

int nn_exec_run(nn_exec_ctx_t *c, const int32_t *ids, size_t n, float *rows, char *err, size_t errlen) {
    const nn_exec_model_t *m = c->m;
    int rc = run_check(c, ids, n, err, errlen);
    if (rc != NN_OK) return rc;
    id<MTLCommandBuffer> fly[NN_INFLIGHT] = {nil};
    for (size_t i = 0; i < n && rc == NN_OK; i++) {
        @autoreleasepool {
            /* every buffer the graph binds is owned by the model or the context and outlives the wait */
            id<MTLCommandBuffer> cb = [m->gpu->queue commandBufferWithUnretainedReferences];
            c->lslot = (int)(c->b.pos % 2);
            nn_graph_encode(cb, &m->pipes, m->w, &c->b, ids[i], rows || i + 1 == n ? NN_GRAPH_LOGITS : 0, m->xhop);
            hist_push(c, ids[i]);
            [cb commit];
            if (rows) {
                if ((rc = check_cb(c, cb, err, errlen)) == NN_OK)
                    memcpy(rows + i * (size_t)m->info.vocab, nn_exec_logits(c), (size_t)m->info.vocab * 4);
                continue;
            }
            const size_t slot = i % NN_INFLIGHT;
            if (fly[slot]) rc = check_cb(c, fly[slot], err, errlen);
            fly[slot] = cb;
        }
    }
    for (size_t k = 0; k < NN_INFLIGHT; k++) {
        if (!fly[k]) continue;
        const int r = check_cb(c, fly[k], err, errlen);
        if (rc == NN_OK) rc = r;
        fly[k] = nil;
    }
    return rc;
}

/* The scratch, shared by the model's contexts, for the largest chunk of at most want tokens that
 * fits the recommended working set beside the weights and contexts; pf_T 1 (no scratch) when none
 * does. */
static int pf_scratch(nn_exec_model_t *m, int want, char *err, size_t errlen) {
    if (m->pf_req == want) return NN_OK;
    const uint64_t base = resident_bytes(m, m->live) + (m->head ? m->head.length : 0);
    const uint64_t have = m->gpu->dev.recommendedMaxWorkingSetSize;
    int T = want;
    while (T > 1 && base + nn_pf_layout(&m->w->dm, T).total > have) T /= 2;
    m->pf = nil;
    m->pf_req = m->pf_T = 0;
    if (T > 1) {
        const size_t bytes = nn_pf_layout(&m->w->dm, T).total;
        if (!(m->pf = nn_gpu_alloc(m->gpu, bytes, m->xhop ? 0 : 1))) {
            snprintf(err, errlen, "prefill scratch for %d tokens (%zu bytes) could not be allocated", T, bytes);
            return NN_E_GPU;
        }
    }
    m->pf_req = want;
    m->pf_T = T;
    return NN_OK;
}

static int pf_head(nn_exec_model_t *m, char *err, size_t errlen) {
    if (m->head) return NN_OK;
    const size_t bytes = (size_t)NN_PF_HEAD_ROWS * (size_t)m->info.vocab * 4;
    const uint64_t need = resident_bytes(m, m->live) + m->pf.length + bytes;
    const uint64_t have = m->gpu->dev.recommendedMaxWorkingSetSize;
    if (need > have) {
        snprintf(err, errlen,
                 "prompt logits rows (%.2f GB with the model and prefill scratch) exceed the %.2f GB working set",
                 (double)need / 1e9, (double)have / 1e9);
        return NN_E_UNSUPPORTED;
    }
    if (!(m->head = nn_gpu_alloc(m->gpu, bytes, 0))) {
        snprintf(err, errlen, "prompt logits buffer (%zu bytes) could not be allocated", bytes);
        return NN_E_GPU;
    }
    return NN_OK;
}

int nn_exec_prefill(nn_exec_ctx_t *c, const int32_t *ids, size_t n, int chunk, float *rows, char *err, size_t errlen) {
    nn_exec_model_t *m = c->m;
    if (chunk < 1 || chunk > m->chunk_max) {
        snprintf(err, errlen, "prefill chunk %d is outside [1, %d]", chunk, m->chunk_max);
        return NN_E_ARG;
    }
    if (chunk == 1 || n <= 1) return nn_exec_run(c, ids, n, rows, err, errlen);
    int rc = run_check(c, ids, n, err, errlen);
    if (rc == NN_OK) rc = pf_scratch(m, chunk, err, errlen);
    if (rc != NN_OK) return rc;
    if (m->pf_T == 1) return nn_exec_run(c, ids, n, rows, err, errlen);
    if (rows && (rc = pf_head(m, err, errlen)) != NN_OK) return rc;
    const size_t V = (size_t)m->info.vocab;
    /* two chunks in flight: the CPU encodes the next while the GPU runs the previous */
    id<MTLCommandBuffer> fly[2] = {nil};
    for (size_t i = 0, k = 0; i < n && rc == NN_OK; k++) {
        const int T = n - i < (size_t)m->pf_T ? (int)(n - i) : m->pf_T;
        @autoreleasepool {
            const size_t slot = k % 2;
            /* in cache mode the chunk being encoded copies its embedding rows into this slot on the CPU, so
             * the slot's previous chunk must be done before encoding, not only before the next commit */
            if (m->xhop && fly[slot]) {
                rc = check_cb(c, fly[slot], err, errlen);
                fly[slot] = nil;
            }
            if (rc == NN_OK) {
                /* every buffer the encoder binds is owned by the model or the context and outlives the wait */
                id<MTLCommandBuffer> cb = [m->gpu->queue commandBufferWithUnretainedReferences];
                nn_pf_encode(cb, &m->pipes, m->w, &c->b, m->pf, ids + i, T, (int)slot,
                             rows                 ? NN_PF_ROWS
                             : i + (size_t)T == n ? NN_PF_LOGITS
                                                  : 0,
                             m->xhop);
                for (int t = 0; t < T; t++) hist_push(c, ids[i + (size_t)t]);
                [cb commit];
                if (fly[slot]) rc = check_cb(c, fly[slot], err, errlen);
                fly[slot] = cb;
                for (int r0 = 0; rows && rc == NN_OK && r0 < T; r0 += NN_PF_HEAD_ROWS) {
                    const int nr = T - r0 < NN_PF_HEAD_ROWS ? T - r0 : NN_PF_HEAD_ROWS;
                    id<MTLCommandBuffer> hb = [m->gpu->queue commandBufferWithUnretainedReferences];
                    nn_pf_encode_rows(hb, &m->pipes, m->w, m->pf, T, r0, nr, m->head);
                    [hb commit];
                    if ((rc = check_cb(c, hb, err, errlen)) == NN_OK)
                        memcpy(rows + (i + (size_t)r0) * V, m->head.contents, (size_t)nr * V * 4);
                }
            }
        }
        i += (size_t)T;
    }
    for (int k = 0; k < 2; k++) {
        if (!fly[k]) continue;
        const int r = check_cb(c, fly[k], err, errlen);
        if (rc == NN_OK) rc = r;
        fly[k] = nil;
    }
    c->lslot = (int)((c->b.pos - 1) % 2);
    if (rc == NN_OK && rows)
        memcpy((uint8_t *)c->b.arena.contents + c->b.ar.logits + (size_t)c->lslot * V * 4, rows + (n - 1) * V, V * 4);
    return rc;
}

const float *nn_exec_logits(const nn_exec_ctx_t *c) {
    return (const float *)((const uint8_t *)c->b.arena.contents + c->b.ar.logits) + (size_t)c->lslot * c->m->info.vocab;
}

int nn_exec_greedy_submit(nn_exec_ctx_t *c, int32_t tok, char *err, size_t errlen) {
    const nn_exec_model_t *m = c->m;
    const int xrc = nn_xhop_error(m->xhop, err, errlen);
    if (xrc != NN_OK) return xrc;
    rb_forget(c);
    if (c->failed) {
        snprintf(err, errlen, "an earlier GPU failure left this context invalid; reset it");
        return NN_E_GPU;
    }
    if (c->b.pos >= c->b.ctx) {
        snprintf(err, errlen, "position %lld is past the %lld-position context", (long long)c->b.pos,
                 (long long)c->b.ctx);
        return NN_E_CTX;
    }
    if (c->nfly == 2) {
        snprintf(err, errlen, "two greedy steps are already in flight");
        return NN_E_ARG;
    }
    if (tok >= m->info.n_embed) {
        snprintf(err, errlen, "token id %d is outside [0, %lld)", tok, (long long)m->info.n_embed);
        return NN_E_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [m->gpu->queue commandBufferWithUnretainedReferences];
        /* a step submitted behind another may run a token the caller rejects: keep what it overwrites */
        c->undoable = c->nfly > 0;
        if (c->undoable) {
            if (!c->snap) c->snap = nn_gpu_alloc(m->gpu, c->b.conv_bytes, 0);
            if (!c->snap) {
                snprintf(err, errlen, "conv state snapshot (%zu bytes) could not be allocated", c->b.conv_bytes);
                return NN_E_GPU;
            }
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:c->b.conv sourceOffset:0 toBuffer:c->snap destinationOffset:0 size:c->b.conv_bytes];
            [bl endEncoding];
        }
        nn_graph_encode(cb, &m->pipes, m->w, &c->b, tok, NN_GRAPH_LOGITS | NN_GRAPH_PICK, m->xhop);
        hist_push(c, tok < 0 ? -1 : tok);
        [cb commit];
        c->fly[c->nfly++] = cb;
    }
    return NN_OK;
}

int nn_exec_ctx_drain(nn_exec_ctx_t *c, char *err, size_t errlen) { return drain_err(c, err, errlen); }

int nn_exec_greedy_wait(nn_exec_ctx_t *c, int32_t *next, char *err, size_t errlen) {
    if (!c->nfly) {
        snprintf(err, errlen, "no greedy step in flight");
        return NN_E_ARG;
    }
    id<MTLCommandBuffer> cb = c->fly[0];
    c->fly[0] = c->fly[1];
    c->fly[1] = nil;
    c->nfly--;
    const int rc = check_cb(c, cb, err, errlen);
    if (rc != NN_OK) return rc;
    greedy_known(c);
    /* the waited step ran at the position before the ones still in flight */
    c->lslot = (int)((c->b.pos - 1 - c->nfly) % 2);
    *next = ((const int32_t *)((const uint8_t *)c->b.arena.contents + c->b.ar.ids))[c->lslot];
    return NN_OK;
}

int nn_exec_greedy_cancel(nn_exec_ctx_t *c, char *err, size_t errlen) {
    if (c->nfly != 1 || !c->undoable) {
        snprintf(err, errlen, "no undoable greedy step in flight");
        return NN_E_ARG;
    }
    const int rc = check_cb(c, c->fly[0], err, errlen);
    c->fly[0] = nil;
    c->nfly = 0;
    if (rc != NN_OK) return rc;
    memcpy(c->b.conv.contents, c->snap.contents, c->b.conv_bytes);
    c->b.pos--;
    if (c->n_hist) c->n_hist--;
    return NN_OK;
}

/* rows[] grouped by context, each context of m with room for its rows and valid ids; drains greedy
 * steps in flight */
static int
rows_check(nn_exec_model_t *m, const nn_exec_row_t *rows, int n, nn_ctx_bufs_t **bufs, char *err, size_t errlen) {
    if (n < 1 || n > NN_ROWS_MAX) {
        snprintf(err, errlen, "%d rows is outside [1, %d]", n, NN_ROWS_MAX);
        return NN_E_ARG;
    }
    for (int i = 0; i < n; i++) {
        nn_exec_ctx_t *c = rows[i].c;
        if (!c || c->m != m) {
            snprintf(err, errlen, "row %d has no context of this model", i);
            return NN_E_ARG;
        }
        if (i && rows[i - 1].c == c) continue;
        for (int j = 0; j < i; j++)
            if (rows[j].c == c) {
                snprintf(err, errlen, "row %d: a context's rows must be consecutive", i);
                return NN_E_ARG;
            }
        int k = 1;
        while (i + k < n && rows[i + k].c == c) k++;
        int32_t ids[NN_ROWS_MAX];
        for (int j = 0; j < k; j++) ids[j] = rows[i + j].tok;
        const int rc = run_check(c, ids, (size_t)k, err, errlen);
        if (rc != NN_OK) return rc;
    }
    for (int i = 0; i < n; i++) bufs[i] = &rows[i].c->b;
    return NN_OK;
}

static int step_rows(nn_exec_model_t *m,
                     const nn_exec_row_t *rows,
                     int n,
                     float *logits,
                     int32_t *pick,
                     int capture,
                     char *err,
                     size_t errlen) {
    nn_ctx_bufs_t *bufs[NN_ROWS_MAX];
    int rc = rows_check(m, rows, n, bufs, err, errlen);
    if (rc != NN_OK) return rc;
    if (n == 1 && !pick) return nn_exec_run(rows[0].c, &rows[0].tok, 1, logits, err, errlen);
    if (n == 1) {
        nn_exec_ctx_t *c = rows[0].c;
        if ((rc = nn_exec_greedy_submit(c, rows[0].tok, err, errlen)) == NN_OK)
            rc = nn_exec_greedy_wait(c, pick, err, errlen);
        if (rc == NN_OK && logits) memcpy(logits, nn_exec_logits(c), (size_t)m->info.vocab * 4);
        return rc;
    }
    const char *why = nn_rows_unsupported(m->w);
    if (why) {
        snprintf(err, errlen, "multi-row step: %s", why);
        return NN_E_UNSUPPORTED;
    }
    if (!m->rows[n].proj[0] && (rc = nn_rows_pipes_init(&m->rows[n], m->gpu, m->w, n, err, errlen)) != NN_OK) return rc;
    if (!m->rows_buf) {
        const size_t bytes = nn_rows_layout(&m->w->dm, NN_ROWS_MAX, m->ctx).total;
        if (!(m->rows_buf = nn_gpu_alloc(m->gpu, bytes, 0))) {
            snprintf(err, errlen, "multi-row scratch (%zu bytes) could not be allocated", bytes);
            return NN_E_GPU;
        }
    }
    typedef struct {
        nn_exec_ctx_t *c;
        int row0, k, slot, lslot;
        int64_t pos;
    } rb_run_t;
    rb_run_t rb[NN_RB_MAX];
    const int rb_cap = NN_RB_MAX;
    int nrb = 0, rb_row0 = -1, rb_n = 0;
    for (int i = 0; i < n; i++) {
        if (i && rows[i - 1].c == rows[i].c) continue;
        int k = 1;
        while (i + k < n && rows[i + k].c == rows[i].c) k++;
        if (capture && k > 1 && nrb < rb_cap) {
            nn_exec_ctx_t *c = rows[i].c;
            rb[nrb] = (rb_run_t){c, i, k, nrb, c->lslot, c->b.pos};
            nrb++;
            if (rb_row0 < 0) rb_row0 = i;
            rb_n = i + k - rb_row0;
        }
    }
    if (nrb && !m->rb) {
        const size_t bytes = nn_rollback_layout(&m->w->dm, NN_RB_MAX).total;
        if (!(m->rb = nn_gpu_alloc(m->gpu, bytes, 0))) {
            snprintf(err, errlen, "rollback capture (%zu bytes) could not be allocated", bytes);
            return NN_E_GPU;
        }
    }
    int32_t ids[NN_ROWS_MAX];
    for (int i = 0; i < n; i++) ids[i] = rows[i].tok;
    m->rb_seq++;
    m->rows_n = 0;
    @autoreleasepool {
        /* every buffer the step binds is owned by the model or a context and outlives the wait */
        id<MTLCommandBuffer> cb = [m->gpu->queue commandBufferWithUnretainedReferences];
        if (nrb) {
            const size_t v = (size_t)m->info.vocab * 4;
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            for (int q = 0; q < nrb; q++) {
                nn_exec_ctx_t *c = rb[q].c;
                [bl copyFromBuffer:c->b.conv
                         sourceOffset:0
                             toBuffer:m->rb
                    destinationOffset:nn_rollback_state_off(&m->w->dm, rb[q].slot)
                                 size:c->b.conv_bytes];
                [bl copyFromBuffer:c->b.arena
                         sourceOffset:c->b.ar.logits + (size_t)rb[q].lslot * v
                             toBuffer:m->rb
                    destinationOffset:nn_rollback_logits_off(&m->w->dm, rb[q].slot)
                                 size:v];
            }
            [bl endEncoding];
        }
        nn_rows_encode(cb, &m->pipes, &m->rows[n], m->w, bufs, ids, n, pick != NULL, m->rows_buf, nrb ? m->rb : nil,
                       rb_row0, rb_n, m->xhop);
        for (int i = 0; i < n; i++) hist_push(rows[i].c, rows[i].tok);
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            /* argmax_rows' handoff counters live in the shared scratch; a step that failed mid-kernel can
             * leave them counting (nn_ctx_bufs_reset does the same for each context's own) */
            const nn_rows_layout_t F = nn_rows_layout(&m->w->dm, NN_ROWS_MAX, m->ctx);
            uint8_t *sc = m->rows_buf.contents;
            for (int r = 0; r < NN_ROWS_MAX; r++)
                memset(sc + F.amax + (size_t)r * sizeof(nn_argmax_part) + offsetof(nn_argmax_part, done), 0,
                       sizeof(uint32_t));
        }
        for (int i = 0; i < n; i++) {
            nn_exec_ctx_t *c = rows[i].c;
            c->lslot = (int)((c->b.pos - 1) % 2);
            if (rc == NN_OK) rc = check_cb(c, cb, err, errlen);
            else c->failed = 1;
        }
    }
    if (rc == NN_OK) {
        m->rows_n = n;
        for (int q = 0; q < nrb; q++) {
            nn_exec_ctx_t *c = rb[q].c;
            c->rb_valid = 1;
            c->rb_R = n;
            c->rb_row0 = rb[q].row0;
            c->rb_k = rb[q].k;
            c->rb_pos = rb[q].pos;
            c->rb_lslot = rb[q].lslot;
            c->rb_slot = rb[q].slot;
            c->rb_seq = m->rb_seq;
        }
    }
    const nn_rows_layout_t L = nn_rows_layout(&m->w->dm, n, m->ctx);
    if (rc == NN_OK && logits)
        memcpy(logits, (const uint8_t *)m->rows_buf.contents + L.logits, (size_t)n * (size_t)m->info.vocab * 4);
    if (rc == NN_OK && pick) memcpy(pick, (const uint8_t *)m->rows_buf.contents + L.pick, (size_t)n * 4);
    return rc;
}

int nn_exec_step_rows(
    nn_exec_model_t *m, const nn_exec_row_t *rows, int n, float *logits, int32_t *pick, char *err, size_t errlen) {
    return step_rows(m, rows, n, logits, pick, 0, err, errlen);
}

int nn_exec_step_rows_capture(
    nn_exec_model_t *m, const nn_exec_row_t *rows, int n, float *logits, int32_t *pick, char *err, size_t errlen) {
    return step_rows(m, rows, n, logits, pick, 1, err, errlen);
}

const float *nn_exec_rows_logits(nn_exec_model_t *m, int row) {
    if (!m || !m->rows_buf || row < 0 || row >= m->rows_n) return NULL;
    const nn_rows_layout_t L = nn_rows_layout(&m->w->dm, m->rows_n, m->ctx);
    return (const float *)((const uint8_t *)m->rows_buf.contents + L.logits + (size_t)row * (size_t)m->info.vocab * 4);
}

int nn_exec_model_rows_ok(nn_exec_model_t *m) { return m && !nn_rows_unsupported(m->w); }

static float rb_bf16(uint16_t x) {
    const uint32_t u = (uint32_t)x << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

int nn_exec_ctx_rollback(nn_exec_ctx_t *c, int64_t pos, char *err, size_t errlen) {
    nn_exec_model_t *m = c->m;
    drain(c);
    if (c->failed) {
        snprintf(err, errlen, "an earlier GPU failure left this context invalid; reset it");
        return NN_E_GPU;
    }
    if (!c->rb_valid || c->rb_seq != m->rb_seq) {
        snprintf(err, errlen, "no consecutive multi-row step to roll back");
        return NN_E_ARG;
    }
    const int64_t p0 = c->rb_pos, end = p0 + c->rb_k;
    if (pos < p0 || pos > end) {
        snprintf(err, errlen, "position %lld is outside the step's [%lld, %lld]", (long long)pos, (long long)p0,
                 (long long)end);
        return NN_E_ARG;
    }
    if (pos > c->b.pos) {
        snprintf(err, errlen, "position %lld is ahead of the context's %lld", (long long)pos, (long long)c->b.pos);
        return NN_E_ARG;
    }
    if (pos == c->b.pos) return NN_OK;
    if ((int64_t)c->rb_k > nn_kv_rows(m->w->dm.W, c->b.ctx)) {
        snprintf(err, errlen, "a run longer than the local KV ring cannot roll back");
        return NN_E_UNSUPPORTED;
    }
    const int j = (int)(pos - p0);
    int rc = NN_OK;
    if (j < c->rb_k) {
        nn_row rows[NN_ROWS_MAX] = {0};
        for (int i = 0; i < c->rb_k; i++) {
            const int r = c->rb_row0 + i;
            rows[r] = (nn_row){c->b.kv.gpuAddress, c->b.conv.gpuAddress, (int32_t)(p0 + i), c->rb_row0, {0}};
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [m->gpu->queue commandBufferWithUnretainedReferences];
            nn_rows_restore_encode(cb, &m->rows[c->rb_R], m->w, &c->b, rows, c->rb_R, c->rb_row0 + j, c->rb_k - j,
                                   m->rb);
            [cb commit];
            rc = check_cb(c, cb, err, errlen);
        }
        if (rc != NN_OK) return rc;
    }

    const uint8_t *cap = m->rb.contents;
    const size_t rb_state = nn_rollback_state_off(&m->w->dm, c->rb_slot);
    uint8_t *conv = c->b.conv.contents;
    for (int v = 0; v < NN_VISITS; v++)
        for (int s = 0; s < 4; s++) {
            const size_t C = s < 2 ? (size_t)(m->w->dm.G * m->w->dm.d) : (size_t)m->w->dm.D;
            const uint16_t *in = (const uint16_t *)(cap + nn_rollback_conv_off(&m->w->dm, v, s));
            const float *pre = (const float *)(cap + rb_state + c->b.conv_off[v][s]);
            float *out = (float *)(conv + c->b.conv_off[v][s]);
            for (size_t ch = 0; ch < C; ch++) {
                float m3, m2, m1;
                if (j >= 3) {
                    const size_t base = (size_t)c->rb_row0 + (size_t)j;
                    m3 = rb_bf16(in[(base - 3) * C + ch]);
                    m2 = rb_bf16(in[(base - 2) * C + ch]);
                    m1 = rb_bf16(in[(base - 1) * C + ch]);
                } else {
                    m3 = pre[ch];
                    m2 = pre[C + ch];
                    m1 = pre[2 * C + ch];
                    for (int i = 0; i < j; i++) {
                        const float x = rb_bf16(in[((size_t)c->rb_row0 + (size_t)i) * C + ch]);
                        m3 = m2;
                        m2 = m1;
                        m1 = x;
                    }
                }
                out[ch] = m3;
                out[C + ch] = m2;
                out[2 * C + ch] = m1;
            }
        }

    const size_t V = (size_t)m->info.vocab;
    int slot = c->rb_lslot;
    const float *lg = (const float *)(cap + nn_rollback_logits_off(&m->w->dm, c->rb_slot));
    if (j) {
        const nn_rows_layout_t L = nn_rows_layout(&m->w->dm, c->rb_R, m->ctx);
        slot = (int)((pos - 1) % 2);
        lg = (const float *)((const uint8_t *)m->rows_buf.contents + L.logits + (size_t)(c->rb_row0 + j - 1) * V * 4);
    }
    memcpy((uint8_t *)c->b.arena.contents + c->b.ar.logits + (size_t)slot * V * 4, lg, V * 4);
    c->lslot = slot;
    c->b.pos = pos;
    c->n_hist = (size_t)pos;
    return NN_OK;
}

struct nn_xcache *nn_exec_model_xcache(nn_exec_model_t *m) { return m ? m->xc : NULL; }

const struct nn_ctx_bufs *nn_exec_ctx_bufs(const nn_exec_ctx_t *c) { return &c->b; }

const void *nn_exec_model_rb(const nn_exec_model_t *m, size_t *len) {
    if (!m->rb) return NULL;
    *len = m->rb.length;
    return m->rb.contents;
}

int nn_exec_ctx_trace(nn_exec_ctx_t *c, int on) { return nn_ctx_bufs_trace(&c->b, c->m->gpu, &c->m->w->dm, on); }

const float *nn_exec_trace_h(const nn_exec_ctx_t *c) { return c->b.trace_h ? c->b.trace_h.contents : NULL; }

const void *nn_exec_trace_route(const nn_exec_ctx_t *c) { return c->b.trace_route ? c->b.trace_route.contents : NULL; }

const float *nn_exec_trace_y(const nn_exec_ctx_t *c) {
    return (const float *)((const char *)c->b.arena.contents + c->b.ar.yf);
}

const float *nn_exec_trace_ph(const nn_exec_ctx_t *c) { return c->b.trace_ph ? c->b.trace_ph.contents : NULL; }

const int32_t *nn_exec_trace_pr(const nn_exec_ctx_t *c) { return c->b.trace_pr ? c->b.trace_pr.contents : NULL; }
