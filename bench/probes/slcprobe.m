// slcprobe.m - CPU<->GPU handoff through the SLC on this machine (kernels: slcprobe.metal):
//   (A) CPU->GPU handoff: one grid-strided read of 2..32 MB, timed in three states - the CPU just read every
//       128-byte line, 512 MB of CPU+GPU traffic evicted the buffer, and the GPU read the same buffer in the
//       previous command buffer
//   (B) GPU->CPU progress: 64 dependent latency-bound dispatches, each publishing an atomic counter, with the
//       CPU spinning and timestamping every change, plus MTLSharedEvent signal -> CPU wake latency
//   (C) interference: a 1 GiB GPU stream while 0..10 CPU threads stream private 256 MB buffers, with the CPU
//       aggregate GB/s reported alongside
// Run from the repository root (it reads bench/probes/slcprobe.metal).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <arm_neon.h>
#include <mach/mach_time.h>
#include <math.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_queue;
static id<MTLLibrary> g_lib;
static mach_timebase_info_data_t g_tb;
static volatile uint64_t g_cpu_sink;

static double mach_s(uint64_t t) { return (double)t * (double)g_tb.numer / (double)g_tb.denom * 1e-9; }

static double now_s(void) { return mach_s(mach_absolute_time()); }

static id<MTLComputePipelineState> pipe_for(const char *name) {
    NSError *err = nil;
    id<MTLFunction> f = [g_lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    id<MTLComputePipelineState> p = f ? [g_dev newComputePipelineStateWithFunction:f error:&err] : nil;
    if (!p) {
        fprintf(stderr, "pipeline %s: %s\n", name, err ? err.localizedDescription.UTF8String : "missing");
        exit(1);
    }
    return p;
}

static void encode_read(id<MTLCommandBuffer> cb,
                        id<MTLComputePipelineState> p,
                        id<MTLBuffer> buf,
                        uint32_t n4,
                        id<MTLBuffer> out,
                        uint32_t tgs,
                        uint32_t tg,
                        uint32_t passes) {
    const uint32_t nthreads = tgs * tg;
    const uint32_t ngroups = tg / 32;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:buf offset:0 atIndex:0];
    [e setBuffer:out offset:0 atIndex:1];
    [e setBytes:&n4 length:4 atIndex:2];
    [e setBytes:&nthreads length:4 atIndex:3];
    [e setBytes:&passes length:4 atIndex:4];
    [e setBytes:&ngroups length:4 atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [e endEncoding];
}

static void
read_wait(id<MTLComputePipelineState> p, id<MTLBuffer> buf, uint32_t n4, id<MTLBuffer> out, uint32_t tgs, uint32_t tg) {
    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    encode_read(cb, p, buf, n4, out, tgs, tg, 1);
    [cb commit];
    [cb waitUntilCompleted];
}

#define A_BYTES_MAX (32u << 20)
#define A_EVICT_BYTES (512u << 20)
#define A_TGS 320u
#define A_TG 256u

static void cpu_read_lines(void *buf, size_t bytes) {
    volatile uint32_t *p = (volatile uint32_t *)buf;
    uint64_t acc = 0;
    for (size_t i = 0; i < bytes / 128; i++) acc += p[i * 32];
    g_cpu_sink += acc;
}

static void cpu_read_stream(const void *buf, size_t bytes) {
    const volatile uint64_t *p = (const volatile uint64_t *)buf;
    uint64_t acc = 0;
    for (size_t i = 0; i < bytes / 8; i++) acc += p[i];
    g_cpu_sink += acc;
}

static double a_measure(id<MTLComputePipelineState> p,
                        id<MTLBuffer> target,
                        id<MTLBuffer> out,
                        uint32_t n4,
                        size_t bytes,
                        int state,
                        id<MTLBuffer> evict) {
    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    encode_read(cb, p, target, n4, out, A_TGS, A_TG, 1);
    if (state == 0) {
        cpu_read_lines(target.contents, bytes);
    } else if (state == 1) {
        cpu_read_stream(evict.contents, A_EVICT_BYTES);
        read_wait(p, evict, (uint32_t)(A_EVICT_BYTES / 16u), out, A_TGS, A_TG);
    } else {
        read_wait(p, target, n4, out, A_TGS, A_TG);
    }
    [cb commit];
    [cb waitUntilCompleted];
    return cb.GPUEndTime - cb.GPUStartTime;
}

static void run_a(void) {
    id<MTLComputePipelineState> p = pipe_for("read_sum");
    const size_t sizes[] = {2, 4, 8, 16, 32};
    id<MTLBuffer> target = [g_dev newBufferWithLength:A_BYTES_MAX options:MTLResourceStorageModeShared];
    id<MTLBuffer> evict = [g_dev newBufferWithLength:A_EVICT_BYTES options:MTLResourceStorageModeShared];
    id<MTLBuffer> out = [g_dev newBufferWithLength:A_TGS * 8 * sizeof(float) options:MTLResourceStorageModeShared];
    memset(target.contents, 1, A_BYTES_MAX);
    memset(evict.contents, 1, A_EVICT_BYTES);
    memset(out.contents, 0, A_TGS * 8 * sizeof(float));

    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    printf("A: single grid-strided float4 read, %u TGs x %u threads, best of 7 after 2 warm-ups\n", A_TGS, A_TG);
    printf("   0 CPU-warmed: every 128-byte line read on the CPU right before commit\n");
    printf("   1 evicted: 512 MB read by the CPU, then 512 MB read by the GPU, then the timed read\n");
    printf("   2 GPU-touched: the same buffer read by the GPU in the previous command buffer\n");
    printf("\n%6s %14s %12s %13s\n", "size", "CPU-warmed", "evicted", "GPU-touched");
    for (size_t si = 0; si < sizeof sizes / sizeof sizes[0]; si++) {
        const size_t bytes = sizes[si] << 20;
        const uint32_t n4 = (uint32_t)(bytes / 16);
        double best[3] = {1e9, 1e9, 1e9};
        for (int it = -2; it < 7; it++) {
            for (int state = 0; state < 3; state++) {
                double t = a_measure(p, target, out, n4, bytes, state, evict);
                if (it >= 0 && t < best[state]) best[state] = t;
            }
        }
        printf("%4zu MB %14.1f %12.1f %13.1f\n", sizes[si], (double)bytes / best[0] / 1e9,
               (double)bytes / best[1] / 1e9, (double)bytes / best[2] / 1e9);
    }
}

#define B_STEPS 64
#define B_TG 32

static void encode_chain(id<MTLCommandBuffer> cb,
                         id<MTLComputePipelineState> p,
                         id<MTLBuffer> prog,
                         id<MTLBuffer> sink,
                         uint32_t iters,
                         uint32_t steps) {
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:prog offset:0 atIndex:0];
    [e setBuffer:sink offset:0 atIndex:1];
    for (uint32_t k = 0; k < steps; k++) {
        [e setBytes:&iters length:4 atIndex:2];
        [e setBytes:&k length:4 atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(B_TG, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    [e endEncoding];
}

static double
b_chain_time(id<MTLComputePipelineState> p, id<MTLBuffer> prog, id<MTLBuffer> sink, uint32_t iters, uint32_t steps) {
    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    encode_chain(cb, p, prog, sink, iters, steps);
    [cb commit];
    [cb waitUntilCompleted];
    return cb.GPUEndTime - cb.GPUStartTime;
}

static double median_of(const double *v, int n) {
    if (n <= 0) return 0.0;
    double s[128];
    for (int i = 0; i < n && i < 128; i++) s[i] = v[i];
    for (int i = 1; i < n && i < 128; i++) {
        double x = s[i];
        int j = i - 1;
        while (j >= 0 && s[j] > x) {
            s[j + 1] = s[j];
            j--;
        }
        s[j + 1] = x;
    }
    const int m = n < 128 ? n : 128;
    return (m & 1) ? s[m / 2] : 0.5 * (s[m / 2 - 1] + s[m / 2]);
}

static int epoch_ok(double gpu_time, uint64_t host_time) { return fabs(gpu_time - mach_s(host_time)) < 5.0; }

static void b_spin_run(id<MTLComputePipelineState> p, id<MTLBuffer> prog, id<MTLBuffer> sink, uint32_t iters, int run) {
    volatile uint32_t *pv = (volatile uint32_t *)prog.contents;
    pv[0] = 0;
    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    encode_chain(cb, p, prog, sink, iters, B_STEPS);

    uint64_t obs[B_STEPS];
    uint32_t obs_v[B_STEPS];
    const uint64_t t_commit = mach_absolute_time();
    const uint64_t deadline = t_commit + (uint64_t)(5.0 * 1e9 * (double)g_tb.denom / (double)g_tb.numer);
    int n = 0;
    uint32_t seen = 0, chk = 0;
    [cb commit];
    while (seen < B_STEPS) {
        uint32_t v = pv[0];
        if (v > seen) {
            obs[n] = mach_absolute_time();
            obs_v[n] = v;
            n++;
            seen = v;
        } else if ((++chk & 1023u) == 0 && mach_absolute_time() > deadline) {
            break;
        }
    }
    const uint64_t t_spin = mach_absolute_time();
    [cb waitUntilCompleted];
    const uint64_t t_done = mach_absolute_time();

    if (seen < B_STEPS) {
        printf("  run %d: TIMEOUT, last value %u after %.1f ms\n", run, seen,
               (mach_s(t_spin) - mach_s(t_commit)) * 1e3);
        return;
    }

    const double gpu = cb.GPUEndTime - cb.GPUStartTime;
    const double per = gpu / (double)B_STEPS;
    const int epoch = epoch_ok(cb.GPUEndTime, t_done);
    const double base = epoch ? cb.GPUStartTime : mach_s(t_commit);

    double iv[B_STEPS];
    int niv = 0;
    for (int i = 1; i < n; i++) iv[niv++] = (mach_s(obs[i]) - mach_s(obs[i - 1])) * 1e6;

    double lag[B_STEPS];
    int nlag = 0, inter = 0, before_end = 0;
    for (int i = 0; i < n; i++) {
        const double expected = base + (double)obs_v[i] * per;
        lag[nlag++] = (mach_s(obs[i]) - expected) * 1e6;
        if (obs_v[i] < B_STEPS) {
            inter++;
            if (epoch && mach_s(obs[i]) < cb.GPUEndTime) before_end++;
        }
    }

    char note[96];
    if (epoch) snprintf(note, sizeof note, "%2d/63 intermediates before GPU end", before_end);
    else snprintf(note, sizeof note, "GPU clock not comparable, lag vs commit");

    printf("  run %d: GPU %.3f ms = %.1f us/dispatch, %2d/64 distinct, %2d/63 intermediates%s, %s, interval "
           "median %6.1f us max %6.1f us, lag median %+7.1f us max %+7.1f us, value 64 seen %6.0f us before "
           "waitUntilCompleted\n",
           run, gpu * 1e3, per * 1e6, n, inter, inter < 63 ? " (skipped)" : "", note, median_of(iv, niv),
           niv > 0 ? iv[niv - 1] : 0.0, median_of(lag, nlag), nlag > 0 ? lag[nlag - 1] : 0.0,
           (mach_s(t_done) - mach_s(t_spin)) * 1e6);
}

static void b_event_run(id<MTLComputePipelineState> p, id<MTLBuffer> prog, id<MTLBuffer> sink, uint32_t iters) {
    id<MTLSharedEvent> ev = [g_dev newSharedEvent];
    double delays[32];
    int n = 0, already = 0;
    for (int rep = -2; rep < 20; rep++) {
        const uint64_t val = (uint64_t)(rep + 3);
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        encode_chain(cb, p, prog, sink, iters, 1);
        [cb encodeSignalEvent:ev value:val];
        [cb commit];
        const uint64_t w0 = mach_absolute_time();
        const BOOL ok = [ev waitUntilSignaledValue:val timeoutMS:2000];
        const uint64_t w1 = mach_absolute_time();
        [cb waitUntilCompleted];
        if (!ok) {
            fprintf(stderr, "event wait timed out at value %llu\n", (unsigned long long)val);
            return;
        }
        if (rep < 0) continue;
        if (!epoch_ok(cb.GPUEndTime, w1)) continue;
        delays[n++] = (mach_s(w1) - cb.GPUEndTime) * 1e6;
        if (mach_s(w0) > cb.GPUEndTime) already++;
    }
    if (n == 0) {
        printf("  event: GPU timestamps not comparable to mach time, no signal latency\n");
        return;
    }
    double mx = delays[0];
    for (int i = 1; i < n; i++)
        if (delays[i] > mx) mx = delays[i];
    printf("  event: GPU end -> CPU wake from waitUntilSignaledValue, median %.1f us max %.1f us (%d reps, "
           "%d already signaled at entry)\n",
           median_of(delays, n), mx, n, already);
}

static void run_b(void) {
    id<MTLComputePipelineState> p = pipe_for("chain_step");
    id<MTLBuffer> prog =
        [g_dev newBufferWithLength:64 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    id<MTLBuffer> sink = [g_dev newBufferWithLength:256 * sizeof(float) options:MTLResourceStorageModeShared];
    if (!prog || !sink) {
        fprintf(stderr, "B: untracked shared buffer not available\n");
        return;
    }
    memset(sink.contents, 0, 256 * sizeof(float));

    const uint32_t it_lo = 1024, it_hi = 4096;
    const double t_lo = b_chain_time(p, prog, sink, it_lo, 1);
    const double t_hi = b_chain_time(p, prog, sink, it_hi, 1);
    const double per_iter = (t_hi - t_lo) / (double)(it_hi - it_lo);
    uint32_t iters = per_iter > 0 ? (uint32_t)(15e-6 / per_iter) : 8192u;
    if (iters < 512u) iters = 512u;
    if (iters > (1u << 22)) iters = 1u << 22;

    const double warm = b_chain_time(p, prog, sink, iters, B_STEPS);
    printf("B: %d dependent dispatches, %u-thread TG, chain iters=%u, GPU %.3f ms = %.1f us/dispatch\n", B_STEPS, B_TG,
           iters, warm * 1e3, warm * 1e6 / B_STEPS);
    for (int run = 1; run <= 3; run++) b_spin_run(p, prog, sink, iters, run);
    b_event_run(p, prog, sink, iters / 8u < 256u ? 256u : iters / 8u);
}

#define C_GPU_BYTES ((size_t)1 << 30)
#define C_CPU_BYTES (256u << 20)
#define C_MAX_THREADS 10
#define C_TGS 640u
#define C_TG 256u
#define C_CHUNK 16384u

typedef struct {
    const float *buf;
    size_t n;
    atomic_int ready, go, stop;
    atomic_ullong bytes;
    double sink;
} c_arg;

static void *c_worker(void *vp) {
    c_arg *a = (c_arg *)vp;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    atomic_fetch_add_explicit(&a->ready, 1, memory_order_release);
    while (!atomic_load_explicit(&a->go, memory_order_acquire)) {}
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
    while (!atomic_load_explicit(&a->stop, memory_order_acquire)) {
        for (size_t base = 0; base + C_CHUNK <= a->n; base += C_CHUNK) {
            for (size_t i = base; i < base + C_CHUNK; i += 16) {
                s0 = vaddq_f32(s0, vld1q_f32(a->buf + i));
                s1 = vaddq_f32(s1, vld1q_f32(a->buf + i + 4));
                s2 = vaddq_f32(s2, vld1q_f32(a->buf + i + 8));
                s3 = vaddq_f32(s3, vld1q_f32(a->buf + i + 12));
            }
            atomic_fetch_add_explicit(&a->bytes, (unsigned long long)C_CHUNK * 4u, memory_order_relaxed);
        }
    }
    a->sink = (double)vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    return NULL;
}

static void run_c(void) {
    id<MTLComputePipelineState> p = pipe_for("read_sum");
    id<MTLBuffer> gbuf = [g_dev newBufferWithLength:C_GPU_BYTES options:MTLResourceStorageModeShared];
    id<MTLBuffer> out = [g_dev newBufferWithLength:C_TGS * 8 * sizeof(float) options:MTLResourceStorageModeShared];
    if (!gbuf || !out) {
        fprintf(stderr, "C: buffer allocation failed\n");
        return;
    }
    memset(gbuf.contents, 1, C_GPU_BYTES);
    memset(out.contents, 0, C_TGS * 8 * sizeof(float));

    float *cpu[C_MAX_THREADS];
    for (int i = 0; i < C_MAX_THREADS; i++) {
        cpu[i] = (float *)malloc(C_CPU_BYTES);
        if (!cpu[i]) {
            fprintf(stderr, "C: out of memory\n");
            return;
        }
        memset(cpu[i], 1, C_CPU_BYTES);
    }

    printf("C: 1 GiB GPU stream (best of 3) while CPU threads stream private 256 MB buffers\n");
    printf("\n%11s %12s %12s\n", "CPU thr", "CPU GB/s", "GPU GB/s");
    const int ts[] = {0, 1, 2, 4, 6, 8, 10};
    const uint32_t n4 = (uint32_t)(C_GPU_BYTES / 16);
    for (size_t ti = 0; ti < sizeof ts / sizeof ts[0]; ti++) {
        const int T = ts[ti];
        c_arg args[C_MAX_THREADS];
        pthread_t th[C_MAX_THREADS];
        for (int i = 0; i < T; i++) {
            atomic_init(&args[i].ready, 0);
            atomic_init(&args[i].go, 0);
            atomic_init(&args[i].stop, 0);
            atomic_init(&args[i].bytes, 0);
            args[i].buf = cpu[i];
            args[i].n = C_CPU_BYTES / 4;
            args[i].sink = 0;
            if (pthread_create(&th[i], NULL, c_worker, &args[i]) != 0) {
                fprintf(stderr, "C: pthread_create failed\n");
                return;
            }
        }
        int ready = 0;
        while (ready < T) {
            ready = 0;
            for (int i = 0; i < T; i++) ready += atomic_load_explicit(&args[i].ready, memory_order_acquire);
        }
        for (int i = 0; i < T; i++) atomic_store_explicit(&args[i].go, 1, memory_order_release);

        double best_gpu = 0, best_cpu = 0;
        for (int rep = 0; rep < 3; rep++) {
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            encode_read(cb, p, gbuf, n4, out, C_TGS, C_TG, 1);
            uint64_t b0 = 0;
            for (int i = 0; i < T; i++) b0 += atomic_load_explicit(&args[i].bytes, memory_order_relaxed);
            const double t0 = now_s();
            [cb commit];
            [cb waitUntilCompleted];
            const double t1 = now_s();
            uint64_t b1 = 0;
            for (int i = 0; i < T; i++) b1 += atomic_load_explicit(&args[i].bytes, memory_order_relaxed);
            const double gpu_gbs = (double)C_GPU_BYTES / (cb.GPUEndTime - cb.GPUStartTime) / 1e9;
            const double cpu_gbs = T > 0 ? (double)(b1 - b0) / (t1 - t0) / 1e9 : 0.0;
            if (gpu_gbs > best_gpu) {
                best_gpu = gpu_gbs;
                best_cpu = cpu_gbs;
            }
        }

        for (int i = 0; i < T; i++) atomic_store_explicit(&args[i].stop, 1, memory_order_release);
        for (int i = 0; i < T; i++) pthread_join(th[i], NULL);
        printf("%11d %12.1f %12.1f\n", T, best_cpu, best_gpu);
    }
    for (int i = 0; i < C_MAX_THREADS; i++) free(cpu[i]);
}

static void usage(void) { fprintf(stderr, "usage: slcprobe [--only A|B|C]\n"); }

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *only = NULL;
        for (int i = 1; i < argc; i++) {
            if (!strcmp(argv[i], "--only") && i + 1 < argc) {
                only = argv[++i];
            } else {
                usage();
                return 2;
            }
        }
        if (only && strcmp(only, "A") && strcmp(only, "B") && strcmp(only, "C")) {
            usage();
            return 2;
        }
        mach_timebase_info(&g_tb);
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) {
            fprintf(stderr, "no Metal device\n");
            return 1;
        }
        g_queue = [g_dev newCommandQueue];
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:@"bench/probes/slcprobe.metal"
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) {
            fprintf(stderr, "read bench/probes/slcprobe.metal: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.languageVersion = MTLLanguageVersion3_2;
        g_lib = [g_dev newLibraryWithSource:src options:opt error:&err];
        if (!g_lib) {
            fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        printf("device: %s, unified=%d\n", g_dev.name.UTF8String, g_dev.hasUnifiedMemory);
        if (!only || !strcmp(only, "A")) run_a();
        if (!only || !strcmp(only, "B")) run_b();
        if (!only || !strcmp(only, "C")) run_c();
    }
    return 0;
}
