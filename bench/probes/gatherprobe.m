// gatherprobe.m - how fast scattered expert-sized reads stream, against one sequential stream:
//   (1) sequential: 1 GiB contiguous in one dispatch
//   (2) scattered chunks: 4.48, 2.99 and 1.49 MB chunks, 8 and 16 of them at random 16 KB-aligned
//       offsets across the whole buffer set, all in one dispatch, against the same total bytes placed
//       back to back (so the ratio separates scatter from chunk size)
//   (3) dispatch ramp: 0.25 .. 64 MB contiguous regions, one dispatch per command buffer and ten
//       such dispatches back to back in one command buffer, reported per dispatch
//   (4) start alignment: scattered 2.99 MB chunks starting at 16 KB, +4 KB and +256 B
//   (5) --file FILE: the same reading out of a real checkpoint shard wrapped with newBufferWithBytesNoCopy
// Each threadgroup reads a contiguous 16 KB span of one chunk with 256 threads x 4 uint4 (coalesced
// 512 B per simdgroup per load, 4 loads in flight per thread), and writes once per simdgroup so the
// loads are not eliminated. Time is the command buffer's GPUEndTime - GPUStartTime, best of 5 after
// 2 warm-ups. Run from the repository root (it reads bench/probes/gatherprobe.metal).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MAXBUF 16
#define MAXDESC 32
#define MAXOFF 16
#define BPTG 16384u
#define TG 256u

typedef struct {
    uint32_t buf, pad;
    uint64_t base, bytes, start, ntgs;
} gp_chunk;

typedef struct {
    gp_chunk ch[MAXDESC];
    uint32_t n;
} gp_dispatch;

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static id<MTLComputePipelineState> pstate;
static id<MTLBuffer> bufs[MAXBUF];
static uint32_t nbuf;
static uint64_t bufbytes;
static id<MTLBuffer> outbuf;

static double now_s(void) { return (double)clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) * 1e-9; }

static void die(const char *msg) {
    fprintf(stderr, "%s\n", msg);
    exit(1);
}

static id<MTLComputePipelineState> pipe_for(const char *name) {
    NSError *err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&err] : nil;
    if (!p) {
        fprintf(stderr, "pipeline %s: %s\n", name, err ? err.localizedDescription.UTF8String : "missing");
        exit(1);
    }
    return p;
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ull;

static uint64_t rnd64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return rng_state = x;
}

static uint64_t rnd_off(uint64_t bytes) { return (rnd64() % ((bufbytes * nbuf - bytes) / 16384 + 1)) * 16384; }

static void set_range(gp_chunk *c, uint64_t off, uint64_t bytes) {
    uint32_t b = (uint32_t)(off / bufbytes);
    uint64_t o = off % bufbytes;
    if (o + bytes > bufbytes) {
        b++;
        o = 0;
        if (b >= nbuf) {
            b = nbuf - 1;
            o = bufbytes - bytes;
        }
    }
    memset(c, 0, sizeof *c);
    c->buf = b;
    c->base = o;
    c->bytes = bytes;
}

static void set_range_shift(gp_chunk *c, uint64_t off, uint64_t bytes, uint64_t shift) {
    uint32_t b = (uint32_t)(off / bufbytes);
    uint64_t o = off % bufbytes;
    if (b >= nbuf) b = nbuf - 1;
    if (o + bytes + shift > bufbytes) o = bufbytes - bytes - shift;
    memset(c, 0, sizeof *c);
    c->buf = b;
    c->base = o + shift;
    c->bytes = bytes;
}

/* GPU time of one command buffer holding nd dispatches, best of 5 after 2 warm-ups */
static double run_dispatches(const gp_dispatch *ds, uint32_t nd, id<MTLBuffer> outp) {
    double best = 1e9;
    for (int it = -2; it < 5; it++) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:pstate];
        for (uint32_t i = 0; i < MAXBUF; i++) [e setBuffer:(i < nbuf ? bufs[i] : bufs[0]) offset:0 atIndex:i];
        [e setBuffer:outp offset:0 atIndex:19];
        uint32_t bptg = BPTG;
        [e setBytes:&bptg length:4 atIndex:18];
        for (uint32_t d = 0; d < nd; d++) {
            gp_chunk ch[MAXDESC];
            uint32_t n = ds[d].n;
            uint64_t total = 0;
            memcpy(ch, ds[d].ch, sizeof(gp_chunk) * n);
            for (uint32_t i = 0; i < n; i++) {
                ch[i].start = total;
                ch[i].ntgs = (ch[i].bytes + BPTG - 1) / BPTG;
                total += ch[i].ntgs;
            }
            [e setBytes:ch length:sizeof(gp_chunk) * n atIndex:16];
            [e setBytes:&n length:4 atIndex:17];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)total, 1, 1) threadsPerThreadgroup:MTLSizeMake(TG, 1, 1)];
        }
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        double t = cb.GPUEndTime - cb.GPUStartTime;
        if (it >= 0 && t < best) best = t;
    }
    return best;
}

static double report_line(const char *what, const gp_dispatch *d, uint64_t bytes) {
    double t = run_dispatches(d, 1, outbuf);
    printf("  %-26s %8.2f MB %9.1f us %6.1f GB/s\n", what, bytes / 1e6, t * 1e6, bytes / t / 1e9);
    return t;
}

static int parse_offsets(const char *s, uint64_t *o, int max) {
    int n = 0;
    while (*s) {
        char *end = NULL;
        unsigned long long v = strtoull(s, &end, 0);
        if (end == s || n == max) return -1;
        o[n++] = (uint64_t)v;
        s = end;
        while (*s == ',' || *s == ' ') s++;
    }
    return n;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        double gb = 12.0;
        const char *file = NULL;
        uint64_t offs[MAXOFF];
        int noffs = 0;
        uint64_t chunk = 2985984;
        for (int i = 1; i < argc; i++) {
            if (!strcmp(argv[i], "--gb") && i + 1 < argc) {
                gb = atof(argv[++i]);
            } else if (!strcmp(argv[i], "--file") && i + 1 < argc) {
                file = argv[++i];
            } else if (!strcmp(argv[i], "--chunk") && i + 1 < argc) {
                chunk = strtoull(argv[++i], NULL, 0);
            } else if (!strcmp(argv[i], "--offsets") && i + 1 < argc) {
                noffs = parse_offsets(argv[++i], offs, MAXOFF);
                if (noffs < 0) die("--offsets: bad list");
            } else {
                fprintf(stderr, "usage: %s [--gb N] [--file FILE --offsets LIST --chunk BYTES]\n", argv[0]);
                return 1;
            }
        }

        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:@"bench/probes/gatherprobe.metal"
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) {
            fprintf(stderr, "read bench/probes/gatherprobe.metal: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.languageVersion = MTLLanguageVersion3_2;
        opt.mathMode = MTLMathModeFast;
        lib = [dev newLibraryWithSource:src options:opt error:&err];
        if (!lib) {
            fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        printf("device: %s\n", dev.name.UTF8String);
        pstate = pipe_for("gp_read");

        if (file) {
            if (noffs <= 0) die("--file needs --offsets");
            if (chunk % 16) die("--chunk must be a multiple of 16");
            int fd = open(file, O_RDONLY);
            if (fd < 0) {
                perror(file);
                return 1;
            }
            struct stat st;
            if (fstat(fd, &st) != 0) {
                perror("fstat");
                return 1;
            }
            uint64_t len = (uint64_t)st.st_size;
            void *map = mmap(NULL, (size_t)len, PROT_READ, MAP_PRIVATE, fd, 0);
            if (map == MAP_FAILED) {
                perror("mmap");
                return 1;
            }
            size_t page = (size_t)getpagesize();
            uint64_t piece = 1ull << 30;
            if (dev.maxBufferLength < piece) piece = (uint64_t)dev.maxBufferLength / page * page;
            nbuf = (uint32_t)((len + piece - 1) / piece);
            if (nbuf > MAXBUF) {
                fprintf(stderr, "%s: %u pieces of <= %.2f GB do not fit in %u buffers\n", file, nbuf, piece / 1e9,
                        MAXBUF);
                return 1;
            }
            uint64_t plen[MAXBUF];
            for (uint32_t i = 0; i < nbuf; i++) {
                uint64_t off = (uint64_t)i * piece;
                uint64_t pl = (len - off < piece ? len - off : piece) / page * page;
                plen[i] = pl;
                bufs[i] = pl ? [dev newBufferWithBytesNoCopy:(char *)map + off
                                                      length:(NSUInteger)pl
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:nil]
                             : nil;
            }
            if (!bufs[0]) die("newBufferWithBytesNoCopy failed");
            for (uint32_t i = 0; i < nbuf; i++)
                if (!bufs[i]) bufs[i] = bufs[0];
            gp_dispatch d;
            memset(&d, 0, sizeof d);
            uint64_t total = 0;
            for (int k = 0; k < noffs; k++) {
                if (offs[k] % 16) die("--offsets must be 16-byte aligned");
                uint64_t o = offs[k], rem = chunk;
                if (o + rem > len) die("chunk runs past the end of the file");
                while (rem) {
                    if (d.n == MAXDESC) die("too many chunk pieces");
                    uint32_t pbidx = (uint32_t)(o / piece);
                    uint64_t po = o % piece;
                    uint64_t take = (piece - po < rem ? piece - po : rem);
                    if (po + take > plen[pbidx]) die("chunk reaches past the mapped pieces (file tail)");
                    gp_chunk *c = &d.ch[d.n++];
                    memset(c, 0, sizeof *c);
                    c->buf = pbidx;
                    c->base = po;
                    c->bytes = take;
                    o += take;
                    rem -= take;
                }
                total += chunk;
            }
            outbuf = [dev newBufferWithLength:1u << 20 options:MTLResourceStorageModeShared];
            printf("file: %s, %.2f GB, %u pieces of <= %.2f GB (%zu B pages)\n", file, len / 1e9, nbuf, piece / 1e9,
                   page);
            printf("\n(5) real file, %d chunks of %.2f MB in one dispatch\n", noffs, chunk / 1e6);
            printf("  %-10s %10s %8s\n", "chunks", "GB/s", "us");
            double t = run_dispatches(&d, 1, outbuf);
            printf("  %-10d %10.1f %8.1f   (%u descriptors, %.2f MB)\n", noffs, total / t / 1e9, t * 1e6, d.n,
                   total / 1e6);
            return 0;
        }

        bufbytes = 1ull << 30;
        if (dev.maxBufferLength < bufbytes) bufbytes = (uint64_t)dev.maxBufferLength & ~16383ull;
        uint64_t want = (uint64_t)(gb * (double)(1ull << 30));
        nbuf = (uint32_t)((want + bufbytes - 1) / bufbytes);
        if (nbuf < 1) nbuf = 1;
        if (nbuf > MAXBUF) {
            nbuf = MAXBUF;
            fprintf(stderr, "note: buffer set capped at %u x %.2f GB\n", MAXBUF, bufbytes / 1e9);
        }
        double tf = now_s();
        for (uint32_t i = 0; i < nbuf; i++) {
            bufs[i] = [dev newBufferWithLength:(NSUInteger)bufbytes options:MTLResourceStorageModeShared];
            if (!bufs[i]) die("buffer allocation failed");
            memset(bufs[i].contents, 0x5a, (size_t)bufbytes);
        }
        double fill = now_s() - tf;
        outbuf = [dev newBufferWithLength:8u << 20 options:MTLResourceStorageModeShared];
        printf("buffers: %u x %.2f GB shared, %.1f GB total, filled in %.0f ms (%.1f GB/s CPU)\n", nbuf, bufbytes / 1e9,
               nbuf * bufbytes / 1e9, fill * 1e3, nbuf * bufbytes / fill / 1e9);

        printf("\n(1) sequential read, one dispatch\n");
        uint64_t seq = bufbytes < (1ull << 30) ? bufbytes : (1ull << 30);
        gp_dispatch d1;
        memset(&d1, 0, sizeof d1);
        d1.n = 1;
        set_range(&d1.ch[0], 0, seq);
        report_line("contiguous, one buffer", &d1, seq);

        printf("\n(2) scattered chunks in one dispatch, 256 threads x %u KB per threadgroup\n", BPTG >> 10);
        printf("  %-9s %2s %10s %8s %10s %8s %6s\n", "chunk", "n", "scat GB/s", "us", "seq GB/s", "us", "t_s/t_q");
        const uint64_t csize[3] = {4478976, 2985984, 1492992};
        for (int si = 0; si < 3; si++) {
            for (int ni = 0; ni < 2; ni++) {
                uint32_t n = ni ? 16u : 8u;
                uint64_t b = csize[si], total = b * n;
                gp_dispatch sc, sq;
                memset(&sc, 0, sizeof sc);
                memset(&sq, 0, sizeof sq);
                sc.n = n;
                sq.n = n;
                for (uint32_t i = 0; i < n; i++) {
                    set_range(&sc.ch[i], rnd_off(b), b);
                    set_range(&sq.ch[i], (uint64_t)i * b, b);
                }
                double ts = run_dispatches(&sc, 1, outbuf);
                double tq = run_dispatches(&sq, 1, outbuf);
                printf("  %6.2f MB %2u %10.1f %8.1f %10.1f %8.1f %6.2f\n", b / 1e6, n, total / ts / 1e9, ts * 1e6,
                       total / tq / 1e9, tq * 1e6, ts / tq);
            }
        }

        printf("\n(3) dispatch ramp, contiguous regions, one dispatch per command buffer and ten in one\n");
        printf("  %8s %10s %8s %12s %8s\n", "MB", "1x GB/s", "us", "10x us/dsp", "10x GB/s");
        const uint64_t ramp[9] = {1ull << 18, 1ull << 19, 1ull << 20, 1ull << 21, 1ull << 22,
                                  1ull << 23, 1ull << 24, 1ull << 25, 1ull << 26};
        for (int i = 0; i < 9; i++) {
            uint64_t sz = ramp[i];
            gp_dispatch one;
            memset(&one, 0, sizeof one);
            one.n = 1;
            set_range(&one.ch[0], 0, sz);
            double t1 = run_dispatches(&one, 1, outbuf);
            gp_dispatch ten[10];
            for (int j = 0; j < 10; j++) {
                memset(&ten[j], 0, sizeof ten[j]);
                ten[j].n = 1;
                set_range(&ten[j].ch[0], (uint64_t)j * sz, sz);
            }
            double t10 = run_dispatches(ten, 10, outbuf);
            printf("  %8.2f %10.1f %8.1f %12.2f %8.1f\n", sz / 1e6, sz / t1 / 1e9, t1 * 1e6, t10 * 1e6 / 10,
                   10.0 * sz / t10 / 1e9);
        }

        printf("\n(4) start alignment, 8 scattered 2.99 MB chunks\n");
        printf("  %-10s %10s %8s\n", "alignment", "GB/s", "us");
        uint64_t abase[8];
        for (int i = 0; i < 8; i++) abase[i] = rnd_off(2985984);
        const uint64_t shift[3] = {0, 4096, 256};
        const char *const alab[3] = {"16 KB", "+4 KB", "+256 B"};
        for (int v = 0; v < 3; v++) {
            gp_dispatch d;
            memset(&d, 0, sizeof d);
            d.n = 8;
            for (int i = 0; i < 8; i++) set_range_shift(&d.ch[i], abase[i], 2985984, shift[v]);
            double t = run_dispatches(&d, 1, outbuf);
            printf("  %-10s %10.1f %8.1f\n", alab[v], 8.0 * 2985984 / t / 1e9, t * 1e6);
        }
    }
    return 0;
}
