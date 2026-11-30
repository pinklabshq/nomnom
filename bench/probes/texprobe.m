// texprobe.m - the same bytes read from a private MTLBuffer and from a private RGBA32Uint texture
// with allowGPUOptimizedContents, both filled by a blit from one shared staging buffer (kernels:
// texprobe.metal). Run from the repository root (it reads bench/probes/texprobe.metal).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NT 262144u
#define WIDTH 4096u
#define ROW 65536u

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLBuffer> out;

static void die(const char *msg) {
    fprintf(stderr, "%s\n", msg);
    exit(1);
}

static id<MTLComputePipelineState> pipe_for(id<MTLLibrary> lib, const char *name) {
    NSError *err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&err] : nil;
    if (!p) {
        fprintf(stderr, "pipeline %s: %s\n", name, err ? err.localizedDescription.UTF8String : "missing");
        exit(1);
    }
    return p;
}

static void submit(id<MTLComputePipelineState> p, void (^bind)(id<MTLComputeCommandEncoder>)) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    bind(e);
    [e dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

static double
median_gbs(id<MTLComputePipelineState> p, void (^bind)(id<MTLComputeCommandEncoder>), uint64_t bytes, int reps) {
    double *t = malloc((size_t)reps * sizeof *t);
    if (!t) die("out of memory");
    for (int it = -1; it < reps; it++) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p];
        bind(e);
        [e dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (it >= 0) t[it] = cb.GPUEndTime - cb.GPUStartTime;
    }
    for (int i = 1; i < reps; i++) {
        double v = t[i];
        int j = i;
        while (j > 0 && t[j - 1] > v) {
            t[j] = t[j - 1];
            j--;
        }
        t[j] = v;
    }
    double med = t[reps / 2];
    free(t);
    return bytes / med / 1e9;
}

static uint32_t checksum(id<MTLComputePipelineState> p, void (^bind)(id<MTLComputeCommandEncoder>)) {
    submit(p, bind);
    const uint32_t *v = (const uint32_t *)out.contents;
    uint32_t s = 0;
    for (uint32_t i = 0; i < NT; i++) s ^= v[i];
    return s;
}

static id<MTLBuffer> fill_buffer(id<MTLBuffer> stage, uint64_t bytes) {
    id<MTLBuffer> buf = [dev newBufferWithLength:(NSUInteger)bytes options:MTLResourceStorageModePrivate];
    if (!buf) die("buffer allocation failed");
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b copyFromBuffer:stage sourceOffset:0 toBuffer:buf destinationOffset:0 size:(NSUInteger)bytes];
    [b endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return buf;
}

static id<MTLTexture> fill_texture(id<MTLBuffer> stage, uint64_t bytes, uint32_t height) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Uint
                                                                                 width:WIDTH
                                                                                height:height
                                                                             mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModePrivate;
    d.allowGPUOptimizedContents = YES;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:d];
    if (!tex) die("texture allocation failed");
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b copyFromBuffer:stage
               sourceOffset:0
          sourceBytesPerRow:ROW
        sourceBytesPerImage:(NSUInteger)bytes
                 sourceSize:MTLSizeMake(WIDTH, height, 1)
                  toTexture:tex
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
    if ([b respondsToSelector:@selector(optimizeContentsForGPUAccess:)]) [b optimizeContentsForGPUAccess:tex];
    [b endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return tex;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        NSString *file = @"~/models/inkling-2-mini/model.safetensors";
        uint64_t offset = 4ull << 30;
        uint32_t mb = 1024;
        int reps = 10;
        for (int i = 1; i < argc; i++) {
            if (!strcmp(argv[i], "--file") && i + 1 < argc) {
                file = [NSString stringWithUTF8String:argv[++i]];
            } else if (!strcmp(argv[i], "--offset") && i + 1 < argc) {
                offset = strtoull(argv[++i], NULL, 0);
            } else if (!strcmp(argv[i], "--mb") && i + 1 < argc) {
                mb = (uint32_t)strtoul(argv[++i], NULL, 0);
            } else if (!strcmp(argv[i], "--reps") && i + 1 < argc) {
                reps = atoi(argv[++i]);
            } else {
                fprintf(stderr, "usage: %s [--file PATH] [--offset BYTES] [--mb N] [--reps N]\n", argv[0]);
                return 2;
            }
        }
        if (mb < 1) die("--mb must be at least 1");
        if (reps < 1) reps = 1;
        offset &= ~16383ull;
        const uint64_t bytes = (uint64_t)mb << 20;
        const uint32_t height = mb * 16;
        const uint32_t n = (uint32_t)(bytes / 16);

        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:@"bench/probes/texprobe.metal"
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) {
            fprintf(stderr, "read bench/probes/texprobe.metal: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.languageVersion = MTLLanguageVersion3_2;
        opt.mathMode = MTLMathModeFast;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
        if (!lib) {
            fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        id<MTLComputePipelineState> p_buf = pipe_for(lib, "buf_sum");
        id<MTLComputePipelineState> p_tex = pipe_for(lib, "tex_sum");
        out = [dev newBufferWithLength:NT * sizeof(uint32_t) options:MTLResourceStorageModeShared];

        id<MTLBuffer> stage = [dev newBufferWithLength:(NSUInteger)bytes options:MTLResourceStorageModeShared];
        if (!stage) die("staging allocation failed");

        printf("device: %s, %s, offset %llu, %u MB, %d reps\n", dev.name.UTF8String,
               file.stringByExpandingTildeInPath.UTF8String, (unsigned long long)offset, mb, reps);

        const char *names[2] = {"weights", "zeros"};
        uint32_t sum_buf = 0, sum_tex = 0;
        for (int s = 0; s < 2; s++) {
            if (s == 0) {
                int fd = open(file.stringByExpandingTildeInPath.fileSystemRepresentation, O_RDONLY);
                if (fd < 0) {
                    perror(file.stringByExpandingTildeInPath.UTF8String);
                    return 1;
                }
                ssize_t got = pread(fd, stage.contents, (size_t)bytes, (off_t)offset);
                if (got < 0) {
                    perror("pread");
                    return 1;
                }
                close(fd);
                if ((uint64_t)got != bytes) {
                    fprintf(stderr, "pread %lld of %llu bytes at %llu\n", (long long)got, (unsigned long long)bytes,
                            (unsigned long long)offset);
                    return 1;
                }
            } else {
                memset(stage.contents, 0, (size_t)bytes);
            }

            id<MTLBuffer> buf = fill_buffer(stage, bytes);
            double bgb = median_gbs(
                p_buf,
                ^(id<MTLComputeCommandEncoder> e) {
                    [e setBuffer:buf offset:0 atIndex:0];
                    [e setBuffer:out offset:0 atIndex:1];
                    [e setBytes:&n length:4 atIndex:2];
                },
                bytes, reps);
            uint32_t cbuf = checksum(p_buf, ^(id<MTLComputeCommandEncoder> e) {
                [e setBuffer:buf offset:0 atIndex:0];
                [e setBuffer:out offset:0 atIndex:1];
                [e setBytes:&n length:4 atIndex:2];
            });
            printf("texprobe %s buffer %u MB median %.1f GB/s\n", names[s], mb, bgb);

            id<MTLTexture> tex = fill_texture(stage, bytes, height);
            double tgb = median_gbs(
                p_tex,
                ^(id<MTLComputeCommandEncoder> e) {
                    [e setTexture:tex atIndex:0];
                    [e setBuffer:out offset:0 atIndex:1];
                    [e setBytes:&n length:4 atIndex:2];
                },
                bytes, reps);
            uint32_t ctex = checksum(p_tex, ^(id<MTLComputeCommandEncoder> e) {
                [e setTexture:tex atIndex:0];
                [e setBuffer:out offset:0 atIndex:1];
                [e setBytes:&n length:4 atIndex:2];
            });
            printf("texprobe %s texture %u MB median %.1f GB/s\n", names[s], mb, tgb);

            if (s == 0) {
                sum_buf = cbuf;
                sum_tex = ctex;
            }
        }
        printf("texprobe checksum weights %s (buffer %08x texture %08x)\n", sum_buf == sum_tex ? "MATCH" : "MISMATCH",
               sum_buf, sum_tex);
    }
    return 0;
}
