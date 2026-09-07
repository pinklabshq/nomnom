#include "device.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

typedef struct { const char *name; const char *src; size_t len; } nn_kernel_unit_t;
extern const nn_kernel_unit_t nn_kernel_units[];
extern const int nn_kernel_unit_count;
#ifdef NN_HAVE_METALLIB
extern const unsigned char nn_metallib_data[];
extern const size_t nn_metallib_len;
#endif

static double now_ms(void) { return (double)clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) * 1e-6; }

uint32_t nn_gpu_page_size(void) { return (uint32_t)sysconf(_SC_PAGESIZE); }

static int load_libraries(nn_gpu_t *g, char *err, size_t errsz) {
    g->libs = [NSMutableArray new];
    NSError *nserr = nil;
#ifdef NN_HAVE_METALLIB
    dispatch_data_t data = dispatch_data_create(nn_metallib_data, nn_metallib_len, NULL,
                                                DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    id<MTLLibrary> lib = [g->dev newLibraryWithData:data error:&nserr];
    if (lib) { [g->libs addObject:lib]; return 0; }
#endif
    g->lib_from_source = 1;
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeFast;
    int bad = 0;
    for (int i = 0; i < nn_kernel_unit_count; i++) {
        NSString *msl = [[NSString alloc] initWithBytesNoCopy:(void *)nn_kernel_units[i].src
                                                      length:nn_kernel_units[i].len
                                                    encoding:NSUTF8StringEncoding
                                                freeWhenDone:NO];
        nserr = nil;
        id<MTLLibrary> lib = [g->dev newLibraryWithSource:msl options:opts error:&nserr];
        if (!lib) {
            bad++;
            fprintf(stderr, "nomnom: %s failed to compile:\n%s\n", nn_kernel_units[i].name,
                    nserr.localizedDescription.UTF8String ? nserr.localizedDescription.UTF8String : "?");
            continue;
        }
        [g->libs addObject:lib];
    }
    if (g->libs.count == 0) { snprintf(err, errsz, "no Metal kernel unit compiled"); return -1; }
    if (bad) snprintf(err, errsz, "%d kernel unit(s) failed to compile", bad);
    return 0;
}

int nn_gpu_init(nn_gpu_t **out, char *err, size_t errsz) {
    *out = NULL;
    double t0 = now_ms();
    nn_gpu_t *g = calloc(1, sizeof *g);
    g->dev = MTLCreateSystemDefaultDevice();
    if (!g->dev) { snprintf(err, errsz, "no Metal device"); free(g); return -1; }
    g->queue = [g->dev newCommandQueue];
    if (!g->queue) { snprintf(err, errsz, "command queue creation failed"); free(g); return -1; }

    if (load_libraries(g, err, errsz) != 0) { free(g); return -1; }
    g->pipes = [NSMutableDictionary new];
    g->event = [g->dev newSharedEvent];

    if ([g->dev respondsToSelector:@selector(newResidencySetWithDescriptor:error:)]) {
        MTLResidencySetDescriptor *rd = [[MTLResidencySetDescriptor alloc] init];
        rd.label = @"nomnom";
        rd.initialCapacity = 8;
        NSError *rerr = nil;
        g->residency = [g->dev newResidencySetWithDescriptor:rd error:&rerr];
        if (g->residency) [g->queue addResidencySet:g->residency];
    }
    g->init_ms = now_ms() - t0;
    *out = g;
    return 0;
}

void nn_gpu_free(nn_gpu_t *g) {
    if (!g) return;
    g->pipes = nil;
    g->residency = nil;
    g->event = nil;
    g->libs = nil;
    g->queue = nil;
    g->dev = nil;
    free(g);
}

id<MTLComputePipelineState> nn_gpu_pipeline(nn_gpu_t *g, const char *fn) {
    return nn_gpu_pipeline_fc(g, fn, NULL, 0);
}

id<MTLComputePipelineState> nn_gpu_pipeline_fc(nn_gpu_t *g, const char *fn, const nn_fc_t *fcs, int n) {
    NSMutableString *key = [NSMutableString stringWithUTF8String:fn];
    for (int i = 0; i < n; i++) [key appendFormat:@"|%d=%d", fcs[i].index, fcs[i].value];
    id<MTLComputePipelineState> hit = g->pipes[key];
    if (hit) return hit;

    NSError *e = nil;
    id<MTLFunction> f = nil;
    NSString *name = [NSString stringWithUTF8String:fn];
    MTLFunctionConstantValues *cv = [[MTLFunctionConstantValues alloc] init];
    {
        for (int i = 0; i < n; i++) {
            if (fcs[i].is_bool) {
                bool b = fcs[i].value != 0;
                [cv setConstantValue:&b type:MTLDataTypeBool atIndex:(NSUInteger)fcs[i].index];
            } else {
                int32_t v = fcs[i].value;
                [cv setConstantValue:&v type:MTLDataTypeInt atIndex:(NSUInteger)fcs[i].index];
            }
        }
    }
    for (id<MTLLibrary> lib in g->libs) {
        if (![lib.functionNames containsObject:name]) continue;
        f = [lib newFunctionWithName:name constantValues:cv error:&e];
        break;
    }
    if (!f) {
        if (e) fprintf(stderr, "nomnom: kernel %s: %s\n", fn, e.localizedDescription.UTF8String);
        return NULL;
    }
    id<MTLComputePipelineState> p = [g->dev newComputePipelineStateWithFunction:f error:&e];
    if (!p) {
        fprintf(stderr, "nomnom: pipeline %s: %s\n", fn, e ? e.localizedDescription.UTF8String : "?");
        return NULL;
    }
    g->pipes[key] = p;
    return p;
}

int nn_gpu_buffer_from_mmap(nn_gpu_t *g, nn_gpu_buf_t *out, void *bytes, size_t size) {
    size_t page = nn_gpu_page_size();
    if (((uintptr_t)bytes & (page - 1)) != 0) return -1;
    size_t len = (size + page - 1) & ~(page - 1);
    if (len > g->dev.maxBufferLength) return -1;
    id<MTLBuffer> buf = [g->dev newBufferWithBytesNoCopy:bytes
                                                 length:len
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
    if (!buf) return -1;
    buf.label = @"weights (mmap)";
    out->buf = buf; out->size = len;
    nn_gpu_residency_add(g, buf);
    return 0;
}

int nn_gpu_buffer_alloc(nn_gpu_t *g, nn_gpu_buf_t *out, size_t size, const char *label) {
    const size_t page = nn_gpu_page_size();
    size_t aligned = (size + page - 1) & ~(page - 1);
    if (aligned == 0) aligned = page;
    id<MTLBuffer> buf = [g->dev newBufferWithLength:aligned options:MTLResourceStorageModeShared];
    if (!buf) return -1;
    buf.label = [NSString stringWithUTF8String:label];
    out->buf = buf; out->size = aligned;
    nn_gpu_residency_add(g, buf);
    return 0;
}

void nn_gpu_residency_add(nn_gpu_t *g, id<MTLBuffer> buf) {
    if (g->residency) [g->residency addAllocation:buf];
}

void nn_gpu_residency_commit(nn_gpu_t *g) {
    if (!g->residency) return;
    [g->residency commit];
    [g->residency requestResidency];
}
