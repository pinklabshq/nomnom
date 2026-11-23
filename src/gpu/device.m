#include "gpu/device.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifdef NN_HAVE_METALLIB
extern const unsigned char nn_metallib_data[];
extern const size_t nn_metallib_len;
#endif

static int load_library(nn_gpu_t *g, char *err, size_t errsz) {
    NSError *nserr = nil;
#ifdef NN_HAVE_METALLIB
    dispatch_data_t data =
        dispatch_data_create(nn_metallib_data, nn_metallib_len, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    g->lib = [g->dev newLibraryWithData:data error:&nserr];
    if (g->lib) return 0;
#endif
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeFast;
    opts.languageVersion = MTLLanguageVersion3_2; /* bfloat needs 3.1; matches the offline -std=metal3.2 */
    NSString *msl = [[NSString alloc] initWithBytesNoCopy:(void *)nn_kernels_msl
                                                   length:nn_kernels_msl_len
                                                 encoding:NSUTF8StringEncoding
                                             freeWhenDone:NO];
    nserr = nil;
    g->lib = [g->dev newLibraryWithSource:msl options:opts error:&nserr];
    if (!g->lib) {
        snprintf(err, errsz, "Metal kernels failed to compile:\n%s",
                 nserr.localizedDescription.UTF8String ? nserr.localizedDescription.UTF8String : "?");
        return -1;
    }
    return 0;
}

int nn_gpu_init(nn_gpu_t **out, char *err, size_t errsz) {
    *out = NULL;
    nn_gpu_t *g = calloc(1, sizeof *g);
    g->dev = MTLCreateSystemDefaultDevice();
    if (!g->dev) {
        snprintf(err, errsz, "no Metal device");
        free(g);
        return -1;
    }
    g->queue = [g->dev newCommandQueue];
    if (!g->queue) {
        snprintf(err, errsz, "command queue creation failed");
        free(g);
        return -1;
    }

    if (load_library(g, err, errsz) != 0) {
        free(g);
        return -1;
    }
    g->pipes = [NSMutableDictionary new];
    *out = g;
    return 0;
}

void nn_gpu_free(nn_gpu_t *g) {
    if (!g) return;
    g->pipes = nil;
    g->lib = nil;
    g->queue = nil;
    g->dev = nil;
    free(g);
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
    for (int i = 0; i < n; i++) {
        if (fcs[i].is_bool) {
            bool b = fcs[i].value != 0;
            [cv setConstantValue:&b type:MTLDataTypeBool atIndex:(NSUInteger)fcs[i].index];
        } else {
            int32_t v = fcs[i].value;
            [cv setConstantValue:&v type:MTLDataTypeInt atIndex:(NSUInteger)fcs[i].index];
        }
    }
    if ([g->lib.functionNames containsObject:name]) {
        /* Metal specializes a function even when a required constant has no value */
        for (MTLFunctionConstant *c in [g->lib newFunctionWithName:name].functionConstantsDictionary.allValues) {
            int set = !c.required;
            for (int i = 0; i < n; i++) set |= (NSUInteger)fcs[i].index == c.index;
            if (!set) {
                fprintf(stderr, "nomnom: kernel %s: function constant %s has no value\n", fn, c.name.UTF8String);
                return NULL;
            }
        }
        f = [g->lib newFunctionWithName:name constantValues:cv error:&e];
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

id<MTLBuffer> nn_gpu_wrap(nn_gpu_t *g, const void *p, size_t len) {
    const size_t page = (size_t)getpagesize();
    if (!p || (uintptr_t)p % page || len == 0) return nil;
    const size_t n = (len + page - 1) / page * page;
    if (n > g->dev.maxBufferLength) return nil;
    return [g->dev newBufferWithBytesNoCopy:(void *)p
                                     length:n
                                    options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                deallocator:nil];
}

id<MTLBuffer> nn_gpu_alloc(nn_gpu_t *g, size_t len, int priv) {
    if (len == 0) len = 16;
    if (len > g->dev.maxBufferLength) return nil;
    id<MTLBuffer> b = [g->dev newBufferWithLength:len
                                          options:priv ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared];
    if (b && !priv) memset(b.contents, 0, len);
    return b;
}

id nn_gpu_residency_new(nn_gpu_t *g, NSArray<id<MTLBuffer>> *bufs, char *err, size_t errsz) {
    if (@available(macOS 15.0, *)) {
        MTLResidencySetDescriptor *d = [MTLResidencySetDescriptor new];
        d.initialCapacity = bufs.count;
        NSError *e = nil;
        id<MTLResidencySet> set = [g->dev newResidencySetWithDescriptor:d error:&e];
        if (!set) {
            snprintf(err, errsz, "residency set: %s", e ? e.localizedDescription.UTF8String : "?");
            return nil;
        }
        for (id<MTLBuffer> b in bufs) [set addAllocation:b];
        [set commit];
        [set requestResidency];
        [g->queue addResidencySet:set];
        return set;
    }
    return [NSNull null];
}

void nn_gpu_residency_free(nn_gpu_t *g, id set) {
    if (@available(macOS 15.0, *)) {
        if ([set conformsToProtocol:@protocol(MTLResidencySet)]) {
            id<MTLResidencySet> s = set;
            [g->queue removeResidencySet:s];
            [s endResidency];
            [s removeAllAllocations];
        }
    }
}
