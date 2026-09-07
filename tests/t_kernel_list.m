/* t_kernel_list - print every kernel entry point the Metal libraries expose,
 * one per line; the coverage gate (tests/check_kernels.sh) checks them against
 * tests/kernels.txt. Exits non-zero when a source file fails to compile. */
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { const char *name; const char *src; size_t len; } nn_kernel_unit_t;
extern const nn_kernel_unit_t nn_kernel_units[];
extern const int nn_kernel_unit_count;

int main(void) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { fprintf(stderr, "no Metal device\n"); return 1; }
    int bad = 0;
    NSMutableArray<NSString *> *names = [NSMutableArray new];
    for (int i = 0; i < nn_kernel_unit_count; i++) {
        NSError *e = nil;
        NSString *src = [[NSString alloc] initWithBytesNoCopy:(void *)nn_kernel_units[i].src
                                                      length:nn_kernel_units[i].len
                                                    encoding:NSUTF8StringEncoding
                                                freeWhenDone:NO];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&e];
        if (!lib) {
            fprintf(stderr, "%s failed to compile:\n%s\n", nn_kernel_units[i].name,
                    e.localizedDescription.UTF8String ? e.localizedDescription.UTF8String : "?");
            bad++;
            continue;
        }
        for (NSString *n in lib.functionNames) [names addObject:n];
    }
    [names sortUsingSelector:@selector(compare:)];
    for (NSString *n in names) printf("%s\n", n.UTF8String);
    return bad ? 1 : 0;
}
