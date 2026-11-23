/* t_kernel_list - print every kernel entry point the compiled Metal library exposes, one per line;
 * the coverage gate (tests/check_kernels.sh) checks them against the source and tests/kernels.txt.
 * Exits non-zero when the source fails to compile. */
#import <Metal/Metal.h>
#include "gpu/device.h"

#include <stdio.h>
#include <stdlib.h>

int main(void) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
        fprintf(stderr, "no Metal device\n");
        return 1;
    }
    NSError *e = nil;
    NSString *src = [[NSString alloc] initWithBytesNoCopy:(void *)nn_kernels_msl
                                                   length:nn_kernels_msl_len
                                                 encoding:NSUTF8StringEncoding
                                             freeWhenDone:NO];
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&e];
    if (!lib) {
        fprintf(stderr, "kernels failed to compile:\n%s\n",
                e.localizedDescription.UTF8String ? e.localizedDescription.UTF8String : "?");
        return 1;
    }
    NSMutableArray<NSString *> *names = [lib.functionNames mutableCopy];
    [names sortUsingSelector:@selector(compare:)];
    for (NSString *n in names) printf("%s\n", n.UTF8String);
    return 0;
}
