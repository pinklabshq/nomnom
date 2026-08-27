/* Head-to-head: CPU bf16 kernel vs Accelerate at LLM-scale matrix sizes. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>
#include "nomnom/nomnom.h"
#include "mac_accel.h"

static double now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}


int main(void) {
    static int dims[][2] = { {128,192}, {512,512}, {1024,1024}, {2048,2048}, {4096,4096}, {8192,512} };
    const int REP = 40;
    printf("  out x in | CPU ms | ACCEL ms | winner\n");
    for (int d = 0; d < 6; d++) {
        const int out = dims[d][0], in = dims[d][1];
        static float x[1<<22], yc[1<<22], ya[1<<22];
        static uint16_t W[1<<28];
        const size_t nw = (size_t)in * out;
        if (nw > (size_t)1<<24) { printf("skip %d x %d (buf)\n", out, in); continue; }
        for (int i = 0; i < in; i++) x[i] = (float)(i % 13) / 13.0f - 0.5f;
        for (size_t i = 0; i < nw; i++) { uint16_t h=(uint16_t)((i*2654435761u)>>16); if((h&0x7F80)==0x7F80)h^=0x4000; W[i]=h; }
        double t0=now();
        for (int r=0;r<REP;r++) nn_matmul_bf16(yc,x,W,in,out);
        double tc=now()-t0;
        double t1=now();
        for (int r=0;r<REP;r++) nn_matmul_bf16_mac(ya,x,W,in,out);
        double ta=now()-t1;
        printf("%6d x %6d | %6.2f | %6.2f | %s\n", out, in, tc*1e3, ta*1e3,
               ta<tc ? "ACCEL (AMX)" : "cpu-kernel");
    }
    return 0;
}
