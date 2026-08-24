#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <string.h>
#include <time.h>
#include "nomnom/nomnom.h"

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static uint16_t lcg16(uint32_t *s) { *s = *s * 1664525u + 1013904223u; return (uint16_t)(*s >> 16); }

static int cmd_selftest(void) {
    nn_gates_t g;
    if (nn_run_gates(&g) != 0) { fprintf(stderr, "SELFTEST FAILED (%d gates failed)\n", g.failed); return 1; }
    printf("selftest OK: %d/%d gates passed | backend=%s\n", g.passed, g.passed + g.failed, nn_backend());
    return 0;
}

static int cmd_bench(void) {
    enum { IN = 1024, OUT = 1024, REPS = 200 };
    static float x[IN], y[OUT];
    static uint16_t W[IN * OUT];
    uint32_t s = 42u;
    for (int i = 0; i < IN; i++)      x[i] = (float)((int)(lcg16(&s) % 2000u) - 1000) / 997.0f;
    for (int i = 0; i < IN * OUT; i++) {
        uint16_t h = lcg16(&s);
        /* random 16-bit patterns sometimes form bf16 NaN/Inf (exp=0xFF);
           fold them back into the finite range so the checksum stays meaningful */
        if ((h & 0x7F80u) == 0x7F80u) h ^= 0x4000u;
        W[i] = h;
    }

    const double t0 = now_s();
    for (int r = 0; r < REPS; r++) nn_matmul_bf16(y, x, W, IN, OUT);
    const double dt = now_s() - t0;

    const double gb = (double)REPS * IN * OUT * sizeof(uint16_t) / 1e9;
    printf("backend=%s  bf16 matmul %dx%d x%d\n", nn_backend(), IN, OUT, REPS);
    printf("%.1f ms total | %.2f GB/s weight-stream rate\n", dt * 1e3, gb / dt);
    printf("checksum y[0]=%.6f (must be identical on every machine)\n", y[0]);
    return 0;
}

static int cmd_index(const char *path) {
    nn_st_index_t ix;
    char err[4096];
    double t0, dt;

    err[0] = '\0';
    t0 = now_s();
    if (nn_st_open(&ix, path, err, sizeof err) != 0) {
        fprintf(stderr, "index FAILED: %s\n", err);
        return 1;
    }
    dt = now_s() - t0;
    printf("indexed %zu tensors from %s in %.1f ms\n", ix.n_tensors, path, dt * 1e3);
    printf("header bytes read: %llu of %llu-byte file (weights untouched)\n",
           (unsigned long long)nn_st_bytes_read(&ix),
           (unsigned long long)ix.file_size);
    nn_st_close(&ix);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "selftest") == 0) return cmd_selftest();
    if (argc >= 2 && strcmp(argv[1], "bench") == 0)    return cmd_bench();
    if (argc >= 3 && strcmp(argv[1], "index") == 0)    return cmd_index(argv[2]);
    printf("nomnom %s - om nom nom, disk-first LLM inference (PinkLabs HQ)\n", NOMNOM_VERSION);
    printf("usage: nomnom selftest | bench | index <model.safetensors>\nbackend: %s\n",
           nn_backend());
    return 0;
}
