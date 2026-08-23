/* Weightless gate suite: runs with no model weights at all, in seconds.
 * These gates prove the CODE. They prove nothing about any checkpoint. */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "nomnom/nomnom.h"

static nn_gates_t *G;

static void gate(const char *name, int ok) {
    if (ok) { G->passed++; printf("PASS  %s\n", name); }
    else    { G->failed++; printf("FAIL  %s\n", name); }
}

static uint32_t st = 12345u;
static uint16_t rnd16(void) { st = st * 1664525u + 1013904223u; return (uint16_t)(st >> 16); }
static float    rxf(uint32_t m) { return (float)((int)(rnd16() % m) - (int)(m / 2)) / 97.0f; }

int nn_run_gates(nn_gates_t *g) {
    G = g; G->passed = 0; G->failed = 0;

    /* gate 1: dot4 vs naive ordered sum, odd length exercises the tail */
    {
        enum { N = 257 };
        static float x[N], w[N];
        double naive = 0.0;
        for (int i = 0; i < N; i++) { x[i] = rxf(1997u); w[i] = rxf(2003u); }
        for (int i = 0; i < N; i++) naive += (double)x[i] * (double)w[i];
        const float got = nn_dot4(x, w, N);
        gate("dot4 n=257 vs naive", fabsf(got - (float)naive) <= 1e-5f * (fabsf((float)naive) + 1e-30f));
    }

    /* gate 2: rmsnorm hand fixture x={3,4}, unweighted */
    {
        float x[2] = { 3.0f, 4.0f }, out[2];
        nn_rmsnorm(out, x, NULL, 2, 1e-5f);
        const double inv = 1.0 / sqrt((9.0 + 16.0) / 2.0 + 1e-5);
        gate("rmsnorm fixture {3,4}",
             fabsf(out[0] - (float)(3.0 * inv)) < 1e-5f &&
             fabsf(out[1] - (float)(4.0 * inv)) < 1e-5f);
    }

    /* gate 3: bf16 widen semantics: 0x3F80=+1.0, 0xBF80=-1.0 sum to zero */
    {
        float x[2] = { 1.0f, 1.0f }, y[1];
        const uint16_t W[2] = { 0x3F80u, 0xBF80u };
        nn_matmul_bf16_scalar(y, x, W, 2, 1);
        gate("bf16 widen (+1)+(-1)=0", fabsf(y[0]) < 1e-6f);
    }

    /* gate 4: matmul vs independent f64 reference */
    {
        enum { IN = 130, OUT = 7 };
        static float x[IN], y[OUT], Wf[IN * OUT];
        static uint16_t W[IN * OUT];
        for (int i = 0; i < IN; i++) x[i] = rxf(409u);
        for (int i = 0; i < IN * OUT; i++) {
            union { uint32_t u; float f; } v;
            W[i] = rnd16(); v.u = (uint32_t)W[i] << 16; Wf[i] = v.f;
        }
        nn_matmul_bf16_scalar(y, x, W, IN, OUT);
        int ok = 1;
        for (int o = 0; o < OUT && ok; o++) {
            double acc = 0.0;
            for (int i = 0; i < IN; i++) acc += (double)Wf[o * IN + i] * (double)x[i];
            if (fabsf(y[o] - (float)acc) > 1e-4f * (fabsf((float)acc) + 1.0f)) ok = 0;
        }
        gate("matmul_bf16 vs f64 reference", ok);
    }

    /* gate 5: dispatched backend is BIT-IDENTICAL to the scalar reference */
    {
        enum { IN = 333, OUT = 17 };
        static float x[IN], yr[OUT], ym[OUT];
        static uint16_t W[IN * OUT];
        for (int i = 0; i < IN; i++)      x[i] = rxf(997u);
        for (int i = 0; i < IN * OUT; i++) W[i] = rnd16();
        nn_matmul_bf16_scalar(yr, x, W, IN, OUT);
        nn_matmul_bf16(ym, x, W, IN, OUT);
        gate("cross-backend bit-identity", memcmp(yr, ym, sizeof yr) == 0);
    }

    /* gate 6: determinism across repeated runs */
    {
        enum { IN = 64, OUT = 8 };
        static float x[IN], y1[OUT], y2[OUT];
        static uint16_t W[IN * OUT];
        for (int i = 0; i < IN; i++)       x[i] = rxf(251u);
        for (int i = 0; i < IN * OUT; i++) W[i] = rnd16();
        nn_matmul_bf16(y1, x, W, IN, OUT);
        nn_matmul_bf16(y2, x, W, IN, OUT);
        gate("determinism re-run", memcmp(y1, y2, sizeof y1) == 0);
    }

    return G->failed ? 1 : 0;
}
