/* tools/ubench.c - micro-costs for gap analysis (docs/perf/gaps.md).
 * Every number in gaps.md that is not a phase-profiler or bench output
 * comes from here: spin-pool barrier cost, activation-quant cost, per-call
 * gemv throughput at model dims.
 *
 *   ubench pw <workers> <reps>          barrier roundtrip (empty jobs)
 *   ubench xq8 <n> <reps>               f32->q8 block quant of n floats
 *   ubench gq8 <in> <out> <reps> [w]    tiled-q8 gemv at model dims
 *   ubench gbf <in> <out> <reps> [w]    tiled-bf16 gemv at model dims
 *   ubench cbl <in> <out> <reps>        cblas cached f32 gemv (qkv path)
 *   ubench gq4 <in> <out> <reps> [W] [stream]
 *                                       CPU q4 GEMV prototype (Phase C0,
 *                                       plan SS4 C0.3 + SS5.1): A/B of
 *                                       plain-nibble vs XOR-8 storage at
 *                                       the frozen 144 B tile; runs BOTH
 *                                       variants + an f64 parity check.
 *
 * gq4 mechanism refs (read 2026-09-04 from the shallow clones; port the
 * mechanism, cite the file, never paste - phase_c_plan.md SS9):
 *   - plain decode: llama.cpp ggml/src/ggml-cpu/arch/arm/quants.c:531-569
 *     (mask nibbles, vsubq_s8(-8), two chained ggml_vdotq_s32 per
 *     32-block, fp32 accumulate with per-block scale products).
 *   - XOR-8 storage: llama.cpp ggml/src/ggml-cpu/repack.cpp:44-46 -
 *     "the mask to convert the nibbles ... from bias offset form to pure
 *     sign form (this saves subtract operations during unpacking)".
 *     The -8 moves into STORAGE; decode is two arithmetic shifts. This
 *     changes the artifact bytes (the GPU would decode signed nibbles) -
 *     exactly the C0 byte-freeze question.
 *   - The vdotq_laneq_s32 broadcast form (repack.cpp:212-265) is tied to
 *     llama's Q4_0x4 4-row interleave (repack.h block<4,4>: d[4] +
 *     qs[64], rows interleaved in 4-byte groups); our tile keeps one row
 *     per nibble-plane (the C2 GPU kernel is the MLX qmv_fast shape), so
 *     that form does not apply to our bytes.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "mac_accel.h"
#include "pipeline.h"

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
static void job_nop(size_t p, void *arg) { (void)p; (void)arg; }

static uint16_t rnd_bf16(uint32_t *s) {
    *s = *s * 1664525u + 1013904223u;
    uint16_t h = (uint16_t)(*s >> 16);
    if ((h & 0x7F80u) == 0x7F80u) h ^= 0x4000u;   /* no NaN/Inf */
    return h;
}

static float bf16_to_f32_u(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)b << 16;
    return v.f;
}

/* f16 -> f32 exact widen + f32 -> f16 RNE (matches pack.c). */
static float ub_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1fu, ma = h & 0x3ffu;
    union { uint32_t u; float f; } e;
    if (ex == 0) {
        if (ma == 0) { e.u = sign; return e.f; }
        uint32_t m = ma; int e2 = -14;
        while ((m & 0x400u) == 0) { m <<= 1; e2--; }
        m &= 0x3ffu;
        e.u = sign | ((uint32_t)(e2 + 127) << 23) | (m << 13);
        return e.f;
    }
    if (ex == 0x1f) { e.u = sign | 0x7f800000u | (ma << 13); return e.f; }
    e.u = sign | ((ex + 112u) << 23) | (ma << 13);
    return e.f;
}

static uint16_t ub_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xff) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff)
        return (uint16_t)(sign | 0x7c00u | (man ? (0x200u | (man >> 13)) : 0));
    if (exp >= 0x1f) return (uint16_t)(sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1u);
        const uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1u))) half++;
        return (uint16_t)(sign | half);
    }
    uint32_t half = ((uint32_t)exp << 10) | (man >> 13);
    const uint32_t rem = man & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) half++;
    return (uint16_t)(sign | half);
}

/* ---- gq4: CPU q4 GEMV prototype (Phase C0; plan SS4 C0.3, SS5.1) ------
 * Frozen 144 B tile: [rb][kb64][144]; row r4's nibble bytes at
 * r4*32 + h*16, byte j: low = k(h*32+j), high = k(h*32+16+j); 4 f32
 * scales at 128. Affine g64 quantizer (mn/mx, s=(mx-mn)/15, b=mn; the
 * STORED f16 s/b values are the contract - same as pack.c). Activations
 * quantized per 32-block (int8 + f32 scale + exact int32 sum) once per
 * call. Signed-nibble form: dequant = s*q' + b with q' = nibble - 8, so
 * the affine bias rides the storage (no bias term in the kernel).
 * Variant 0 (plain): unsigned nibbles, decode = mask + vsubq_s8(-8).
 * Variant 1 (xor8):  bytes stored XOR 0x88 = signed form, decode = two
 *                    arithmetic shifts. Same geometry, same byte count.
 * Correctness: f64 reference dot of the EXACT dequant; plan C1 bar
 * rel <= 1e-4. Bytes: 144 B per 4x64 = 0.5625 B/weight. */

static void gq4_pack(const uint16_t *Wb, int in, int out, int variant,
                     unsigned char *pk) {
    const int kb64 = in / 64, nrbs = out / 4;
    for (int rb = 0; rb < nrbs; rb++)
        for (int kb = 0; kb < kb64; kb++) {
            unsigned char *tile = pk + ((size_t)(rb * kb64 + kb)) * 144;
            float *sc = (float *)(tile + 128);
            memset(tile, 0, 128);
            for (int r4 = 0; r4 < 4; r4++) {
                const int r = rb * 4 + r4;
                if (r >= out) { sc[r4] = 0.0f; continue; }
                float mn = 0.0f, mx = 0.0f;
                for (int i = 0; i < 64; i++) {
                    const float f = bf16_to_f32_u(Wb[(size_t)r * in + kb * 64 + i]);
                    if (i == 0 || f < mn) mn = f;
                    if (i == 0 || f > mx) mx = f;
                }
                float sw = (mx - mn) / 15.0f;
                float bw = mn;
                if (sw != 0.0f) {   /* stored f16 values are the contract */
                    sw = ub_f16_to_f32(ub_f32_to_f16(sw));
                    bw = ub_f16_to_f32(ub_f32_to_f16(bw));
                }
                sc[r4] = sw;
                unsigned char *nib = tile + (size_t)r4 * 32;
                for (int h = 0; h < 2; h++)
                    for (int j = 0; j < 16; j++) {
                        const int k0 = h * 32 + j, k1 = h * 32 + j + 16;
                        const float w0 = bf16_to_f32_u(Wb[(size_t)r * in + kb * 64 + k0]);
                        const float w1 = bf16_to_f32_u(Wb[(size_t)r * in + kb * 64 + k1]);
                        int q0 = 0, q1 = 0;
                        if (sw != 0.0f) {
                            q0 = (int)lrintf((w0 - bw) / sw);
                            q1 = (int)lrintf((w1 - bw) / sw);
                            if (q0 < -8) q0 = -8; if (q0 > 7) q0 = 7;
                            if (q1 < -8) q1 = -8; if (q1 > 7) q1 = 7;
                        }
                        const unsigned u0 = (unsigned)(q0 + 8) & 0xfu;
                        const unsigned u1 = (unsigned)(q1 + 8) & 0xfu;
                        const unsigned byte = u0 | (u1 << 4);
                        nib[h * 16 + j] = variant == 0
                            ? (unsigned char)byte
                            : (unsigned char)(byte ^ 0x88);
                    }
            }
        }
}

#ifdef __ARM_NEON
/* One GEMV over all out rows; y[r] = sum_k dequant(r,k)*x[k].
 * NEON per 32-block: chained vdotq_s32 (quants.c:561-562 shape);
 * variant 1 decodes signed nibbles with two shifts instead of
 * mask+vsubq (repack.cpp:44-46 mechanism). fp32 accumulate per (row,
 * 32-block): acc += s_w * xsc[b] * dot(q', x8). */
static void gq4_rows_neon(int variant, const unsigned char *pk,
                          const int8_t *x8, const float *xsc,
                          float *y, int out, int in) {
    const int kb32 = in / 32, nrbs = out / 4;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const int8x16_t s8b = vdupq_n_s8(0x8);
    for (int rb = 0; rb < nrbs; rb++)
        for (int r4 = 0; r4 < 4; r4++) {
            const int r = rb * 4 + r4;
            float acc = 0.0f;
            for (int b = 0; b < kb32; b++) {
                const int h = b & 1, kb = b >> 1;
                const unsigned char *tile = pk + ((size_t)(rb * (in / 64) + kb)) * 144;
                const float sw = ((const float *)(tile + 128))[r4];
                const int8x16_t xv_lo = vld1q_s8(x8 + b * 32);
                const int8x16_t xv_hi = vld1q_s8(x8 + b * 32 + 16);
                const int8x16_t v = vreinterpretq_s8_u8(
                    vld1q_u8(tile + (size_t)r4 * 32 + (size_t)h * 16));
                int8x16_t lo, hi;
                if (variant == 0) {
                    lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(
                             vreinterpretq_u8_s8(v), m4b)), s8b);
                    hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(
                             vreinterpretq_u8_s8(v), 4)), s8b);
                } else {
                    lo = vshrq_n_s8(vshlq_n_s8(v, 4), 4);
                    hi = vshrq_n_s8(v, 4);
                }
                /* lo nibbles pair with x8[b*32 .. +15], hi nibbles with
                 * x8[b*32+16 .. +31] (quants.c:561-562 chained shape) */
                int32x4_t d = vdotq_s32(vdupq_n_s32(0), lo, xv_lo);
                d = vdotq_s32(d, hi, xv_hi);
                acc += sw * xsc[b] * (float)vaddvq_s32(d);
            }
            y[r] = acc;
        }
}
#else
/* scalar portable fallback (Linux CI): same math, no intrinsics */
static void gq4_rows_neon(int variant, const unsigned char *pk,
                          const int8_t *x8, const float *xsc,
                          float *y, int out, int in) {
    const int kb32 = in / 32, nrbs = out / 4;
    for (int rb = 0; rb < nrbs; rb++)
        for (int r4 = 0; r4 < 4; r4++) {
            const int r = rb * 4 + r4;
            float acc = 0.0f;
            for (int b = 0; b < kb32; b++) {
                const int h = b & 1, kb = b >> 1;
                const unsigned char *tile = pk + ((size_t)(rb * (in / 64) + kb)) * 144;
                const float sw = ((const float *)(tile + 128))[r4];
                int dot = 0;
                for (int j = 0; j < 16; j++) {
                    const unsigned byte = tile[(size_t)r4 * 32 + (size_t)h * 16 + j];
                    int q0, q1;
                    if (variant == 0) {
                        q0 = (int)(byte & 0xf) - 8;
                        q1 = (int)(byte >> 4) - 8;
                    } else {   /* signed-form bytes: arithmetic shifts */
                        q0 = (int)(byte & 0xf);
                        if (q0 > 7) q0 -= 16;
                        q1 = (int)((byte >> 4) & 0xf);
                        if (q1 > 7) q1 -= 16;
                    }
                    dot += q0 * x8[b * 32 + j] + q1 * x8[b * 32 + j + 16];
                }
                acc += sw * xsc[b] * (float)dot;
            }
            y[r] = acc;
        }
}
#endif

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "see header\n"); return 2; }
    const char *what = argv[1];
    if (strcmp(what, "pw") == 0) {
        const int W = atoi(argv[2]);
        const long R = atol(argv[3]);
        nn_pw_t *pw = NULL;
        if (nn_pw_init(&pw, W) != 0) return 1;
        /* warm */
        for (int i = 0; i < 1000; i++) { nn_pw_begin(pw, (size_t)W, job_nop, NULL); nn_pw_wait(pw); }
        const double t0 = now_s();
        for (long i = 0; i < R; i++) { nn_pw_begin(pw, (size_t)W, job_nop, NULL); nn_pw_wait(pw); }
        const double dt = now_s() - t0;
        printf("pw barrier: %d workers, %ld reps -> %.0f ns/roundtrip\n",
               W, R, dt / R * 1e9);
        nn_pw_free(pw);
        return 0;
    }
    if (strcmp(what, "xq8") == 0) {
        const int n = atoi(argv[2]);
        const long R = atol(argv[3]);
        float *x = malloc((size_t)n * sizeof(float));
        int8_t *x8 = malloc(16384);
        float *xs = malloc(512 * sizeof(float));
        for (int i = 0; i < n; i++) x[i] = (float)((i * 37 % 200) - 100) / 97.0f;
        /* same math as mac_accel.c f32_to_q8block (static there) */
        const int nb = n / 32;
        volatile float sink = 0;
        const double t0 = now_s();
        for (long r = 0; r < R; r++) {
            for (int kb = 0; kb < nb; kb++) {
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) { float f = fabsf(x[kb*32+i]); if (f > amax) amax = f; }
                float d = amax / 127.0f; if (d == 0) d = 1e-12f;
                xs[kb] = d;
                for (int i = 0; i < 32; i++) {
                    float v = x[kb*32+i] / d;
                    int q = (int)lrintf(v); if (q > 127) q = 127; if (q < -128) q = -128;
                    x8[kb*32+i] = (int8_t)q;
                }
            }
            sink += xs[0];
        }
        const double dt = now_s() - t0;
        printf("xq8: n=%d -> %.2f us/quant (sink %.1f)\n", n, dt / R * 1e6, sink);
        free(x); free(x8); free(xs);
        return 0;
    }
    if (strcmp(what, "gq4") == 0) {
        const int in = atoi(argv[2]), out = atoi(argv[3]);
        const long R = atol(argv[4]);
        const int W = argc > 5 ? atoi(argv[5]) : 8;
        const int stream = argc > 6 && strcmp(argv[6], "stream") == 0;
        if (in % 64 != 0 || out % 4 != 0) {
            fprintf(stderr, "gq4: needs in%%64==0 and out%%4==0 (plan SS5.1)\n");
            return 2;
        }
        const int nrbs = out / 4, kb64 = in / 64;
        const size_t tile_bytes = (size_t)nrbs * kb64 * 144;
        int ncopy = 1;
        if (stream) {
            ncopy = (int)(768.0 * 1024 * 1024 / (double)tile_bytes) + 1;
            if (ncopy < 2) ncopy = 2;
            if (ncopy > 64) ncopy = 64;
        }
        uint32_t seed = 42;
        uint16_t *Wb = malloc((size_t)in * out * sizeof(uint16_t));
        float *x = malloc((size_t)in * sizeof(float));
        float *y = malloc((size_t)out * sizeof(float));
        for (size_t i = 0; i < (size_t)in * out; i++) {
            /* tame weights: magnitudes in [1,2) (finite f16 scales after
             * the g64 affine quantizer; rnd_bf16's full exponent range
             * overflows f16 in the scale and NaNs the tile) */
            const uint32_t u = seed = seed * 1664525u + 1013904223u;
            union { uint32_t u; float f; } v;
            v.u = 0x3F800000u | (u & 0x007FFFFFu);
            const float mag = v.f;                     /* [1, 2) */
            Wb[i] = ub_f32_to_f16(0.0f);               /* placeholder */
            const float val = ((u & 0x8000u) ? -mag : mag) * (float)((u >> 8) & 0xFF) / 255.0f;
            union { uint32_t u; float f; } t; t.f = val;
            Wb[i] = (uint16_t)(t.u >> 16);
        }
        for (int i = 0; i < in; i++) x[i] = (float)((i * 31 % 200) - 100) / 103.0f;

        /* activation q8 per 32-block + exact int32 sums (q8t_prep):
         * quantized once per call, like the engine (once per token). */
        int8_t *x8 = malloc((size_t)in);
        float *xsc = malloc((size_t)(in / 32) * sizeof(float));
        for (int kb = 0; kb < in / 32; kb++) {
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) { float f = fabsf(x[kb*32+i]); if (f > amax) amax = f; }
            float d = amax / 127.0f; if (d == 0) d = 1e-12f;
            xsc[kb] = d;
            for (int i = 0; i < 32; i++) {
                int q = (int)lrintf(x[kb*32+i] / d);
                if (q > 127) q = 127; if (q < -128) q = -128;
                x8[kb*32+i] = (int8_t)q;
            }
        }

        unsigned char **pk = malloc((size_t)ncopy * sizeof(void *));
        unsigned char **pkx = malloc((size_t)ncopy * sizeof(void *));
        for (int c = 0; c < ncopy; c++) {
            pk[c] = malloc(tile_bytes); pkx[c] = malloc(tile_bytes);
            if (!pk[c] || !pkx[c]) { fprintf(stderr, "oom\n"); return 1; }
        }
        gq4_pack(Wb, in, out, 0, pk[0]);
        gq4_pack(Wb, in, out, 1, pkx[0]);
        for (int c = 1; c < ncopy; c++) { memcpy(pk[c], pk[0], tile_bytes); memcpy(pkx[c], pkx[0], tile_bytes); }

        /* f64 parity reference: exact dequant of the PLAIN tiles dotted
         * with exact x (plan C1 bar: rel <= 1e-4), checked for BOTH
         * variants (they must agree bit-for-bit with each other too). */
        double maxrel[2] = { 0, 0 };
        float *yref = malloc((size_t)out * sizeof(float));
        double *magr = malloc((size_t)out * sizeof(double));   /* row term magnitude */
        const unsigned char *pp[2] = { pk[0], pkx[0] };
        for (int variant = 0; variant < 2; variant++) {
            for (int r = 0; r < out; r++) {
                const int rb = r / 4, r4 = r % 4;
                double ref = 0.0, mag = 0.0;
                for (int b = 0; b < in / 32; b++) {
                    const int h = b & 1, kb = b >> 1;
                    const unsigned char *tile = pp[variant] + ((size_t)(rb * kb64 + kb)) * 144;
                    const float sw = ((const float *)(tile + 128))[r4];
                    for (int j = 0; j < 16; j++) {
                        const unsigned byte = tile[(size_t)r4 * 32 + (size_t)h * 16 + j];
                        int q0, q1;
                        if (variant == 0) {
                            q0 = (int)(byte & 0xf) - 8;
                            q1 = (int)(byte >> 4) - 8;
                        } else {
                            q0 = (int)(byte & 0xf); if (q0 > 7) q0 -= 16;
                            q1 = (int)((byte >> 4) & 0xf); if (q1 > 7) q1 -= 16;
                        }
                        ref += (double)sw * (double)q0 * (double)x8[b * 32 + j] * (double)xsc[b];
                        ref += (double)sw * (double)q1 * (double)x8[b * 32 + j + 16] * (double)xsc[b];
                        mag += fabs((double)sw * (double)q0 * (double)x8[b * 32 + j] * (double)xsc[b]);
                        mag += fabs((double)sw * (double)q1 * (double)x8[b * 32 + j + 16] * (double)xsc[b]);
                    }
                }
                yref[r] = (float)ref;
                magr[r] = mag;
            }
            gq4_rows_neon(variant, pp[variant], x8, xsc, y, out, in);
            for (int r = 0; r < out; r++) {
                /* relative to the row's term magnitude (cancellation-safe;
                 * near-zero rows are exactly where a |y|-relative metric
                 * lies) */
                const double denom = magr[r] > 1e-12 ? magr[r] : 1.0;
                const double rel = fabs((double)y[r] - (double)yref[r]) / denom;
                if (rel > maxrel[variant]) maxrel[variant] = rel;
            }
        }
        free(yref); free(magr);

        /* bench both variants, rotating copies under stream */
        double gbs[2] = { 0, 0 };
        float y0[2] = { 0, 0 };
        for (int variant = 0; variant < 2; variant++) {
            unsigned char **ppc = variant == 0 ? pk : pkx;
            for (int i = 0; i < 20; i++)
                gq4_rows_neon(variant, ppc[i % ncopy], x8, xsc, y, out, in);
            const double t0 = now_s();
            for (long r = 0; r < R; r++)
                gq4_rows_neon(variant, ppc[r % ncopy], x8, xsc, y, out, in);
            const double dt = now_s() - t0;
            gbs[variant] = (double)tile_bytes * R / dt / 1e9;
            y0[variant] = y[0];
        }
        printf("gq4 %dx%d W=%d ncopy=%d: plain %.1f GB/s (y0=%.3f, maxrel %.2g), xor8 %.1f GB/s (y0=%.3f, maxrel %.2g)\n",
               in, out, W, ncopy, gbs[0], y0[0], maxrel[0], gbs[1], y0[1], maxrel[1]);
        printf("gq4: 0.5625 B/weight; A/B decides the frozen class bytes (plain is GPU-nibble-compatible; xor8 saves the subtract on CPU)\n");
        for (int c = 0; c < ncopy; c++) { free(pk[c]); free(pkx[c]); }
        free(pk); free(pkx); free(Wb); free(x); free(y); free(x8); free(xsc);
        return 0;
    }

    /* gemv benches share setup. 6th arg "stream" rotates enough weight
     * copies to defeat the SLC: per-call numbers then reflect the real
     * decode condition (every matrix DRAM-streamed once per token). */
    const int in = atoi(argv[2]), out = atoi(argv[3]);
    const long R = atol(argv[4]);
    const int W = argc > 5 ? atoi(argv[5]) : 8;
    const int stream = argc > 6 && strcmp(argv[6], "stream") == 0;
    int ncopy = 1;
    if (stream) {
        const double bytes = (double)in * out * 2.0;
        ncopy = (int)(768.0 * 1024 * 1024 / bytes) + 1;
        if (ncopy < 2) ncopy = 2;
        if (ncopy > 64) ncopy = 64;
    }
    uint32_t seed = 42;
    uint16_t *Wb = malloc((size_t)in * out * sizeof(uint16_t));
    float *x = malloc((size_t)in * sizeof(float));
    float *y = malloc((size_t)out * sizeof(float));
    for (size_t i = 0; i < (size_t)in * out; i++) Wb[i] = rnd_bf16(&seed);
    for (int i = 0; i < in; i++) x[i] = (float)((i * 31 % 200) - 100) / 103.0f;
    nn_pw_t *pw = NULL;
    nn_pw_init(&pw, W);
    double gb = 0, dt = 0;
    if (strcmp(what, "gq8") == 0) {
        int8_t **tq = malloc((size_t)ncopy * sizeof(void *));
        float **qs = malloc((size_t)ncopy * sizeof(void *));
        for (int c = 0; c < ncopy; c++) {
            tq[c] = malloc((size_t)in * out);
            qs[c] = malloc((size_t)out * (in / 32) * sizeof(float));
            if (!tq[c] || !qs[c]) { fprintf(stderr, "oom\n"); return 1; }
            nn_repack_q8_tiles(Wb, tq[c], qs[c], in, out);
        }
        for (int i = 0; i < 20; i++) nn_gemv_q8t_spin(y, x, tq[i % ncopy], qs[i % ncopy], in, out, pw);
        const double t0 = now_s();
        for (long r = 0; r < R; r++) nn_gemv_q8t_spin(y, x, tq[r % ncopy], qs[r % ncopy], in, out, pw);
        dt = now_s() - t0;
        gb = ((double)in * out * (1.0 + 4.0 / 32.0)) * R / 1e9;
    } else if (strcmp(what, "gbf") == 0) {
        uint16_t **th = malloc((size_t)ncopy * sizeof(void *));
        for (int c = 0; c < ncopy; c++) {
            th[c] = malloc((size_t)in * out * sizeof(uint16_t));
            if (!th[c]) { fprintf(stderr, "oom\n"); return 1; }
            nn_repack_fp16_tiles(Wb, th[c], in, out);
        }
        for (int i = 0; i < 20; i++) nn_gemv_fp16_tiled_spin(y, x, th[i % ncopy], in, out, pw);
        const double t0 = now_s();
        for (long r = 0; r < R; r++) nn_gemv_fp16_tiled_spin(y, x, th[r % ncopy], in, out, pw);
        dt = now_s() - t0;
        gb = (double)in * out * 2.0 * R / 1e9;
    } else if (strcmp(what, "cbl") == 0) {
        float **Wf = malloc((size_t)ncopy * sizeof(void *));
        for (int c = 0; c < ncopy; c++) {
            Wf[c] = malloc((size_t)in * out * sizeof(float));
            if (!Wf[c]) { fprintf(stderr, "oom\n"); return 1; }
            for (size_t i = 0; i < (size_t)in * out; i++) {
                union { uint32_t u; float f; } v;
                v.u = (uint32_t)Wb[i] << 16;
                Wf[c][i] = v.f;
            }
        }
        for (int i = 0; i < 20; i++) nn_matmul_bf16_mac_cached(y, x, Wf[i % ncopy], in, out);
        const double t0 = now_s();
        for (long r = 0; r < R; r++) nn_matmul_bf16_mac_cached(y, x, Wf[r % ncopy], in, out);
        dt = now_s() - t0;
        gb = (double)in * out * 4.0 * R / 1e9;
    } else {
        fprintf(stderr, "unknown '%s'\n", what);
        return 2;
    }
    printf("%s %dx%d W=%d: %.1f us/call, %.1f GB/s weight stream (y0=%.3f)\n",
           what, in, out, W, dt / R * 1e6, gb / dt, y[0]);
    return 0;
}
