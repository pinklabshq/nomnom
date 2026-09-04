#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#include "nomnom/nomnom.h"
#include "ring.h"
#include "model.h"
#include "mac_accel.h"
#include "backend.h"
#include "metal.h"
#include "threadpool.h"
#include <time.h>

/* PR41: page-aligned helpers (Apple Silicon page >= 16 KiB; never hardcode).
 * Resident weight blobs + f32 widen caches allocated here can be wrapped
 * zero-copy by the Metal backend (newBufferWithBytesNoCopy). */
static size_t page_size(void) {
    static size_t ps = 0;
    if (!ps) {
        long r = sysconf(_SC_PAGESIZE);
        ps = r > 0 ? (size_t)r : 4096;
    }
    return ps;
}
static size_t pad_to_page(size_t n) {
    size_t ps = page_size();
    return (n + ps - 1) / ps * ps;
}
static void *page_alloc(size_t n, size_t sz) {
    size_t bytes = n * sz;
    size_t ps = page_size();
    void *p;
    if (posix_memalign(&p, ps, pad_to_page(bytes)) != 0) return NULL;
    return p;
}
static void *page_calloc(size_t n, size_t sz) {
    size_t bytes = n * sz;
    void *p = page_alloc(n, sz);
    if (p) memset(p, 0, bytes);
    return p;
}
static void *page_realloc(void *oldp, size_t old_bytes, size_t new_bytes) {
    void *p = page_alloc(new_bytes, 1);
    if (!p) return NULL;
    if (oldp) {
        memcpy(p, oldp, old_bytes < new_bytes ? old_bytes : new_bytes);
        free(oldp);
    }
    return p;
}

#if !defined(_SC_NPROCESSORS_ONLN)
#define NN_SC_NPROC 84      /* POSIX fallback (should be unreachable) */
#else
/* R2: _SC_NPROCESSORS_ONLN is POSIX and exists on macOS - the old code
 * hardcoded the selector value 58 (a guess that drifted across OS
 * releases). Use the symbolic name everywhere. */
#define NN_SC_NPROC _SC_NPROCESSORS_ONLN
#endif

/* Phase profiler (opt-in via NN_PROFILE env): exact per-section wall time,
 * accumulated across steps, printed by oracle_free. Better data than
 * sampling for a deterministic pipeline. */
static double pf_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
static int     pf_on  = -1;
static void pf_maybe_init(void) {
    if (pf_on < 0) pf_on = getenv("NN_PROFILE") != NULL;
}
/* C9: NN_DEBUG was read with getenv() per expert per layer per token
 * (a hot-loop syscall + fprintf-pointer probe). Hoist to a load-once
 * flag; the fprintf itself only fires when the flag is set. */
static int nn_debug_on = -1;
static int nn_debug(void) {
    if (nn_debug_on < 0) nn_debug_on = getenv("NN_DEBUG") != NULL;
    return nn_debug_on;
}
static double  pf_embed, pf_qkv, pf_attn_scores, pf_attn_mix, pf_moe, pf_final;
static long    pf_steps;
#define PF_START(name) const double pf_t_##name = pf_now()
#define PF_STOP(name) do { if (pf_on) pf_##name += pf_now() - pf_t_##name; } while (0)

static uint16_t *find_w(nn_st_index_t *ix, const unsigned char *blob,
                        const char *name, char *err, size_t errsz) {
    const nn_tensor_info_t *ti = nn_st_find(ix, name, strlen(name));
    if (!ti) {
        snprintf(err, errsz, "oracle: missing weight '%s'", name);
        return NULL;
    }
    return (uint16_t *)(blob + ti->abs_off);
}

static float b2f(uint16_t h) {
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)h << 16;
    return v.f;
}

/* f16 (IEEE half) -> f32 exact bit expansion (W1: f16 KV reads). */
static float half_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t)h;
    const uint32_t sign = (u & 0x8000u) << 16;
    const uint32_t exp = (u >> 10) & 0x1Fu;
    const uint32_t man = u & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) f = sign;                       /* +/-0 */
        else {                                        /* subnormal */
            uint32_t m = man;
            int e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            f = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 0x1F) f = sign | 0x7F800000u | (man << 13);
    else f = sign | ((exp + 112u) << 23) | (man << 13);
    union { uint32_t u; float f; } v;
    v.u = f;
    return v.f;
}

/* A6: add a layer's learned attention-projection bias to a computed row
 * (q: [H]; k/v: [kv_heads*head_dim]). Bias is NULL when absent. Stored
 * bf16 in the oracle; b2f is an exact shift, so these are the same f32
 * values llama.cpp applies. Must run BEFORE RoPE (llama adds bias then
 * ropes). */
static void add_attn_bias(float *row, const uint16_t *b, int n) {
    if (!b) return;
    for (int i = 0; i < n; i++) row[i] += b2f(b[i]);
}

/* W1 (NN_KV16): cache element width is 2 (f16) or 4 (f32) bytes. */
static inline size_t kv_elem(const oracle_t *m) {
    return m->kv16 ? sizeof(uint16_t) : sizeof(float);
}
/* K-row pointer for head g (float* when f32-KV, uint16_t* when f16-KV).
 * Callers use nn_dot_f32_f16 or nn_dot4 accordingly. */
static inline const void *krow(const oracle_t *m, int L, int j, int g,
                               int hd) {
    const char *base = (const char *)m->k_cache
                       + ((size_t)L * m->max_ctx + (size_t)j) * m->kvd
                       * kv_elem(m);
    return base + (size_t)g * hd * kv_elem(m);
}
static inline const void *vrow(const oracle_t *m, int L, int j, int g,
                               int hd) {
    const char *base = (const char *)m->v_cache
                       + ((size_t)L * m->max_ctx + (size_t)j) * m->kvd
                       * kv_elem(m);
    return base + (size_t)g * hd * kv_elem(m);
}
/* one V element widened to f32 (bit-exact from f16, identity from f32) */
static inline float vget(const oracle_t *m, const void *row, int i) {
    if (m->kv16)
        return half_to_f32(((const uint16_t *)row)[i]);
    return ((const float *)row)[i];
}
/* one K dot: f32-acc f16 dot when kv16, else the f64 contract dot */
static inline float kdot(const oracle_t *m, const float *q, const void *row,
                         int hd, float inv) {
    if (m->kv16)
        return nn_dot_f32_f16(q, (const uint16_t *)row, hd) * inv;
    return nn_dot4(q, (const float *)row, hd) * inv;
}

/* C1/W3-lite: PREFILL attention scores use the f32 NEON dot (tolerance-
 * class; prefill refs are re-pinned tolerance refs, not the f64 contract).
 * Decode keeps kdot (f64 on f32-KV) so the touch-free default path stays
 * bit-identical. */
static inline float kdot_pref(const oracle_t *m, const float *q,
                              const void *row, int hd, float inv) {
    if (m->kv16)
        return nn_dot_f32_f16(q, (const uint16_t *)row, hd) * inv;
    return nn_dot_f32(q, (const float *)row, hd) * inv;
}

/* W1: f32 -> IEEE f16 bits, round-to-nearest-even (portable integer
 * implementation; bit-exact with the arm64 __fp16 hardware cast for every
 * finite/overflow/underflow input - differential-tested on M4, keeps x64
 * and arm64 bit-identical). Same value llama stores in its f16 KV. */
static nn_f16_t f32_to_f16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int e32 = (int)((u >> 23) & 0xffu);
    const uint32_t mant = u & 0x7fffffu;
    const int e16 = e32 - 112;               /* unbiased -> f16 biased */
    if (e32 == 0xff) {                       /* inf / NaN -> canonical */
        return (nn_f16_t)(sign | (mant ? 0x7e00u : 0x7c00u));
    }
    if (e16 >= 0x1f)                         /* overflow -> inf */
        return (nn_f16_t)(sign | 0x7c00u);
    if (e16 > 0) {                           /* normal f16 (RNE on 13 bits) */
        uint32_t h = sign | ((uint32_t)e16 << 10) | (mant >> 13);
        const uint32_t rest = mant & 0x1fffu;
        if (rest > 0x1000u || (rest == 0x1000u && (h & 1u)))
            h += 1u;
        return (nn_f16_t)h;
    }
    if (e16 < -10)                           /* underflow -> +/-0 */
        return (nn_f16_t)sign;
    {                                        /* subnormal f16 (RNE) */
        const uint32_t m = mant | 0x800000u;
        const int sh = 14 - e16;
        uint32_t h = m >> sh;
        const uint32_t rest = m & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1);
        if (rest > half || (rest == half && (h & 1u)))
            h += 1u;
        return (nn_f16_t)(sign | h);
    }
}

static nn_f16_t f32_to_f16_bits(float f) {
    return f32_to_f16_rne(f);
}

/* W1 (NN_KV16): f32 row -> f16 packed store (nn_f16_t = uint16_t);
 * f32 path keeps the raw row. The f16 rounding is the tolerance-class
 * element of the f16-KV path (llama's default KV class). */
static void kv_store_row(oracle_t *m, int L, int pos, const float *src,
                         void *cache) {
    float *dst32 = (float *)cache;
    dst32 = dst32 + ((size_t)L * m->max_ctx + pos) * m->kvd;
    if (m->kv16) {
        nn_f16_t *dst16 = (nn_f16_t *)cache;
        dst16 = dst16 + ((size_t)L * m->max_ctx + pos) * m->kvd;
        for (int i = 0; i < m->kvd; i++)
            dst16[i] = f32_to_f16_bits(src[i]);
    } else {
        float *dst32b = (float *)cache;
        dst32b = dst32b + ((size_t)L * m->max_ctx + pos) * m->kvd;
        memcpy(dst32b, src, (size_t)m->kvd * sizeof(float));
    }
    (void)dst32;
}

/* A7 fix: bf16 -> fp16 with round-to-nearest-EVEN (the old version
 * TRUNCATED - dropped the low 3 mantissa bits with no rounding, a
 * systematic -1/2 ulp bias per converted weight in the whole NN_F16MAC
 * class). bf16->f32 is an exact shift; the portable RNE f32->f16 applies
 * the hardware-cast rounding. No FMA intrinsics; load-time only. */
static uint16_t bf16_to_f16_bits2(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f32_to_f16_rne(f);
}

static void f2x16(const float *src, nn_f16_t *dst, int n) {
    for (int i = 0; i < n; i++) dst[i] = (nn_f16_t)src[i];
}
static int matmul_cpu(float *y, const float *x, const uint16_t *W,
                          int in, int out) { nn_backend_matmul_bf16(y, x, W, in, out); return 0; }
static int (*g_model_matmul)(float *, const float *, const uint16_t *,
                            int, int) = matmul_cpu;
/* set by the load auto-tuner: 1 = Accelerate won AND its pre-widened f32
 * copies are usable (resident weights) - resident and streamed then share
 * the SAME backend, preserving streamed==resident bit-identity gate. */
static int g_use_cached = 0;

static void lin_bf16(float *out, const uint16_t *W, const float *Wf,
                     const float *x, int in, int out_n) {
    if (Wf && g_use_cached)   /* T1: pre-widened f32 copy; no per-token widen */
        nn_backend_matmul_f32(out, x, Wf, in, out_n);
    else                      /* per-call widen (ring bytes, or CPU pick) */
        g_model_matmul(out, x, W, in, out_n);
}

/* W4: batched prefill matmul Y[T x out] = X[T x in] . W[out x in]^T.
 * Under NN_GEMM_I8+NN_Q8 this runs the i8mm SMMLA GEMM over the resident
 * q8 tiles (Y, X, Tq, Sq given); otherwise the f32 Accelerate path.
 * Shape-guards fall back to the f32 path (the prefill caller also does).
 * The i8mm path threads over token slices on the condvar pool (each slice
 * is independent; the kernel allocs its own scratch), matching ACCELERATE
 * BLAS's own thread fan-out. */
typedef struct {
    float *Y; const float *X; const int8_t *Tq; const float *Sq;
    int in, out, T; int t0, t1; int nth;
} gemm_i8_job_t;

static void gemm_i8_job(size_t p, void *arg) {
    const gemm_i8_job_t *j = arg;
    /* contiguous token slice per worker (deterministic: each <t,row> is
     * computed exactly once; slices are disjoint so results are identical
     * to the serial kernel row-for-row) */
    const int n = j->t1 - j->t0;
    const int slice = (n + j->nth - 1) / j->nth;
    int lo = j->t0 + (int)p * slice;
    int hi = lo + slice < j->t1 ? lo + slice : j->t1;
    if (hi <= lo) return;
    nn_gemm_q8t_i8mm(j->Y + (size_t)lo * j->out,
                     j->X + (size_t)lo * j->in,
                     j->Tq, j->Sq, j->in, j->out, hi - lo);
}

/* P5: sdot-lane job with 4-aligned token slices (kernel needs T%4==0). */
static void gemm_sdot_job(size_t p, void *arg) {
    const gemm_i8_job_t *j = arg;
    const int n = j->t1 - j->t0;
    const int slice = (((n + j->nth - 1) / j->nth + 3) & ~3);
    int lo = j->t0 + (int)p * slice;
    int hi = lo + slice < j->t1 ? lo + slice : j->t1;
    if (hi <= lo || (hi - lo) % 4) return;
    nn_gemm_q8t_sdot4x4(j->Y + (size_t)lo * j->out,
                        j->X + (size_t)lo * j->in,
                        j->Tq, j->Sq, j->in, j->out, hi - lo);
}

/* iteration 47: HETEROGENEOUS GEMM - use the whole machine at once.
 * The GPU (tiled bf16 shader on the natural weight layout, zero-copy
 * regions) computes output columns [0, ng) while the CPU (Accelerate f32
 * GEMM on the widened rows) computes [ng, out) CONCURRENTLY; both write
 * disjoint, 256-byte-aligned column ranges of the same Y. GPU share of the
 * columns: NN_METAL_SPLIT=<0..1> (default 1.0 = GPU-only: measured 2026-09-03,
 * a concurrent CPU share slows BOTH engines ~1.7-2x - shared memory fabric /
 * package power - and nets ~0-5%; it also needs f32 rows, which the GPU-only
 * mode no longer keeps resident: -6 GB at 1.5B), rounded to the 64-column
 * tile; NN_AUTOTUNE=1 re-balances per (in,out) shape from the measured rates
 * (rg / (rg + rc)). Active only when the selected backend offers the async
 * GEMM (NN_BACKEND=metal); otherwise -1 and the caller's existing path runs
 * untouched (the pinned default refs never see this code). GEMMs under ~1
 * GFLOP stay on the CPU when f32 rows exist (GPU round trip > work). */
static double het_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
typedef struct { int in, out; float share; } het_shape_t;
static het_shape_t g_het[16];
static int g_het_n = 0;
static float g_het_default = -1.0f;
static double g_het_t_gpu = 0.0, g_het_t_cpu = 0.0;   /* NN_PROFILE accounting */
static long g_het_calls = 0, g_het_gpu_only = 0;

static float het_share(int in, int out) {
    if (g_het_default < 0.0f) {
        const char *e = getenv("NN_METAL_SPLIT");
        g_het_default = e ? (float)atof(e) : 1.0f;
        if (g_het_default < 0.0f) g_het_default = 0.0f;
        if (g_het_default > 1.0f) g_het_default = 1.0f;
    }
    for (int i = 0; i < g_het_n; i++)
        if (g_het[i].in == in && g_het[i].out == out) return g_het[i].share;
    return g_het_default;
}
static void het_learn(int in, int out, float share) {
    for (int i = 0; i < g_het_n; i++)
        if (g_het[i].in == in && g_het[i].out == out) { g_het[i].share = share; return; }
    if (g_het_n < 16) {
        g_het[g_het_n].in = in; g_het[g_het_n].out = out;
        g_het[g_het_n].share = share; g_het_n++;
    }
}

/* Active when the selected backend offers the async bf16 GEMM (metal). */
static int het_active(void) {
    const nn_backend_t *b = nn_backend_current();
    return b && b->gemm_bf16_T_begin && b->gemm_bf16_T_end;
}

/* CPU slice of a split GEMM: the rows [ng, out) of Wb widened to f32 into a
 * reusable scratch (parallel on the condvar pool) - so a CPU share never
 * needs the 6 GB resident f32 copy of the experts. */
typedef struct { const uint16_t *src; float *dst; size_t n, nth; } het_widen_t;
static void het_widen_fn(size_t p, void *arg) {
    const het_widen_t *j = arg;
    const size_t sz = (j->n + j->nth - 1) / j->nth;
    const size_t a = p * sz, b = a + sz < j->n ? a + sz : j->n;
    for (size_t i = a; i < b; i++) j->dst[i] = b2f(j->src[i]);
}
static float *g_het_wf = NULL;
static size_t g_het_wf_cap = 0;
static const float *het_cpu_rows(oracle_t *m, const uint16_t *Wb, int in,
                                 int row0, int rows) {
    const size_t n = (size_t)rows * (size_t)in;
    if (n > g_het_wf_cap) {
        float *nf = page_alloc(n, sizeof(float));
        if (!nf) return NULL;
        free(g_het_wf);
        g_het_wf = nf; g_het_wf_cap = n;
    }
    het_widen_t j = { Wb + (size_t)row0 * in, g_het_wf, n,
                      (m->tp && m->tp_n >= 2) ? (size_t)m->tp_n : 1 };
    if (j.nth > 1) nn_tp_run(m->tp, j.nth, het_widen_fn, &j);
    else het_widen_fn(0, &j);
    return g_het_wf;
}

/* One or two GEMMs sharing X (w1 and w3): the GPU parts are queued
 * back-to-back before any wait (no idle gap between them), the CPU parts
 * run meanwhile, then both are joined. Y2/Wb2/Wf2 may be NULL. */
static int gemm_hetero2(oracle_t *m, float *Y, float *Y2, const float *X,
                        const uint16_t *Wb, const uint16_t *Wb2,
                        const float *Wf, const float *Wf2,
                        int in, int out, int T) {
    const nn_backend_t *b = nn_backend_current();
    if (!b || !b->gemm_bf16_T_begin || !Wb) return -1;
    if (in % 32 || out % 64) return -1;
    const int small = 2.0 * (double)T * (double)in * (double)out < 1.0e9;
    if (small && Wf) return -1;            /* tiny + f32 rows exist: cblas wins */
    if (small) {
        /* tiny GEMM, single-copy mode (no resident f32): the GPU round trip
         * costs more than the work (smol prefill 2885 -> 2154 tok/s when the
         * GPU took these). Widen the rows into the reusable scratch and run
         * Accelerate - same reference-class f32 math, still no resident copy. */
        const float *R = het_cpu_rows(m, Wb, in, 0, out);
        if (!R) return -1;
        nn_sgemm_abt_stride_ldc(Y, out, X, in, R, in, T, out, in);
        if (Y2 && Wb2) {
            const float *R2 = het_cpu_rows(m, Wb2, in, 0, out);
            if (!R2) return -1;
            nn_sgemm_abt_stride_ldc(Y2, out, X, in, R2, in, T, out, in);
        }
        return 0;
    }
    const float share = het_share(in, out);
    int ng = (int)((double)share * (double)out / 64.0 + 0.5) * 64;
    if (ng > out) ng = out;
    if (ng <= 0) { if (Wf) return -1; ng = 64; }
    const int n2 = Y2 && Wb2;
    unsigned char h1[NN_GEMM_HANDLE_BYTES], h2[NN_GEMM_HANDLE_BYTES];
    const double t0 = het_now();
    if (b->gemm_bf16_T_begin(Y, out, X, Wb, in, ng, T, h1) != 0) return -1;
    int began2 = 0;
    if (n2) {
        if (b->gemm_bf16_T_begin(Y2, out, X, Wb2, in, ng, T, h2) != 0) {
            (void)b->gemm_bf16_T_end(h1);
            return -1;
        }
        began2 = 1;
    }
    int ended = 0;
    if (getenv("NN_HET_SERIAL")) {       /* diagnostic: GPU first, then CPU */
        int rc = b->gemm_bf16_T_end(h1);
        if (began2) rc |= b->gemm_bf16_T_end(h2);
        if (rc) return -1;
        ended = 1;
    }
    const double t1 = het_now();
    if (ng < out) {
        const float *R = Wf ? Wf + (size_t)ng * in
                            : het_cpu_rows(m, Wb, in, ng, out - ng);
        if (R) nn_sgemm_abt_stride_ldc(Y + ng, out, X, in, R, in, T, out - ng, in);
        if (n2) {
            const float *R2 = Wf2 ? Wf2 + (size_t)ng * in
                                  : het_cpu_rows(m, Wb2, in, ng, out - ng);
            if (R2) nn_sgemm_abt_stride_ldc(Y2 + ng, out, X, in, R2, in, T, out - ng, in);
            if (!R2) R = NULL;
        }
        if (!R) { fprintf(stderr, "gemm_hetero: oom widening the CPU slice\n"); exit(70); }
    }
    const double t2 = het_now();
    if (!ended) {
        int rc = b->gemm_bf16_T_end(h1);
        if (began2) rc |= b->gemm_bf16_T_end(h2);
        if (rc) {
            /* GPU failed after the CPU share landed: complete on the CPU and
             * say so - never a silently partial matrix */
            fprintf(stderr, "gemm_hetero: GPU GEMM failed (%dx%d T=%d) - CPU recompute\n",
                    in, out, T);
            const float *R = Wf ? Wf : het_cpu_rows(m, Wb, in, 0, ng);
            if (!R) return -1;
            nn_sgemm_abt_stride_ldc(Y, out, X, in, R, in, T, ng, in);
            if (n2) {
                const float *R2 = Wf2 ? Wf2 : het_cpu_rows(m, Wb2, in, 0, ng);
                if (!R2) return -1;
                nn_sgemm_abt_stride_ldc(Y2, out, X, in, R2, in, T, ng, in);
            }
        }
    }
    const double t3 = het_now();
    g_het_t_gpu += t3 - t0; g_het_t_cpu += t2 - t1; g_het_calls += 1 + n2;
    if (ng == out) g_het_gpu_only += 1 + n2;
    if (ng < out && getenv("NN_AUTOTUNE")) {
        const double rg = (double)ng / (t3 - t0 + 1e-9);
        const double rc = (double)(out - ng) / (t2 - t1 + 1e-9);
        het_learn(in, out, 0.5f * share + 0.5f * (float)(rg / (rg + rc)));
    }
    return 0;
}
static int gemm_hetero(oracle_t *m, float *Y, const float *X, const uint16_t *Wb,
                       const float *Wf, int in, int out, int T) {
    return gemm_hetero2(m, Y, NULL, X, Wb, NULL, Wf, NULL, in, out, T);
}

static void gemm_prefill(oracle_t *m, float *Y, const float *X,
                         const int8_t *Tq, const float *Sq,
                         int in, int out, int T,
                         const uint16_t *Wb, const float *Wf) {
    if (m->gemm_i8 && Tq && in % 32 == 0 && out % 4 == 0) {
        if (getenv("NN_GEMM_SDOT") && T % 4 == 0) {
            if (m->tp && T >= 4 && m->tp_n >= 2) {
                gemm_i8_job_t j = { Y, X, Tq, Sq, in, out, T, 0, T,
                                      m->tp_n };
                nn_tp_run(m->tp, (size_t)m->tp_n, gemm_sdot_job, &j);
            } else {
                nn_gemm_q8t_sdot4x4(Y, X, Tq, Sq, in, out, T);
            }
        } else if (m->tp && T >= 32 && m->tp_n >= 2) {
            gemm_i8_job_t j = { Y, X, Tq, Sq, in, out, T, 0, T,
                                  m->tp_n };
            nn_tp_run(m->tp, (size_t)m->tp_n, gemm_i8_job, &j);
        } else {
            nn_gemm_q8t_i8mm(Y, X, Tq, Sq, in, out, T);
        }
    } else if (Wb && gemm_hetero(m, Y, X, Wb, Wf, in, out, T) == 0) {
        /* iteration 47: GPU (+ optional CPU slice) column split, NN_BACKEND=metal */
    } else if (g_use_cached && Wf)
        nn_backend_matmul_f32_T(Y, X, Wf, in, out, T);
    else
        for (int t = 0; t < T; t++)
            lin_bf16(Y + (size_t)t * out, Wb, Wf, X + (size_t)t * in,
                     in, out);
}

/* T1: widen a bf16 row-major [rows][cols] weight to an f32 buffer
 * (b2f is an exact shift; same values the per-call path would produce). */
/* P5: NN_GEMM_SDOT selects the sdot-lane repack at load (same buffer
 * footprints: tq out*in int8, qs out*(in/32) f32); default keeps the old
 * tiles so the gate path is byte-identical. */
static void repack_q8_maybe(const uint16_t *src, int8_t *tq, float *qs,
                            int in, int out) {
    if (getenv("NN_GEMM_SDOT") && in % 32 == 0 && out % 4 == 0)
        nn_repack_q8_tiles_sdot(src, tq, qs, in, out);
    else
        nn_repack_q8_tiles(src, tq, qs, in, out);
}

static float *widen_w(const uint16_t *W, size_t n) {
    float *out = page_alloc(n, sizeof(float));  /* PR41: page-aligned for Metal */
    if (!out) return NULL;
    for (size_t i = 0; i < n; i++) out[i] = b2f(W[i]);
    return out;
}

/* Optional-weight lookup: NULL when the tensor is absent (identity default).
 * The oracle has no learned in/post norm tensors; real models do. */
static uint16_t *find_w_opt(nn_st_index_t *ix, const unsigned char *blob,
                            const char *name) {
    const nn_tensor_info_t *ti = nn_st_find(ix, name, strlen(name));
    return ti ? (uint16_t *)(blob + ti->abs_off) : NULL;
}

/* A6: attention biases are read as bf16 + exact-shift widen (b2f) - the
 * same f32 values llama.cpp applies (its GGUF widens the checkpoint's
 * bf16 bias to f32 exactly). No separate f32 lookup needed; if a future
 * checkpoint stores bias as F32 the converter will need a dtype-aware
 * read here. */


/* Learned RMS gamma: normalize then scale by the stored weight. gamma == NULL
 * keeps the exact oracle path (identity). */
static void rms_g(float *out, const float *x, const uint16_t *gamma,
                  int n, float eps) {
    nn_rmsnorm(out, x, NULL, n, eps);
    if (gamma)
        for (int i = 0; i < n; i++) out[i] *= b2f(gamma[i]);
}

/* activations (default relu preserves the oracle). */
static float act_relu(float x) { return x > 0 ? x : 0.0f; }
static float act_silu(float x) { return x / (1.0f + expf(-x)); }
static float act_gelu(float x) {
    const float c = 0.7978845608028654f;   /* sqrt(2/pi) */
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
}

/* Rotary position embedding (HF/Llama half-split convention): per head,
 * pairs (x[i], x[i+hd/2]) rotated by angle pos * theta^(-2i/hd), i<half.
 * Applied in place to q (per token) and to the k cache row at store time
 * (position p only ever compares against positions <= p). */
static void rope_apply(oracle_t *m, float *v, int pos, int hd,
                         int n_heads) {
    const int half = hd / 2;
    /* W2: powval table. Bit-identity: the table holds pow(theta, 2i/hd)
     * computed in double at load; each angle is pos/table[i] - the SAME
     * double divide the old code did with an identical pow() result.
     * (Fall back to the inline pow when no table, e.g. very early load.) */
    const double *tbl = (m && m->rope_powval) ? m->rope_powval : NULL;
    for (int h = 0; h < n_heads; h++) {
        float *x = v + (size_t)h * hd;
        for (int i = 0; i < half; i++) {
            const double den = tbl ? tbl[i] : pow((double)m->rope_theta,
                                                  (double)(2 * i) / hd);
            const double ang = (double)pos / den;
            const float c = (float)cos(ang), s = (float)sin(ang);
            const float a = x[i], b = x[i + half];
            x[i]        = a * c - b * s;
            x[i + half] = b * c + a * s;
        }
    }
}

/* P2 (llama precomputed rope tables): per-position cos/sin cache for the
 * GEMM-batch prefill. The angle depends only on (pos, i); cos/sin are the
 * SAME libm calls the inline path makes, computed ONCE per position and
 * replayed -> bit-identical results, no per-pair trig in the hot loop.
 * Layout: cs[(pos*2+0)*half + i] = cos, cs[(pos*2+1)*half + i] = sin. */
static void rope_apply_cs(float *v, int hd, int n_heads, int half,
                          const float *cs, size_t t) {
    for (int h = 0; h < n_heads; h++) {
        float *x = v + (size_t)h * hd;
        for (int i = 0; i < half; i++) {
            const float c = cs[(t * 2 + 0) * (size_t)half + i];
            const float s = cs[(t * 2 + 1) * (size_t)half + i];
            const float a = x[i], b = x[i + half];
            x[i]        = a * c - b * s;
            x[i + half] = b * c + a * s;
        }
    }
}
static float *rope_cache_build(oracle_t *m, size_t T, int hd, int start,
                               int half) {
    float *cs = malloc(T * 2 * (size_t)half * sizeof(float));
    if (!cs) return NULL;
    const double *tbl = m->rope_powval;
    for (size_t t = 0; t < T; t++) {
        const int pos = start + (int)t;
        for (int i = 0; i < half; i++) {
            const double den = tbl ? tbl[i] : pow((double)m->rope_theta,
                                                  (double)(2 * i) / hd);
            const double ang = (double)pos / den;
            cs[(t * 2 + 0) * (size_t)half + i] = (float)cos(ang);
            cs[(t * 2 + 1) * (size_t)half + i] = (float)sin(ang);
        }
    }
    return cs;
}

static void act_apply(float *h, int n, float (*fn)(float)) {
    for (int i = 0; i < n; i++) h[i] = fn(h[i]);
}

static void softmax_prefix(float *s, int n) {
    float mx = s[0];
    for (int i = 1; i < n; i++) if (s[i] > mx) mx = s[i];
    double sum = 0.0;
    for (int i = 0; i < n; i++) { s[i] = expf(s[i] - mx); sum += s[i]; }
    for (int i = 0; i < n; i++) s[i] = (float)(s[i] / sum);
}

/* ---- pooled prefill attention ROWS (re-enabled iter 18 with the Scores
 * pointer fix; contiguous per-worker slices, disjoint writes, same per-row
 * op order -> deterministic; used ONLY for the single-shot case start=0,
 * T<=512 where it was measured >= serial). ---- */
typedef struct {
    oracle_t *m;
    const float *Q;
    float *ATT;
    float *Scores;   /* BATCH-local scores (never m->scores) */
    int L, nh, hd, kvh, H, nth, start;
    float inv;
    size_t T, S;
    int stream;   /* W3: online-softmax streaming (no full score material) */
} pfa_t;

static void prefill_attn_row_job(size_t p, void *arg) {
    const pfa_t *a = arg;
    oracle_t *m = a->m;
    const size_t total = (size_t)a->nh * a->T;
    const size_t sz = (total + (size_t)a->nth - 1) / (size_t)a->nth;
    for (size_t kk = p * sz; kk < total && kk < (p + 1) * sz; kk++) {
        const int h = (int)(kk / a->T);
        const size_t i = kk % a->T;
        const size_t hoff = (size_t)h * a->hd;
        const int g = (h * a->kvh) / a->nh;
        float *si = a->Scores + ((size_t)h * a->T + i) * a->S;
        const float *qi = a->Q + i * (size_t)a->H + hoff;
        const size_t upto = a->S - a->T + i;      /* start + i */
        if (a->stream) {
            /* W3: online-softmax in ONE streaming pass - q dot K, rescale
             * the running output by exp(m_old - m_new) on max change, no
             * full nh*T*S score tensor (kills the O(T^2) write+read
             * round-trip; tolerance-class, same kdot_pref per-element). */
            float mm = -INFINITY, ll = 0.0f;
            float *Ai = a->ATT + i * (size_t)a->H + hoff;
            for (int d = 0; d < a->hd; d++) Ai[d] = 0.0f;
            for (size_t j = 0; j <= upto; j++) {
                const float sj = kdot_pref(a->m, qi,
                    krow(a->m, a->L, (int)j, g, a->hd), a->hd, a->inv);
                const float nm = mm > sj ? mm : sj;
                const float sc = expf(mm - nm);
                const float pj = expf(sj - nm);
                ll = ll * sc + pj;
                const void *vj = vrow(a->m, a->L, (int)j, g, a->hd);
                for (int d = 0; d < a->hd; d++)
                    Ai[d] = Ai[d] * sc + pj * vget(a->m, vj, d);
                mm = nm;
            }
            for (int d = 0; d < a->hd; d++) Ai[d] /= ll;
            continue;   /* this row done - next kk */
        }
        for (size_t j = 0; j <= upto; j++) {
            /* D3 fix: K rows hold kv_heads*head_dim dims; a q-head reads
             * its GQA GROUP's K at g*hd (was hoff = h*hd, which for
             * h >= kv_heads dotted against zero fill - wrong context for
             * every GQA model; V below always used g*hd correctly). */
            si[j] = kdot_pref(m, qi, krow(m, a->L, (int)j, g, a->hd),
                             a->hd, a->inv);
        }
        softmax_prefix(si, (int)upto + 1);
        float *Ai = a->ATT + i * (size_t)a->H + hoff;
        for (size_t j = 0; j <= upto; j++) {
            const float wgt = si[j];
            const void *vj = vrow(m, a->L, (int)j, g, a->hd);
            for (int d = 0; d < a->hd; d++) Ai[d] += wgt * vget(m, vj, d);
        }
    }
}

/* P1 (llama flash_attn_ext_tiled clone, tolerance-class): chunked causal
 * flash attention for the GEMM-batch prefill. Scores per head as chunked
 * cblas GEMMs (Q_h . K_tile^T), online softmax with llama's rescale math,
 * output accumulated as softmax . V via cblas (beta=1). f16 KV tiles are
 * widened to f32 per tile exactly like llama's tiled path. Gated by NN_PFA
 * (default off: pinned prefill refs untouched). */
enum { PFA_KV = 64 };
static float *g_pfa_scr = NULL;
static size_t g_pfa_cap = 0;
static int nn_pfa_on = -1;
static int nn_pfa_en(void) {
    /* default ON (perfgate fnv-exact + in-tolerance probes); NN_PFA=0 opt-out */
    if (nn_pfa_on < 0) {
        const char *e = getenv("NN_PFA");
        nn_pfa_on = (e == NULL) || (e[0] != '0');
    }
    return nn_pfa_on;
}
static void prefill_attn_flash(oracle_t *m, const float *Q, float *ATT,
                               int L, size_t T, size_t S, int nh, int hd,
                               int kvh, int H, float inv, size_t start) {
    const int kv16 = m->kv16;
    const size_t tile = PFA_KV;
    const size_t need = T * tile + 2u * tile * (size_t)hd + 2u * T;
    if (need > g_pfa_cap) {
        float *nf = realloc(g_pfa_scr, need * sizeof(float));
        if (!nf) { fprintf(stderr, "pfa: oom scratch\n"); exit(70); }
        g_pfa_scr = nf; g_pfa_cap = need;
    }
    float *SC  = g_pfa_scr;                  /* [T][tile] scores */
    float *KT  = SC + T * tile;              /* [tile][hd] K transpose */
    float *VT  = KT + tile * (size_t)hd;     /* [tile][hd] V tile */
    float *MSv = VT + tile * (size_t)hd;     /* per-row max M */
    float *Sv  = MSv + T;                    /* per-row softmax sum */

    for (int h = 0; h < nh; h++) {
        const int g = (h * kvh) / nh;
        const size_t hoff = (size_t)h * hd;
        float *Ah = ATT + hoff;              /* [T][H] head slice */
        for (size_t i = 0; i < T; i++) { MSv[i] = -INFINITY; Sv[i] = 0.0f; }
        for (size_t jb = 0; jb < S; jb += tile) {
            const size_t jj = (S - jb < tile) ? S - jb : tile;
            /* K tile transposed: KT[j][d] = K[jb+j][g][d] */
            for (size_t j = 0; j < jj; j++) {
                const void *kp = krow(m, L, (int)(jb + j), g, hd);
                if (kv16) {
                    const nn_f16_t *k16 = (const nn_f16_t *)kp;
                    for (int d = 0; d < hd; d++)
                        KT[j * (size_t)hd + d] = half_to_f32(k16[d]);
                } else {
                    memcpy(KT + j * (size_t)hd, kp,
                           (size_t)hd * sizeof(float));
                }
            }
            /* SC[i][j] = Q[i][hoff..hoff+hd] . KT[j][.]  (M=T, N=jj, K=hd).
             * Row stride MUST be `tile`: the softmax below and the V GEMM
             * read SC with stride tile. The plain abt_stride helper writes
             * with ldc = N = jj, which only coincides with tile on FULL
             * tiles - every prefill whose key count was not a multiple of
             * 64 (T%64 != 0, or any chunk of a long prompt) read misaligned
             * scores (found 2026-09-03 by the chunked xprefill self-check;
             * the pinned T=256/512 refs never hit a partial tile). */
            nn_sgemm_abt_stride_ldc(SC, (int)tile, Q + hoff, H, KT, hd,
                                    (int)T, (int)jj, hd);
            /* online softmax per query row (llama tiled math) */
            for (size_t i = 0; i < T; i++) {
                const size_t upto = start + i;             /* causal bound */
                float *sc = SC + i * tile;
                if (jb > upto) {                           /* all masked */
                    for (size_t j = 0; j < tile; j++) sc[j] = 0.0f;
                    continue;
                }
                const size_t jv = (upto - jb + 1 < jj) ? upto - jb + 1 : jj;
                float tmax = -INFINITY;
                for (size_t j = 0; j < jv; j++) {
                    const float v = sc[j] * inv;
                    if (v > tmax) tmax = v;
                }
                if (tmax == -INFINITY) continue;
                const float Mold = MSv[i];
                const float Mnew = Mold > tmax ? Mold : tmax;
                if (Mnew > Mold) {
                    const float ms = expf(Mold - Mnew);
                    float *ai = ATT + i * H + hoff;
                    for (int d = 0; d < hd; d++) ai[d] *= ms;
                    Sv[i] *= ms;
                }
                MSv[i] = Mnew;
                float ssum = 0.0f;
                for (size_t j = 0; j < jv; j++) {
                    const float p = expf(sc[j] * inv - Mnew);
                    sc[j] = p; ssum += p;
                }
                Sv[i] += ssum;
                for (size_t j = jv; j < tile; j++) sc[j] = 0.0f;
            }
            /* V tile, then ACC += softmax(KQ) . V via cblas (beta=1) */
            for (size_t j = 0; j < jj; j++) {
                const void *vp = vrow(m, L, (int)(jb + j), g, hd);
                if (kv16) {
                    const nn_f16_t *v16 = (const nn_f16_t *)vp;
                    for (int d = 0; d < hd; d++)
                        VT[j * (size_t)hd + d] = half_to_f32(v16[d]);
                } else {
                    memcpy(VT + j * (size_t)hd, vp,
                           (size_t)hd * sizeof(float));
                }
            }
            nn_sgemm_nn_acc_stride(Ah, H, SC, (int)tile, VT, hd,
                                   (int)T, hd, (int)jj);
        }
        for (size_t i = 0; i < T; i++) {
            const float s = Sv[i] == 0.0f ? 0.0f : 1.0f / Sv[i];
            float *ai = ATT + i * H + hoff;
            for (int d = 0; d < hd; d++) ai[d] *= s;
        }
    }
}

/* P2 (llama n_tasks=n_threads for elementwise ops): bit-safe row-sliced
 * parallel-for over the worker pool. Each worker processes a contiguous
 * slice of TOKEN rows; every row's work is element-independent with the
 * exact serial math, so results are byte-identical (pure loop partition).
 * Serial fallback when no pool / tiny T. */
typedef struct {
    oracle_t *m;
    size_t T, nw;
    const int32_t *ids;
    float *X, *XN, *MOE, *HB, *HB3;
    int H, FF, f3;
    float (*act)(float);
    const uint16_t *gamma;
    float eps;
} pj_t;

static void pj_run(oracle_t *m, size_t T, pj_t *j, void (*fn)(size_t, void *)) {
    j->T = T;
    j->nw = (m->tp && T >= 2 && m->tp_n >= 2 && (size_t)m->tp_n < T)
                ? (size_t)m->tp_n : T;
    if (j->nw == T) {
        for (size_t p = 0; p < T; p++) fn(p, j);
        return;
    }
    nn_tp_run(m->tp, j->nw, fn, j);
}

static void pj_embed_fn(size_t p, void *arg) {
    const pj_t *j = arg;
    const size_t sz = (j->T + j->nw - 1) / j->nw;
    const size_t t0 = p * sz, t1 = t0 + sz < j->T ? t0 + sz : j->T;
    oracle_t *m = j->m;
    for (size_t t = t0; t < t1; t++) {
        const uint16_t *E = m->embed + (size_t)j->ids[t] * (size_t)j->H;
        float *row = j->X + t * (size_t)j->H;
        for (int i = 0; i < j->H; i++) row[i] = b2f(E[i]);
    }
}
static void pj_rms_fn(size_t p, void *arg) {
    const pj_t *j = arg;
    const size_t sz = (j->T + j->nw - 1) / j->nw;
    const size_t t0 = p * sz, t1 = t0 + sz < j->T ? t0 + sz : j->T;
    for (size_t t = t0; t < t1; t++)
        rms_g(j->XN + t * (size_t)j->H, j->X + t * (size_t)j->H,
              j->gamma, j->H, j->eps);
}
static void pj_act_fn(size_t p, void *arg) {
    const pj_t *j = arg;
    const size_t sz = (j->T + j->nw - 1) / j->nw;
    const size_t t0 = p * sz, t1 = t0 + sz < j->T ? t0 + sz : j->T;
    const int FF = j->FF, f3 = j->f3;
    for (size_t t = t0; t < t1; t++) {
        float *row = j->HB + t * (size_t)FF;
        if (f3) {
            const float *row3 = j->HB3 + t * (size_t)FF;
            for (int i = 0; i < FF; i++) row[i] = j->act(row[i]) * row3[i];
        } else {
            for (int i = 0; i < FF; i++) row[i] = j->act(row[i]);
        }
    }
}
static void pj_resid_fn(size_t p, void *arg) {
    const pj_t *j = arg;
    const size_t sz = (j->T + j->nw - 1) / j->nw;
    const size_t t0 = p * sz, t1 = t0 + sz < j->T ? t0 + sz : j->T;
    for (size_t t = t0; t < t1; t++) {
        const float *s = j->MOE + t * (size_t)j->H;
        float *d = j->X + t * (size_t)j->H;
        for (int i = 0; i < j->H; i++) d[i] += s[i];
    }
}

/* G2b: decode attention parcels - each job owns a contiguous slice of
 * q-heads and runs scores -> softmax -> V-mix for them, exactly the serial
 * per-head order (disjoint writes: scores + h*max_ctx, att + h*hd) =>
 * results BIT-IDENTICAL to the serial loops, now on all pool workers.
 * (The old "pool handshake exceeds the work" note predates packed KV and
 * long contexts: at d1800 the serial pass was 33 ms/step vs a 645 ns
 * barrier - measured in docs/perf/gaps.md.) */
typedef struct {
    oracle_t *m;
    int L, pos, nh, hd, kvh, nth;
    float inv;
    const float *q;
    float *att, *scores;
} datt_t;

static void decode_attn_job(size_t p, void *arg) {
    const datt_t *a = arg;
    oracle_t *m = a->m;
    const int per = (a->nh + a->nth - 1) / a->nth;
    const int h0 = (int)p * per;
    const int h1 = h0 + per < a->nh ? h0 + per : a->nh;
    for (int h = h0; h < h1; h++) {
        const int g = (h * a->kvh) / a->nh;
        const float *qh = a->q + (size_t)h * a->hd;
        float *sh = a->scores + (size_t)h * m->max_ctx;
        for (int j = 0; j <= a->pos && j < m->max_ctx; j++) {
            /* W1: k_attn_decode_f16kv - f32-acc dot over f16 KV rows when
             * kv16 (tolerance-class; re-pins those decode cases), else the
             * f64 contract dot on f32 rows (authority unchanged). */
            sh[j] = kdot(m, qh, krow(m, a->L, j, g, a->hd), a->hd, a->inv);
        }
        softmax_prefix(sh, a->pos + 1);
        float *Ah = a->att + (size_t)h * a->hd;
        memset(Ah, 0, (size_t)a->hd * sizeof(float));
        for (int j = 0; j <= a->pos && j < m->max_ctx; j++) {
            const float wgt = sh[j];
            const void *vj = vrow(m, a->L, j, g, a->hd);
            if (m->kv16) {
                /* W1: NEON f16 V mix (4-lane vcvt + FMA) - the per-element
                 * software widen was ~30x slower than the f32 load it
                 * replaced (measured regression at d1800). */
                const uint16_t *v16 = (const uint16_t *)vj;
#ifdef __ARM_NEON
                int i = 0;
                for (; i + 4 <= a->hd; i += 4) {
                    float32x4_t vf = vcvt_f32_f16(
                        vreinterpret_f16_u16(vld1_u16(v16 + i)));
                    float32x4_t acc = vld1q_f32(Ah + i);
                    acc = vmlaq_n_f32(acc, vf, wgt);
                    vst1q_f32(Ah + i, acc);
                }
                for (; i < a->hd; i++) Ah[i] += wgt * half_to_f32(v16[i]);
#else
                /* x86: no arm_neon.h (model.h guards it) - scalar mix was
                 * the pre-NEON path and is the arm64 tail loop verbatim. */
                for (int i = 0; i < a->hd; i++) Ah[i] += wgt * half_to_f32(v16[i]);
#endif
            } else {
                const float *vf32 = (const float *)vj;
                for (int i = 0; i < a->hd; i++) Ah[i] += wgt * vf32[i];
            }
        }
    }
}

static void moe_block(oracle_t *m, const oracle_layer_t *ly, size_t layer_i,
                      const float *xn, float *out_add) {
    const int H = m->hidden, FF = m->ff;
    float *const rlog = m->rlog;
    int *const sel = m->sel;
    float *const selw = m->selw;
    if (ly->router == NULL && m->n_experts == 1 && m->top_k == 1) {
        /* dense clamp (real dense Llama models have no router tensor):
         * the single expert is always selected with weight 1.0 */
        sel[0] = 0;
        selw[0] = 1.0f;
    } else {
    lin_bf16(rlog, ly->router, ly->router_f, xn, H, m->n_experts);

    /* deterministic top-k: max first; ties -> lowest index */
    for (int kk = 0; kk < m->top_k; kk++) {
        int best = -1;
        float bv = -1e30f;
        for (int e2 = 0; e2 < m->n_experts; e2++) {
            int taken = 0;
            for (int t2 = 0; t2 < kk; t2++) if (sel[t2] == e2) taken = 1;
            if (!taken && rlog[e2] > bv) { bv = rlog[e2]; best = e2; }
        }
        sel[kk] = best;
        selw[kk] = bv;
    }
    softmax_prefix(selw, m->top_k);
    }

    for (int i = 0; i < H; i++) out_add[i] = 0.0f;
    const size_t layer_base = layer_i * (size_t)m->n_experts;
    const int has_w3 = m->ffn_matrices == 3;
    for (int kk = 0; kk < m->top_k; kk++) {
        const int e2 = sel[kk];
        const size_t iL = layer_base + (size_t)e2;
        const uint16_t *W1, *W2, *W3 = NULL;
        const float *F1 = NULL, *F2 = NULL, *F3 = NULL;   /* T1 f32 caches */
        if (m->streamed) {
            /* expert bytes stream off disk: same BYTES therefore bit-identical
             * outputs (proven by test_m5 budget-ladder gate). w1,w3,w2 are
             * adjacent in the trunk, so fetch ALL as ONE contiguous span -
             * cuts ring traffic per selected expert. */
            char jerr[192];
            uint64_t lo = m->w1_off[iL], hi1 = lo + m->w1_span;
            const uint64_t h2 = m->w2_off[iL] + m->w2_span;
            if (m->w2_off[iL] < lo) lo = m->w2_off[iL];
            if (h2 > hi1) hi1 = h2;
            if (has_w3) {
                const uint64_t lo3 = m->w3_off[iL];
                const uint64_t hi3 = lo3 + m->w3_span;
                if (lo3 < lo) lo = lo3;
                if (hi3 > hi1) hi1 = hi3;
            }
            const void *p = nn_ring_get(m->ring, lo, (size_t)(hi1 - lo),
                                        jerr, sizeof jerr);
            if (!p) { fprintf(stderr, "stream w1w2: %s\n", jerr); continue; }
            {
                const uint16_t *const base = (const uint16_t *)p;
                W1 = base + (size_t)(m->w1_off[iL] - lo) / sizeof(uint16_t);
                W2 = base + (size_t)(m->w2_off[iL] - lo) / sizeof(uint16_t);
                if (has_w3)
                    W3 = base + (size_t)(m->w3_off[iL] - lo) / sizeof(uint16_t);
            }
        } else {
            W1 = ly->w1 + (size_t)e2 * FF * H;
            W2 = ly->w2 + (size_t)e2 * H * FF;
            if (has_w3) W3 = ly->w3 + (size_t)e2 * FF * H;
            F1 = ly->w1f + (size_t)e2 * FF * H;
            F2 = ly->w2f + (size_t)e2 * H * FF;
            if (has_w3) F3 = ly->w3f + (size_t)e2 * FF * H;
        }
        if (nn_debug()) fprintf(stderr, "[fp16] fp16_on=%d pw=%p st=%d w1h=%p\n", m->fp16_on, (void *)m->pw, m->streamed, (void *)ly->w1h);
        if (m->q8ok && m->pw && !m->streamed && ly->w1qt
            && ly->router == NULL && m->n_experts == 1 && m->top_k == 1) {
            if (has_w3) {
                /* G4: w1+w3+act fused in ONE phase, one x-quant (bit-
                 * identical per-row order; gate-verified) */
                nn_gemv_q8t_gate_spin(m->hb, xn, ly->w1qt, ly->w1qs,
                                      ly->w3qt, ly->w3qs, m->act_fn,
                                      H, FF, m->pw);
            } else {
                nn_gemv_q8t_spin(m->hb, xn, ly->w1qt, ly->w1qs, H, FF, m->pw);
                act_apply(m->hb, FF, m->act_fn);
            }
            nn_gemv_q8t_spin(m->hb2, m->hb, ly->w2qt, ly->w2qs, FF, H, m->pw);
        } else if (m->q8ok && m->pw && !m->streamed && ly->w1q
            && ly->router == NULL && m->n_experts == 1 && m->top_k == 1) {
            nn_gemv_q8_spin(m->hb, xn,
                            ly->w1q + (size_t)e2 * FF * H * 33 / 32,
                            ly->w1s + (size_t)e2 * FF * (H / 32),
                            H, FF, m->pw);
            if (has_w3) {
                nn_gemv_q8_spin(m->hb3, xn,
                                ly->w3q + (size_t)e2 * FF * H * 33 / 32,
                                ly->w3s + (size_t)e2 * FF * (H / 32),
                                H, FF, m->pw);
                for (int i = 0; i < FF; i++)
                    m->hb[i] = m->act_fn(m->hb[i]) * m->hb3[i];
            } else {
                act_apply(m->hb, FF, m->act_fn);
            }
            nn_gemv_q8_spin(m->hb2, m->hb,
                            ly->w2q + (size_t)e2 * H * FF * 33 / 32,
                            ly->w2s + (size_t)e2 * H * (FF / 32),
                            FF, H, m->pw);
        } else if (m->f16mac && m->pw && !m->streamed && ly->w1h
                   && ly->router == NULL && m->n_experts == 1
                   && m->top_k == 1) {
            f2x16(xn, m->x16, H);
            nn_gemv_f16mac_spin(m->hb, m->x16, ly->w1h, H, FF, m->pw);
            if (has_w3) {
                nn_gemv_f16mac_spin(m->hb3, m->x16, ly->w3h, H, FF, m->pw);
                for (int i = 0; i < FF; i++)
                    m->hb[i] = m->act_fn(m->hb[i]) * m->hb3[i];
            } else {
                act_apply(m->hb, FF, m->act_fn);
            }
            f2x16(m->hb, m->x16, FF);
            nn_gemv_f16mac_spin(m->hb2, m->x16, ly->w2h, FF, H, m->pw);
        } else if (m->fp16_ok && m->pw && !m->streamed && ly->w1h
                   && ly->router == NULL && m->n_experts == 1
                   && m->top_k == 1) {
            if (has_w3) {
                /* w1+w3 in ONE pool phase (independent outputs) */
                nn_gemv_fp16_tiled_spin2(m->hb, m->hb3, xn,
                    (const uint16_t *)ly->w1h + (size_t)e2 * FF * H,
                    (const uint16_t *)ly->w3h + (size_t)e2 * FF * H,
                    H, FF, m->pw);
                for (int i = 0; i < FF; i++)
                    m->hb[i] = m->act_fn(m->hb[i]) * m->hb3[i];
            } else {
                nn_gemv_fp16_tiled_spin(m->hb, xn,
                    (const uint16_t *)ly->w1h + (size_t)e2 * FF * H,
                    H, FF, m->pw);
                act_apply(m->hb, FF, m->act_fn);
            }
            nn_gemv_fp16_tiled_spin(m->hb2, m->hb,
                                   (const uint16_t *)ly->w2h + (size_t)e2 * H * FF,
                              FF, H, m->pw);
        } else if (has_w3) {
            /* SWiGLU: y = w2( act(w1 x) . (w3 x) ) */
            lin_bf16(m->hb,  W1, F1, xn, H, FF);
            lin_bf16(m->hb3, W3, F3, xn, H, FF);
            for (int i = 0; i < FF; i++)
                m->hb[i] = m->act_fn(m->hb[i]) * m->hb3[i];
            lin_bf16(m->hb2, W2, F2, m->hb, FF, H);
        } else {
            lin_bf16(m->hb, W1, F1, xn, H, FF);
            act_apply(m->hb, FF, m->act_fn);
            lin_bf16(m->hb2, W2, F2, m->hb, FF, H);
        }
        float *restrict OA = out_add;
        const float *restrict HB = m->hb2;
        const float wk = selw[kk];
        for (int i = 0; i < H; i++) OA[i] += wk * HB[i];
    }
}

/* one token through all layers at sequence position pos (writes KV) */
/* B4: GPU decode opt-in gate (NN_DECGPU=1; default OFF keeps every
 * existing decode gate/ref on the CPU paths). Metal backend + dense clamp +
 * the flash-kernel contract; the int8/bf16 GEMVs stay CPU (bandwidth wall). */
static int dec_gpu_ok(const oracle_t *m)
{
    const nn_backend_t *sb = nn_backend_current();
    const char *e = getenv("NN_DECGPU");
    const int kvr = (int)(m->kv_heads * m->head_dim);
    return e != NULL && e[0] != '0' &&
           nn_metal_seq_available() && sb &&
           strcmp(sb->name, "metal") == 0 &&
           m->n_experts == 1 && m->top_k == 1 &&
           (m->ffn_matrices == 2 || m->ffn_matrices == 3) &&
           !m->streamed &&
           m->head_dim <= 256 && m->head_dim > 0 &&
           (m->hidden & 31) == 0 && (kvr & 63) == 0;
}

static void forward_token(oracle_t *m, int32_t token, int pos) {
    const int H = m->hidden;
    float *const att = m->att, *const attn_out = m->attn_out;
    float *const moe_out = m->moe_out, *const scores = m->scores;
    if (pos < 0 || pos >= m->max_ctx) {
        /* fail loudly (contract #7): silent wraparound here would corrupt
         * the KV cache of every other position */
        fprintf(stderr, "oracle: position %d outside context window %d\n",
                pos, m->max_ctx);
        exit(70);
    }
    pf_maybe_init();
    pf_steps++;

    PF_START(embed);
    {
        const uint16_t *restrict E = m->embed + (size_t)token * H;
        float *restrict X = m->x;
        for (int i = 0; i < H; i++) X[i] = b2f(E[i]);
    }

    PF_STOP(embed);

    const int nh = m->n_heads, hd = m->head_dim, kvh = m->kv_heads;
    for (int L = 0; L < m->n_layers; L++) {
        const oracle_layer_t *ly = &m->layers[L];
        PF_START(qkv);
        rms_g(m->xn, m->x, ly->in_norm, H, m->eps);
        /* W1: k/v row destinations (kv16 scratch or direct in-cache write) */
        float *kr = m->kv16
            ? m->kvscratch
            : (float *)m->k_cache + ((size_t)L * m->max_ctx + pos) * m->kvd;
        float *vr = m->kv16
            ? m->kvscratch + (size_t)m->kvd
            : (float *)m->v_cache + ((size_t)L * m->max_ctx + pos) * m->kvd;
        /* W5a (opt-in NN_FUSED_QKV): quantize x ONCE, one pool phase for
         * q|k|v - bit-identical (same per-row kb order as the 3-phase
         * chain; measured-NULL at q05, NEVER measured at q15 where rows
         * amortize the segment branch). */
        /* W5a/q15: fused q|k|v is the Q8 DEFAULT (bit-identical - same
         * per-row kb order - and +1.6% e2e at q15 vs 3-phase). Opt out
         * with NN_FUSED_QKV=0. */
        const char *fq = getenv("NN_FUSED_QKV");
        const int fused = (fq == NULL || fq[0] != '0')
            && m->q8ok && m->pw && ly->qqt && ly->kqt && ly->vqt;
        fprintf(stderr, "OLD L%d xn0=%.6g q0=%.6g\n", L, m->xn[0], m->q[0]);
        if (fused)
            nn_gemv_q8t3_spin(m->q, kr, vr, m->xn,
                              ly->qqt, ly->qqs, ly->kqt, ly->kqs,
                              ly->vqt, ly->vqs,
                              H, H, kvh * hd, kvh * hd, m->pw);
        else if (m->q8ok && m->pw && ly->qqt)   /* G1: int8-class q */
            nn_gemv_q8t_spin(m->q, m->xn, ly->qqt, ly->qqs, H, H, m->pw);
        else if (m->fp16_ok && m->pw && ly->qh)   /* tiled bf16 q */
            nn_gemv_fp16_tiled_spin(m->q, m->xn, ly->qh, H, H, m->pw);
        else
            lin_bf16(m->q, ly->q, ly->qf, m->xn, H, H);
        add_attn_bias(m->q, ly->qb, H);   /* A6 */
        if (m->rope_on) rope_apply(m, m->q, pos, hd, nh);
        if (fused) {
            /* fused kernel already wrote kr/vr: bias+rope same order */
            add_attn_bias(kr, ly->kb, kvh * hd);
            if (m->rope_on) rope_apply(m, kr, pos, hd, kvh);
            add_attn_bias(vr, ly->vb, kvh * hd);
        } else {
            /* GQA: k/v project kv_heads*head_dim dims (rows H wide; stale
             * tail bytes never read). RoPE rotates kv_heads groups. */
            if (m->q8ok && m->pw && ly->kqt)
                nn_gemv_q8t_spin(kr, m->xn, ly->kqt, ly->kqs, H, kvh * hd, m->pw);
            else if (m->fp16_ok && m->pw && ly->kh)
                nn_gemv_fp16_tiled_spin(kr, m->xn, ly->kh, H, kvh * hd, m->pw);
            else
                lin_bf16(kr, ly->k, ly->kf, m->xn, H, kvh * hd);
            add_attn_bias(kr, ly->kb, kvh * hd);   /* A6 */
            if (m->rope_on) rope_apply(m, kr, pos, hd, kvh);
            if (m->q8ok && m->pw && ly->vqt)
                nn_gemv_q8t_spin(vr, m->xn, ly->vqt, ly->vqs, H, kvh * hd, m->pw);
            else if (m->fp16_ok && m->pw && ly->vh)
                nn_gemv_fp16_tiled_spin(vr, m->xn, ly->vh, H, kvh * hd, m->pw);
            else
                lin_bf16(vr, ly->v, ly->vf, m->xn, H, kvh * hd);
            add_attn_bias(vr, ly->vb, kvh * hd);   /* A6 */
        }
        if (m->kv16) {
            kv_store_row(m, L, pos, kr, m->k_cache);
            kv_store_row(m, L, pos, vr, m->v_cache);
        }
        PF_STOP(qkv);

        const float inv = 1.0f / sqrtf((float)hd);
        PF_START(attn_scores);
        if (dec_gpu_ok(m)) {
            /* B4: GPU decode attention - the prefill flash kernel with T=1:
             * att = softmax(q . K[:, g]^T * inv, causal 0..pos) . V[:, g].
             * Reads m->q and the shared KV cache, writes m->att; the CPU
             * attention path below is bypassed. One CB per layer-attention. */
            nn_metal_seq_t *sd = NULL;
            const int okd =
                nn_metal_seq_begin(&sd) == 0 &&
                nn_metal_seq_flash_attn(sd, m->att, m->q, m->k_cache,
                                        m->v_cache, L, 1, pos + 1, pos,
                                        nh, hd, kvh, H, m->kvd, m->max_ctx,
                                        m->kv16, inv) == 0 &&
                nn_metal_seq_end(sd) == 0;
            if (!okd) {
                fprintf(stderr, "decode: GPU attention failed\n");
                exit(70);
            }
        } else {
        {
            /* G2b: one pool phase runs scores+softmax+mix for all heads
             * (bit-identical per-head order; disjoint writes). Serial
             * fallback when no pool. */
            datt_t da = { m, L, pos, nh, hd, kvh,
                          m->pw ? nn_pw_threads(m->pw) : 1, inv,
                          m->q, att, scores };
            if (m->pw && da.nth > 1 && nh >= 2) {
                /* one job per head: pw's atomic claim counter load-balances
                 * 12 heads over 8 workers dynamically */
                datt_t da2 = da;
                da2.nth = nh;
                nn_pw_begin(m->pw, (size_t)nh, decode_attn_job, &da2);
                nn_pw_wait(m->pw);
            } else {
                da.nth = 1;
                decode_attn_job(0, &da);
            }
        }
        }
        PF_STOP(attn_scores);

        PF_START(attn_mix);
        if (m->q8ok && m->pw && ly->oqt)   /* G1b: int8-class o-proj */
            nn_gemv_q8t_spin(attn_out, att, ly->oqt, ly->oqs, H, H, m->pw);
        else if (m->fp16_ok && m->pw && ly->oh)
            nn_gemv_fp16_tiled_spin(attn_out, att, ly->oh, H, H, m->pw);
        else
            lin_bf16(attn_out, ly->o, ly->of, att, H, H);
        for (int i = 0; i < H; i++) m->x[i] += attn_out[i];
        PF_STOP(attn_mix);

        PF_START(moe);      /* includes post-norm (bucket accounting) */
        rms_g(m->xn, m->x, ly->post_norm, H, m->eps);
        moe_block(m, ly, (size_t)L, m->xn, moe_out);
        PF_STOP(moe);
        for (int i = 0; i < H; i++) m->x[i] += moe_out[i];
    }

    /* final norm WITH learned weights, then lm_head */
    PF_START(final);
    {
        double ss = 0.0;
        for (int i = 0; i < H; i++) ss += (double)m->x[i] * (double)m->x[i];
        const float inv = (float)(1.0 / sqrt(ss / (double)H + (double)m->eps));
        for (int i = 0; i < H; i++)
            m->xn[i] = m->x[i] * inv * b2f(m->final_norm[i]);
        if (m->f16mac && m->pw && m->lm_head_h) {
            f2x16(m->xn, m->x16, H);
            nn_gemv_f16mac_spin(m->logits, m->x16, m->lm_head_h,
                                H, m->vocab, m->pw);
        }
        /* G3 (docs/perf/gaps.md): under NN_Q8 the int8 lm_head tiles were
         * built at load but UNREACHABLE - the bf16 branch was checked
         * first, reading 467 MB/token instead of 262 MB at 1.5B. Q8 class
         * now uses the q8 lm_head (matches llama.cpp Q8_0, which
         * quantizes the output head too). */
        else if (m->q8ok && m->lm_head_qt && m->pw)
            nn_gemv_q8t_spin(m->logits, m->xn, m->lm_head_qt,
                             m->lm_head_qs, H, m->vocab, m->pw);
        else if (m->fp16_on && m->pw && m->lm_head_h && m->fp16_ok)
            nn_gemv_fp16_tiled_spin(m->logits, m->xn, m->lm_head_h,
                              H, m->vocab, m->pw);
        else if (m->lm_head_qt && m->pw)
            nn_gemv_q8t_spin(m->logits, m->xn, m->lm_head_qt,
                             m->lm_head_qs, H, m->vocab, m->pw);
        else if (m->lm_head_q8 && m->pw)
            nn_gemv_q8_spin(m->logits, m->xn, m->lm_head_q8,
                            m->lm_head_ws, H, m->vocab, m->pw);
        else if (m->lm_head_q8)
            nn_gemv_q8_pooled(m->logits, m->xn, m->lm_head_q8,
                              m->lm_head_ws, H, m->vocab, m->tp);
        else if (m->lm_head_f && g_use_cached)
            nn_backend_matmul_f32(m->logits, m->xn, m->lm_head_f,
                                      H, m->vocab);
        else
            nn_backend_matmul_bf16(m->logits, m->xn, m->lm_head, H, m->vocab);
    }
    PF_STOP(final);
}

/* Gap D: batched dense prefill - one GEMM pass over T tokens. Requires the
 * dense clamp (n_experts=1, top_k=1, no router); MoE models fall back to
 * per-token oracle_step (the fallback stays selectable). Numerics are
 * tolerance-class vs stepwise (GEMM accumulation order differs); streamed
 * expert bytes are untouched because a dense model has no ring experts
 * (w1/w2/w3 resident, T1 caches active when the tuner picked Accelerate). */
/* fetch expert e2 of layer layer_i for the BATCH (gap D streamed support):
 * resident -> ly->wXf slice pointers; streamed -> ONE ring fetch of the
 * w1(+w3)+w2 span, widened into EF1/EF3/EF2 (per-batch, not per-token).
 * Also returns the bf16 pointers for the non-cached fallback. */
static int fetch_expert_fp(oracle_t *m, const oracle_layer_t *ly,
                           size_t layer_i, int e2, int f3,
                           const uint16_t *RB, float *EF1, float *EF3,
                           float *EF2,
                           const float **W1e, const float **W3e,
                           const float **W2e,
                           const uint16_t **W1b, const uint16_t **W3b,
                           const uint16_t **W2b) {
    (void)RB;   /* the ring get returns mapped bytes directly; no temp */
    const size_t ffh = (size_t)m->ff * m->hidden;
    if (!m->streamed) {
        *W1e = ly->w1f ? ly->w1f + (size_t)e2 * ffh : NULL;
        *W2e = ly->w2f ? ly->w2f + (size_t)e2 * ffh : NULL;
        *W3e = (f3 && ly->w3f) ? ly->w3f + (size_t)e2 * ffh : NULL;
        *W1b = ly->w1 + (size_t)e2 * ffh;
        *W2b = ly->w2 + (size_t)e2 * ffh;
        *W3b = f3 ? ly->w3 + (size_t)e2 * ffh : NULL;
        return 1;
    }
    const size_t iL = layer_i * (size_t)m->n_experts + (size_t)e2;
    char jerr[192];
    uint64_t lo = m->w1_off[iL], hi1 = lo + m->w1_span;
    const uint64_t h2 = m->w2_off[iL] + m->w2_span;
    if (m->w2_off[iL] < lo) lo = m->w2_off[iL];
    if (h2 > hi1) hi1 = h2;
    if (f3) {
        const uint64_t lo3 = m->w3_off[iL];
        const uint64_t hi3 = lo3 + m->w3_span;
        if (lo3 < lo) lo = lo3;
        if (hi3 > hi1) hi1 = hi3;
    }
    const void *p = nn_ring_get(m->ring, lo, (size_t)(hi1 - lo),
                                jerr, sizeof jerr);
    if (!p) { fprintf(stderr, "prefill stream: %s\n", jerr); return 0; }
    const uint16_t *base = (const uint16_t *)p;
    const uint16_t *b1 = base + (size_t)(m->w1_off[iL] - lo) / 2;
    const uint16_t *b2 = base + (size_t)(m->w2_off[iL] - lo) / 2;
    for (size_t i = 0; i < ffh; i++) EF1[i] = b2f(b1[i]);
    for (size_t i = 0; i < ffh; i++) EF2[i] = b2f(b2[i]);
    *W1e = EF1; *W2e = EF2; *W1b = b1; *W2b = b2;
    if (f3) {
        const uint16_t *b3 = base + (size_t)(m->w3_off[iL] - lo) / 2;
        for (size_t i = 0; i < ffh; i++) EF3[i] = b2f(b3[i]);
        *W3e = EF3; *W3b = b3;
    } else { *W3e = NULL; *W3b = NULL; }
    return 1;
}

/* G7-lite: the GEMM prefill path runs on f32 copies (cblas); when the
 * fast decode paths skipped those at load, widen them here ONCE - the
 * values are identical to the eager path (b2f is exact), so prefill
 * results are unchanged (gate-verified). */
static void ensure_f32(oracle_t *m) {
    if (m->streamed) return;
    const size_t kvdn = (size_t)m->kv_heads * m->head_dim;
    const size_t ffe = (size_t)m->ff * m->hidden;
    for (int L = 0; L < m->n_layers; L++) {
        oracle_layer_t *ly = &m->layers[L];
        if (!ly->qf) ly->qf = widen_w(ly->q, (size_t)m->hidden * m->hidden);
        if (!ly->kf) ly->kf = widen_w(ly->k, (size_t)m->hidden * kvdn);
        if (!ly->vf) ly->vf = widen_w(ly->v, (size_t)m->hidden * kvdn);
        if (!ly->of) ly->of = widen_w(ly->o, (size_t)m->hidden * m->hidden);
        /* iteration 47 single-copy mode: under the metal backend the expert
         * and lm_head GEMMs read the bf16 blob on the GPU (and a CPU slice
         * widens its own rows on the fly), so the resident f32 copies -
         * 6 GB at 1.5B, the memory-pressure source under NN_TILED - are
         * not built. q/k/v/o stay f32 (the attention path still uses them). */
        /* Single-copy rule with the GPU path active: skip the resident f32
         * expert cache when the expert GEMMs are big enough for the GPU at
         * the standard chunk (2*512*H*FF >= 1 GFLOP - the gemm_hetero
         * threshold): 6 GB saved at 1.5B, 1.2 GB at 0.5B. Models whose
         * expert GEMMs stay sub-GFLOP (SmolLM2: 0.9 GFLOP) keep the cache
         * (0.3 GB) so Accelerate runs them at full speed instead of the
         * per-call widen (smol prefill 2885 vs 2373 tok/s). */
        const int gpu_takes_experts =
            2.0 * 512.0 * (double)m->hidden * (double)m->ff >= 1.0e9;
        const int skip_experts = het_active() && gpu_takes_experts;
        if (!skip_experts) {
            if (!ly->w1f) ly->w1f = widen_w(ly->w1, (size_t)m->n_experts * ffe);
            if (!ly->w2f) ly->w2f = widen_w(ly->w2, (size_t)m->n_experts * ffe);
            if (m->ffn_matrices == 3 && !ly->w3f)
                ly->w3f = widen_w(ly->w3, (size_t)m->n_experts * ffe);
        }
        if (!ly->qf || !ly->kf || !ly->vf || !ly->of ||
            (!skip_experts && (!ly->w1f || !ly->w2f ||
                               (m->ffn_matrices == 3 && !ly->w3f)))) {
            fprintf(stderr, "oracle: oom lazy widen (prefill)\n");
            exit(70);
        }
    }
    if (!m->lm_head_f &&
        !(het_active() && 2.0 * 512.0 * (double)m->hidden * (double)m->vocab >= 1.0e9)) {
        m->lm_head_f = widen_w(m->lm_head,
                               (size_t)m->vocab * (size_t)m->hidden);
        if (!m->lm_head_f) { fprintf(stderr, "oracle: oom lm_head widen\n"); exit(70); }
    }
}

void oracle_prefill_warm(oracle_t *m) {
    if (g_use_cached) ensure_f32(m);
}

void oracle_prefill_dense(oracle_t *m, const int32_t *tokens, size_t T,
                        int start_pos) {
    if (T == 0) return;
    if (g_use_cached) ensure_f32(m);
    /* ffn 2 or 3 required; streamed experts are FETCHED ONCE per batch via
     * the ring (the per-token fetch+widen disappears). Anything else falls
     * back to per-token steps (the fallback stays selectable). */
    pf_maybe_init();
    if (m->ffn_matrices != 2 && m->ffn_matrices != 3) {
        for (size_t t = 0; t < T; t++) oracle_step(m, tokens[t], (int)t);
        return;
    }
    const int H = m->hidden, FF = m->ff, V = m->vocab;
    const int nh = m->n_heads, hd = m->head_dim, kvh = m->kv_heads;
    if (T > 512) T = 512;                 /* scratch cap; CLI chunks larger */
    const size_t TH = T * (size_t)H, TFF = T * (size_t)FF;
    const size_t KVROWS = (size_t)kvh * hd;
    const size_t NL = (size_t)m->n_experts;
    const size_t GRPMAX = T * (size_t)m->top_k;
    const size_t xb_bytes = TH * sizeof(float) * 5 + TFF * 2 * sizeof(float) +
                       T * KVROWS * 2 * sizeof(float) +
                       (size_t)nh * T * (T + (size_t)start_pos) * sizeof(float) +
                       T * NL * sizeof(float) +
                       GRPMAX * (sizeof(float) + sizeof(int32_t)) +
                       GRPMAX * (H + 2 * FF + 2) * sizeof(float) +
                       (size_t)FF * H * 3 * (sizeof(float) + sizeof(uint16_t)) + 64;
    /* page-aligned + registered as a zero-copy Metal region (iteration 47):
     * every prefill scratch matrix (X, XN, GB1-3, HB, HB3) is GPU-visible as
     * (buffer, offset) - the GPU half of a split GEMM reads X and writes its
     * Y columns in place while the CPU half writes the others */
    float *XB = page_alloc(xb_bytes, 1);
    if (!XB) { fprintf(stderr, "prefill: oom scratch\n"); exit(70); }
    nn_metal_register_region(XB, xb_bytes);
    float *X = XB, *XN = X + TH, *Q = XN + TH, *ATT = Q + TH;
    float *MOE = ATT + TH, *HB = MOE + TH, *HB3 = HB + TFF;
    float *K = HB3 + TFF, *VB = K + T * KVROWS;
    float *scores = VB + T * KVROWS;
    float *rlog = scores + (size_t)nh * T * T;
    float *SW = rlog + T * NL;
    int32_t *SEL = (int32_t *)(SW + GRPMAX);
    float *GB1 = (float *)(SEL + GRPMAX);   /* gathered x [GRPMAX][H] */
    float *GB2 = GB1 + GRPMAX * H;          /* w1 out [GRPMAX][FF] */
    float *GB3 = GB2 + GRPMAX * FF;         /* w3 out [GRPMAX][FF] */
    float *SWg = GB3 + GRPMAX * FF;         /* per-group weights */
    int32_t *TG = (int32_t *)(SWg + GRPMAX); /* source token per group row */
    /* streamed-expert scratch: bf16 fetch buffer + 3 f32 widen targets.
     * FF*H is even for all supported models (gram: even product of ints? not
     * guaranteed - align EF1 explicitly). */
    uint16_t *RB = (uint16_t *)(TG + GRPMAX);
    float *EF1 = (float *)(((uintptr_t)(RB + (size_t)3 * FF * H) + 3u)
                           & ~(uintptr_t)3u);
    float *EF3 = EF1 + (size_t)FF * H;
    float *EF2 = EF3 + (size_t)FF * H;

    /* embed all T tokens */
    PF_START(embed);
    {
        pj_t J = { m, T, 0, tokens, X, NULL, NULL, NULL, NULL,
                   H, 0, 0, NULL, NULL, 0.0f };
        pj_run(m, T, &J, pj_embed_fn);
    }
    PF_STOP(embed);
    float *rope_cs = NULL;
    const int rope_half = hd / 2;
    if (m->rope_on)
        rope_cs = rope_cache_build(m, T, hd, (int)start_pos, rope_half);

    /* B2: whole-layer GPU sequence (NN_BACKEND=metal). Feasibility is probed
     * ONCE per prefill from the model dims: dense-clamp layers, silu act,
     * GEMM shapes inside the kernel contracts (K%32, N%64), and the seq
     * library online. Under the sequence each layer becomes TWO command
     * buffers (pre/post the CPU attention) instead of per-GEMM round trips:
     * [norm, q/k/v GEMMs, RoPE] and [o GEMM, resid, norm, w1/w3 GEMMs,
     * silu*mul, w2 GEMM, resid]; the final norm+lm_head become a third. */
    int seq_on = 0;
    {
        const nn_backend_t *sb = nn_backend_current();
        const int kvr = (int)KVROWS;
        seq_on = nn_metal_seq_available() && sb &&
                 strcmp(sb->name, "metal") == 0 &&
                 m->n_experts == 1 && m->top_k == 1 &&
                 m->ffn_matrices == 3 && m->act_fn == act_silu &&
                 !m->gemm_i8 && !m->streamed &&
                 2.0 * 512.0 * (double)H * (double)m->ff >= 1.0e9 &&
                 (H & 63) == 0 && (H & 31) == 0 &&
                 (m->ff & 63) == 0 && (m->ff & 31) == 0 &&
                 (m->vocab & 63) == 0 && (kvr & 63) == 0 &&
                 (!m->rope_on || rope_cs != NULL) &&
                 m->head_dim <= 256;
        if (seq_on && m->rope_on)
            nn_metal_register_region(rope_cs,
                                     T * 2 * (size_t)rope_half * sizeof(float));
        if (seq_on) {
            const size_t kvel = (size_t)m->n_layers * (size_t)m->max_ctx
                                * (size_t)m->kvd;
            const size_t keb = kvel * (m->kv16 ? sizeof(uint16_t)
                                               : sizeof(float));
            nn_metal_register_region(m->k_cache, keb);
            nn_metal_register_region(m->v_cache, keb);
        }
    }


    for (int L = 0; L < m->n_layers; L++) {
        PF_START(qkv);
        const oracle_layer_t *ly = &m->layers[L];
        if (seq_on) {
            /* B2: one command buffer for [norm, q/k/v GEMMs, RoPE]; the GQA
             * k-rows rotate on the GPU (same expression order as the CPU
             * rope), biases and KV cache rows stay CPU per-token work. */
            nn_metal_seq_t *s1 = NULL;
            const int ok1 =
                nn_metal_seq_begin(&s1) == 0 &&
                nn_metal_seq_rmsnorm(s1, XN, X, ly->in_norm, (int)T, H,
                                     m->eps) == 0 &&
                nn_metal_seq_stage_gemm(s1, Q, H, XN, ly->q, H, H,
                                        (int)T) == 0 &&
                nn_metal_seq_stage_gemm(s1, K, (int)KVROWS, XN, ly->k, H,
                                        (int)KVROWS, (int)T) == 0 &&
                nn_metal_seq_stage_gemm(s1, VB, (int)KVROWS, XN, ly->v, H,
                                        (int)KVROWS, (int)T) == 0 &&
                (!ly->qb || nn_metal_seq_addbias(s1, Q, ly->qb, (int)T, H) == 0) &&
                (!ly->kb || nn_metal_seq_addbias(s1, K, ly->kb, (int)T,
                                                 (int)KVROWS) == 0) &&
                (!ly->vb || nn_metal_seq_addbias(s1, VB, ly->vb, (int)T,
                                                 (int)KVROWS) == 0) &&
                nn_metal_seq_rope(s1, Q, rope_cs, nh, hd, rope_half,
                                  (int)T) == 0 &&
                nn_metal_seq_rope(s1, K, rope_cs, kvh, hd, rope_half,
                                  (int)T) == 0 &&
                nn_metal_seq_end(s1) == 0;
            if (!ok1) {
                fprintf(stderr, "prefill: GPU sequence qkv failed\n");
                exit(70);
            }
        } else {
            {
                pj_t J = { m, T, 0, NULL, X, XN, NULL, NULL, NULL,
                           H, 0, 0, NULL, ly->in_norm, m->eps };
                pj_run(m, T, &J, pj_rms_fn);
            }
            /* W4: i8mm GEMM on the q8 tiles when enabled (else f32 sgemm). */
            gemm_prefill(m, Q, XN, ly->qqt, ly->qqs, H, H, (int)T,
                         ly->q, ly->qf);
            gemm_prefill(m, K, XN, ly->kqt, ly->kqs, H, (int)KVROWS, (int)T,
                         ly->k, ly->kf);
            gemm_prefill(m, VB, XN, ly->vqt, ly->vqs, H, (int)KVROWS, (int)T,
                         ly->v, ly->vf);
        }
        for (size_t t = 0; t < T; t++) {
            const int p = start_pos + (int)t;
            /* W1: under kv16, k/v rows are built in the f32 scratch then
             * converted at store (f32-KV writes the cache directly). */
            float *kr = m->kv16
                ? m->kvscratch
                : (float *)m->k_cache
                  + ((size_t)L * m->max_ctx + p) * m->kvd;
            float *vr = m->kv16
                ? m->kvscratch + (size_t)m->kvd
                : (float *)m->v_cache
                  + ((size_t)L * m->max_ctx + p) * m->kvd;
            /* A6: attention projection biases (llama applies these);
             * under the GPU sequence they were added inside the command
             * buffer BEFORE the RoPE, matching the CPU order. */
            if (!seq_on) {
                add_attn_bias(Q + t * H, ly->qb, H);
                add_attn_bias(K + t * KVROWS, ly->kb, (int)KVROWS);
                add_attn_bias(VB + t * KVROWS, ly->vb, (int)KVROWS);
            }
            memcpy(kr, K + t * KVROWS, KVROWS * sizeof(float));
            memcpy(vr, VB + t * KVROWS, KVROWS * sizeof(float));
            if (m->rope_on && !seq_on) {
                rope_apply_cs(Q + t * H, hd, nh, rope_half, rope_cs, t);
                rope_apply_cs(kr, hd, kvh, rope_half, rope_cs, t);
            }
            /* under the GPU sequence the Q/K blocks arrived pre-rotated */
            if (m->kv16) {
                kv_store_row(m, L, p, kr, m->k_cache);
                kv_store_row(m, L, p, vr, m->v_cache);
            }
        }
        PF_STOP(qkv);
        /* per-head causal attention over the batch: row parcels via the
         * thread pool (big self-contained rows -> handshake amortized). */

        PF_START(attn_scores);
        if (!seq_on) {
        memset(ATT, 0, TH * sizeof(float));
        {
            const float inv = 1.0f / sqrtf((float)hd);
            /* iteration 48a: the flash and pooled paths both bound the causal
             * window by start+i (prefill_attn_flash `start`, pfa_t S-T+i), so
             * they serve EVERY chunk of a long prompt, not just the first.
             * Before, chunks with start_pos > 0 fell to the serial O(T*S)
             * loop below: an 1800-token prompt prefilled at ~20 tok/s. */
            if (nn_pfa_en() && m->tp && T <= 512 &&
                /* dense-clamp layers only: flash-attn arithmetic diffs flip
                 * expert selection through the MoE router beyond the 1e-2
                 * batch-vs-incremental tolerance (m13); routed layers keep
                 * the pooled path (identical to pre-P1). */
                ly->router == NULL && m->n_experts == 1 && m->top_k == 1) {
                prefill_attn_flash(m, Q, ATT, L, T, T + (size_t)start_pos,
                                   nh, hd, kvh, H, inv, (size_t)start_pos);
            } else {
                pfa_t pa = { m, Q, ATT, scores, L, nh, hd, kvh, H,
                             m->tp_n, start_pos, inv, T,
                             T + (size_t)start_pos,
                             getenv("NN_PFSTREAM") != NULL };
                if (m->tp && T <= 512 &&
                    (size_t)nh * T >= 4u * m->tp_n) {
                    nn_tp_run(m->tp, (size_t)m->tp_n,
                              prefill_attn_row_job, &pa);
                } else {
                const size_t SG = T + (size_t)start_pos;
                for (int h = 0; h < nh; h++) {
                    const size_t hoff = (size_t)h * hd;
                    const int gk = (h * kvh) / nh;   /* D3 fix: GQA group */
                    float *sh = scores + (size_t)h * SG * T;
                    for (size_t i = 0; i < T; i++) {
                        const float *qi = Q + i * H + hoff;
                        float *si = sh + i * SG;
                        const size_t upto = start_pos + i;
                        for (size_t j = 0; j <= upto; j++) {
                            si[j] = kdot_pref(m, qi, krow(m, L, (int)j,
                                                       gk, hd), hd, inv);
                        }
                        softmax_prefix(si, (int)upto + 1);
                    }
                }
                for (int h = 0; h < nh; h++) {
                    const size_t hoff = (size_t)h * hd;
                    const float *sh = scores + (size_t)h * SG * T;
                    for (size_t i = 0; i < T; i++) {
                        float *Ai = ATT + i * H + hoff;
                        const int g = (int)((h * kvh) / nh);
                        const size_t upto = start_pos + i;
                        for (size_t j = 0; j <= upto; j++) {
                            const float wgt = sh[i * SG + j];
                            const void *vj = vrow(m, L, (int)j, g, hd);
                            for (int d = 0; d < hd; d++)
                                Ai[d] += wgt * vget(m, vj, d);
                        }
                    }
                }
            }
            }
        }
        }   /* !seq_on: CPU attention */
        PF_STOP(attn_scores);
        PF_START(moe);
        if (seq_on) {
            /* B2+B3: [flash attention, o GEMM, resid1, post-norm, w1/w3
             * GEMMs, silu*mul, w2 GEMM, resid2] in ONE command buffer.
             * The GPU attention (first op) writes ATT from the shared KV
             * cache; the o GEMM below reads it via queue order. */
            const int f3 = m->ffn_matrices == 3;
            const float *W1e, *W3e, *W2e; const uint16_t *W1b, *W3b, *W2b;
            if (!fetch_expert_fp(m, ly, (size_t)L, 0, f3, RB, EF1, EF3, EF2,
                                 &W1e, &W3e, &W2e, &W1b, &W3b, &W2b)) continue;
            (void)W1e; (void)W3e; (void)W2e;   /* seq reads the bf16 blob */
            nn_metal_seq_t *s2 = NULL;
            nn_metal_seq_t *s2b = NULL;
            const float attn_inv = 1.0f / sqrtf((float)hd);
            const int ok2 =
                nn_metal_seq_begin(&s2) == 0 &&
                nn_metal_seq_flash_attn(s2, ATT, Q, m->k_cache, m->v_cache,
                                        L, (int)T, (int)(T + start_pos),
                                        (int)start_pos, nh, hd, kvh, H,
                                        m->kvd, m->max_ctx, m->kv16,
                                        attn_inv) == 0 &&
                nn_metal_seq_stage_gemm(s2, MOE, H, ATT, ly->o, H, H,
                                        (int)T) == 0 &&
                nn_metal_seq_resid(s2, X, MOE, (int)T, H) == 0 &&
                nn_metal_seq_end(s2) == 0;
            const int ok2b =
                ok2 &&
                nn_metal_seq_begin(&s2b) == 0 &&
                nn_metal_seq_rmsnorm(s2b, XN, X, ly->post_norm, (int)T, H,
                                     m->eps) == 0 &&
                nn_metal_seq_stage_gemm(s2b, HB, FF, XN, W1b, H, FF,
                                        (int)T) == 0 &&
                nn_metal_seq_stage_gemm(s2b, HB3, FF, XN, W3b, H, FF,
                                        (int)T) == 0 &&
                nn_metal_seq_act(s2b, HB, HB3, (int)T, FF, 1, f3) == 0 &&
                nn_metal_seq_stage_gemm(s2b, MOE, H, HB, W2b, FF, H,
                                        (int)T) == 0 &&
                nn_metal_seq_resid(s2b, X, MOE, (int)T, H) == 0 &&
                nn_metal_seq_end(s2b) == 0;
            if (!ok2b) {
                fprintf(stderr, "prefill: GPU sequence ffn failed\n");
                exit(70);
            }
        } else {
            gemm_prefill(m, MOE, ATT, ly->oqt, ly->oqs, H, H, (int)T,
                         ly->o, ly->of);
            {
                pj_t J = { m, T, 0, NULL, X, NULL, MOE, NULL, NULL,
                           H, 0, 0, NULL, NULL, 0.0f };
                pj_run(m, T, &J, pj_resid_fn);
            }

            /* MoE: dense clamp (single expert, no router) OR routed top-k with
             * per-expert grouped GEMMs over the batch (resident experts only;
             * the streamed ring path falls back to per-token steps). */
            {
                pj_t J = { m, T, 0, NULL, X, XN, NULL, NULL, NULL,
                           H, 0, 0, NULL, ly->post_norm, m->eps };
                pj_run(m, T, &J, pj_rms_fn);
            }
            if (ly->router == NULL && m->n_experts == 1 && m->top_k == 1) {
                const int f3 = m->ffn_matrices == 3;
                const float *W1e, *W3e, *W2e; const uint16_t *W1b, *W3b, *W2b;
                if (!fetch_expert_fp(m, ly, (size_t)L, 0, f3, RB, EF1, EF3, EF2,
                                     &W1e, &W3e, &W2e, &W1b, &W3b, &W2b)) continue;
                /* iteration 47: w1 and w3 share X - queue both GPU GEMMs before
                 * any wait (no idle gap); falls back to the per-matrix path */
                if (m->gemm_i8 || !f3 ||
                    gemm_hetero2(m, HB, HB3, XN, W1b, W3b, W1e, W3e, H, FF, (int)T) != 0) {
                    gemm_prefill(m, HB, XN, ly->w1qt, ly->w1qs, H, FF, (int)T,
                                 W1b, W1e);
                    if (f3)
                        gemm_prefill(m, HB3, XN, ly->w3qt, ly->w3qs, H, FF, (int)T,
                                     W3b, W3e);
                }
                {
                    pj_t J = { m, T, 0, NULL, NULL, NULL, NULL, HB,
                               f3 ? HB3 : NULL, H, FF, f3, m->act_fn,
                               NULL, 0.0f };
                    pj_run(m, T, &J, pj_act_fn);
                }
                gemm_prefill(m, MOE, HB, ly->w2qt, ly->w2qs, FF, H, (int)T,
                             W2b, W2e);
                {
                    pj_t J = { m, T, 0, NULL, X, NULL, MOE, NULL, NULL,
                               H, 0, 0, NULL, NULL, 0.0f };
                    pj_run(m, T, &J, pj_resid_fn);
            }
        } else {
            /* routed MoE: router GEMM over the batch, per-token top-k */
            if (g_use_cached)
                nn_backend_matmul_f32_T(rlog, XN, ly->router_f,
                                            H, (int)NL, (int)T);
            else
                for (size_t t = 0; t < T; t++)
                    lin_bf16(rlog + t * NL, ly->router, ly->router_f,
                             XN + t * H, H, (int)NL);
            for (size_t t = 0; t < T; t++)
                for (int kk = 0; kk < m->top_k; kk++) {
                    int best = -1;
                    float bv = -1e30f;
                    for (int e2 = 0; e2 < m->n_experts; e2++) {
                        int taken = 0;
                        for (int t2 = 0; t2 < kk; t2++)
                            if (SEL[t * (size_t)m->top_k + t2] == e2) taken = 1;
                        if (!taken && rlog[t * NL + e2] > bv) {
                            bv = rlog[t * NL + e2]; best = e2;
                        }
                    }
                    SEL[t * (size_t)m->top_k + kk] = best;
                    SW[t * (size_t)m->top_k + kk] = bv;
                }
            if (m->top_k > 1)
                for (size_t t = 0; t < T; t++)
                    softmax_prefix(SW + t * (size_t)m->top_k, m->top_k);
            memset(MOE, 0, TH * sizeof(float));
            for (int e2 = 0; e2 < m->n_experts; e2++) {
                size_t cnt = 0;
                for (size_t t = 0; t < T; t++)
                    for (int kk = 0; kk < m->top_k; kk++)
                        if (SEL[t * (size_t)m->top_k + kk] == e2) cnt++;
                if (cnt == 0) continue;
                size_t g2 = 0;
                for (size_t t = 0; t < T; t++)
                    for (int kk = 0; kk < m->top_k; kk++) {
                        if (SEL[t * (size_t)m->top_k + kk] != e2) continue;
                        memcpy(GB1 + g2 * H, XN + t * H, H * sizeof(float));
                        SWg[g2] = SW[t * (size_t)m->top_k + kk];
                        TG[g2] = (int)t;
                        g2++;
                    }
                const int f3 = m->ffn_matrices == 3;
                const float *W1e, *W3e, *W2e;
                const uint16_t *W1b, *W3b, *W2b;
                if (!fetch_expert_fp(m, ly, (size_t)L, e2, f3, RB,
                                     EF1, EF3, EF2,
                                     &W1e, &W3e, &W2e,
                                     &W1b, &W3b, &W2b)) continue;
                if (g_use_cached && W1e && (!f3 || W3e)) {
                    if (gemm_hetero(m, GB2, GB1, W1b, W1e, H, FF, (int)cnt) != 0)
                        nn_backend_matmul_f32_T(GB2, GB1, W1e, H, FF,
                                                (int)cnt);
                    if (f3 && gemm_hetero(m, GB3, GB1, W3b, W3e, H, FF, (int)cnt) != 0)
                        nn_backend_matmul_f32_T(GB3, GB1, W3e, H, FF,
                                                (int)cnt);
                } else if (gemm_hetero2(m, GB2, f3 ? GB3 : NULL, GB1, W1b,
                                        f3 ? W3b : NULL, NULL, NULL, H, FF,
                                        (int)cnt) == 0) {
                    /* single-copy mode: no f32 rows, GPU from the bf16 blob */
                } else {
                    for (size_t g3 = 0; g3 < cnt; g3++) {
                        lin_bf16(GB2 + g3 * FF, W1b, W1e, GB1 + g3 * H,
                                 H, FF);
                        if (f3)
                            lin_bf16(GB3 + g3 * FF, W3b, W3e, GB1 + g3 * H,
                                     H, FF);
                    }
                }
                {
                    pj_t J = { m, cnt, 0, NULL, NULL, NULL, NULL, GB2,
                               f3 ? GB3 : NULL, H, FF, f3, m->act_fn,
                               NULL, 0.0f };
                    pj_run(m, cnt, &J, pj_act_fn);
                }
                if (gemm_hetero(m, GB1, GB2, W2b, W2e, FF, H, (int)cnt) == 0) {
                    /* GPU (bf16 blob) - with or without f32 rows */
                } else if (g_use_cached && W2e)
                    nn_backend_matmul_f32_T(GB1, GB2, W2e, FF, H, (int)cnt);
                else
                    for (size_t g3 = 0; g3 < cnt; g3++)
                        lin_bf16(GB1 + g3 * H, W2b, W2e,
                                 GB2 + g3 * FF, FF, H);
                for (size_t g3 = 0; g3 < cnt; g3++) {
                    float *dst = MOE + (size_t)TG[g3] * H;
                    const float *src = GB1 + g3 * H;
                    const float wk = SWg[g3];
                    for (int i = 0; i < H; i++) dst[i] += wk * src[i];
                }
            }
            {
                pj_t J = { m, T, 0, NULL, X, NULL, MOE, NULL, NULL,
                           H, 0, 0, NULL, NULL, 0.0f };
                pj_run(m, T, &J, pj_resid_fn);
            }
        }
        }
        PF_STOP(moe);
    }
    if (seq_on && m->rope_on)
        nn_metal_unregister_region(rope_cs);
    free(rope_cs);
    PF_START(final);

    /* final norm + lm_head (GEMM over T) - last row's logits in place;
     * under the GPU sequence the final norm becomes a seq op (below) */
    if (!seq_on)
        for (size_t t = 0; t < T; t++) {
            double ss = 0.0;
            for (int i = 0; i < H; i++) ss += (double)X[t * H + i] * (double)X[t * H + i];
            const float inv = (float)(1.0 / sqrt(ss / (double)H + (double)m->eps));
            for (int i = 0; i < H; i++)
                XN[t * H + i] = X[t * H + i] * inv * b2f(m->final_norm[i]);
        }
    const size_t need_l = T * (size_t)V;
    if (need_l > m->logits_batch_cap) {
        nn_metal_unregister_region(m->logits_batch);
        float *nl = page_realloc(m->logits_batch,
                                 m->logits_batch_cap * sizeof(float),
                                 need_l * sizeof(float));
        if (!nl) { fprintf(stderr, "prefill: oom logits\n"); nn_metal_unregister_region(XB); free(XB); exit(70); }
        m->logits_batch = nl;
        m->logits_batch_cap = need_l;
        nn_metal_register_region(m->logits_batch, need_l * sizeof(float));
    }
    if (seq_on) {
        /* B2: final norm + lm_head in ONE command buffer */
        nn_metal_seq_t *s3 = NULL;
        const int ok3 =
            nn_metal_seq_begin(&s3) == 0 &&
            nn_metal_seq_rmsnorm(s3, XN, X, m->final_norm, (int)T, H,
                                 m->eps) == 0 &&
            nn_metal_seq_stage_gemm(s3, m->logits_batch, V, XN, m->lm_head,
                                    H, V, (int)T) == 0 &&
            nn_metal_seq_end(s3) == 0;
        if (!ok3) {
            fprintf(stderr, "prefill: GPU sequence final failed\n");
            exit(70);
        }
    }
    else if (m->gemm_i8 && m->lm_head_qt && H % 32 == 0 && V % 4 == 0) {
        if (getenv("NN_GEMM_SDOT") && T % 4 == 0)
            nn_gemm_q8t_sdot4x4(m->logits_batch, XN, m->lm_head_qt,
                                m->lm_head_qs, H, V, (int)T);
        else
            nn_gemm_q8t_i8mm(m->logits_batch, XN, m->lm_head_qt,
                             m->lm_head_qs, H, V, (int)T);
    }
    else if (gemm_hetero(m, m->logits_batch, XN, m->lm_head, m->lm_head_f,
                         H, V, (int)T) == 0) {
        /* iteration 47: GPU (+ optional CPU slice) column split, NN_BACKEND=metal */
    }
    else if (g_use_cached && m->lm_head_f)
        nn_backend_matmul_f32_T(m->logits_batch, XN, m->lm_head_f,
                                    H, V, (int)T);
    else
        for (size_t t = 0; t < T; t++)
            nn_backend_matmul_bf16(m->logits_batch + t * (size_t)V, XN + t * H,
                           m->lm_head, H, V);
    nn_metal_unregister_region(XB); free(XB);
    if (pf_on) pf_steps = (long)T;
    PF_STOP(final);
    if (pf_on && g_het_calls) {
        fprintf(stderr, "[NN_HETERO] gemms=%ld (gpu-only %ld) gpu_wall=%.3fs gpu_busy=%.3fs cpu_wall=%.3fs share=%.2f",
                g_het_calls, g_het_gpu_only, g_het_t_gpu, nn_metal_gemm_gpu_seconds(1),
                g_het_t_cpu, (double)g_het_default);
        for (int i = 0; i < g_het_n; i++)
            fprintf(stderr, " [%dx%d:%.2f]", g_het[i].in, g_het[i].out, (double)g_het[i].share);
        fprintf(stderr, "\n");
        g_het_calls = 0; g_het_gpu_only = 0; g_het_t_gpu = 0.0; g_het_t_cpu = 0.0;
    }
}

/* shared attention+o helper for the DUAL decode (buffers parameterized) */
static void decode_attn_sm_to(oracle_t *m, int L, int pos, float inv,
                              int nh, int hd, int kvh, int H,
                              const float *q, float *xout, float *attbuf) {
    for (int h = 0; h < nh; h++) {
        const int g = (h * kvh) / nh;
        const float *qh = q + (size_t)h * hd;
        float *sh = m->scores + (size_t)h * m->max_ctx;
        for (int j = 0; j <= pos && j < m->max_ctx; j++) {
            const float *kj = m->k_cache + ((size_t)L * m->max_ctx + j) * m->kvd + (size_t)g * hd;
            sh[j] = nn_dot4(qh, kj, hd) * inv;
        }
        softmax_prefix(sh, pos + 1);
    }
    float *restrict A = attbuf;
    memset(A, 0, H * sizeof(float));
    for (int h = 0; h < nh; h++) {
        const int g = (h * kvh) / nh;
        const float *sh = m->scores + (size_t)h * m->max_ctx;
        float *Ah = A + (size_t)h * hd;
        for (int j = 0; j <= pos && j < m->max_ctx; j++) {
            const float wgt = sh[j];
            const float *restrict vj = m->v_cache + ((size_t)L * m->max_ctx + j) * m->kvd + (size_t)g * hd;
            for (int i = 0; i < hd; i++) Ah[i] += wgt * vj[i];
        }
    }
    (void)xout;
}

static void final_norm_to(oracle_t *m, const float *src, float *dst) {
    const int H = m->hidden;
    double ss = 0.0;
    for (int i = 0; i < H; i++) ss += (double)src[i] * (double)src[i];
    const float inv = (float)(1.0 / sqrt(ss / (double)H + (double)m->eps));
    for (int i = 0; i < H; i++) dst[i] = src[i] * inv * b2f(m->final_norm[i]);
}
void oracle_step(oracle_t *m, int32_t token, int pos) {
    forward_token(m, token, pos);
}

/* B4: decode argmax dispatch. Under the GPU-decode opt-in the win index is
 * computed by the nn_argmax_vec kernel over the SAME logits the CPU argmax
 * would read (identical input -> identical id: total-order tie-breaking);
 * otherwise the CPU nn_argmax. */
int32_t nn_argmax_dispatch(oracle_t *m)
{
    if (dec_gpu_ok(m)) {
        nn_metal_seq_t *sd = NULL;
        const int ok = nn_metal_seq_begin(&sd) == 0 &&
                       nn_metal_seq_argmax(sd, m->didx, m->logits,
                                           m->vocab) == 0 &&
                       nn_metal_seq_end(sd) == 0;
        if (ok) return (int32_t)m->didx[0];
        fprintf(stderr, "decode: GPU argmax unavailable - CPU fallback\n");
    }
    return nn_argmax(m->logits, m->vocab);
}

/* continuous decode (dual): two sequences per forward; the expert and
   lm_head matrices are read ONCE for both tokens (the DRAM amortization).
   Attention/stats stay serial per token. Dense-only: routed models fall
   back to two oracle_step() calls. Exact per-row order per column. */
void oracle_step_dual(oracle_t *m, int32_t ta, int posa,
                      int32_t tb, int posb) {
    const int H = m->hidden;
    int dense_ok = 1;
    for (int L0 = 0; L0 < m->n_layers; L0++)
        if (m->layers[L0].router != NULL) { dense_ok = 0; break; }
    if (!(m->fp16_ok && m->pw && !m->streamed && dense_ok)) {
        oracle_step(m, ta, posa);
        oracle_step(m, tb, posb);
        return;
    }
    if (m->kv16) {
        /* DUAL is parked (D1) AND its f32 KV reads are incompatible with
         * the f16 KV cache; refuse loudly rather than read garbage. */
        fprintf(stderr,
                "oracle: NN_KV16 is not supported with NN_DUAL (parked "
                "D1); refusing\n");
        exit(70);
    }
    if (posa < 0 || posa >= m->max_ctx || posb < 0 || posb >= m->max_ctx) {
        fprintf(stderr, "oracle: dual pos out of context\n");
        exit(70);
    }
    pf_maybe_init();
    pf_steps += 2;
    {   /* embed both tokens */
        const uint16_t *E0 = m->embed + (size_t)ta * H;
        const uint16_t *E1 = m->embed + (size_t)tb * H;
        for (int i = 0; i < H; i++) { m->x[i] = b2f(E0[i]); m->x2[i] = b2f(E1[i]); }
    }
    for (int L = 0; L < m->n_layers; L++) {
        const oracle_layer_t *ly = &m->layers[L];
        const int nh = m->n_heads, hd = m->head_dim, kvh = m->kv_heads;
        const float inv = 1.0f / sqrtf((float)hd);
        /* token A: in-norm, qkv, kv-write, rope, attention(+residual) */
        /* SHARED qkv (both tokens in ONE phase each; the measured dual
         * overhead was these serial per-token projections - iter 35) */
        rms_g(m->xn, m->x, ly->in_norm, H, m->eps);
        rms_g(m->xn2, m->x2, ly->in_norm, H, m->eps);
        {

            float *kra = m->k_cache + ((size_t)L * m->max_ctx + posa) * m->kvd;
            float *vra = m->v_cache + ((size_t)L * m->max_ctx + posa) * m->kvd;
            float *krb = m->k_cache + ((size_t)L * m->max_ctx + posb) * m->kvd;
            float *vrb = m->v_cache + ((size_t)L * m->max_ctx + posb) * m->kvd;
            if (ly->qh && m->pw) nn_gemv_bf16_tiled_spin2x(m->q, m->q2,
                        m->xn, m->xn2, ly->qh, H, H, m->pw);
            else { lin_bf16(m->q, ly->q, ly->qf, m->xn, H, H);
                           lin_bf16(m->q2, ly->q, ly->qf, m->xn2, H, H); }
            add_attn_bias(m->q, ly->qb, H);   /* A6 */
            add_attn_bias(m->q2, ly->qb, H);  /* A6 */
            if (m->rope_on) { rope_apply(m, m->q, posa, hd, nh);
                               rope_apply(m, m->q2, posb, hd, nh); }
            if (ly->kh && m->pw) nn_gemv_bf16_tiled_spin2x(kra, krb,
                        m->xn, m->xn2, ly->kh, H, kvh * hd, m->pw);
            else { lin_bf16(kra, ly->k, ly->kf, m->xn, H, kvh * hd);
                           lin_bf16(krb, ly->k, ly->kf, m->xn2, H, kvh * hd); }
            add_attn_bias(kra, ly->kb, kvh * hd);   /* A6 */
            add_attn_bias(krb, ly->kb, kvh * hd);   /* A6 */
            if (m->rope_on) { rope_apply(m, kra, posa, hd, kvh);
                               rope_apply(m, krb, posb, hd, kvh); }
            if (ly->vh && m->pw) nn_gemv_bf16_tiled_spin2x(vra, vrb,
                        m->xn, m->xn2, ly->vh, H, kvh * hd, m->pw);
            else { lin_bf16(vra, ly->v, ly->vf, m->xn, H, kvh * hd);
                           lin_bf16(vrb, ly->v, ly->vf, m->xn2, H, kvh * hd); }
            add_attn_bias(vra, ly->vb, kvh * hd);   /* A6 */
            add_attn_bias(vrb, ly->vb, kvh * hd);   /* A6 */
        }
        /* attention scores+mix per token (serial; small at decode ctx),
         * o-projection SHARED (2x) */
        decode_attn_sm_to(m, L, posa, inv, nh, hd, kvh, H,
                          m->q, m->x, m->att);
        decode_attn_sm_to(m, L, posb, inv, nh, hd, kvh, H,
                          m->q2, m->x2, m->att2);
        if (ly->oh && m->pw) nn_gemv_bf16_tiled_spin2x(m->attn_out,
                    m->attn_out2, m->att, m->att2, ly->oh, H, H, m->pw);
        else { lin_bf16(m->attn_out, ly->o, ly->of, m->att, H, H);
                       lin_bf16(m->attn_out2, ly->o, ly->of, m->att2, H, H); }
        for (int i = 0; i < H; i++) { m->x[i] += m->attn_out[i];
                                      m->x2[i] += m->attn_out2[i]; }
        /* post-norm both; then SHARED moe (w1/w3/w2 read once) */
        rms_g(m->xn, m->x, ly->post_norm, H, m->eps);
        rms_g(m->xn2, m->x2, ly->post_norm, H, m->eps);
        {
            const int FF = m->ff, f3 = m->ffn_matrices == 3;
            if (m->q8ok && ly->router == NULL && m->n_experts == 1
                && m->top_k == 1 && ly->w1qt && m->pw) {
                nn_gemv_q8t_spin2x(m->hb, m->hb2_2, m->xn, m->xn2,
                                   ly->w1qt, ly->w1qs, H, FF, m->pw);
                if (f3) {
                    nn_gemv_q8t_spin2x(m->hb3, m->hb3_2, m->xn, m->xn2,
                                       ly->w3qt, ly->w3qs, H, FF, m->pw);
                    for (int i = 0; i < FF; i++) {
                        m->hb[i] = m->act_fn(m->hb[i]) * m->hb3[i];
                        m->hb2_2[i] = m->act_fn(m->hb2_2[i]) * m->hb3_2[i];
                    }
                } else {
                    act_apply(m->hb, FF, m->act_fn);
                    act_apply(m->hb2_2, FF, m->act_fn);
                }
                nn_gemv_q8t_spin2x(m->hb2, m->hb2x, m->hb, m->hb2_2,
                                   ly->w2qt, ly->w2qs, FF, H, m->pw);
                for (int i = 0; i < H; i++) {
                    m->x[i] += m->hb2[i];
                    m->x2[i] += m->hb2x[i];
                }
            } else if (m->f16mac && ly->router == NULL && m->n_experts == 1
                && m->top_k == 1 && ly->w1h && m->pw) {
                f2x16(m->xn, m->x16, H);
                f2x16(m->xn2, m->x162, H);
                nn_gemv_f16mac_spin2x(m->hb, m->hb2_2, m->x16, m->x162,
                                      ly->w1h, H, FF, m->pw);
                if (f3) {
                    nn_gemv_f16mac_spin2x(m->hb3, m->hb3_2, m->x16, m->x162,
                                              ly->w3h, H, FF, m->pw);
                    for (int i = 0; i < FF; i++) {
                        m->hb[i] = m->act_fn(m->hb[i]) * m->hb3[i];
                        m->hb2_2[i] = m->act_fn(m->hb2_2[i]) * m->hb3_2[i];
                    }
                } else {
                    act_apply(m->hb, FF, m->act_fn);
                    act_apply(m->hb2_2, FF, m->act_fn);
                }
                f2x16(m->hb, m->x16, FF);
                f2x16(m->hb2_2, m->x162, FF);
                nn_gemv_f16mac_spin2x(m->hb2, m->hb2x, m->x16, m->x162,
                                      ly->w2h, FF, H, m->pw);
                for (int i = 0; i < H; i++) {
                    m->x[i] += m->hb2[i];
                    m->x2[i] += m->hb2x[i];
                }
            } else {
                /* routed/untiled fallback: two serial steps then bail */
                oracle_step(m, ta, posa);
                oracle_step(m, tb, posb);
                return;
            }
        }
    }
    /* final norm + lm_head SHARED */
    final_norm_to(m, m->x, m->xn);
    final_norm_to(m, m->x2, m->xn2);
    if (m->q8ok && m->pw && m->lm_head_qt) {
        nn_gemv_q8t_spin2x(m->logits, m->logits2, m->xn, m->xn2,
                           m->lm_head_qt, m->lm_head_qs, H, m->vocab, m->pw);
    } else if (m->f16mac && m->pw && m->lm_head_h) {
        f2x16(m->xn, m->x16, H);
        f2x16(m->xn2, m->x162, H);
        nn_gemv_f16mac_spin2x(m->logits, m->logits2, m->x16, m->x162,
                              m->lm_head_h, H, m->vocab, m->pw);
    } else if (m->fp16_ok && m->pw && m->lm_head_h) {
        nn_gemv_bf16_tiled_spin2x(m->logits, m->logits2, m->xn, m->xn2,
                                  m->lm_head_h, H, m->vocab, m->pw);
    } else {
        oracle_step(m, ta, posa);
        oracle_step(m, tb, posb);
    }
}
void oracle_reset(oracle_t *m) {
    /* CHEAP no-op: forward_token always writes k_cache/v_cache at pos
     * before any read touches a row <= pos, and attention only reads
     * rows <= current pos. Stale bytes beyond pos are unreachable, so
     * the memset was wasted O(n_layers*ctx*H) work per sequence.
     * Correctness pinned by test_m5 teacher-vs-incremental memcmp. */
    (void)m;
}

void oracle_teacher_logits(oracle_t *m, const int32_t *tokens, size_t T) {
    if (T > (size_t)m->max_ctx) {
        fprintf(stderr, "oracle: teacher T=%zu exceeds context %d\n",
                T, m->max_ctx);
        exit(70);
    }
    const size_t need = T * (size_t)m->vocab;
    if (need > m->teacher_cap) {
        float *nt = realloc(m->teacher_out, need * sizeof(float));
        if (!nt) { fprintf(stderr, "oracle: oom teacher_out\n"); exit(70); }
        m->teacher_out = nt;
        m->teacher_cap = need;
    }
    for (size_t t = 0; t < T; t++) {
        oracle_reset(m);          /* wipe KV: full recompute per position */
        for (size_t j = 0; j <= t; j++)
            forward_token(m, tokens[j], (int)j);
        memcpy(m->teacher_out + t * (size_t)m->vocab, m->logits,
               (size_t)m->vocab * sizeof(float));
    }
}

int32_t nn_argmax(const float *logits, int vocab) {
    int best = 0;
    float bv = logits[0];
    for (int i = 1; i < vocab; i++)
        if (logits[i] > bv) { bv = logits[i]; best = i; }
    return (int32_t)best;   /* strict > keeps lowest index on ties */
}

static int load_impl(oracle_t *m, const char *safetensors_path,
                     const char *cfg_path, int max_ctx, int streamed,
                     char *err, size_t errsz) {
    memset(m, 0, sizeof *m);
    if (errsz) err[0] = '\0';
    m->streamed = streamed;

    {
        nn_cfg_t *cfg = NULL;
        nn_cfg_req_t reqs[] = {
            { "model.hidden_size", 'i', 1, 1 << 20 },
            { "model.n_layers",    'i', 1, 4096 },
            { "model.vocab_size",  'i', 1, 1 << 24 },
            { "model.eps",         'f', 0, 1 },
            { "model.moe.n_experts", 'i', 1, 1024 },
            { "model.moe.top_k",     'i', 1, 64 },
            { "model.moe.expert_hidden", 'i', 1, 1 << 20 },
        };
        if (nn_cfg_load(&cfg, cfg_path, err, errsz) != 0 ||
            nn_cfg_validate(cfg, reqs,
                            sizeof reqs / sizeof reqs[0],
                            err, errsz) != 0)
            return -1;
        int64_t v;
        nn_cfg_int(cfg, "model.hidden_size", 1, 1 << 20, &v, err, errsz);
        m->hidden = (int)v;
        nn_cfg_int(cfg, "model.vocab_size", 1, 1 << 24, &v, err, errsz);
        m->vocab = (int)v;
        nn_cfg_int(cfg, "model.n_layers", 1, 4096, &v, err, errsz);
        m->n_layers = (int)v;
        nn_cfg_int(cfg, "model.moe.n_experts", 1, 1024, &v, err, errsz);
        m->n_experts = (int)v;
        nn_cfg_int(cfg, "model.moe.top_k", 1, 64, &v, err, errsz);
        m->top_k = (int)v;
        nn_cfg_int(cfg, "model.moe.expert_hidden", 1, 1 << 20, &v, err, errsz);
        m->ff = (int)v;
        {
            const nn_jval_t *eps = nn_cfg_path(cfg, "model.eps");
            m->eps = eps ? (eps->t == NN_J_DBL ? (float)eps->u.d
                                               : (float)eps->u.i) : 1e-5f;
        }
        /* M2 optional keys: identity defaults keep the oracle exact; real
         * checkpoints MUST set them (tools/real_to_oracle.py always does). */
        {
            int heads = 1, head_dim = 0, kv_heads = 0, ffn2 = 2, act = 0;
            float theta = 0.0f;
            const nn_jval_t *jv;
            if ((jv = nn_cfg_path(cfg, "model.heads")) != NULL && jv->t != NN_J_STR)
                heads = (int)(jv->t == NN_J_DBL ? jv->u.d : jv->u.i);
            if ((jv = nn_cfg_path(cfg, "model.head_dim")) != NULL && jv->t != NN_J_STR)
                head_dim = (int)(jv->t == NN_J_DBL ? jv->u.d : jv->u.i);
            if ((jv = nn_cfg_path(cfg, "model.kv_heads")) != NULL && jv->t != NN_J_STR)
                kv_heads = (int)(jv->t == NN_J_DBL ? jv->u.d : jv->u.i);
            if ((jv = nn_cfg_path(cfg, "model.ffn_matrices")) != NULL && jv->t != NN_J_STR)
                ffn2 = (int)(jv->t == NN_J_DBL ? jv->u.d : jv->u.i);
            if ((jv = nn_cfg_path(cfg, "model.rope_theta")) != NULL &&
                jv->t == NN_J_DBL)
                theta = (float)jv->u.d;
            if ((jv = nn_cfg_path(cfg, "model.activation")) != NULL &&
                jv->t == NN_J_STR) {
                const size_t l2 = jv->u.s.len;
                if (l2 == 4 && memcmp(jv->u.s.ptr, "relu", 4) == 0) act = 0;
                else if (l2 == 4 && memcmp(jv->u.s.ptr, "silu", 4) == 0) act = 1;
                else if (l2 == 4 && memcmp(jv->u.s.ptr, "gelu", 4) == 0) act = 2;
                else {
                    snprintf(err, errsz, "oracle: unknown activation '%s'",
                             jv->u.s.ptr);
                    nn_cfg_free(cfg);
                    return -1;
                }
            }
            m->n_heads = heads;
            m->head_dim = head_dim;
            m->kv_heads = kv_heads;
            m->ffn_matrices = ffn2;
            m->activation = act;
            m->rope_theta = theta;
            m->rope_on = theta > 0.0f ? 1 : 0;
            /* W2: precompute theta^(2i/hd) in DOUBLE (bit-identical to the
             * per-call pow(); the per-token divide below is pos/table[i],
             * the same operation the old code did per (head,i). */
            if (m->rope_on && m->head_dim > 0 && !m->rope_powval) {
                const int half = m->head_dim / 2;
                m->rope_powval = malloc((size_t)half * sizeof(double));
                if (!m->rope_powval) {
                    snprintf(err, errsz, "oracle: oom rope table");
                    return -1;
                }
                for (int i = 0; i < half; i++)
                    m->rope_powval[i] = pow((double)theta,
                                            (double)(2 * i) / m->head_dim);
            }
        }
        nn_cfg_free(cfg);

        /* derived dims + fail-loudly guards */
        if (m->head_dim <= 0) m->head_dim = m->hidden / m->n_heads;
        if (m->kv_heads <= 0) m->kv_heads = m->n_heads;
        if ((size_t)m->n_heads * (size_t)m->head_dim != (size_t)m->hidden) {
            snprintf(err, errsz,
                     "oracle: heads*head_dim (%d*%d) != hidden %d",
                     m->n_heads, m->head_dim, m->hidden);
            return -1;
        }
        if (m->kv_heads > m->n_heads || m->n_heads % m->kv_heads != 0) {
            snprintf(err, errsz,
                     "oracle: GQA kv_heads %d must divide heads %d",
                     m->kv_heads, m->n_heads);
            return -1;
        }
        if (m->ffn_matrices != 2 && m->ffn_matrices != 3) {
            snprintf(err, errsz, "oracle: ffn_matrices %d (2|3 only)",
                     m->ffn_matrices);
            return -1;
        }
        if (m->activation == 1) m->act_fn = act_silu;
        else if (m->activation == 2) m->act_fn = act_gelu;
        else m->act_fn = act_relu;
    }

    nn_st_index_t ix;
    if (nn_st_open(&ix, safetensors_path, err, errsz) != 0) return -1;

    int fd = open(safetensors_path, O_RDONLY);
    struct stat sb;
    if (fd < 0 || fstat(fd, &sb) != 0) {
        snprintf(err, errsz, "oracle: open/fstat %s", safetensors_path);
        return -1;
    }
    m->blob_len = (size_t)sb.st_size;
    /* page-aligned + page-padded: the whole blob is registered ONCE as a
     * zero-copy Metal region (iteration 47) - every resident tensor is then
     * (buffer, offset) for the GPU, no copies, no per-call buffer objects */
    m->blob = page_alloc(m->blob_len, 1);
    if (!m->blob) {
        snprintf(err, errsz, "oracle: alloc %s (%zu bytes)", safetensors_path,
                 (size_t)sb.st_size);
        close(fd);
        return -1;
    }
    /* read() may return SHORT transfers for multi-GB files (iter 28: the
     * 3.08GB Qwen-1.5B failed with one read) - loop until fully read */
    {
        size_t got = 0;
        while (got < m->blob_len) {
            /* macOS read() rejects counts > INT_MAX (EINVAL) - chunk */
            size_t want = m->blob_len - got;
            if (want > (size_t)0x7FFFFFFF) want = (size_t)0x7FFFFFFF;
            const ssize_t n = read(fd, (char *)m->blob + got, want);
            if (n < 0 && errno == EINTR) continue;   /* retry signals */
            if (n <= 0) {
                snprintf(err, errsz, "oracle: read %s (%zu/%zu, errno=%d)",
                         safetensors_path, got, (size_t)sb.st_size, errno);
                close(fd);
                return -1;
            }
            got += (size_t)n;
        }
    }
    close(fd);

    const size_t ne = (size_t)m->n_layers * (size_t)m->n_experts;
    if (streamed) {
        m->w1_off = calloc(ne ? ne : 1, sizeof(uint64_t));
        m->w2_off = calloc(ne ? ne : 1, sizeof(uint64_t));
        m->w1_span = (size_t)m->ff * m->hidden * sizeof(uint16_t);
        m->w2_span = (size_t)m->hidden * m->ff * sizeof(uint16_t);
        m->w3_span = (size_t)m->ff * m->hidden * sizeof(uint16_t);
        if (m->ffn_matrices == 3) {
            m->w3_off = calloc(ne ? ne : 1, sizeof(uint64_t));
            if (!m->w3_off) { snprintf(err, errsz, "oom offsets"); return -1; }
        }
        if (!m->w1_off || !m->w2_off) { snprintf(err, errsz, "oom offsets"); return -1; }
    }

    nn_metal_register_region(m->blob, m->blob_len);
    m->embed      = find_w(&ix, m->blob, "model.embed_tokens.weight", err, errsz);
    m->final_norm = find_w(&ix, m->blob, "model.final_norm.weight", err, errsz);
    m->lm_head    = find_w(&ix, m->blob, "model.lm_head.weight", err, errsz);
    if (!m->embed || !m->final_norm || !m->lm_head) return -1;

    m->layers = calloc((size_t)m->n_layers, sizeof(oracle_layer_t));
    if (!m->layers) { snprintf(err, errsz, "oom layers"); return -1; }

    for (int L = 0; L < m->n_layers; L++) {
        char nm[256];
        oracle_layer_t *ly = &m->layers[L];
        static const char *parts[4] = { "q_proj", "k_proj", "v_proj", "o_proj" };
        uint16_t **dst[4] = { &ly->q, &ly->k, &ly->v, &ly->o };
        for (int pi = 0; pi < 4; pi++) {
            snprintf(nm, sizeof nm, "model.layers.%d.attn.%s.weight",
                     L, parts[pi]);
            if ((*dst[pi] = find_w(&ix, m->blob, nm, err, errsz)) == NULL)
                return -1;
        }
        /* A6: attention projection biases (optional; NULL when absent).
         * llama.cpp applies attn q/k/v bias (llama-graph.cpp ggml_add on
         * Qcur/Kcur/Vcur) - the old converter dropped them, making our
         * real-model oracle a DIFFERENT model than the anchor. */
        {
            static const char *bparts[3] = { "q_proj", "k_proj", "v_proj" };
            uint16_t **bdst[3] = { &ly->qb, &ly->kb, &ly->vb };
            for (int bpi = 0; bpi < 3; bpi++) {
                snprintf(nm, sizeof nm, "model.layers.%d.attn.%s.bias",
                         L, bparts[bpi]);
                *bdst[bpi] = find_w_opt(&ix, m->blob, nm);
            }
        }
        snprintf(nm, sizeof nm, "model.layers.%d.router.weight", L);
        ly->router = find_w_opt(&ix, m->blob, nm);
        if (!ly->router && !(m->n_experts == 1 && m->top_k == 1)) {
            snprintf(err, errsz,
                     "oracle: missing router L%d (dense models need "
                     "n_experts=top_k=1 clamp)", L);
            return -1;
        }
        snprintf(nm, sizeof nm, "model.layers.%d.input_norm.weight", L);
        ly->in_norm = find_w_opt(&ix, m->blob, nm);
        snprintf(nm, sizeof nm, "model.layers.%d.post_norm.weight", L);
        ly->post_norm = find_w_opt(&ix, m->blob, nm);

        if (!streamed) {
            ly->w1 = malloc((size_t)m->n_experts * m->ff * m->hidden
                            * sizeof(uint16_t));
            ly->w2 = malloc((size_t)m->n_experts * m->hidden * m->ff
                            * sizeof(uint16_t));
            if (m->ffn_matrices == 3)
                ly->w3 = malloc((size_t)m->n_experts * m->ff * m->hidden
                                * sizeof(uint16_t));
            if (!ly->w1 || !ly->w2 ||
                (m->ffn_matrices == 3 && !ly->w3)) {
                snprintf(err, errsz, "oom experts"); return -1;
            }
        }
        for (int e = 0; e < m->n_experts; e++) {
            snprintf(nm, sizeof nm, "model.layers.%d.experts.%d.w1", L, e);
            const nn_tensor_info_t *t1 = nn_st_find(&ix, nm, strlen(nm));
            snprintf(nm, sizeof nm, "model.layers.%d.experts.%d.w2", L, e);
            const nn_tensor_info_t *t2 = nn_st_find(&ix, nm, strlen(nm));
            const nn_tensor_info_t *t3 = NULL;
            if (m->ffn_matrices == 3) {
                snprintf(nm, sizeof nm, "model.layers.%d.experts.%d.w3", L, e);
                t3 = nn_st_find(&ix, nm, strlen(nm));
                if (!t3) {
                    snprintf(err, errsz,
                             "oracle: missing expert w3 L%d E%d (ffn=3)", L, e);
                    return -1;
                }
            }
            if (!t1 || !t2) {
                snprintf(err, errsz, "oracle: missing expert L%d E%d", L, e);
                return -1;
            }
            if (!streamed) {
                memcpy(ly->w1 + (size_t)e * m->ff * m->hidden,
                       m->blob + t1->abs_off,
                       (size_t)m->ff * m->hidden * sizeof(uint16_t));
                memcpy(ly->w2 + (size_t)e * m->hidden * m->ff,
                       m->blob + t2->abs_off,
                       (size_t)m->hidden * m->ff * sizeof(uint16_t));
                if (t3)
                    memcpy(ly->w3 + (size_t)e * m->ff * m->hidden,
                           m->blob + t3->abs_off,
                           (size_t)m->ff * m->hidden * sizeof(uint16_t));
            } else {
                const size_t iL = (size_t)L * m->n_experts + (size_t)e;
                m->w1_off[iL] = t1->abs_off;
                m->w2_off[iL] = t2->abs_off;
                if (t3) m->w3_off[iL] = t3->abs_off;
            }
        }
        /* T1: widen the always-resident layer weights. G7-lite: when a
         * fast decode path will cover a tensor (q8 tiles / bf16 tiles),
         * its f32 copy is NOT built here - prefill/teacher widen lazily
         * via ensure_f32() to the SAME values (b2f is exact), so decode-
         * only runs stop paying ~7 GB of dead copies at 1.5B (measured
         * OOM kills on the 24 GB machine, docs/perf/log.md G7). q8_now /
         * tiled_now mirror the flags computed later (env-based). */
        const int q8_now = !streamed && getenv("NN_Q8") != NULL;
        const int tiled_now = !streamed && getenv("NN_TILED") != NULL &&
                              !(m->hidden % NN_F16_KB);
        const int dense_now = m->n_experts == 1 && m->top_k == 1;
        if (!q8_now && !tiled_now) {   /* fast decode paths project q/k/v
                                          from int8 / bf16 tiles */
            ly->qf = widen_w(ly->q, (size_t)m->hidden * m->hidden);
            ly->kf = widen_w(ly->k,
                             (size_t)m->hidden * m->kv_heads * m->head_dim);
            ly->vf = widen_w(ly->v,
                             (size_t)m->hidden * m->kv_heads * m->head_dim);
            if (!ly->qf || !ly->kf || !ly->vf) {
                snprintf(err, errsz, "oracle: oom widen");
                return -1;
            }
        }
        if (!tiled_now) {   /* tiled decode o-proj reads oh tiles */
            ly->of = widen_w(ly->o, (size_t)m->hidden * m->hidden);
            if (!ly->of) { snprintf(err, errsz, "oracle: oom widen"); return -1; }
        }
        ly->router_f = ly->router
                      ? widen_w(ly->router,
                                (size_t)m->n_experts * m->hidden)
                      : NULL;   /* dense clamp: no router tensor */
        if (ly->router && !ly->router_f) {
            snprintf(err, errsz, "oracle: oom widen");
            return -1;
        }
        if (!streamed && !(dense_now && (q8_now || tiled_now))) {
            /* routed MoE or plain-cblas mode: decode itself reads the f32
             * expert copies - keep them eager */
            const size_t ffe = (size_t)m->ff * m->hidden;
            ly->w1f = widen_w(ly->w1, (size_t)m->n_experts * ffe);
            ly->w2f = widen_w(ly->w2, (size_t)m->n_experts * ffe);
            if (m->ffn_matrices == 3)
                ly->w3f = widen_w(ly->w3, (size_t)m->n_experts * ffe);
            if (!ly->w1f || !ly->w2f ||
                (m->ffn_matrices == 3 && !ly->w3f)) {
                snprintf(err, errsz, "oracle: oom widen");
                return -1;
            }
        }
    }
    nn_st_close(&ix);

    /* A3: out-of-range max_ctx is a LOAD ERROR listing the limit, never a
     * silent clamp (the old default of 512 made a 4096-token run die later
     * with exit(70) at pos 512). Embedders raise NN_MAX_CTX deliberately. */
    if (max_ctx <= 0 || max_ctx > NN_MAX_CTX) {
        snprintf(err, errsz,
                 "oracle: max_ctx %d out of range (1..%d); refusing "
                 "(raise NN_MAX_CTX to allow longer contexts)",
                 max_ctx, NN_MAX_CTX);
        return -1;
    }
    m->max_ctx = max_ctx;
    const size_t H = (size_t)m->hidden;
    m->kvd = m->kv_heads * m->head_dim;   /* packed KV row width (G2a) */
    /* W1 staging: kv16 is the perf-class LONG-CONTEXT default (NN_TILED
     * and max_ctx > 1024), halving the KV bytes the score loop streams
     * (+39.7% measured on smol d1800 f16). NN_KV16=0 forces the f32-KV
     * authority path; NN_KV16=1 forces kv16 anywhere. Short-context
     * gate refs (< 1024) stay on f32-KV unchanged. */
    {
        const char *kv = getenv("NN_KV16");
        m->kv16 = kv ? (kv[0] != '0')
                     : (getenv("NN_TILED") != NULL && max_ctx > 1024);
    }
    {
        const size_t kvel = (size_t)m->n_layers * (size_t)m->max_ctx
                            * (size_t)m->kvd;
        /* PR41: KV caches page-aligned so the Metal backend can wrap them
         * zero-copy later (newBufferWithBytesNoCopy). Content identical to
         * calloc (zeroed), so numerics are unchanged. */
        m->k_cache = page_calloc(kvel, m->kv16 ? sizeof(uint16_t) : sizeof(float));
        m->v_cache = page_calloc(kvel, m->kv16 ? sizeof(uint16_t) : sizeof(float));
    }
    m->x   = malloc(H * sizeof(float));
    m->xn  = malloc(H * sizeof(float));
    /* B4: q/att participate in the GPU decode (NN_DECGPU) - page-aligned
     * so the Metal backend can wrap them zero-copy; CPU semantics unchanged. */
    m->q   = page_calloc(1, H * sizeof(float));
    m->att = page_calloc(1, H * sizeof(float));
    m->attn_out = malloc(H * sizeof(float));
    m->moe_out  = malloc(H * sizeof(float));
    m->scores   = malloc((size_t)m->max_ctx * (size_t)m->n_heads
                          * sizeof(float));
    m->hb  = malloc((size_t)m->ff * sizeof(float));
    m->hb3 = malloc((size_t)m->ff * sizeof(float));
    m->kvscratch = malloc(2u * (size_t)m->kvd * sizeof(float)); /* W1: k+v rows */
    m->hb2 = malloc(H * sizeof(float));
    m->rlog = malloc((size_t)m->n_experts * sizeof(float));
    m->sel  = malloc((size_t)m->top_k * sizeof(int32_t));
    m->selw = malloc((size_t)m->top_k * sizeof(float));
    m->logits = page_calloc(1, (size_t)m->vocab * sizeof(float)); /* B4: GPU argmax */
    m->didx   = page_calloc(1, sizeof(uint32_t));   /* B4: GPU argmax result */
    m->x2        = malloc(H * sizeof(float));
    m->xn2       = malloc(H * sizeof(float));
    m->q2        = malloc(H * sizeof(float));
    m->att2      = malloc(H * sizeof(float));
    m->attn_out2 = malloc(H * sizeof(float));
    m->hb2_2     = malloc((size_t)m->ff * sizeof(float));
    m->hb3_2     = malloc((size_t)m->ff * sizeof(float));
    m->hb2x      = malloc(H * sizeof(float));
    m->logits2   = malloc((size_t)m->vocab * sizeof(float));
    /* teacher_out is LAZY (allocated on first oracle_teacher_logits): an
     * eager max_ctx*vocab*4B alloc is pure waste for decode-only runs and
     * is 1.2GB+ for big-vocab real models (e.g. 151936 vocab @ 2048 ctx). */
    m->teacher_out = NULL;
    m->teacher_cap = 0;
    if (!m->k_cache || !m->v_cache || !m->x || !m->xn || !m->q || !m->att ||
        !m->attn_out || !m->moe_out || !m->scores ||
        !m->hb || !m->hb3 || !m->hb2 || !m->rlog || !m->sel || !m->selw ||
        !m->logits || !m->kvscratch) {
        snprintf(err, errsz, "oracle: oom scratch");
        return -1;
    }
    /* B4: decode buffers wrapped zero-copy when Metal is online (harmless
     * otherwise; NN_DECGPU gates the GPU decode path itself). */
    if (nn_metal_seq_available() && m->k_cache) {
        const size_t kvel = (size_t)m->n_layers * (size_t)m->max_ctx
                            * (size_t)m->kvd;
        const size_t keb = kvel * (m->kv16 ? sizeof(uint16_t)
                                           : sizeof(float));
        nn_metal_register_region(m->k_cache, keb);
        nn_metal_register_region(m->v_cache, keb);
        nn_metal_register_region(m->q, H * sizeof(float));
        nn_metal_register_region(m->att, H * sizeof(float));
        nn_metal_register_region(m->logits,
                                 (size_t)m->vocab * sizeof(float));
        nn_metal_register_region(m->didx, sizeof(uint32_t));
    }
    /* T1: lm_head f32 copy - only when the decode path reads it (plain
     * cblas mode); tiled/q8 decode uses lm_head_h / lm_head_qt and
     * prefill widens lazily (ensure_f32). */
    if (!(getenv("NN_TILED") || getenv("NN_Q8")) || m->streamed) {
        m->lm_head_f = widen_w(m->lm_head,
                               (size_t)m->vocab * (size_t)m->hidden);
        if (!m->lm_head_f) { snprintf(err, errsz, "oracle: oom lm_head widen"); return -1; }
    }
    /* TILED BF16 ENGINE (NN_TILED opt-in): the model's own bf16 bits,
     * EXACT widening (shift) + f32 accumulate - runs the checkpoint at ITS
     * PRECISION; only the reduction order differs (tolerance-class). The
     * DEFAULT resident path stays the bit-identical cblas-widen authority. */
    if (getenv("NN_TILED") && !m->streamed) {
        int fok = 1;
        /* G7-lite: under NN_Q8 the q8 tiles serve the FFN, q/k/v and
         * lm_head - the bf16 tiles for those are DEAD copies (2.9 GB at
         * 1.5B) and are skipped (kept under NN_F16MAC, which converts the
         * FFN tiles in place). o-proj tiles stay: q8 keeps o at bf16. */
        const int skip_bf16_dead = getenv("NN_Q8") != NULL &&
                                   getenv("NN_F16MAC") == NULL;
        for (int L = 0; L < m->n_layers; L++) {
            oracle_layer_t *ly = &m->layers[L];
            const size_t ffe = (size_t)m->ff * m->hidden;
            if (!skip_bf16_dead) {
            ly->w1h = malloc(ffe * sizeof(uint16_t));
            ly->w2h = malloc(ffe * sizeof(uint16_t));
            if (m->ffn_matrices == 3)
                ly->w3h = malloc(ffe * sizeof(uint16_t));
            if (!ly->w1h || !ly->w2h ||
                (m->ffn_matrices == 3 && !ly->w3h)) { fok = 0; break; }
            nn_repack_fp16_tiles(ly->w1, ly->w1h,
                                 m->hidden, m->ff);
            if (m->ffn_matrices == 3)
                nn_repack_fp16_tiles(ly->w3, ly->w3h,
                                     m->hidden, m->ff);
            nn_repack_fp16_tiles(ly->w2, ly->w2h,
                                 m->ff, m->hidden);
            }
            (void)ffe;
            if (!skip_bf16_dead) {
            /* tiled o-proj: the attn_mix's cblas N=1 gemv was ~1ms/token
             * (dead under NN_Q8 since G1b - o runs from q8 tiles) */
            ly->oh = malloc((size_t)m->hidden * m->hidden * sizeof(uint16_t));
            if (ly->oh)
                nn_repack_fp16_tiles(ly->o, ly->oh,
                                     m->hidden, m->hidden);
            else
                fok = 0;
            }
            if (!skip_bf16_dead) {
            /* tiled q/k/v: the last cblas N=1 calls at H x H per layer */
            ly->qh = malloc((size_t)m->hidden * m->hidden * sizeof(uint16_t));
            ly->kh = malloc((size_t)m->hidden * (size_t)m->kv_heads * m->head_dim
                            * sizeof(uint16_t));
            ly->vh = malloc((size_t)m->hidden * (size_t)m->kv_heads * m->head_dim
                            * sizeof(uint16_t));
            if (ly->qh && ly->kh && ly->vh) {
                nn_repack_fp16_tiles(ly->q, ly->qh, m->hidden, m->hidden);
                nn_repack_fp16_tiles(ly->k, ly->kh, m->hidden, m->kv_heads * m->head_dim);
                nn_repack_fp16_tiles(ly->v, ly->vh, m->hidden, m->kv_heads * m->head_dim);
            } else {
                fok = 0;
            }
            }
        }
        if (!skip_bf16_dead) {
            m->lm_head_h = malloc((size_t)m->vocab * (size_t)m->hidden
                                  * sizeof(uint16_t));
        }
        if (fok && !(m->hidden % NN_F16_KB) &&
            (skip_bf16_dead || m->lm_head_h)) {
            if (m->lm_head_h)
                nn_repack_fp16_tiles(m->lm_head, m->lm_head_h,
                                     m->hidden, m->vocab);
            m->fp16_on = 1;
        } else {
            for (int L = 0; L < m->n_layers; L++) {
                free(m->layers[L].w1h); free(m->layers[L].w3h);
                free(m->layers[L].w2h); free(m->layers[L].oh);
                free(m->layers[L].qh); free(m->layers[L].kh); free(m->layers[L].vh);
                m->layers[L].w1h = m->layers[L].w3h = NULL;
                m->layers[L].w2h = NULL; m->layers[L].oh = NULL;
                m->layers[L].qh = m->layers[L].kh = NULL; m->layers[L].vh = NULL;
            }
            free(m->lm_head_h);
            m->lm_head_h = NULL;
        }
    }
    /* NN_Q8 opt-in: Q8_0 weights (lm_head + resident experts) + spin pool.
     * Tolerance-correct backend; deterministic; NOT the default path. */
    if (getenv("NN_Q8")) {
        /* A4/A5: the q8 kernels quantize x into block-32 grids with fixed
         * stack buffers; a projection input dim that is not %32==0 would
         * silently no-write or truncate (A4), and >16384 would smash the
         * stack (A5). Refuse loudly instead of guessing (contract #6/#7). */
        if (m->hidden % 32 != 0 || m->ff % 32 != 0) {
            snprintf(err, errsz,
                     "oracle: NN_Q8 requires all projection dims %%32==0 "
                     "(got hidden=%d ff=%d); refusing (A4/A5 dim-guard)",
                     m->hidden, m->ff);
            return -1;
        }
        m->q8ok = 1;
        m->gemm_i8 = getenv("NN_GEMM_I8") != NULL;   /* W4 */
        /* G7-lite: the block-layout q8 lm_head is a LEGACY path (the tiled
         * q8 lm_head ships); its extra copy is opt-in only. */
        if (getenv("NN_Q8_LEGACY")) {
        m->lm_head_q8 = malloc((size_t)m->vocab * m->hidden * 33 / 32);
        m->lm_head_ws = malloc((size_t)m->vocab * ((size_t)m->hidden / 32)
                               * sizeof(float));
        if (!m->lm_head_q8 || !m->lm_head_ws ||
            nn_quant_q8_0(m->lm_head, m->hidden, m->vocab,
                          m->lm_head_q8, m->lm_head_ws) != 0) {
            free(m->lm_head_q8); free(m->lm_head_ws);
            m->lm_head_q8 = NULL; m->lm_head_ws = NULL;
        }
        }
        m->lm_head_qt = malloc((size_t)m->vocab * m->hidden);
        m->lm_head_qs = malloc((size_t)m->vocab * (m->hidden / 32)
                               * sizeof(float));
        if (m->lm_head_qt && m->lm_head_qs)
            repack_q8_maybe(m->lm_head, m->lm_head_qt, m->lm_head_qs,
                               m->hidden, m->vocab);
        if (!m->streamed) {
            int qok = 1;
            for (int L = 0; L < m->n_layers; L++) {
                oracle_layer_t *ly = &m->layers[L];
                const size_t ffe = (size_t)m->ff * m->hidden;
                if (getenv("NN_Q8_LEGACY")) {   /* G7-lite: dead by default */
                ly->w1q = malloc(ffe * 33 / 32);
                ly->w1s = malloc(ffe / 32 * sizeof(float));
                ly->w2q = malloc(ffe * 33 / 32);
                ly->w2s = malloc(ffe / 32 * sizeof(float));
                if (m->ffn_matrices == 3) {
                    ly->w3q = malloc(ffe * 33 / 32);
                    ly->w3s = malloc(ffe / 32 * sizeof(float));
                }
                if (!ly->w1q || !ly->w1s || !ly->w2q || !ly->w2s ||
                    (m->ffn_matrices == 3 &&
                     (!ly->w3q || !ly->w3s))) {
                    qok = 0; break;
                }
                /* dense clamp: single expert at offset 0 (n_experts==1) */
                nn_quant_q8_0(ly->w1, m->hidden, m->ff, ly->w1q, ly->w1s);
                nn_quant_q8_0(ly->w2, m->ff, m->hidden, ly->w2q, ly->w2s);
                if (m->ffn_matrices == 3)
                    nn_quant_q8_0(ly->w3, m->hidden, m->ff,
                                  ly->w3q, ly->w3s);
                }
                /* tiled-q8 fast path: int8 4x64 tiles + scales */
                ly->w1qt = malloc((size_t)m->ff * m->hidden);
                ly->w2qt = malloc((size_t)m->hidden * m->ff);
                ly->w1qs = malloc((size_t)m->ff * (m->hidden / 32)
                                  * sizeof(float));
                ly->w2qs = malloc((size_t)m->hidden * (m->ff / 32)
                                  * sizeof(float));
                if (m->ffn_matrices == 3) {
                    ly->w3qt = malloc((size_t)m->ff * m->hidden);
                    ly->w3qs = malloc((size_t)m->ff * (m->hidden / 32)
                                      * sizeof(float));
                } else { ly->w3qt = NULL; ly->w3qs = NULL; }
                if (!ly->w1qt || !ly->w2qt || !ly->w1qs || !ly->w2qs ||
                    (m->ffn_matrices == 3 && (!ly->w3qt || !ly->w3qs))) {
                    qok = 0; break;
                }
                repack_q8_maybe(ly->w1, ly->w1qt, ly->w1qs,
                                   m->hidden, m->ff);
                if (m->ffn_matrices == 3)
                    repack_q8_maybe(ly->w3, ly->w3qt, ly->w3qs,
                                       m->hidden, m->ff);
                repack_q8_maybe(ly->w2, ly->w2qt, ly->w2qs,
                                   m->ff, m->hidden);
                /* G1: q/k/v int8 tiles (kv rows = kv_heads*head_dim) */
                {
                    const size_t kvd = (size_t)m->kv_heads * m->head_dim;
                    ly->qqt = malloc((size_t)m->hidden * m->hidden);
                    ly->qqs = malloc((size_t)m->hidden * (m->hidden / 32)
                                     * sizeof(float));
                    ly->kqt = malloc((size_t)m->hidden * kvd);
                    ly->kqs = malloc(kvd * (m->hidden / 32) * sizeof(float));
                    ly->vqt = malloc((size_t)m->hidden * kvd);
                    ly->vqs = malloc(kvd * (m->hidden / 32) * sizeof(float));
                    if (!ly->qqt || !ly->qqs || !ly->kqt || !ly->kqs ||
                        !ly->vqt || !ly->vqs) { qok = 0; break; }
                    repack_q8_maybe(ly->q, ly->qqt, ly->qqs,
                                       m->hidden, m->hidden);
                    repack_q8_maybe(ly->k, ly->kqt, ly->kqs,
                                       m->hidden, (int)kvd);
                    repack_q8_maybe(ly->v, ly->vqt, ly->vqs,
                                       m->hidden, (int)kvd);
                    /* G1b: o-proj joins the int8 class (the last bf16
                     * weight tensor in the q8 path; llama Q8_0 quantizes
                     * attn_output too) */
                    ly->oqt = malloc((size_t)m->hidden * m->hidden);
                    ly->oqs = malloc((size_t)m->hidden * (m->hidden / 32)
                                     * sizeof(float));
                    if (!ly->oqt || !ly->oqs) { qok = 0; break; }
                    repack_q8_maybe(ly->o, ly->oqt, ly->oqs,
                                       m->hidden, m->hidden);
                }
            }
            if (!qok) {
                for (int L = 0; L < m->n_layers; L++) {
                    oracle_layer_t *ly = &m->layers[L];
                    free(ly->w1q); free(ly->w1s);
                    free(ly->w2q); free(ly->w2s);
                    free(ly->w3q); free(ly->w3s);
                    ly->w1q = ly->w2q = ly->w3q = NULL;
                    ly->w1s = ly->w2s = ly->w3s = NULL;
                }
            }
        }
        {
            /* W5(b)/C7: honor NN_PW on the Q8 spin pool (was hardcoded 8 -
             * the knob was silently ignored under NN_Q8). Default 8 stays
             * (measured sweet spot at 1.5B); NN_PW sweeps 4/6/8 override. */
            const int pw_n = getenv("NN_PW") ? atoi(getenv("NN_PW")) : 8;
            if (nn_pw_init(&m->pw, m->tp_n > 1 && pw_n <= 1
                           ? m->tp_n : (pw_n > 0 ? pw_n : 8)) != 0)
                m->pw = NULL;
        }
    }
    if (m->fp16_on && getenv("NN_TILED")) {
        m->fp16_ok = 1;
        if (getenv("NN_F16MAC")) {
            /* explicit f16-accumulate mode: convert the tiles in place to
             * fp16 bits + prep the fp16 activation buffer (opt-in only) */
            for (int L = 0; L < m->n_layers; L++) {
                oracle_layer_t *ly = &m->layers[L];
                const size_t ffe = (size_t)m->ff * m->hidden;
                for (size_t i = 0; i < ffe; i++) {
                    ly->w1h[i] = bf16_to_f16_bits2(ly->w1h[i]);
                    ly->w2h[i] = bf16_to_f16_bits2(ly->w2h[i]);
                    if (m->ffn_matrices == 3)
                        ly->w3h[i] = bf16_to_f16_bits2(ly->w3h[i]);
                }
            }
            {
                const size_t n = (size_t)m->vocab * (size_t)m->hidden;
                for (size_t i = 0; i < n; i++)
                    m->lm_head_h[i] = bf16_to_f16_bits2(m->lm_head_h[i]);
            }
            /* x16 must hold max(H, FF): the w2 conversion writes FF
             * entries (iter 37: sized H only -> heap overflow, the 0.5B
             * F16MAC crash) */
            m->x16 = malloc((size_t)(m->hidden > m->ff ? m->hidden : m->ff)
                            * sizeof(nn_f16_t));
            m->x162 = malloc((size_t)(m->hidden > m->ff ? m->hidden : m->ff)
                             * sizeof(nn_f16_t));
            m->f16mac = 1;
        }
        if (!m->pw) {
            /* decode worker count: measured on Qwen-1.5B (NN_TILED,
             * iter 30) - 1-2 workers beat 10 (fewer concurrent DRAM
             * streams, ~106->160+ GB/s effective); 8-10 regress */
            const int pw_n = getenv("NN_PW") ? atoi(getenv("NN_PW")) : 8;
            if (nn_pw_init(&m->pw, pw_n > 0 ? pw_n : 2) != 0)
                m->pw = NULL;
        }
    }

    if (streamed) {
        m->ring = calloc(1, sizeof(nn_ring_t));
        /* mmap mover: zero syscalls per expert fetch once mapped; bytes are
         * identical, so outputs stay bit-exact (proven by test_m5 ladder).
         * Falls back to buffered where mmap is unavailable. */
        nn_io_t *io = nn_io_mmap_open(safetensors_path, err, errsz);
        if (!io) io = nn_io_buffered_open(safetensors_path, err, errsz);
        if (!io) return -1;
        const size_t span = m->w1_span
                           + (m->ffn_matrices == 3 ? m->w3_span : 0)
                           + m->w2_span;
        if (nn_ring_init(m->ring, io, 2, span, err, errsz) != 0) return -1;
    }

    /* ---- automatic highest-throughput matmul selection ---- */
    /* G7-lite: the pick has been FULLY DETERMINISTIC for a long time
     * (Accelerate whenever it is available - see the comment below), yet
     * the old code still burned ~5 s per 1.5B load timing 1300 matmuls
     * (half of them on the slow CPU kernel) to compute numbers it then
     * ignored. Availability is now probed with ONE small call. */
    {
        const int ITERS = 1;               /* availability probe */
        const int k1 = m->hidden, k2 = m->ff > 0 ? m->ff : m->hidden;
        /* dynamic: hidden*ff overflows the old static cap (Qwen ff=4864:
         * 896*4864 > 1<<22) - was a global-buffer-overflow caught by ASAN */
        const int kmax = k1 > k2 ? k1 : k2;
        static float *xin = NULL, *ya_cpu = NULL, *ya_mac = NULL;
        static uint16_t *Wb = NULL;
        static int xin_cap = 0, ya_cap = 0;
        if (k1 > xin_cap) {
            float *nx = realloc(xin, (size_t)k1 * sizeof(float));
            if (!nx) return -1;
            xin = nx;
            xin_cap = k1;
        }
        if (kmax > ya_cap) {
            float *n1 = realloc(ya_cpu, (size_t)kmax * sizeof(float));
            float *n2 = realloc(ya_mac, (size_t)kmax * sizeof(float));
            if (!n1 || !n2) return -1;
            ya_cpu = n1;
            ya_mac = n2;
            ya_cap = kmax;
        }
        {
            static size_t Wb_cap = 0;
            const size_t need = (size_t)k1 * k2;
            if (need > Wb_cap) {
                uint16_t *nw = realloc(Wb, need * sizeof(uint16_t));
                if (!nw) return -1;
                Wb = nw;
                Wb_cap = need;
            }
            for (size_t i = 0; i < need; i++) {
                uint16_t h = (uint16_t)((i * 2654435761u) >> 16);
                if ((h & 0x7F80) == 0x7F80) h ^= 0x4000;
                Wb[i] = h;
            }
        }
        for (int i = 0; i < k1; i++) xin[i] = (float)(i % 7) / 7.0f - 0.5f;
        /* FULLY DETERMINISTIC: pick Accelerate when AVAILABLE, always.
         * (Timing was advisory-only and ignored; see G7-lite note above.) */
        const int mac_ok =
            nn_matmul_bf16_mac(ya_mac, xin, Wb, k1, k2 > 64 ? 64 : k2) == 0;
        (void)ya_cpu; (void)ITERS;
        if (mac_ok) {
            g_model_matmul = nn_matmul_bf16_mac;
            g_use_cached = 1;   /* Accelerate available: cached-f32 path */
        } else {
            g_use_cached = 0;   /* no Accelerate: bf16 CPU kernel everywhere */
        }
        fprintf(stderr,
                "[auto-tune] matmul backend: %s (availability probe, dims %dx%d)\n",
                mac_ok ? "accelerate-cblas" : "cpu-kernel", k1, k2);
    /* NN_AUTOTUNE=1 (PR41 opt-in): replace the deterministic availability
     * pick above with a timed comparison of the REGISTERED backends
     * (cpu/accelerate/metal) on a synthetic hidden x ff matmul, then select
     * the winner through the backend registry. NOT default-on: the pinned
     * correctness refs were captured under the deterministic pick above,
     * and a timing winner can flip the numerics class (metal = GPU fp32). */
    if (getenv("NN_AUTOTUNE")) {
        const int IT = 200;
        static float *Wf = NULL;
        static size_t Wf_cap = 0;
        const size_t need = (size_t)k1 * k2;
        if (Wf_cap < need) {
            const size_t oldb = Wf_cap * sizeof(float);
            float *nf = page_realloc(Wf, oldb, need * sizeof(float));
            if (!nf) return -1;
            Wf = nf;
            Wf_cap = need;
        }
        for (size_t i = 0; i < need; i++) Wf[i] = b2f(Wb[i]);
        double best = 1e30;
        const char *best_name = NULL;
        const char *cand_names[3] = {"cpu", "accelerate", "metal"};
        for (size_t ci = 0; ci < 3; ci++) {
            const nn_backend_t *b = nn_backend_get(cand_names[ci]);
            if (!b || !b->matmul_f32) continue;
            if (b->available && !b->available()) continue;
            for (int r = 0; r < 50; r++)
                (void)b->matmul_f32(ya_cpu, xin, Wf, k1, k2);
            for (int s = 0; s < 3; s++) {
                struct timespec ta, tb;
                clock_gettime(CLOCK_MONOTONIC, &ta);
                int rc = 0;
                for (int r = 0; r < IT; r++)
                    rc |= b->matmul_f32(ya_cpu, xin, Wf, k1, k2);
                clock_gettime(CLOCK_MONOTONIC, &tb);
                if (rc != 0) continue;
                double d = (double)(tb.tv_sec - ta.tv_sec)
                         + 1e-9 * (tb.tv_nsec - ta.tv_nsec);
                if (d < best) { best = d; best_name = cand_names[ci]; }
            }
        }
        if (best_name && nn_backend_select(best_name) == 0 &&
            strcmp(best_name, "cpu") != 0) {
            g_use_cached = 1;   /* f32-cached path usable via the registry */
        } else {
            g_use_cached = 0;
            best_name = "cpu";
            (void)nn_backend_select("cpu");
        }
        fprintf(stderr,
                "[NN_AUTOTUNE] matmul backend: %s (best %.3f ms x%d, dims %dx%d)\n",
                best_name, best < 1e29 ? best * 1e3 : -1.0, IT, k1, k2);
    }
    }
    /* gap B: forward-pass thread pool (default: all cores, capped 12;
     * NN_THREADS=N overrides, NN_THREADS=0 keeps the serial fallback). */
    {
        const char *nt = getenv("NN_THREADS");
        int nthreads;
        if (nt && atoi(nt) == 0) nthreads = 0;
        else {
            long np = sysconf(NN_SC_NPROC);
            nthreads = nt ? atoi(nt) : (int)(np > 1 ? np : 8);
        }
        if (nthreads > 12) nthreads = 12;
        if (nthreads >= 2 && nn_tp_init(&m->tp, nthreads) == 0)
            m->tp_n = nn_tp_threads(m->tp);
        else
            m->tp_n = 1;
    }
    if (getenv("NN_DEBUG"))
        fprintf(stderr, "[tp] workers=%d\n", m->tp_n);
    oracle_reset(m);
    return 0;
}

int oracle_load(oracle_t *m, const char *sp, const char *cp, int mc,
                char *err, size_t esz) {
    return load_impl(m, sp, cp, mc, 0, err, esz);
}

int oracle_load_streamed(oracle_t *m, const char *sp, const char *cp, int mc,
                         char *err, size_t esz) {
    return load_impl(m, sp, cp, mc, 1, err, esz);
}

void oracle_free(oracle_t *m) {
    if (!m) return;
    if (pf_on == 1 && pf_steps > 0) {
        const double tot = pf_embed + pf_qkv + pf_attn_scores + pf_attn_mix +
                           pf_moe + pf_final;
        fprintf(stderr,
                "[NN_PROFILE] steps=%ld total=%.3fs | embed %.1f%% qkv %.1f%% "
                "attn_scores %.1f%% attn_mix %.1f%% moe %.1f%% final %.1f%% "
                "| ms/step: qkv %.3f scores %.3f mix %.3f moe %.3f final %.3f\n",
                pf_steps, tot,
                100.0 * pf_embed / tot, 100.0 * pf_qkv / tot,
                100.0 * pf_attn_scores / tot,
                100.0 * pf_attn_mix / tot, 100.0 * pf_moe / tot,
                100.0 * pf_final / tot,
                1e3 * pf_qkv / pf_steps, 1e3 * pf_attn_scores / pf_steps,
                1e3 * pf_attn_mix / pf_steps, 1e3 * pf_moe / pf_steps,
                1e3 * pf_final / pf_steps);
    }
    for (int L = 0; L < m->n_layers; L++) {
        free(m->layers[L].w1);
        free(m->layers[L].w3);
        free(m->layers[L].w2);
        free(m->layers[L].qf); free(m->layers[L].kf);
        free(m->layers[L].vf); free(m->layers[L].of);
        free(m->layers[L].w1h); free(m->layers[L].w3h);
        free(m->layers[L].w2h); free(m->layers[L].oh);
        free(m->layers[L].qh); free(m->layers[L].kh); free(m->layers[L].vh);
        free(m->layers[L].router_f);
        free(m->layers[L].w1f); free(m->layers[L].w3f);
        free(m->layers[L].w2f);
        free(m->layers[L].w1q); free(m->layers[L].w1s);
        free(m->layers[L].w3q); free(m->layers[L].w3s);
        free(m->layers[L].w2q); free(m->layers[L].w2s);
        free(m->layers[L].w1qt); free(m->layers[L].w1qs);
        free(m->layers[L].w2qt); free(m->layers[L].w2qs);
        free(m->layers[L].w3qt); free(m->layers[L].w3qs);
        free(m->layers[L].qqt); free(m->layers[L].qqs);
        free(m->layers[L].kqt); free(m->layers[L].kqs);
        free(m->layers[L].vqt); free(m->layers[L].vqs);
        free(m->layers[L].oqt); free(m->layers[L].oqs);
    }
    free(m->layers);
    nn_metal_unregister_region(m->blob);
    free(m->blob);
    free(m->lm_head_f);
    free(m->lm_head_h);
    free(m->lm_head_q8);
    free(m->lm_head_ws);
    free(m->lm_head_qt); free(m->lm_head_qs);
    nn_metal_unregister_region(m->logits_batch);
    free(m->logits_batch);
    free(m->k_cache); free(m->v_cache);
    free(m->rope_powval);
    free(m->x); free(m->xn); free(m->q); free(m->att);
    free(m->attn_out); free(m->moe_out); free(m->scores);
    free(m->rlog); free(m->sel); free(m->selw);
    free(m->hb); free(m->hb3); free(m->hb2); free(m->logits);
    free(m->kvscratch);
    free(m->x16); free(m->x162);
    free(m->x2); free(m->xn2); free(m->q2);
    free(m->att2); free(m->attn_out2);
    free(m->hb2_2); free(m->hb3_2); free(m->hb2x); free(m->logits2);
    free(m->teacher_out);
    if (m->ring) {
        if (m->ring->io) m->ring->io->close(m->ring->io);
        nn_ring_free(m->ring);
        free(m->ring);
    }
    free(m->w1_off); free(m->w2_off); free(m->w3_off);
    nn_tp_free(m->tp);
    nn_pw_free(m->pw);
    memset(m, 0, sizeof *m);
}
