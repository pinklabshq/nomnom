#include "gpu/quant_test.h"

#define SENTINEL 12345.0f
#define FMT_BF16 2

/* the kernel whose bug --mutate plants (gm_put_w16's path of its format): none, or format mut - 1 */
enum { MUT_NONE, MUT_NVFP4, MUT_MXFP8, MUT_BF16 };
static int g_mut;

static const char *fmt_name(int fmt) {
    return fmt == NN_QFMT_NVFP4 ? "nvfp4" : fmt == NN_QFMT_MXFP8 ? "mxfp8" : "bf16";
}

static int64_t code_bytes(int fmt, int64_t N, int64_t K) {
    return fmt == FMT_BF16 ? N * K * 2 : gq_code_bytes(fmt, N, K);
}
static int64_t scale_bytes(int fmt, int64_t N, int64_t K) { return fmt == FMT_BF16 ? 16 : gq_scale_bytes(fmt, N, K); }

static id<MTLComputePipelineState> gemm_pipe(int fmt, int round, int softcap) {
    static const char *const fn[3] = {"gemm_nvfp4", "gemm_mxfp8", "gemm_bf16"};
    nn_fc_t fc[4] = {{NN_FC_GEMM_ROUND, 1, round},
                     {NN_FC_GEMM_SOFTCAP, 1, softcap},
                     {NN_FC_PF_MUTATE, 0, g_mut == fmt + 1 ? NN_PFM_GEMM : NN_PFM_NONE},
                     {NN_FC_Q_CHECK_NAN, 1, 1}};
    return gt_pipeline(fn[fmt], fc, 4);
}

/* split-K partials and tile counters, shared by every launch; the counters must stay zero */
static id<MTLBuffer> g_part, g_cnt;

static void encode_gemm(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> w,
                        id<MTLBuffer> s,
                        id<MTLBuffer> x,
                        id<MTLBuffer> y,
                        nn_gemm_args a,
                        int batch) {
    if (!g_part) {
        g_part = gt_buf(NULL, (size_t)NN_GEMM_SPLIT_TGS * NN_GEMM_BM * NN_GEMM_BN * 4);
        g_cnt = gt_buf(NULL, (size_t)NN_GEMM_SPLIT_TGS * 4);
    }
    [enc setBuffer:w offset:0 atIndex:NN_GEMM_BUF_W];
    [enc setBuffer:s offset:0 atIndex:NN_GEMM_BUF_S];
    [enc setBuffer:x offset:0 atIndex:NN_GEMM_BUF_X];
    [enc setBuffer:y offset:0 atIndex:NN_GEMM_BUF_Y];
    [enc setBytes:&a length:sizeof a atIndex:NN_GEMM_BUF_ARGS];
    [enc setBuffer:g_part offset:0 atIndex:NN_GEMM_BUF_PART];
    [enc setBuffer:g_cnt offset:0 atIndex:NN_GEMM_BUF_CNT];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(a.T + NN_GEMM_BM - 1) / NN_GEMM_BM,
                                          (NSUInteger)(a.N + NN_GEMM_BN - 1) / NN_GEMM_BN,
                                          (NSUInteger)(batch * (a.ksplit > 1 ? a.ksplit : 1)))
        threadsPerThreadgroup:MTLSizeMake(NN_GEMM_TG, 1, 1)];
}

/* every split-K tile counter is back at zero */
static int counters_clear(void) {
    const uint32_t *c = g_cnt.contents;
    for (int i = 0; i < NN_GEMM_SPLIT_TGS; i++)
        if (c[i]) return 0;
    return 1;
}

static void fill_w(int fmt, id<MTLBuffer> w, id<MTLBuffer> s, int64_t rows, int64_t K) {
    if (fmt == FMT_BF16) {
        gt_fill_bf16(w.contents, rows * K, 1.0f);
        return;
    }
    gq_fill_codes(fmt, w.contents, code_bytes(fmt, rows, K));
    gq_fill_scales(fmt, s.contents, scale_bytes(fmt, rows, K));
}

/* exact pre-epilogue dots and sum |w x| of rows [row0, row0 + N) of one problem for one token */
static void ref_rows(int fmt,
                     const uint8_t *w,
                     const uint8_t *s,
                     int64_t K,
                     int64_t row0,
                     int64_t N,
                     float factor,
                     const float *x,
                     float *v,
                     float *va) {
    if (fmt == FMT_BF16) {
        nn_ref_gemv_bf16((const uint16_t *)w + row0 * K, x, N, K, v, va);
        return;
    }
    const nn_ref_qmat m = {fmt, N, K, w + code_bytes(fmt, row0, K), s + scale_bytes(fmt, row0, K), factor};
    nn_ref_gemv_q(&m, x, v, va);
}

/* tokens checked against the f64 reference: all for small problems, else tile edges and a stride */
static int checked_token(int64_t t, int64_t T, int64_t work) {
    if (T * work <= (int64_t)1 << 30) return 1;
    return t % 37 == 0 || t % NN_GEMM_BM == 0 || t % NN_GEMM_BM == NN_GEMM_BM - 1 || t == T - 1;
}

/* batch problems over rows [row0, row0 + N) of random [rows, K] matrices; Y at ld N + 3 with a
 * sentinel border. The decode GEMV of the same format runs on the same data for gemv_agree. */
static void case_gemm(int fmt,
                      const char *what,
                      int64_t rows,
                      int64_t K,
                      int64_t row0,
                      int64_t N,
                      int64_t T,
                      int round,
                      float softcap,
                      int batch,
                      int ksplit) {
    const int64_t ldx = K + 16, ldy = N + 3, cb = code_bytes(fmt, rows, K), sb = scale_bytes(fmt, rows, K);
    id<MTLBuffer> w = gt_buf(NULL, (size_t)(cb * batch)), s = gt_buf(NULL, (size_t)(sb * batch));
    float factor[NN_GEMM_MAX_BATCH] = {0};
    for (int b = 0; b < batch; b++) {
        id<MTLBuffer> wt = gt_buf(NULL, (size_t)cb), st = gt_buf(NULL, (size_t)sb);
        fill_w(fmt, wt, st, rows, K);
        memcpy((uint8_t *)w.contents + b * cb, wt.contents, (size_t)cb);
        memcpy((uint8_t *)s.contents + b * sb, st.contents, (size_t)sb);
        factor[b] = fmt == NN_QFMT_NVFP4 ? (3.0f + gt_frand()) / 2688.0f * 0.33f : 1.0f;
    }
    float *x = gt_fill_act(batch * T * ldx, 1.0f);
    id<MTLBuffer> xb = gt_buf(x, (size_t)(batch * T * ldx) * 4);
    const int64_t ny = batch * (T + 1) * ldy;
    id<MTLBuffer> yb = gt_buf(NULL, (size_t)ny * 4);
    float *y = yb.contents;
    for (int64_t i = 0; i < ny; i++) y[i] = SENTINEL;
    nn_gemm_args a = {(int32_t)T,
                      (int32_t)N,
                      (int32_t)K,
                      (int32_t)row0,
                      (int32_t)ldx,
                      (int32_t)ldy,
                      (int32_t)(T * ldx),
                      (int32_t)((T + 1) * ldy),
                      (uint32_t)cb,
                      (uint32_t)sb,
                      softcap,
                      ksplit,
                      {0}};
    memcpy(a.factor, factor, sizeof factor);
    gt_dispatch_t d = gt_begin(gemm_pipe(fmt, round, softcap > 0));
    encode_gemm(d.enc, w, s, xb, yb, a, batch);
    gt_run_encoded(d);

    float *got = malloc((size_t)(batch * T * N) * 4), *v = malloc((size_t)(batch * T * N) * 4);
    float *va = malloc((size_t)(batch * T * N) * 4);
    int64_t n = 0, clean = 1;
    for (int b = 0; b < batch; b++)
        for (int64_t t = 0; t < T; t++) {
            const float *yr = y + b * (T + 1) * ldy + t * ldy;
            for (int64_t i = N; i < ldy; i++) clean &= yr[i] == SENTINEL;
            if (!checked_token(t, T, N * K)) continue;
            ref_rows(fmt, (const uint8_t *)w.contents + b * cb, (const uint8_t *)s.contents + b * sb, K, row0, N,
                     factor[b], x + (b * T + t) * ldx, v + n, va + n);
            memcpy(got + n, yr, (size_t)N * 4);
            n += N;
        }
    for (int b = 0; b < batch; b++)
        for (int64_t i = 0; i < ldy; i++) clean &= y[b * (T + 1) * ldy + T * ldy + i] == SENTINEL;
    char nm[192];
    snprintf(nm, sizeof nm, "gemm_%s %s T=%lld N=%lld K=%lld row0=%lld r=%d c=%g b=%d s=%d", fmt_name(fmt), what,
             (long long)T, (long long)N, (long long)K, (long long)row0, round, softcap, batch, ksplit);
    gt_check_dot(nm, got, v, va, n, round, softcap, GT_GEMM_TOL);
    snprintf(nm, sizeof nm, "gemm_%s %s writes only Y[0..T)[0..N), leaves the split counters zero", fmt_name(fmt),
             what);
    gt_expect(nm, clean && counters_clear());

    /* prefill = decode: the decode GEMV over the same tokens, at most one bf16 step apart */
    if (batch == 1 && g_mut == MUT_NONE && N * K * T <= (int64_t)1 << 28) {
        id<MTLComputePipelineState> gp;
        if (fmt == FMT_BF16) {
            nn_fc_t fc[2] = {{NN_FC_GEMV_ROUND, 1, round}, {NN_FC_GEMV_SOFTCAP, 1, softcap > 0}};
            gp = gt_pipeline("gemv_bf16", fc, 2);
        } else {
            nn_fc_t fc[2] = {{NN_FC_GEMVQ_ROUND, 1, round}, {NN_FC_GEMVQ_SOFTCAP, 1, softcap > 0}};
            gp = gt_pipeline(fmt == NN_QFMT_NVFP4 ? "gemv_nvfp4" : "gemv_mxfp8", fc, 2);
        }
        id<MTLBuffer> gy = gt_buf(NULL, (size_t)(T * N) * 4);
        gt_dispatch_t g = gt_begin(gp);
        for (int64_t t = 0; t < T; t++) {
            if (fmt == FMT_BF16) {
                const nn_gemv_args ga = {(int32_t)N, (int32_t)K, (int32_t)row0, softcap};
                [g.enc setBuffer:w offset:0 atIndex:NN_GEMV_BUF_W];
                [g.enc setBuffer:xb offset:(NSUInteger)(t * ldx) * 4 atIndex:NN_GEMV_BUF_X];
                [g.enc setBuffer:gy offset:(NSUInteger)(t * N) * 4 atIndex:NN_GEMV_BUF_Y];
                [g.enc setBytes:&ga length:sizeof ga atIndex:NN_GEMV_BUF_ARGS];
                [g.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + NN_GEMV_ROWS_PER_TG - 1) / NN_GEMV_ROWS_PER_TG,
                                                        1, 1)
                      threadsPerThreadgroup:MTLSizeMake(NN_GEMV_TG, 1, 1)];
            } else {
                const nn_gemvq_args ga = {(int32_t)N, (int32_t)K, (int32_t)row0, softcap, factor[0]};
                [g.enc setBuffer:w offset:0 atIndex:NN_GEMVQ_BUF_W];
                [g.enc setBuffer:s offset:0 atIndex:NN_GEMVQ_BUF_S];
                [g.enc setBuffer:xb offset:(NSUInteger)(t * ldx) * 4 atIndex:NN_GEMVQ_BUF_X];
                [g.enc setBuffer:gy offset:(NSUInteger)(t * N) * 4 atIndex:NN_GEMVQ_BUF_Y];
                [g.enc setBytes:&ga length:sizeof ga atIndex:NN_GEMVQ_BUF_ARGS];
                [g.enc dispatchThreadgroups:MTLSizeMake(
                                                (NSUInteger)(N + NN_GEMVQ_ROWS_PER_TG - 1) / NN_GEMVQ_ROWS_PER_TG, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(NN_GEMVQ_TG, 1, 1)];
            }
        }
        gt_run_encoded(g);
        /* both are within GT_GEMM_TOL * sum|w x| of the exact dot before the epilogue; rounding adds at most
         * one bf16 step, tanh a few f32 ulps of the cap */
        const float *gv = gy.contents;
        float *rv = malloc((size_t)N * 4), *ra = malloc((size_t)N * 4);
        int64_t differ = 0, far = 0;
        for (int64_t t = 0; t < T; t++) {
            ref_rows(fmt, w.contents, s.contents, K, row0, N, factor[0], x + t * ldx, rv, ra);
            for (int64_t i = 0; i < N; i++) {
                const float p = y[t * ldy + i], q = gv[t * N + i];
                if (p == q) continue;
                differ++;
                const double e = fabs((double)p - q), m = fmax(fabs((double)p), fabs((double)q));
                const double step = round && m > 0 ? ldexp(1.0, ilogb(m) - 7) : 0;
                far += e > 2 * GT_GEMM_TOL * ra[i] + step + (softcap > 0 ? 4e-6 * softcap : 0);
            }
        }
        snprintf(nm, sizeof nm, "gemm_%s %s = gemv per token (differ %lld/%lld)", fmt_name(fmt), what,
                 (long long)differ, (long long)(T * N));
        gt_expect(nm, far == 0);
        free(rv);
        free(ra);
    }
    free(x);
    free(got);
    free(v);
    free(va);
}

/* The staged decoders, exhaustively: row r holds one code in column 0 (zeros elsewhere) under scale
 * r / 16 (NVFP4) or r / 256 (MXFP8), x = 1, so Y is exactly the decoded weight. */
static void decoders(void) {
    const int64_t K = 32;
    for (int fmt = NN_QFMT_NVFP4; fmt <= NN_QFMT_MXFP8; fmt++) {
        const int64_t N = fmt == NN_QFMT_NVFP4 ? 256 * 16 : 256 * 256, ncode = fmt == NN_QFMT_NVFP4 ? 16 : 256;
        id<MTLBuffer> wb = gt_buf(NULL, (size_t)gq_code_bytes(fmt, N, K)),
                      sb = gt_buf(NULL, (size_t)gq_scale_bytes(fmt, N, K));
        uint8_t *w = wb.contents, *s = sb.contents;
        for (int64_t r = 0; r < N; r++) {
            if (fmt == NN_QFMT_NVFP4) {
                w[r * K / 2] = (uint8_t)(r % 16);
                s[r * 2] = (uint8_t)(r / 16);
                s[r * 2 + 1] = 0x38;
            } else {
                w[r * K] = (uint8_t)(r % 256);
                s[r] = (uint8_t)(r / 256);
            }
        }
        float x[32];
        for (int i = 0; i < 32; i++) x[i] = 1.0f;
        id<MTLBuffer> xb = gt_buf(x, sizeof x), yb = gt_buf(NULL, (size_t)N * 4);
        nn_gemm_args a = {1, (int32_t)N, (int32_t)K, 0, (int32_t)K, (int32_t)N, 0, 0, 0, 0, 0, 0, {1, 1, 1, 1}};
        gt_dispatch_t d = gt_begin(gemm_pipe(fmt, 0, 0));
        encode_gemm(d.enc, wb, sb, xb, yb, a, 1);
        gt_run_encoded(d);
        const float *y = yb.contents;
        int64_t bad = 0, checked = 0;
        for (int64_t r = 0; r < N; r++) {
            const unsigned sc = (unsigned)(r / ncode);
            if (fmt == NN_QFMT_MXFP8 && sc >= 247 && sc != 255) continue;
            checked++;
            const float want = fmt == NN_QFMT_NVFP4 ? nn_ref_e2m1((uint8_t)(r % 16)) * nn_ref_e4m3((uint8_t)sc)
                                                    : nn_ref_e4m3((uint8_t)(r % 256)) * nn_ref_ue8m0((uint8_t)sc);
            /* bfloat staging flushes results below 2^-126 like the GEMV's f32 path may */
            const int flushed = fabsf(want) < 0x1p-126f && y[r] == 0;
            if (!gt_same(y[r], want) && !(want == 0 && y[r] == 0) && !flushed)
                if (bad++ < 4)
                    printf("  %s scale %u code 0x%02llx: got %g want %g\n", fmt_name(fmt), sc, r % ncode, y[r], want);
        }
        char nm[128];
        snprintf(nm, sizeof nm, "decode gemm_%s: %lld (code, scale) pairs exact, NaN codes NaN", fmt_name(fmt),
                 (long long)checked);
        gt_expect(nm, bad == 0);
    }
}

static int suite(int mut) {
    gt_fails = 0;
    g_mut = mut;
    decoders();
    for (int fmt = NN_QFMT_NVFP4; fmt <= FMT_BF16; fmt++) {
        /* Inkling-2-Mini: the fused u_q projection [q | gate | wr | sink], k, wo */
        case_gemm(fmt, "real fused", 6552, 2304, 0, 6552, 512, 1, 0, 1, 1);
        case_gemm(fmt, "real fused gate rows", 6552, 2304, 3072, 3072, 64, 1, 0, 1, 1);
        case_gemm(fmt, "real k f32", 1024, 2304, 0, 1024, 7, 0, 0, 1, 1);
        case_gemm(fmt, "real fused f32", 6552, 2304, 0, 6552, 64, 0, 0, 1, 1);
        case_gemm(fmt, "real wo", 2304, 3072, 0, 2304, 512, 1, 0, 1, 1);
        case_gemm(fmt, "real wo T=1", 2304, 3072, 0, 2304, 1, 1, 0, 1, 1);
        /* tiny model: hidden 256, 6 heads x 32, 2 kv heads, d_rel 16 */
        const int64_t tt[] = {1, 7, 64, 512};
        for (int i = 0; i < 4; i++) case_gemm(fmt, "tiny fused", 486, 256, 0, 486, tt[i], 1, 0, 1, 1);
        case_gemm(fmt, "tiny unembed", 2003, 256, 0, 2003, 65, 1, 30.0f, 1, 1);
        case_gemm(fmt, "tiny softcap f32", 2003, 256, 0, 2003, 7, 0, 30.0f, 1, 1);
        case_gemm(fmt, "N=1 T=1", 7, 256, 3, 1, 1, 0, 0, 1, 1);
        /* message gates: down [64, 2D] for 3 gates in one launch, and the tiny model's K = R = 16 */
        case_gemm(fmt, "real msg down x3", 64, 4608, 0, 64, 64, 1, 0, 3, 1);
        if (fmt != NN_QFMT_MXFP8) case_gemm(fmt, "tiny msg out K=16", 256, 16, 0, 256, 33, 0, 0, 2, 1);
        /* split K: the router and the message-gate down projections as prefill runs them, splits of
         * unequal depth, and splits past the end of K */
        case_gemm(fmt, "real router split", 128, 2304, 0, 128, 512, 0, 0, 1, 8);
        case_gemm(fmt, "real msg down x3 split", 64, 4608, 0, 64, 512, 1, 0, 3, 8);
        case_gemm(fmt, "uneven split", 75, 1056, 5, 70, 100, 1, 0, 2, 5);
        case_gemm(fmt, "short split", 64, 160, 0, 64, 70, 0, 0, 1, 8);
    }
    case_gemm(NN_QFMT_MXFP8, "real unembed", 200058, 2304, 0, 200058, 2, 1, 30.0f, 1, 1);
    return gt_fails;
}

#define BENCH_RUNS 10

/* GPU time per launch, best of BENCH_RUNS command buffers after a warmup */
static void bench_gemm(int fmt, const char *what, int64_t N, int64_t K, int64_t T) {
    const int64_t cb = code_bytes(fmt, N, K), sb = scale_bytes(fmt, N, K);
    id<MTLBuffer> w = gt_buf(NULL, (size_t)cb), s = gt_buf(NULL, (size_t)sb);
    fill_w(fmt, w, s, N, K);
    float *x = gt_fill_act(T * K, 1.0f);
    id<MTLBuffer> xb = gt_buf(x, (size_t)(T * K) * 4), yb = gt_buf(NULL, (size_t)(T * N) * 4);
    nn_gemm_args a = {(int32_t)T, (int32_t)N, (int32_t)K, 0, (int32_t)K, (int32_t)N, 0, 0, 0, 0, 0, 0, {1e-3f}};
    id<MTLComputePipelineState> p = gemm_pipe(fmt, 1, 0);
    double best = INFINITY;
    for (int it = -3; it < BENCH_RUNS; it++) {
        gt_dispatch_t d = gt_begin(p);
        encode_gemm(d.enc, w, s, xb, yb, a, 1);
        gt_run_encoded(d);
        if (it >= 0) best = fmin(best, d.cb.GPUEndTime - d.cb.GPUStartTime);
    }
    const double flop = 2.0 * (double)T * (double)N * (double)K;
    printf("bench gemm_%-5s %-10s T=%4lld N=%6lld K=%4lld  %8.1f us  %5.2f TFLOP/s  %6.1f GB/s weights\n",
           fmt_name(fmt), what, (long long)T, (long long)N, (long long)K, best * 1e6, flop / best / 1e12,
           (double)(cb + sb) / best / 1e9);
    free(x);
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    if (gt_bench) {
        for (int fmt = NN_QFMT_NVFP4; fmt <= FMT_BF16; fmt++) {
            bench_gemm(fmt, "fused uq", 6552, 2304, 512);
            bench_gemm(fmt, "k", 1024, 2304, 512);
            bench_gemm(fmt, "wo", 2304, 3072, 512);
            bench_gemm(fmt, "router", 128, 2304, 512);
            bench_gemm(fmt, "msg down", 64, 4608, 512);
            bench_gemm(fmt, "fused uq", 6552, 2304, 64);
        }
        return 0;
    }
    const int muts[3] = {MUT_NVFP4, MUT_MXFP8, MUT_BF16};
    const char *const what[3] = {"gemm_nvfp4", "gemm_mxfp8", "gemm_bf16"};
    return gt_suites("t_gemm", suite, MUT_NONE, 3, muts, what);
}
