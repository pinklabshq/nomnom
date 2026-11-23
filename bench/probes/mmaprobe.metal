#include <metal_stdlib>
using namespace metal;

/* Register-only: each simdgroup keeps 4 A and 4 B fragments and 16 accumulators, and runs n rounds
 * of 16 multiply-accumulates. Nothing but the MMA unit is exercised. */
template <typename TI, typename TA> static void reg_body(device float *out, uint tg, int n) {
    simdgroup_matrix<TI, 8, 8> a[4], b[4];
    simdgroup_matrix<TA, 8, 8> c[16];
    for (int i = 0; i < 4; i++) {
        a[i] = simdgroup_matrix<TI, 8, 8>(TI(0.001f * (i + 1)));
        b[i] = simdgroup_matrix<TI, 8, 8>(TI(0.002f * (i + 1)));
    }
    for (int i = 0; i < 16; i++) c[i] = simdgroup_matrix<TA, 8, 8>(TA(0));
    for (int it = 0; it < n; it++)
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(c[4 * i + j], a[i], b[j], c[4 * i + j]);
    float s = 0;
    for (int i = 0; i < 16; i++) s += float(c[i].thread_elements()[0]);
    if (s == 12345.0f) out[tg] = s;
}

kernel void
reg_h_h(device float *o [[buffer(0)]], constant int &n [[buffer(1)]], uint tg [[threadgroup_position_in_grid]]) {
    reg_body<half, half>(o, tg, n);
}
kernel void
reg_h_f(device float *o [[buffer(0)]], constant int &n [[buffer(1)]], uint tg [[threadgroup_position_in_grid]]) {
    reg_body<half, float>(o, tg, n);
}
kernel void
reg_bf_f(device float *o [[buffer(0)]], constant int &n [[buffer(1)]], uint tg [[threadgroup_position_in_grid]]) {
    reg_body<bfloat, float>(o, tg, n);
}
kernel void
reg_f_f(device float *o [[buffer(0)]], constant int &n [[buffer(1)]], uint tg [[threadgroup_position_in_grid]]) {
    reg_body<float, float>(o, tg, n);
}

/* A tiled GEMM C[M, N] = X[M, K] W[N, K]^T: 64 x 64 tiles, 128 threads, each simdgroup 32 x 32
 * (4 x 4 accumulators), K steps of 32 staged in threadgroup memory, the next step's device loads
 * issued before this step's MMAs. W is TI (dense) or NVFP4 (codes [N, K/2], e4m3 scales [N, K/16]),
 * decoded to TI on staging: e2m1 * e4m3 is exact in half and bfloat. With MMA false the
 * multiply-accumulates are skipped (fetch, decode and staging only); with FETCH false the loads
 * come from the same address every step (cache-resident, no DRAM traffic). */
constant constexpr int pb_bk = 32, pb_ld = pb_bk + 8, pb_bm = 64, pb_bn = 64, pb_tg = 128;

struct pb_args {
    int M, N, K, pad;
};

static inline void pb_e2m1x8_h(uint w, half sc, threadgroup half *d) {
    const half2 h0 = as_type<half2>(((w << 9) & 0x0e000e00u) | ((w << 12) & 0x80008000u));
    const half2 h1 = as_type<half2>(((w << 5) & 0x0e000e00u) | ((w << 8) & 0x80008000u));
    const half2 h2 = as_type<half2>(((w << 1) & 0x0e000e00u) | ((w << 4) & 0x80008000u));
    const half2 h3 = as_type<half2>(((w >> 3) & 0x0e000e00u) | (w & 0x80008000u));
    ((threadgroup half4 *)d)[0] = half4(h0.x, h1.x, h2.x, h3.x) * 0x1p14h * sc;
    ((threadgroup half4 *)d)[1] = half4(h0.y, h1.y, h2.y, h3.y) * 0x1p14h * sc;
}

static inline void pb_e2m1x8_bf(uint w, float sc, threadgroup bfloat *d) {
    const half2 h0 = as_type<half2>(((w << 9) & 0x0e000e00u) | ((w << 12) & 0x80008000u));
    const half2 h1 = as_type<half2>(((w << 5) & 0x0e000e00u) | ((w << 8) & 0x80008000u));
    const half2 h2 = as_type<half2>(((w << 1) & 0x0e000e00u) | ((w << 4) & 0x80008000u));
    const half2 h3 = as_type<half2>(((w >> 3) & 0x0e000e00u) | (w & 0x80008000u));
    ((threadgroup bfloat4 *)d)[0] = bfloat4(float4(h0.x, h1.x, h2.x, h3.x) * sc);
    ((threadgroup bfloat4 *)d)[1] = bfloat4(float4(h0.y, h1.y, h2.y, h3.y) * sc);
}

static inline float pb_e4m3(uint b) {
    const uint e = (b >> 3) & 15u, m = b & 7u;
    float v = e ? as_type<float>(((e + 120u) << 23) | (m << 20)) : float(m) * 0x1p-9f;
    return (b & 0x80u) ? -v : v;
}

template <typename TI, typename TA, bool NV, bool MMA, bool FETCH, bool DB = false>
static void pb_gemm(device const uchar *x,
                    device const uchar *w,
                    device const uchar *s,
                    device float *c,
                    constant pb_args &a,
                    threadgroup TI *xs,
                    threadgroup TI *ws,
                    uint2 tg,
                    uint tid,
                    uint sg,
                    uint lane) {
    const int m0 = (int)tg.x * pb_bm, n0 = (int)tg.y * pb_bn, K = a.K;
    /* thread stages 16 elements of X row r and of W row r at column h */
    const int r = (int)tid / 2, h = 16 * (int)(tid % 2);
    device const uchar *xr = x + ((ulong)(m0 + r) * (ulong)K) * 2;
    device const uchar *wr = NV ? w + (ulong)(n0 + r) * (ulong)(K / 2) : w + (ulong)(n0 + r) * (ulong)K * 2;
    device const uchar *sr = s + (ulong)(n0 + r) * (ulong)(K / 16);
    const int r0 = (int)(sg / 2) * 32, c0 = (int)(sg % 2) * 32;
    simdgroup_matrix<TA, 8, 8> acc[16];
    for (int i = 0; i < 16; i++) acc[i] = simdgroup_matrix<TA, 8, 8>(TA(0));
    uint4 xa, xb, wa, wb;
    uint sb;
    const auto fetch = [&](int k) {
        const int kk = FETCH ? k + h : h;
        xa = *(device const uint4 *)(xr + kk * 2);
        xb = *(device const uint4 *)(xr + kk * 2 + 16);
        if (NV) {
            wa.xy = *(device const uint2 *)(wr + kk / 2);
            sb = sr[kk / 16];
        } else {
            wa = *(device const uint4 *)(wr + kk * 2);
            wb = *(device const uint4 *)(wr + kk * 2 + 16);
        }
    };
    const auto put = [&](int buf) {
        threadgroup TI *xd = xs + (buf * pb_bm + r) * pb_ld + h, *wd = ws + (buf * pb_bn + r) * pb_ld + h;
        ((threadgroup uint4 *)xd)[0] = xa;
        ((threadgroup uint4 *)xd)[1] = xb;
        if (NV) {
            if (is_same<TI, half>::value) {
                const half sc = half(pb_e4m3(sb));
                pb_e2m1x8_h(wa.x, sc, (threadgroup half *)wd);
                pb_e2m1x8_h(wa.y, sc, (threadgroup half *)(wd + 8));
            } else {
                const float sc = pb_e4m3(sb) * 0x1p14f;
                pb_e2m1x8_bf(wa.x, sc, (threadgroup bfloat *)wd);
                pb_e2m1x8_bf(wa.y, sc, (threadgroup bfloat *)(wd + 8));
            }
        } else {
            ((threadgroup uint4 *)wd)[0] = wa;
            ((threadgroup uint4 *)wd)[1] = wb;
        }
    };
    const auto mma = [&](int buf) {
        if (MMA) {
            for (int kk = 0; kk < pb_bk; kk += 8) {
                simdgroup_matrix<TI, 8, 8> fa[4], fb[4];
                for (int i = 0; i < 4; i++) simdgroup_load(fa[i], xs + (buf * pb_bm + r0 + 8 * i) * pb_ld + kk, pb_ld);
                for (int j = 0; j < 4; j++)
                    simdgroup_load(fb[j], ws + (buf * pb_bn + c0 + 8 * j) * pb_ld + kk, pb_ld, ulong2(0, 0), true);
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                        simdgroup_multiply_accumulate(acc[4 * i + j], fa[i], fb[j], acc[4 * i + j]);
            }
        } else {
            acc[0].thread_elements()[0] += TA(float(xs[(int)lane]) + float(ws[(int)lane]));
        }
    };
    fetch(0);
    if (DB) {
        put(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k0 = 0, buf = 0; k0 < K; k0 += pb_bk, buf ^= 1) {
            const bool more = k0 + pb_bk < K;
            if (more) fetch(k0 + pb_bk);
            mma(buf);
            if (more) put(buf ^ 1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (int k0 = 0; k0 < K; k0 += pb_bk) {
            put(0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (k0 + pb_bk < K) fetch(k0 + pb_bk);
            mma(0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            simdgroup_matrix<float, 8, 8> f;
            f.thread_elements()[0] = float(acc[4 * i + j].thread_elements()[0]);
            f.thread_elements()[1] = float(acc[4 * i + j].thread_elements()[1]);
            simdgroup_store(f, c + (ulong)(m0 + r0 + 8 * i) * (ulong)a.N + (ulong)(n0 + c0 + 8 * j), (ulong)a.N);
        }
}

#define PB_GEMM(NAME, TI, TA, NV, MMA, FETCH, DB)                                                                      \
    kernel void NAME(device const uchar *x [[buffer(0)]], device const uchar *w [[buffer(1)]],                         \
                     device const uchar *s [[buffer(2)]], device float *c [[buffer(3)]],                               \
                     constant pb_args &a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],                     \
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],             \
                     uint lane [[thread_index_in_simdgroup]]) {                                                        \
        threadgroup TI xs[(DB ? 2 : 1) * pb_bm * pb_ld], ws[(DB ? 2 : 1) * pb_bn * pb_ld];                             \
        pb_gemm<TI, TA, NV, MMA, FETCH, DB>(x, w, s, c, a, xs, ws, tg, tid, sg, lane);                                 \
    }

PB_GEMM(gemm_h_h, half, half, false, true, true, false)
PB_GEMM(gemm_h_f, half, float, false, true, true, false)
PB_GEMM(gemm_bf_f, bfloat, float, false, true, true, false)
PB_GEMM(gemm_bf_f_nofetch, bfloat, float, false, true, false, false)
PB_GEMM(gemm_nv_h_f, half, float, true, true, true, false)
PB_GEMM(gemm_nv_bf_f, bfloat, float, true, true, true, false)
PB_GEMM(gemm_nv_bf_f_nofetch, bfloat, float, true, true, false, false)
PB_GEMM(stage_bf, bfloat, float, false, false, true, false)
PB_GEMM(stage_nv_bf, bfloat, float, true, false, true, false)
PB_GEMM(stage_nv_bf_nofetch, bfloat, float, true, false, false, false)
PB_GEMM(stage_nv_h_nofetch, half, float, true, false, false, false)
PB_GEMM(gemm_bf_f_db, bfloat, float, false, true, true, true)
PB_GEMM(gemm_nv_bf_f_db, bfloat, float, true, true, true, true)

/* MMA fed from threadgroup memory as the GEMM's inner loop feeds it: each simdgroup loads MI A and NJ
 * B fragments per 8-wide k step and runs MI x NJ multiply-accumulates; no staging, no barriers. */
template <int MI, int NJ>
static void tg_body(device float *out, threadgroup bfloat *xs, threadgroup bfloat *ws, uint tid, uint sg, int n) {
    for (int i = (int)tid; i < 64 * pb_ld; i += 128) xs[i] = bfloat(0.001f * (i % 7));
    for (int i = (int)tid; i < 128 * pb_ld; i += 128) ws[i] = bfloat(0.002f * (i % 5));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<float, 8, 8> c[MI * NJ];
    for (int i = 0; i < MI * NJ; i++) c[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    const int r0 = (int)(sg % 2) * (64 - 8 * MI), c0 = (int)(sg / 2) * (128 - 8 * NJ);
    for (int it = 0; it < n; it++)
        for (int kk = 0; kk < pb_bk; kk += 8) {
            simdgroup_matrix<bfloat, 8, 8> a[MI], b[NJ];
            for (int i = 0; i < MI; i++) simdgroup_load(a[i], xs + (r0 + 8 * i) * pb_ld + kk, pb_ld);
            for (int j = 0; j < NJ; j++)
                simdgroup_load(b[j], ws + (c0 + 8 * j) * pb_ld + kk, pb_ld, ulong2(0, 0), true);
            for (int i = 0; i < MI; i++)
                for (int j = 0; j < NJ; j++) simdgroup_multiply_accumulate(c[NJ * i + j], a[i], b[j], c[NJ * i + j]);
        }
    float s = 0;
    for (int i = 0; i < MI * NJ; i++) s += c[i].thread_elements()[0];
    if (s == 12345.0f) out[sg] = s;
}

#define PB_TG(MI, NJ)                                                                                                  \
    kernel void tg_##MI##x##NJ(device float *o [[buffer(0)]], constant int &n [[buffer(1)]],                           \
                               uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
        threadgroup bfloat xs[64 * pb_ld], ws[128 * pb_ld];                                                            \
        tg_body<MI, NJ>(o, xs, ws, tid, sg, n);                                                                        \
    }

PB_TG(1, 4)
PB_TG(2, 4)
PB_TG(4, 4)
PB_TG(4, 8)
PB_TG(8, 4)
PB_TG(8, 8)
