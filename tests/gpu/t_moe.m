#include "gpu/quant_test.h"

#define PAD 64
#define SENTINEL 12345.0f
/* f32 accumulation error allowance relative to sum |w x| (t_gemv_q measures ~9e-8 worst) */
#define GQ_TOL 2e-7

enum { MUT_NONE, MUT_W13, MUT_W2 };

/* one layer's experts: E blocks of w13 codes | w13 scales | w2 codes | w2 scales */
typedef struct {
    int fmt, E, k;
    int64_t D, I;
    nn_moe_args args;
    id<MTLBuffer> blk, f13, f2;
} layer_t;

static uint32_t align16(int64_t n) { return (uint32_t)((n + 15) & ~15); }

static layer_t layer_new(int fmt, int64_t D, int64_t I, int E, int k) {
    layer_t L = {fmt, E, k, D, I, {(int32_t)D, (int32_t)I, k, 0, 0, 0, 0, 0}, nil, nil, nil};
    L.args.w13_scale_off = (uint32_t)gq_code_bytes(fmt, 2 * I, D);
    L.args.w2_off = align16(L.args.w13_scale_off + gq_scale_bytes(fmt, 2 * I, D));
    L.args.w2_scale_off = L.args.w2_off + (uint32_t)gq_code_bytes(fmt, D, I);
    L.args.expert_stride = align16(L.args.w2_scale_off + gq_scale_bytes(fmt, D, I));
    L.blk = gt_buf(NULL, (size_t)E * L.args.expert_stride);
    for (int e = 0; e < E; e++) {
        uint8_t *b = (uint8_t *)L.blk.contents + (size_t)e * L.args.expert_stride;
        gq_fill_codes(fmt, b, gq_code_bytes(fmt, 2 * I, D));
        gq_fill_scales(fmt, b + L.args.w13_scale_off, gq_scale_bytes(fmt, 2 * I, D));
        gq_fill_codes(fmt, b + L.args.w2_off, gq_code_bytes(fmt, D, I));
        gq_fill_scales(fmt, b + L.args.w2_scale_off, gq_scale_bytes(fmt, D, I));
    }
    /* f_e = amax_e / denominator with the tiny checkpoint's distinct w13 / w2 denominators */
    float f13[NN_ROUTER_MAX_E], f2[NN_ROUTER_MAX_E];
    for (int e = 0; e < E; e++) {
        f13[e] = (3.0f + gt_frand()) / 2688.0f;
        f2[e] = (3.0f + gt_frand()) / 2700.5f;
    }
    L.f13 = gt_buf(f13, (size_t)E * 4);
    L.f2 = gt_buf(f2, (size_t)E * 4);
    return L;
}

static nn_ref_qmat expert_mat(const layer_t *L, int e, int w2) {
    const uint8_t *b = (const uint8_t *)L->blk.contents + (size_t)e * L->args.expert_stride;
    const float *f = (w2 ? L->f2 : L->f13).contents;
    if (w2) return (nn_ref_qmat){L->fmt, L->D, L->I, b + L->args.w2_off, b + L->args.w2_scale_off, f[e]};
    return (nn_ref_qmat){L->fmt, 2 * L->I, L->D, b, b + L->args.w13_scale_off, f[e]};
}

/* k distinct ascending ids including 0 and E - 1 (block-offset edges); weights sum to 8 */
static nn_route route_rand(int E, int k) {
    nn_route r;
    memset(&r, 0, sizeof r);
    int used[NN_ROUTER_MAX_E] = {0};
    used[0] = used[E - 1] = 1;
    for (int n = 2; n < k;) {
        const int e = (int)(gq_bits() % (uint64_t)E);
        if (!used[e]) used[e] = 1, n++;
    }
    float sum = 0;
    for (int e = 0, j = 0; e < E; e++)
        if (used[e]) {
            r.ids[j] = e;
            sum += r.w[j] = 0.2f + (float)(gq_bits() % 1000) / 1000.0f;
            j++;
        }
    for (int j = 0; j < k; j++) r.w[j] *= 8.0f / sum;
    return r;
}

static id<MTLComputePipelineState> moe_pipe(const char *fn, int fmt, int mutate) {
    nn_fc_t fc[2] = {{NN_FC_QFMT, 0, fmt}, {NN_FC_Q_MUTATE, 1, mutate}};
    return gt_pipeline(fn, fc, 2);
}

static void encode_moe(id<MTLComputeCommandEncoder> enc,
                       const layer_t *L,
                       id<MTLBuffer> route,
                       NSUInteger route_off,
                       id<MTLBuffer> y,
                       id<MTLBuffer> act,
                       id<MTLBuffer> out,
                       id<MTLComputePipelineState> p13,
                       id<MTLComputePipelineState> p2) {
    [enc setComputePipelineState:p13];
    [enc setBuffer:L->blk offset:0 atIndex:NN_MOE_BUF_W];
    [enc setBuffer:L->f13 offset:0 atIndex:NN_MOE_BUF_FACTOR];
    [enc setBuffer:route offset:route_off atIndex:NN_MOE_BUF_ROUTE];
    [enc setBuffer:y offset:0 atIndex:NN_MOE_BUF_X];
    [enc setBuffer:act offset:0 atIndex:NN_MOE_BUF_OUT];
    [enc setBytes:&L->args length:sizeof L->args atIndex:NN_MOE_BUF_ARGS];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(2 * L->I + NN_MOE_W13_ROWS_PER_TG - 1) / NN_MOE_W13_ROWS_PER_TG,
                                          (NSUInteger)L->k, 1)
        threadsPerThreadgroup:MTLSizeMake(NN_MOE_TG, 1, 1)];
    if (!p2) return;
    [enc setComputePipelineState:p2];
    [enc setBuffer:L->f2 offset:0 atIndex:NN_MOE_BUF_FACTOR];
    [enc setBuffer:act offset:0 atIndex:NN_MOE_BUF_X];
    [enc setBuffer:out offset:0 atIndex:NN_MOE_BUF_OUT];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(L->D + NN_MOE_W2_ROWS_PER_TG - 1) / NN_MOE_W2_ROWS_PER_TG, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(NN_MOE_TG, 1, 1)];
}

static float bf16_at(double v) { return nn_ref_bf16_round((float)v); }

static int on_bf16_grid(float v) { return nn_ref_bf16_round(v) == v; }

/* the next bf16 value above bf16 value x */
static float bf16_next(float x) {
    if (x == 0) return 0x1p-133f;
    uint32_t u;
    memcpy(&u, &x, 4);
    u = u >> 31 ? u - 0x10000 : u + 0x10000;
    memcpy(&x, &u, 4);
    return x == 0 ? 0.0f : x;
}

/* Every act[j, i] must be bf16(p(g, u)), p evaluated to within 1e-6 relative (f32 tanh/exp), for
 * some bf16 g, u between the bf16 roundings of the exact gate/up dots -+ GQ_TOL * sum|w y|. Returns failures; *flips
 * counts outputs that differ from the nominal reference. */
static int64_t check_act(const layer_t *L, const nn_route *rt, const float *y, const float *act, int64_t *flips) {
    const int64_t I = L->I;
    float *gu = malloc((size_t)(2 * I) * 4), *ga = malloc((size_t)(2 * I) * 4);
    int64_t bad = 0;
    *flips = 0;
    for (int j = 0; j < L->k; j++) {
        const nn_ref_qmat m = expert_mat(L, rt->ids[j], 0);
        nn_ref_gemv_q(&m, y, 0, 0, gu, ga);
        for (int64_t i = 0; i < I; i++) {
            const float got = act[j * I + i];
            const double g = gu[2 * i], u = gu[2 * i + 1], dg = GQ_TOL * ga[2 * i], du = GQ_TOL * ga[2 * i + 1];
            /* p(g, u) = f(g) h(u) with h monotonic: for each g the admissible u give an interval */
            const double ulo = 25.0 * tanh(bf16_at(u - du) / 25.0), uhi = 25.0 * tanh(bf16_at(u + du) / 25.0);
            int ok = 0;
            for (float gc = bf16_at(g - dg); gc <= bf16_at(g + dg) && !ok; gc = bf16_next(gc)) {
                const double f = 4.0 * tanh(gc / 4.0) / (1.0 + exp(-(double)gc));
                const double a = f * ulo, b = f * uhi, lo = fmin(a, b), hi = fmax(a, b);
                ok = got >= bf16_at(lo - 1e-6 * fabs(lo)) && got <= bf16_at(hi + 1e-6 * fabs(hi));
            }
            ok &= on_bf16_grid(got);
            if (!ok && bad++ < 3) printf("  act[%d, %lld] = %g: g %.9g u %.9g\n", j, (long long)i, (double)got, g, u);
            *flips += got != nn_ref_swiglu_capped(bf16_at(g), bf16_at(u));
        }
    }
    free(gu);
    free(ga);
    return bad;
}

/* out[r] must be bf16 of a value within the f32 error of sum_j w_j d_j, each d_j among the bf16
 * roundings of values within GQ_TOL * sum|w act| of the exact down dot. act and weights are the
 * GPU's (each stage is checked on its own inputs). */
static int64_t check_out(const layer_t *L, const nn_route *rt, const float *act, const float *out, int64_t *flips) {
    const int64_t D = L->D, I = L->I;
    float *d = malloc((size_t)(L->k * D) * 4), *da = malloc((size_t)(L->k * D) * 4), *nom = malloc((size_t)D * 4);
    nn_ref_qmat m[NN_MOE_MAX_K];
    for (int j = 0; j < L->k; j++) {
        m[j] = expert_mat(L, rt->ids[j], 1);
        nn_ref_gemv_q(&m[j], act + j * I, 0, 0, d + j * D, da + j * D);
    }
    nn_ref_moe_w2_acc(m, rt->w, act, L->k, nom);
    int64_t bad = 0;
    *flips = 0;
    for (int64_t r = 0; r < D; r++) {
        double lo = 0, hi = 0, mag = 0;
        for (int j = 0; j < L->k; j++) {
            const double v = d[j * D + r], e = GQ_TOL * da[j * D + r];
            lo += (double)rt->w[j] * bf16_at(v - e);
            hi += (double)rt->w[j] * bf16_at(v + e);
            mag += fabs((double)rt->w[j] * v);
        }
        const double eps = 1e-6 * mag + 1e-30;
        const float got = out[r];
        const int ok = on_bf16_grid(got) && got >= bf16_at(lo - eps) && got <= bf16_at(hi + eps);
        if (!ok && bad++ < 3) printf("  out[%lld] = %g: admissible [%g, %g]\n", (long long)r, (double)got, lo, hi);
        *flips += got != nom[r];
    }
    free(d);
    free(da);
    free(nom);
    return bad;
}

static void report(const char *nm, int64_t bad, int64_t flips, int64_t n) {
    printf("%-60s %s  bad=%lld flips_vs_nominal=%lld/%lld\n", nm, bad ? "FAIL" : "ok  ", (long long)bad,
           (long long)flips, (long long)n);
    if (bad) gt_fails++;
}

/* w13 then w2 in one command buffer reading the route on the GPU; with_router puts the router
 * kernel in front so the ids never visit the CPU */
static void case_moe(int fmt, const char *what, int64_t D, int64_t I, int E, int k, int with_router, int mut) {
    layer_t L = layer_new(fmt, D, I, E, k);
    float *y = gt_fill_act(D, 1.0f);
    id<MTLBuffer> yb = gt_buf(y, (size_t)D * 4);
    id<MTLBuffer> act = gt_buf(NULL, (size_t)(k * I + PAD) * 4), out = gt_buf(NULL, (size_t)(D + PAD) * 4);
    for (int64_t i = 0; i < k * I + PAD; i++) ((float *)act.contents)[i] = SENTINEL;
    for (int64_t i = 0; i < D + PAD; i++) ((float *)out.contents)[i] = SENTINEL;
    nn_route r0 = route_rand(E, k);
    id<MTLBuffer> rb = gt_buf(with_router ? NULL : &r0, sizeof(nn_route));

    gt_dispatch_t d = gt_begin(moe_pipe("moe_w13_act", fmt, mut == MUT_W13));
    if (with_router) {
        uint16_t *rw = malloc((size_t)(E * D) * 2);
        float *bias = malloc((size_t)E * 4);
        gt_fill_bf16(rw, E * D, 0.05f);
        for (int e = 0; e < E; e++) bias[e] = 0.1f * gt_frand();
        const nn_router_args ra = {E, (int32_t)D, k, 8.0f};
        nn_fc_t fc[1] = {{NN_FC_Q_MUTATE, 1, 0}};
        [d.enc setComputePipelineState:gt_pipeline("router", fc, 1)];
        [d.enc setBuffer:gt_buf(rw, (size_t)(E * D) * 2) offset:0 atIndex:NN_ROUTER_BUF_W];
        [d.enc setBuffer:gt_buf(bias, (size_t)E * 4) offset:0 atIndex:NN_ROUTER_BUF_BIAS];
        [d.enc setBuffer:yb offset:0 atIndex:NN_ROUTER_BUF_Y];
        [d.enc setBuffer:rb offset:0 atIndex:NN_ROUTER_BUF_ROUTE];
        [d.enc setBytes:&ra length:sizeof ra atIndex:NN_ROUTER_BUF_ARGS];
        [d.enc
             dispatchThreadgroups:MTLSizeMake((NSUInteger)(E + NN_ROUTER_ROWS_PER_TG - 1) / NN_ROUTER_ROWS_PER_TG, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(NN_ROUTER_TG, 1, 1)];
        int32_t ids[NN_MOE_MAX_K];
        float w[NN_MOE_MAX_K];
        nn_ref_router(rw, bias, y, E, D, k, 8.0f, NULL, ids, w);
        memcpy(r0.ids, ids, sizeof ids);
        free(rw);
        free(bias);
    }
    encode_moe(d.enc, &L, rb, 0, yb, act, out, moe_pipe("moe_w13_act", fmt, mut == MUT_W13),
               moe_pipe("moe_w2_acc", fmt, mut == MUT_W2));
    gt_run_encoded(d);

    const nn_route *rt = rb.contents;
    const float *a = act.contents, *o = out.contents;
    char nm[160];
    const char *fn = fmt == NN_QFMT_NVFP4 ? "nvfp4" : "mxfp8";
    if (with_router) {
        int same = 1;
        for (int j = 0; j < k; j++) same &= rt->ids[j] == r0.ids[j];
        snprintf(nm, sizeof nm, "moe %s %s: router ids on the GPU = ref", fn, what);
        gt_expect(nm, same);
    }
    int64_t flips, bad = check_act(&L, rt, y, a, &flips);
    snprintf(nm, sizeof nm, "moe_w13_act %s %s D=%lld I=%lld k=%d", fn, what, (long long)D, (long long)I, k);
    report(nm, bad, flips, k * I);
    bad = check_out(&L, rt, a, o, &flips);
    snprintf(nm, sizeof nm, "moe_w2_acc %s %s D=%lld I=%lld k=%d", fn, what, (long long)D, (long long)I, k);
    report(nm, bad, flips, D);
    int clean = 1;
    for (int64_t i = k * I; i < k * I + PAD; i++) clean &= a[i] == SENTINEL;
    for (int64_t i = D; i < D + PAD; i++) clean &= o[i] == SENTINEL;
    snprintf(nm, sizeof nm, "moe %s %s writes only act[0..kI), out[0..D)", fn, what);
    gt_expect(nm, clean);
    free(y);
}

/* The NN_FC_MOE_SCONV epilogue must equal moe_w2_acc followed by sconv_res (mlp side: base r, bf16
 * out), output and conv state bit for bit, over a few tokens. */
static void case_sconv(int fmt, const char *what, int64_t D, int64_t I, int E, int k) {
    layer_t L = layer_new(fmt, D, I, E, k);
    float *y = gt_fill_act(D, 1.0f);
    uint16_t *cw = malloc((size_t)D * 8);
    gt_fill_bf16(cw, D * 4, 0.7f);
    id<MTLBuffer> yb = gt_buf(y, (size_t)D * 4), act = gt_buf(NULL, (size_t)(k * I) * 4),
                  m = gt_buf(NULL, (size_t)D * 4);
    id<MTLBuffer> cwb = gt_buf(cw, (size_t)D * 8), s1 = gt_buf(NULL, (size_t)D * 12), s2 = gt_buf(NULL, (size_t)D * 12);
    id<MTLBuffer> two = gt_buf(NULL, (size_t)D * 4), one = gt_buf(NULL, (size_t)D * 4);
    nn_fc_t fc[3] = {{NN_FC_QFMT, 0, fmt}, {NN_FC_Q_MUTATE, 1, 0}, {NN_FC_MOE_SCONV, 1, 1}};
    const nn_sconv_args sa = {(int32_t)D, 1, 1};
    int same = 1;
    for (int st = 0; st < 3; st++) {
        nn_route r = route_rand(E, k);
        id<MTLBuffer> rb = gt_buf(&r, sizeof r);
        float *b1 = two.contents, *b2 = one.contents;
        for (int64_t c = 0; c < D; c++) b1[c] = b2[c] = gt_frand() * 5.0f;
        gt_dispatch_t d = gt_begin(moe_pipe("moe_w13_act", fmt, 0));
        encode_moe(d.enc, &L, rb, 0, yb, act, m, moe_pipe("moe_w13_act", fmt, 0), moe_pipe("moe_w2_acc", fmt, 0));
        [d.enc setComputePipelineState:gt_pipeline("sconv_res", NULL, 0)];
        [d.enc setBuffer:m offset:0 atIndex:NN_SCONV_BUF_X];
        [d.enc setBuffer:cwb offset:0 atIndex:NN_SCONV_BUF_W];
        [d.enc setBuffer:s1 offset:0 atIndex:NN_SCONV_BUF_STATE];
        [d.enc setBuffer:two offset:0 atIndex:NN_SCONV_BUF_BASE];
        [d.enc setBuffer:two offset:0 atIndex:NN_SCONV_BUF_OUT];
        [d.enc setBytes:&sa length:sizeof sa atIndex:NN_SCONV_BUF_ARGS];
        [d.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(D + NN_SCONV_TG - 1) / NN_SCONV_TG, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(NN_SCONV_TG, 1, 1)];
        [d.enc setComputePipelineState:gt_pipeline("moe_w2_acc", fc, 3)];
        [d.enc setBuffer:L.blk offset:0 atIndex:NN_MOE_BUF_W];
        [d.enc setBuffer:L.f2 offset:0 atIndex:NN_MOE_BUF_FACTOR];
        [d.enc setBuffer:rb offset:0 atIndex:NN_MOE_BUF_ROUTE];
        [d.enc setBuffer:act offset:0 atIndex:NN_MOE_BUF_X];
        [d.enc setBuffer:one offset:0 atIndex:NN_MOE_BUF_OUT];
        [d.enc setBytes:&L.args length:sizeof L.args atIndex:NN_MOE_BUF_ARGS];
        [d.enc setBuffer:cwb offset:0 atIndex:NN_MOE_BUF_CW];
        [d.enc setBuffer:s2 offset:0 atIndex:NN_MOE_BUF_CSTATE];
        [d.enc setBuffer:one offset:0 atIndex:NN_MOE_BUF_CBASE];
        gt_run(d, (NSUInteger)D / NN_MOE_W2_ROWS_PER_TG, 1, NN_MOE_TG);
        same &= memcmp(one.contents, two.contents, (size_t)D * 4) == 0;
        same &= memcmp(s1.contents, s2.contents, (size_t)D * 12) == 0;
    }
    char nm[160];
    snprintf(nm, sizeof nm, "moe_w2_acc %s sconv epilogue %s = moe_w2_acc + sconv_res",
             fmt == NN_QFMT_NVFP4 ? "nvfp4" : "mxfp8", what);
    gt_expect(nm, same);
    free(y);
    free(cw);
}

/* The NVFP4 decoder, exhaustively, through moe_w2_acc: row r holds code r % 16 under scale byte
 * r / 16 % 256 in column 0 (first 4096 rows) or 16 (the second scale of the chunk), zero codes
 * under scale 1.0 elsewhere; act = e_0 + e_16, f = 1 and one slot of weight 1, so out[r] is exactly
 * the decoded weight */
static void case_decode(void) {
    const int64_t N = 256 * 16, D = 2 * N, I = 32;
    layer_t L = layer_new(NN_QFMT_NVFP4, D, I, 1, 1);
    uint8_t *w = (uint8_t *)L.blk.contents + L.args.w2_off, *sc = (uint8_t *)L.blk.contents + L.args.w2_scale_off;
    memset(w, 0, (size_t)gq_code_bytes(NN_QFMT_NVFP4, D, I));
    for (int64_t r = 0; r < D; r++) {
        const int hi = r >= N;
        w[r * I / 2 + 8 * hi] = (uint8_t)(r % 16);
        sc[r * 2 + hi] = (uint8_t)(r / 16 % 256);
        sc[r * 2 + !hi] = 0x38;
    }
    ((float *)L.f2.contents)[0] = 1.0f;
    float a[32] = {0};
    a[0] = a[16] = 1.0f;
    nn_route rt;
    memset(&rt, 0, sizeof rt);
    rt.w[0] = 1.0f;
    id<MTLBuffer> out = gt_buf(NULL, (size_t)D * 4);
    gt_dispatch_t d = gt_begin(moe_pipe("moe_w2_acc", NN_QFMT_NVFP4, 0));
    [d.enc setBuffer:L.blk offset:0 atIndex:NN_MOE_BUF_W];
    [d.enc setBuffer:L.f2 offset:0 atIndex:NN_MOE_BUF_FACTOR];
    [d.enc setBuffer:gt_buf(&rt, sizeof rt) offset:0 atIndex:NN_MOE_BUF_ROUTE];
    [d.enc setBuffer:gt_buf(a, sizeof a) offset:0 atIndex:NN_MOE_BUF_X];
    [d.enc setBuffer:out offset:0 atIndex:NN_MOE_BUF_OUT];
    [d.enc setBytes:&L.args length:sizeof L.args atIndex:NN_MOE_BUF_ARGS];
    gt_run(d, (NSUInteger)D / NN_MOE_W2_ROWS_PER_TG, 1, NN_MOE_TG);
    const float *o = out.contents;
    int64_t bad = 0;
    for (int64_t r = 0; r < D; r++) {
        const float want = nn_ref_e2m1((uint8_t)(r % 16)) * nn_ref_e4m3((uint8_t)(r / 16 % 256));
        const int ok = o[r] == want || (o[r] != o[r] && want != want);
        if (!ok && bad++ < 4)
            printf("  scale 0x%02llx (byte %d) code %lld: got %g want %g\n", r / 16 % 256, (int)(r >= N), r % 16,
                   (double)o[r], (double)want);
    }
    gt_expect("decode moe nvfp4: 16 codes x 256 e4m3 scales exact, NaN scales NaN", bad == 0);
}

static int suite(int mut) {
    gt_fails = 0;
    for (int fmt = NN_QFMT_NVFP4; fmt <= NN_QFMT_MXFP8; fmt++) {
        case_moe(fmt, "real", 2304, 1152, 128, 8, 0, mut);
        case_moe(fmt, "real routed", 2304, 1152, 128, 8, 1, mut);
        case_moe(fmt, "tiny", 256, 64, 16, 4, 0, mut);
        case_moe(fmt, "tiny routed", 256, 64, 16, 4, 1, mut);
        case_moe(fmt, "uneven chunks", 288, 96, 20, 5, 0, mut);
        if (mut == MUT_NONE) {
            if (fmt == NN_QFMT_NVFP4) case_decode();
            case_sconv(fmt, "real", 2304, 1152, 128, 8);
            case_sconv(fmt, "tiny", 256, 64, 16, 4);
        }
    }
    return gt_fails;
}

/* One decode step's MoE: 48 visits, each on a different route of distinct experts, so the 573 MB
 * (NVFP4) or 1.05 GB (MXFP8) layer misses the system-level cache. Best of 9 command buffers. */
static void bench_moe(int fmt) {
    enum { VISITS = 48 };
    const int64_t D = 2304, I = 1152;
    layer_t L = layer_new(fmt, D, I, 128, 8);
    nn_route routes[VISITS];
    for (int v = 0; v < VISITS; v++) routes[v] = route_rand(128, 8);
    id<MTLBuffer> rb = gt_buf(routes, sizeof routes);
    float *y = gt_fill_act(D, 1.0f);
    id<MTLBuffer> yb = gt_buf(y, (size_t)D * 4), act = gt_buf(NULL, (size_t)(8 * I) * 4),
                  out = gt_buf(NULL, (size_t)D * 4);
    id<MTLComputePipelineState> p13 = moe_pipe("moe_w13_act", fmt, 0), p2 = moe_pipe("moe_w2_acc", fmt, 0);
    const double b13 = (double)(gq_code_bytes(fmt, 2 * I, D) + gq_scale_bytes(fmt, 2 * I, D)) * 8;
    const double b2 = (double)(gq_code_bytes(fmt, D, I) + gq_scale_bytes(fmt, D, I)) * 8;
    const char *names[3] = {"w13+w2", "w13", "w2"};
    for (int which = 0; which < 3; which++) {
        double best = INFINITY;
        for (int it = -1; it < 9; it++) {
            gt_dispatch_t d = gt_begin(p13);
            for (int v = 0; v < VISITS; v++) {
                if (which == 2) {
                    /* w2 alone: keep the encode_moe bindings, skip the w13 dispatch */
                    [d.enc setComputePipelineState:p2];
                    [d.enc setBuffer:L.blk offset:0 atIndex:NN_MOE_BUF_W];
                    [d.enc setBuffer:L.f2 offset:0 atIndex:NN_MOE_BUF_FACTOR];
                    [d.enc setBuffer:rb offset:(NSUInteger)v * sizeof(nn_route) atIndex:NN_MOE_BUF_ROUTE];
                    [d.enc setBuffer:act offset:0 atIndex:NN_MOE_BUF_X];
                    [d.enc setBuffer:out offset:0 atIndex:NN_MOE_BUF_OUT];
                    [d.enc setBytes:&L.args length:sizeof L.args atIndex:NN_MOE_BUF_ARGS];
                    [d.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)D / NN_MOE_W2_ROWS_PER_TG, 1, 1)
                          threadsPerThreadgroup:MTLSizeMake(NN_MOE_TG, 1, 1)];
                } else {
                    encode_moe(d.enc, &L, rb, (NSUInteger)v * sizeof(nn_route), yb, act, out, p13,
                               which == 0 ? p2 : nil);
                }
            }
            gt_run_encoded(d);
            if (it >= 0) best = fmin(best, (d.cb.GPUEndTime - d.cb.GPUStartTime) / VISITS);
        }
        const double bytes = which == 0 ? b13 + b2 : which == 1 ? b13 : b2;
        printf("bench moe %s %-6s k=8  %6.2f MB/visit  %7.1f us  %6.1f GB/s\n",
               fmt == NN_QFMT_NVFP4 ? "nvfp4" : "mxfp8", names[which], bytes / 1e6, best * 1e6, bytes / best / 1e9);
    }
    free(y);
}

/* --mutate plants each kernel's bug in turn; the binary fails only if both are caught */
int main(int argc, char **argv) {
    gt_init(argc, argv);
    if (gt_bench) {
        bench_moe(NN_QFMT_NVFP4);
        bench_moe(NN_QFMT_MXFP8);
        return 0;
    }
    if (!gt_mutate) {
        suite(MUT_NONE);
        return gt_finish("t_moe");
    }
    const int w13 = suite(MUT_W13), w2 = suite(MUT_W2);
    printf("t_moe --mutate: moe_w13_act %s, moe_w2_acc %s\n", w13 ? "killed" : "SURVIVED", w2 ? "killed" : "SURVIVED");
    return w13 && w2 ? 1 : 0;
}
