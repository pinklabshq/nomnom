#include "gpu/quant_test.h"
#include "ref/ref_prefill.h"

/* f32 accumulation error allowance relative to sum |w x| (t_gemm's GM_TOL) */
#define GM_TOL 1e-6

/* one layer: E expert blocks of w13 codes | w13 scales | w2 codes | w2 scales, as t_moe */
typedef struct {
    int fmt, E, k;
    int64_t D, I;
    nn_moe_t_args args;
    id<MTLBuffer> blk, f13, f2, rw, bias;
} layer_t;

static uint32_t align16(int64_t n) { return (uint32_t)((n + 15) & ~15); }

static layer_t layer_new(int fmt, int64_t D, int64_t I, int E, int k) {
    layer_t L = {fmt, E, k, D, I, {0}, nil, nil, nil, nil, nil};
    nn_moe_t_args *a = &L.args;
    a->D = (int32_t)D;
    a->I = (int32_t)I;
    a->k = k;
    a->w13_scale_off = (uint32_t)gq_code_bytes(fmt, 2 * I, D);
    a->w2_off = align16(a->w13_scale_off + gq_scale_bytes(fmt, 2 * I, D));
    a->w2_scale_off = a->w2_off + (uint32_t)gq_code_bytes(fmt, D, I);
    a->expert_stride = align16(a->w2_scale_off + gq_scale_bytes(fmt, D, I));
    L.blk = gt_buf(NULL, (size_t)E * a->expert_stride);
    for (int e = 0; e < E; e++) {
        uint8_t *b = (uint8_t *)L.blk.contents + (size_t)e * a->expert_stride;
        gq_fill_codes(fmt, b, gq_code_bytes(fmt, 2 * I, D));
        gq_fill_scales(fmt, b + a->w13_scale_off, gq_scale_bytes(fmt, 2 * I, D));
        gq_fill_codes(fmt, b + a->w2_off, gq_code_bytes(fmt, D, I));
        gq_fill_scales(fmt, b + a->w2_scale_off, gq_scale_bytes(fmt, D, I));
    }
    float f13[NN_ROUTER_MAX_E], f2[NN_ROUTER_MAX_E], bias[NN_ROUTER_MAX_E];
    for (int e = 0; e < E; e++) {
        f13[e] = (3.0f + gt_frand()) / 2688.0f;
        f2[e] = (3.0f + gt_frand()) / 2700.5f;
        bias[e] = 0.1f * gt_frand();
    }
    L.f13 = gt_buf(f13, (size_t)E * 4);
    L.f2 = gt_buf(f2, (size_t)E * 4);
    L.bias = gt_buf(bias, (size_t)E * 4);
    L.rw = gt_buf(NULL, (size_t)(E * D) * 2);
    gt_fill_bf16(L.rw.contents, E * D, 0.05f);
    return L;
}

static nn_ref_qmat expert_mat(const layer_t *L, int e, int w2) {
    const uint8_t *b = (const uint8_t *)L->blk.contents + (size_t)e * L->args.expert_stride;
    const float *f = (w2 ? L->f2 : L->f13).contents;
    if (w2) return (nn_ref_qmat){L->fmt, L->D, L->I, b + L->args.w2_off, b + L->args.w2_scale_off, f[e]};
    return (nn_ref_qmat){L->fmt, 2 * L->I, L->D, b, b + L->args.w13_scale_off, f[e]};
}

static id<MTLComputePipelineState> mt_pipe(const char *fn, int fmt, int mut) {
    nn_fc_t fc[2] = {{NN_FC_PF_QFMT, 0, fmt}, {NN_FC_PF_MUTATE, 0, mut}};
    return gt_pipeline(fn, fc, 2);
}

typedef struct {
    int64_t T;
    id<MTLBuffer> y, z, ids, w, hdr, off, list, tiles, act, dout, out;
} run_t;

/* The whole MoE of T tokens in one command buffer: router logits (gemm_bf16), route_T, moe_group,
 * moe_w13_T and moe_w2_T on the indirect grids (or the bounding grids), moe_sum_T. */
static void encode_moe(id<MTLComputeCommandEncoder> enc, const layer_t *L, run_t *R, int indirect, int mut, int first,
                       int last) {
    const int64_t T = R->T, D = L->D, I = L->I;
    const int E = L->E, k = L->k;
    nn_fc_t gf[1] = {{NN_FC_PF_MUTATE, 0, mut}};
    if (first <= 1) {
        const nn_gemm_args ga = {(int32_t)T, E, (int32_t)D, 0, (int32_t)D, E, 0, 0, 0, 0, 0, 0, {1}};
        [enc setComputePipelineState:gt_pipeline("gemm_bf16", gf, 1)];
        [enc setBuffer:L->rw offset:0 atIndex:NN_GEMM_BUF_W];
        [enc setBuffer:L->rw offset:0 atIndex:NN_GEMM_BUF_S];
        [enc setBuffer:R->y offset:0 atIndex:NN_GEMM_BUF_X];
        [enc setBuffer:R->z offset:0 atIndex:NN_GEMM_BUF_Y];
        [enc setBytes:&ga length:sizeof ga atIndex:NN_GEMM_BUF_ARGS];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(T + NN_GEMM_BM - 1) / NN_GEMM_BM,
                                              (NSUInteger)(E + NN_GEMM_BN - 1) / NN_GEMM_BN, 1)
            threadsPerThreadgroup:MTLSizeMake(NN_GEMM_TG, 1, 1)];
    }
    if (last < 2) return;

    const nn_route_t_args ra = {(int32_t)T, E, k, E, 8.0f};
    if (first <= 2) {
        [enc setComputePipelineState:mt_pipe("route_T", L->fmt, mut)];
        [enc setBuffer:R->z offset:0 atIndex:NN_ROUTET_BUF_Z];
        [enc setBuffer:L->bias offset:0 atIndex:NN_ROUTET_BUF_BIAS];
        [enc setBuffer:R->ids offset:0 atIndex:NN_ROUTET_BUF_IDS];
        [enc setBuffer:R->w offset:0 atIndex:NN_ROUTET_BUF_W];
        [enc setBytes:&ra length:sizeof ra atIndex:NN_ROUTET_BUF_ARGS];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(NN_ROUTER_TG, 1, 1)];
    }
    if (last < 3) return;

    const int32_t ncol13 = (int32_t)((2 * I + NN_MOET_BN - 1) / NN_MOET_BN),
                  ncol2 = (int32_t)((D + NN_MOET_BN - 1) / NN_MOET_BN);
    const nn_moe_group_args gra = {(int32_t)T, k, E, ncol13, ncol2};
    if (first <= 3) {
        [enc setComputePipelineState:mt_pipe("moe_group", L->fmt, mut)];
        [enc setBuffer:R->ids offset:0 atIndex:NN_MGRP_BUF_IDS];
        [enc setBuffer:R->hdr offset:0 atIndex:NN_MGRP_BUF_HDR];
        [enc setBuffer:R->off offset:0 atIndex:NN_MGRP_BUF_OFF];
        [enc setBuffer:R->list offset:0 atIndex:NN_MGRP_BUF_LIST];
        [enc setBuffer:R->tiles offset:0 atIndex:NN_MGRP_BUF_TILES];
        [enc setBytes:&gra length:sizeof gra atIndex:NN_MGRP_BUF_ARGS];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(NN_MGRP_TG, 1, 1)];
    }

    nn_moe_t_args ma = L->args;
    ma.T = (int32_t)T;
    ma.ldx = (int32_t)D;
    ma.ldo = (int32_t)D;
    const NSUInteger maxt = (NSUInteger)nn_moe_max_tiles((int32_t)T, k, E);
    for (int s = 0; s < 2; s++) {
        if (s + 4 < first || s + 4 > last) continue;
        [enc setComputePipelineState:mt_pipe(s ? "moe_w2_T" : "moe_w13_T", L->fmt, mut)];
        [enc setBuffer:L->blk offset:0 atIndex:NN_MOET_BUF_W];
        [enc setBuffer:s ? L->f2 : L->f13 offset:0 atIndex:NN_MOET_BUF_FACTOR];
        [enc setBuffer:R->list offset:0 atIndex:NN_MOET_BUF_LIST];
        [enc setBuffer:R->tiles offset:0 atIndex:NN_MOET_BUF_TILES];
        [enc setBuffer:R->hdr offset:0 atIndex:NN_MOET_BUF_HDR];
        [enc setBuffer:s ? R->act : R->y offset:0 atIndex:NN_MOET_BUF_X];
        [enc setBuffer:s ? R->dout : R->act offset:0 atIndex:NN_MOET_BUF_OUT];
        [enc setBytes:&ma length:sizeof ma atIndex:NN_MOET_BUF_ARGS];
        if (indirect)
            [enc dispatchThreadgroupsWithIndirectBuffer:R->hdr
                                   indirectBufferOffset:s ? offsetof(nn_moe_group_hdr, grid2)
                                                          : offsetof(nn_moe_group_hdr, grid13)
                                  threadsPerThreadgroup:MTLSizeMake(NN_MOET_TG, 1, 1)];
        else
            [enc dispatchThreadgroups:MTLSizeMake(maxt, (NSUInteger)(s ? ncol2 : ncol13), 1)
                threadsPerThreadgroup:MTLSizeMake(NN_MOET_TG, 1, 1)];
    }
    if (last < 6) return;
    [enc setComputePipelineState:mt_pipe("moe_sum_T", L->fmt, mut)];
    [enc setBuffer:R->dout offset:0 atIndex:NN_MOET_BUF_X];
    [enc setBuffer:R->w offset:0 atIndex:NN_MOET_BUF_RW];
    [enc setBuffer:R->out offset:0 atIndex:NN_MOET_BUF_OUT];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(D / 4 + NN_MOE_SUM_TG - 1) / NN_MOE_SUM_TG, (NSUInteger)T, 1)
        threadsPerThreadgroup:MTLSizeMake(NN_MOE_SUM_TG, 1, 1)];
}

static run_t run_new(const layer_t *L, int64_t T) {
    const int64_t D = L->D, I = L->I, k = L->k;
    run_t R = {.T = T};
    float *y = gt_fill_act(T * D, 1.0f);
    R.y = gt_buf(y, (size_t)(T * D) * 4);
    free(y);
    R.z = gt_buf(NULL, (size_t)(T * L->E) * 4);
    R.ids = gt_buf(NULL, (size_t)(T * k) * 4);
    R.w = gt_buf(NULL, (size_t)(T * k) * 4);
    R.hdr = gt_buf(NULL, sizeof(nn_moe_group_hdr));
    R.off = gt_buf(NULL, (size_t)(L->E + 1) * 4);
    R.list = gt_buf(NULL, (size_t)(T * k) * 4);
    R.tiles = gt_buf(NULL, (size_t)nn_moe_max_tiles((int32_t)T, (int32_t)k, L->E) * 16);
    R.act = gt_buf(NULL, (size_t)(T * k * I) * 2);
    R.dout = gt_buf(NULL, (size_t)(T * k * D) * 2);
    R.out = gt_buf(NULL, (size_t)(T * D) * 4);
    return R;
}

static float bf(uint16_t b) { return nn_ref_bf16_to_f32(b); }
static float bf16_at(double v) { return nn_ref_bf16_round((float)v); }
static int on_bf16_grid(float v) { return nn_ref_bf16_round(v) == v; }

static float bf16_next(float x) {
    if (x == 0) return 0x1p-133f;
    uint32_t u;
    memcpy(&u, &x, 4);
    u = u >> 31 ? u - 0x10000 : u + 0x10000;
    memcpy(&x, &u, 4);
    return x == 0 ? 0.0f : x;
}

/* act as t_moe's check_act: bf16(p(g, u)) for some bf16 g, u admissible for the exact dots */
static int act_ok(float got, double g, double u, double dg, double du) {
    const double ulo = 25.0 * tanh(bf16_at(u - du) / 25.0), uhi = 25.0 * tanh(bf16_at(u + du) / 25.0);
    int ok = 0;
    for (float gc = bf16_at(g - dg); gc <= bf16_at(g + dg) && !ok; gc = bf16_next(gc)) {
        const double f = 4.0 * tanh(gc / 4.0) / (1.0 + exp(-(double)gc));
        const double a = f * ulo, b = f * uhi, lo = fmin(a, b), hi = fmax(a, b);
        ok = got >= bf16_at(lo - 1e-6 * fabs(lo)) && got <= bf16_at(hi + 1e-6 * fabs(hi));
    }
    return ok && on_bf16_grid(got);
}

static void report(const char *nm, int64_t bad, int64_t n) {
    printf("%-64s %s  bad=%lld/%lld\n", nm, bad ? "FAIL" : "ok  ", (long long)bad, (long long)n);
    if (bad) gt_fails++;
}

/* tokens whose entries are checked against the f64 reference */
static int checked_token(int64_t t, int64_t T, const layer_t *L) {
    if (T * L->k * L->D * L->I <= ((int64_t)1 << 27)) return 1;
    return t % 29 == 0 || t == T - 1;
}

static void case_moe(int fmt, const char *what, int64_t D, int64_t I, int E, int k, int64_t T, int indirect, int mut) {
    layer_t L = layer_new(fmt, D, I, E, k);
    run_t R = run_new(&L, T);
    gt_dispatch_t d = gt_begin(mt_pipe("route_T", fmt, mut));
    encode_moe(d.enc, &L, &R, indirect, mut, 1, 6);
    gt_run_encoded(d);

    const char *fn = fmt == NN_QFMT_NVFP4 ? "nvfp4" : "mxfp8";
    char nm[192];
    const float *y = R.y.contents, *z = R.z.contents, *rw = R.w.contents;
    const int32_t *ids = R.ids.contents;

    /* route_T on the GPU's logits; near ties may select either way */
    int64_t bad = 0, ties = 0;
    for (int64_t t = 0; t < T; t++) {
        int32_t wi[NN_MOE_MAX_K];
        float ww[NN_MOE_MAX_K];
        nn_ref_route_sel(z + t * E, L.bias.contents, E, k, 8.0f, wi, ww);
        if (nn_ref_route_gap(z + t * E, L.bias.contents, E, k) < 1e-5) {
            ties++;
            continue;
        }
        for (int j = 0; j < k; j++) bad += ids[t * k + j] != wi[j] || !(fabsf(rw[t * k + j] - ww[j]) <= 1e-6f * ww[j]);
    }
    snprintf(nm, sizeof nm, "route_T %s %s T=%lld E=%d k=%d (%lld near ties)", fn, what, (long long)T, E, k,
             (long long)ties);
    report(nm, bad, T * k);

    /* moe_group, exactly */
    int32_t *off = malloc((size_t)(E + 1) * 4), *list = malloc((size_t)(T * k) * 4);
    nn_ref_moe_group(ids, (int)T, k, E, off, list);
    const nn_moe_group_hdr *h = R.hdr.contents;
    const int32_t *goff = R.off.contents, *glist = R.list.contents, *gt = R.tiles.contents;
    int ok = memcmp(off, goff, (size_t)(E + 1) * 4) == 0 && memcmp(list, glist, (size_t)(T * k) * 4) == 0;
    int64_t nt = 0;
    for (int e = 0; e < E && ok; e++)
        for (int32_t p = off[e]; p < off[e + 1]; p += NN_MOET_BM, nt++) {
            const int32_t *tl = gt + 4 * nt;
            ok &= tl[0] == e && tl[1] == p && tl[2] == (off[e + 1] - p < NN_MOET_BM ? off[e + 1] - p : NN_MOET_BM);
        }
    ok &= h->ntiles == (uint32_t)nt && h->grid13[0] == nt && h->grid2[0] == nt && h->grid13[2] == 1;
    ok &= nt <= nn_moe_max_tiles((int32_t)T, k, E);
    snprintf(nm, sizeof nm, "moe_group %s %s: lists, tiles, header", fn, what);
    gt_expect(nm, ok);

    /* act and dout of every checked entry against the exact dots of its own inputs */
    const uint16_t *act = R.act.contents, *dout = R.dout.contents;
    float *gu = malloc((size_t)(2 * I) * 4), *ga = malloc((size_t)(2 * I) * 4), *a32 = malloc((size_t)I * 4);
    float *dv = malloc((size_t)D * 4), *da = malloc((size_t)D * 4);
    int64_t bad13 = 0, bad2 = 0, n13 = 0, n2 = 0;
    for (int64_t p = 0; p < T * k; p++) {
        const int32_t entry = glist[p], t = entry / k;
        if (!checked_token(t, T, &L)) continue;
        int e = 0;
        while (goff[e + 1] <= p) e++;
        const nn_ref_qmat m13 = expert_mat(&L, e, 0), m2 = expert_mat(&L, e, 1);
        nn_ref_gemv_q(&m13, y + t * D, 0, 0, gu, ga);
        for (int64_t i = 0; i < I; i++, n13++) {
            const float got = bf(act[p * I + i]);
            if (!act_ok(got, gu[2 * i], gu[2 * i + 1], GM_TOL * ga[2 * i], GM_TOL * ga[2 * i + 1]) && bad13++ < 3)
                printf("  act[%lld, %lld] = %g\n", (long long)p, (long long)i, (double)got);
            a32[i] = got;
        }
        nn_ref_gemv_q(&m2, a32, 0, 0, dv, da);
        for (int64_t r = 0; r < D; r++, n2++) {
            const float got = bf(dout[(int64_t)entry * D + r]);
            const double tol = GM_TOL * da[r];
            if (!(on_bf16_grid(got) && got >= bf16_at(dv[r] - tol) && got <= bf16_at(dv[r] + tol)) && bad2++ < 3)
                printf("  dout[%d, %lld] = %g want %g\n", entry, (long long)r, (double)got, (double)dv[r]);
        }
    }
    snprintf(nm, sizeof nm, "moe_w13_T %s %s D=%lld I=%lld", fn, what, (long long)D, (long long)I);
    report(nm, bad13, n13);
    snprintf(nm, sizeof nm, "moe_w2_T %s %s", fn, what);
    report(nm, bad2, n2);

    /* moe_sum_T on the GPU's dout: bf16 of the f32 sum, within f32 error of the f64 one */
    const float *out = R.out.contents;
    bad = 0;
    for (int64_t t = 0; t < T; t++)
        for (int64_t c = 0; c < D; c++) {
            double s = 0, mag = 0;
            for (int j = 0; j < k; j++) {
                const double v = (double)rw[t * k + j] * bf(dout[(t * k + j) * D + c]);
                s += v;
                mag += fabs(v);
            }
            const float got = out[t * D + c];
            if (!(on_bf16_grid(got) && got >= bf16_at(s - 1e-6 * mag) && got <= bf16_at(s + 1e-6 * mag)) && bad++ < 3)
                printf("  out[%lld, %lld] = %g want %g\n", (long long)t, (long long)c, (double)got, s);
        }
    snprintf(nm, sizeof nm, "moe_sum_T %s %s", fn, what);
    report(nm, bad, T * D);

    /* prefill = decode: moe_w13_act + moe_w2_acc per token on the same routes */
    if (!mut && T <= 64) {
        nn_route *routes = calloc((size_t)T, sizeof(nn_route));
        for (int64_t t = 0; t < T; t++)
            for (int j = 0; j < k; j++) {
                routes[t].ids[j] = ids[t * k + j];
                routes[t].w[j] = rw[t * k + j];
            }
        id<MTLBuffer> rb = gt_buf(routes, (size_t)T * sizeof(nn_route)), ab = gt_buf(NULL, (size_t)(T * k * I) * 4);
        id<MTLBuffer> ob = gt_buf(NULL, (size_t)(T * D) * 4);
        nn_fc_t fc[1] = {{NN_FC_QFMT, 0, fmt}};
        const nn_moe_args ma = {(int32_t)D,           (int32_t)I,         k,
                                L.args.expert_stride, L.args.w13_off,     L.args.w13_scale_off,
                                L.args.w2_off,        L.args.w2_scale_off};
        gt_dispatch_t g = gt_begin(gt_pipeline("moe_w13_act", fc, 1));
        for (int64_t t = 0; t < T; t++) {
            [g.enc setComputePipelineState:gt_pipeline("moe_w13_act", fc, 1)];
            [g.enc setBuffer:L.blk offset:0 atIndex:NN_MOE_BUF_W];
            [g.enc setBuffer:L.f13 offset:0 atIndex:NN_MOE_BUF_FACTOR];
            [g.enc setBuffer:rb offset:(NSUInteger)t * sizeof(nn_route) atIndex:NN_MOE_BUF_ROUTE];
            [g.enc setBuffer:R.y offset:(NSUInteger)(t * D) * 4 atIndex:NN_MOE_BUF_X];
            [g.enc setBuffer:ab offset:(NSUInteger)(t * k * I) * 4 atIndex:NN_MOE_BUF_OUT];
            [g.enc setBytes:&ma length:sizeof ma atIndex:NN_MOE_BUF_ARGS];
            [g.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(2 * I + NN_MOE_W13_ROWS_PER_TG - 1) /
                                                        NN_MOE_W13_ROWS_PER_TG,
                                                    (NSUInteger)k, 1)
                  threadsPerThreadgroup:MTLSizeMake(NN_MOE_TG, 1, 1)];
            [g.enc setComputePipelineState:gt_pipeline("moe_w2_acc", fc, 1)];
            [g.enc setBuffer:L.f2 offset:0 atIndex:NN_MOE_BUF_FACTOR];
            [g.enc setBuffer:ab offset:(NSUInteger)(t * k * I) * 4 atIndex:NN_MOE_BUF_X];
            [g.enc setBuffer:ob offset:(NSUInteger)(t * D) * 4 atIndex:NN_MOE_BUF_OUT];
            [g.enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(D + NN_MOE_W2_ROWS_PER_TG - 1) / NN_MOE_W2_ROWS_PER_TG,
                                                    1, 1)
                  threadsPerThreadgroup:MTLSizeMake(NN_MOE_TG, 1, 1)];
        }
        gt_run_encoded(g);
        /* Each side is held to the exact reference above; this only catches gross disagreement (wrong
         * experts, weights or order). A gate or up rounding flip moves act by up to a few bf16 steps,
         * and an act or dout flip moves a term of the weighted sum by one bf16 step of a summand that
         * may be several times the output. */
        const float *dact = ab.contents, *dec = ob.contents;
        int64_t adiff = 0, differ = 0;
        for (int64_t t = 0; t < T; t++)
            for (int j = 0; j < k; j++) {
                int64_t p = 0;
                while (glist[p] != t * k + j) p++;
                for (int64_t i = 0; i < I; i++) {
                    const float q = bf(act[p * I + i]), dq = dact[(t * k + j) * I + i];
                    adiff += q != dq;
                }
            }
        double worst = 0;
        for (int64_t t = 0; t < T; t++) {
            double ms = 0;
            for (int64_t c = 0; c < D; c++) ms += (double)dec[t * D + c] * dec[t * D + c];
            const double rms = sqrt(ms / (double)D) + 1e-30;
            for (int64_t c = 0; c < D; c++) {
                differ += dec[t * D + c] != out[t * D + c];
                worst = fmax(worst, fabs((double)dec[t * D + c] - out[t * D + c]) / rms);
            }
        }
        snprintf(nm, sizeof nm, "moe %s %s T=%lld = decode: act differ %lld/%lld, out differ %lld/%lld, worst %.1e rms",
                 fn, what, (long long)T, (long long)adiff, (long long)(T * k * I), (long long)differ,
                 (long long)(T * D), worst);
        gt_expect(nm, adiff * 50 <= T * k * I && differ * 20 <= T * D && worst < 0.05);
        free(routes);
    }
    free(off);
    free(list);
    free(gu);
    free(ga);
    free(a32);
    free(dv);
    free(da);
}

/* each case in its own pool: the autoreleased command buffers otherwise keep its ~1 GB layer alive */
static void case_pooled(int fmt, const char *what, int64_t D, int64_t I, int E, int k, int64_t T, int indirect,
                        int mut) {
    @autoreleasepool {
        case_moe(fmt, what, D, I, E, k, T, indirect, mut);
    }
}

static int suite(int mut) {
    gt_fails = 0;
    const int64_t tt[] = {1, 7, 64, 512};
    for (int fmt = NN_QFMT_NVFP4; fmt <= NN_QFMT_MXFP8; fmt++) {
        for (int i = 0; i < 4; i++) case_pooled(fmt, "real", 2304, 1152, 128, 8, tt[i], 1, mut);
        for (int i = 0; i < 4; i++) case_pooled(fmt, "tiny", 256, 64, 16, 4, tt[i], 1, mut);
        case_pooled(fmt, "tiny bounding grid", 256, 64, 16, 4, 100, 0, mut);
        case_pooled(fmt, "uneven", 288, 96, 20, 5, 50, 1, mut);
    }
    return gt_fails;
}

/* one visit's MoE at real dims, best of 5 command buffers; the expert FLOPs are 2 T k (2I D + D I) */
/* one visit's MoE at real dims. Each stage runs BENCH_REPS times per command buffer on the inputs a
 * full run left behind; best of 5 command buffers. The expert FLOPs are 2 T k (2I D + D I). */
#define BENCH_REPS 10
static void bench_moe(int fmt, int64_t T) {
    layer_t L = layer_new(fmt, 2304, 1152, 128, 8);
    run_t R = run_new(&L, T);
    gt_dispatch_t d0 = gt_begin(mt_pipe("route_T", fmt, 0));
    encode_moe(d0.enc, &L, &R, 1, 0, 1, 6);
    gt_run_encoded(d0);
    double best[7];
    for (int st = 1; st <= 6; st++) {
        best[st] = INFINITY;
        for (int it = -2; it < 5; it++) {
            gt_dispatch_t d = gt_begin(mt_pipe("route_T", fmt, 0));
            for (int r = 0; r < BENCH_REPS; r++) encode_moe(d.enc, &L, &R, 1, 0, st, st);
            gt_run_encoded(d);
            if (it >= 0) best[st] = fmin(best[st], (d.cb.GPUEndTime - d.cb.GPUStartTime) / BENCH_REPS);
        }
    }
    double all = 0;
    for (int st = 1; st <= 6; st++) all += best[st];
    const double flop = 2.0 * (double)T * 8 * (2.0 * 1152 * 2304 + 2304.0 * 1152);
    const nn_moe_group_hdr *h = R.hdr.contents;
    printf(
        "bench moe prefill %s T=%4lld  %8.1f us/visit  experts %5.2f TFLOP/s  %3u tiles  %6.1f us/token  (z %.0f route "
        "%.0f group %.0f w13 %.0f w2 %.0f sum %.0f us)\n",
        fmt == NN_QFMT_NVFP4 ? "nvfp4" : "mxfp8", (long long)T, all * 1e6, flop / (best[4] + best[5]) / 1e12, h->ntiles,
        all * 1e6 / (double)T, best[1] * 1e6, best[2] * 1e6, best[3] * 1e6, best[4] * 1e6, best[5] * 1e6,
        best[6] * 1e6);
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    if (gt_bench) {
        for (int fmt = NN_QFMT_NVFP4; fmt <= NN_QFMT_MXFP8; fmt++) {
            bench_moe(fmt, 512);
            bench_moe(fmt, 64);
            bench_moe(fmt, 7);
        }
        return 0;
    }
    if (!gt_mutate) {
        suite(NN_PFM_NONE);
        return gt_finish("t_moe_prefill");
    }
    const int m[5] = {NN_PFM_ROUTE, NN_PFM_GROUP, NN_PFM_W13, NN_PFM_W2, NN_PFM_MOE_SUM};
    const char *names[5] = {"route_T", "moe_group", "moe_w13_T", "moe_w2_T", "moe_sum_T"};
    int all = 1;
    for (int i = 0; i < 5; i++) {
        const int f = suite(m[i]);
        printf("t_moe_prefill --mutate: %s %s\n", names[i], f ? "killed" : "SURVIVED");
        all &= f != 0;
    }
    return all ? 1 : 0;
}
