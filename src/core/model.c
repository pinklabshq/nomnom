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
#include <time.h>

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
static double  pf_embed, pf_attn_scores, pf_attn_mix, pf_moe, pf_final;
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

static int matmul_cpu(float *y, const float *x, const uint16_t *W,
                          int in, int out) { nn_matmul_bf16(y, x, W, in, out); return 0; }
static int (*g_model_matmul)(float *, const float *, const uint16_t *,
                            int, int) = matmul_cpu;
static void lin_bf16(float *out, const uint16_t *W, const float *x,
                     int in, int out_n) {
    g_model_matmul(out, x, W, in, out_n);
}

static void rms(float *out, const float *x, int n, float eps) {
    nn_rmsnorm(out, x, NULL, n, eps);
}

static void softmax_prefix(float *s, int n) {
    float mx = s[0];
    for (int i = 1; i < n; i++) if (s[i] > mx) mx = s[i];
    double sum = 0.0;
    for (int i = 0; i < n; i++) { s[i] = expf(s[i] - mx); sum += s[i]; }
    for (int i = 0; i < n; i++) s[i] = (float)(s[i] / sum);
}

static void moe_block(oracle_t *m, const oracle_layer_t *ly, size_t layer_i,
                      const float *xn, float *out_add) {
    const int H = m->hidden, FF = m->ff;
    float *const rlog = m->rlog;
    lin_bf16(rlog, ly->router, xn, H, m->n_experts);

    /* deterministic top-k: max first; ties -> lowest index */
    int *const sel = m->sel;
    float *const selw = m->selw;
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

    for (int i = 0; i < H; i++) out_add[i] = 0.0f;
    const size_t layer_base = layer_i * (size_t)m->n_experts;
    for (int kk = 0; kk < m->top_k; kk++) {
        const int e2 = sel[kk];
        const size_t iL = layer_base + (size_t)e2;
        const uint16_t *W1;
        const uint16_t *W2;
        if (m->streamed) {
            /* expert bytes stream off disk: same BYTES therefore bit-identical
             * outputs (proven by test_m5 budget-ladder gate). w1 and w2 are
             * adjacent in the trunk, so fetch BOTH as ONE contiguous span -
             * halves ring traffic per selected expert. */
            char jerr[192];
            const uint64_t lo  = m->w1_off[iL] < m->w2_off[iL]
                               ? m->w1_off[iL] : m->w2_off[iL];
            const uint64_t hi1 = m->w1_off[iL] + m->w1_span;
            const uint64_t hi2 = m->w2_off[iL] + m->w2_span;
            const uint64_t hi  = hi1 > hi2 ? hi1 : hi2;
            const void *p = nn_ring_get(m->ring, lo, (size_t)(hi - lo),
                                        jerr, sizeof jerr);
            if (!p) { fprintf(stderr, "stream w1w2: %s\n", jerr); continue; }
            {
                const uint16_t *const base = (const uint16_t *)p;
                W1 = base + (size_t)(m->w1_off[iL] - lo) / sizeof(uint16_t);
                W2 = base + (size_t)(m->w2_off[iL] - lo) / sizeof(uint16_t);
            }
            lin_bf16(m->hb, W1, xn, H, FF);
            for (int i = 0; i < FF; i++)
                m->hb[i] = m->hb[i] > 0 ? m->hb[i] : 0.0f;
            lin_bf16(m->hb2, W2, m->hb, FF, H);
        } else {
            W1 = ly->w1 + (size_t)e2 * FF * H;
            W2 = ly->w2 + (size_t)e2 * H * FF;
            lin_bf16(m->hb, W1, xn, H, FF);
            for (int i = 0; i < FF; i++)
                m->hb[i] = m->hb[i] > 0 ? m->hb[i] : 0.0f;
            lin_bf16(m->hb2, W2, m->hb, FF, H);
        }
        float *restrict OA = out_add;
        const float *restrict HB = m->hb2;
        const float wk = selw[kk];
        for (int i = 0; i < H; i++) OA[i] += wk * HB[i];
    }
}

/* one token through all layers at sequence position pos (writes KV) */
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

    for (int L = 0; L < m->n_layers; L++) {
        const oracle_layer_t *ly = &m->layers[L];
        rms(m->xn, m->x, H, m->eps);
        lin_bf16(m->q, ly->q, m->xn, H, H);
        float *kr = m->k_cache + ((size_t)L * m->max_ctx + pos) * H;
        float *vr = m->v_cache + ((size_t)L * m->max_ctx + pos) * H;
        lin_bf16(kr, ly->k, m->xn, H, H);
        lin_bf16(vr, ly->v, m->xn, H, H);

        const float inv = 1.0f / sqrtf((float)H);
        PF_START(attn_scores);
        for (int j = 0; j <= pos && j < m->max_ctx; j++) {
            const float *kj = m->k_cache + ((size_t)L * m->max_ctx + j) * H;
            scores[j] = nn_dot4(m->q, kj, H) * inv;
        }
        softmax_prefix(scores, pos + 1);
        PF_STOP(attn_scores);

        PF_START(attn_mix);
        float *restrict A = att;
        memset(A, 0, H * sizeof(float));
        for (int j = 0; j <= pos && j < m->max_ctx; j++) {
            const float wgt = scores[j];
            const float *restrict vj = m->v_cache + ((size_t)L * m->max_ctx + j) * H;
            for (int i = 0; i < H; i++) A[i] += wgt * vj[i];
        }
        lin_bf16(attn_out, ly->o, att, H, H);
        for (int i = 0; i < H; i++) m->x[i] += attn_out[i];
        PF_STOP(attn_mix);

        rms(m->xn, m->x, H, m->eps);
        PF_START(moe);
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
        nn_matmul_bf16(m->logits, m->xn, m->lm_head, H, m->vocab);
    }
    PF_STOP(final);
}

void oracle_step(oracle_t *m, int32_t token, int pos) {
    forward_token(m, token, pos);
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
        nn_cfg_free(cfg);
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
    m->blob = malloc(m->blob_len);
    if (!m->blob || read(fd, m->blob, m->blob_len) != (ssize_t)m->blob_len) {
        snprintf(err, errsz, "oracle: read %s", safetensors_path);
        close(fd);
        return -1;
    }
    close(fd);

    const size_t ne = (size_t)m->n_layers * (size_t)m->n_experts;
    if (streamed) {
        m->w1_off = calloc(ne ? ne : 1, sizeof(uint64_t));
        m->w2_off = calloc(ne ? ne : 1, sizeof(uint64_t));
        m->w1_span = (size_t)m->ff * m->hidden * sizeof(uint16_t);
        m->w2_span = (size_t)m->hidden * m->ff * sizeof(uint16_t);
        if (!m->w1_off || !m->w2_off) { snprintf(err, errsz, "oom offsets"); return -1; }
    }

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
        snprintf(nm, sizeof nm, "model.layers.%d.router.weight", L);
        if ((ly->router = find_w(&ix, m->blob, nm, err, errsz)) == NULL)
            return -1;

        if (!streamed) {
            ly->w1 = malloc((size_t)m->n_experts * m->ff * m->hidden
                            * sizeof(uint16_t));
            ly->w2 = malloc((size_t)m->n_experts * m->hidden * m->ff
                            * sizeof(uint16_t));
            if (!ly->w1 || !ly->w2) { snprintf(err, errsz, "oom experts"); return -1; }
        }
        for (int e = 0; e < m->n_experts; e++) {
            snprintf(nm, sizeof nm, "model.layers.%d.experts.%d.w1", L, e);
            const nn_tensor_info_t *t1 = nn_st_find(&ix, nm, strlen(nm));
            snprintf(nm, sizeof nm, "model.layers.%d.experts.%d.w2", L, e);
            const nn_tensor_info_t *t2 = nn_st_find(&ix, nm, strlen(nm));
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
            } else {
                const size_t iL = (size_t)L * m->n_experts + (size_t)e;
                m->w1_off[iL] = t1->abs_off;
                m->w2_off[iL] = t2->abs_off;
            }
        }
    }
    nn_st_close(&ix);

    m->max_ctx = max_ctx > 0 && max_ctx <= 2048 ? max_ctx : 512;
    const size_t H = (size_t)m->hidden;
    m->k_cache = calloc((size_t)m->n_layers * m->max_ctx, H * sizeof(float));
    m->v_cache = calloc((size_t)m->n_layers * m->max_ctx, H * sizeof(float));
    m->x   = malloc(H * sizeof(float));
    m->xn  = malloc(H * sizeof(float));
    m->q   = malloc(H * sizeof(float));
    m->att = malloc(H * sizeof(float));
    m->attn_out = malloc(H * sizeof(float));
    m->moe_out  = malloc(H * sizeof(float));
    m->scores   = malloc((size_t)m->max_ctx * sizeof(float));
    m->hb  = malloc((size_t)m->ff * sizeof(float));
    m->hb2 = malloc(H * sizeof(float));
    m->rlog = malloc((size_t)m->n_experts * sizeof(float));
    m->sel  = malloc((size_t)m->top_k * sizeof(int32_t));
    m->selw = malloc((size_t)m->top_k * sizeof(float));
    m->logits = malloc((size_t)m->vocab * sizeof(float));
    /* teacher_out is LAZY (allocated on first oracle_teacher_logits): an
     * eager max_ctx*vocab*4B alloc is pure waste for decode-only runs and
     * is 1.2GB+ for big-vocab real models (e.g. 151936 vocab @ 2048 ctx). */
    m->teacher_out = NULL;
    m->teacher_cap = 0;
    if (!m->k_cache || !m->v_cache || !m->x || !m->xn || !m->q || !m->att ||
        !m->attn_out || !m->moe_out || !m->scores ||
        !m->hb || !m->hb2 || !m->rlog || !m->sel || !m->selw ||
        !m->logits) {
        snprintf(err, errsz, "oracle: oom scratch");
        return -1;
    }

    if (streamed) {
        m->ring = calloc(1, sizeof(nn_ring_t));
        /* mmap mover: zero syscalls per expert fetch once mapped; bytes are
         * identical, so outputs stay bit-exact (proven by test_m5 ladder).
         * Falls back to buffered where mmap is unavailable. */
        nn_io_t *io = nn_io_mmap_open(safetensors_path, err, errsz);
        if (!io) io = nn_io_buffered_open(safetensors_path, err, errsz);
        if (!io) return -1;
        const size_t span = m->w1_span + m->w2_span;
        if (nn_ring_init(m->ring, io, 2, span, err, errsz) != 0) return -1;
    }

    /* ---- automatic highest-throughput matmul selection ---- */
    /* Benchmark Accelerate (AMX/threaded) vs the CPU kernel on THIS model's
     * dims with warmup + best-of-3 (single-shot reads after model load are
     * dominated by cold-cache / BLAS thread spin-up and mislead). Verified by
     * tools/size-bench: Accelerate wins on Apple Silicon down to small sizes. */
    {
        const int ITERS = 200;             /* warmup+timed reps */
        const int k1 = m->hidden, k2 = m->ff > 0 ? m->ff : m->hidden;
        static float xin[16384], ya_cpu[16384], ya_mac[16384];
        static uint16_t Wb[1 << 22];
        static int seeded = 0;
        double best_cpu = 1e30, best_mac = 1e30;
        struct timespec ta, tb;

        if (!seeded) {
            for (int i = 0; i < k1; i++) xin[i] = (float)(i % 7) / 7.0f - 0.5f;
            for (int i = 0; i < k1 * k2; i++) {
                uint16_t h = (uint16_t)((i * 2654435761u) >> 16);
                if ((h & 0x7F80) == 0x7F80) h ^= 0x4000;
                Wb[i] = h;
            }
            seeded = 1;
        }
        /* warm both backends, then take best of 3 timed samples each */
        for (int r = 0; r < 50; r++) { nn_matmul_bf16(ya_cpu, xin, Wb, k1, k2); }
        for (int r = 0; r < 50; r++) { nn_matmul_bf16_mac(ya_mac, xin, Wb, k1, k2); }
        for (int s = 0; s < 3; s++) {
            clock_gettime(CLOCK_MONOTONIC, &ta);
            for (int r = 0; r < ITERS; r++) nn_matmul_bf16(ya_cpu, xin, Wb, k1, k2);
            clock_gettime(CLOCK_MONOTONIC, &tb);
            { double d = (double)(tb.tv_sec - ta.tv_sec) + 1e-9*(tb.tv_nsec-ta.tv_nsec); if (d < best_cpu) best_cpu = d; }
            clock_gettime(CLOCK_MONOTONIC, &ta);
            int rc = 0;
            for (int r = 0; r < ITERS; r++) rc |= nn_matmul_bf16_mac(ya_mac, xin, Wb, k1, k2);
            clock_gettime(CLOCK_MONOTONIC, &tb);
            { double d = (double)(tb.tv_sec-ta.tv_sec)+1e-9*(tb.tv_nsec-ta.tv_nsec); if (rc==0 && d < best_mac) best_mac = d; }
        }
        if (best_mac < best_cpu)
            g_model_matmul = nn_matmul_bf16_mac;
        fprintf(stderr,
                "[auto-tune] matmul backend: %s (best cpu %.3fms mac %.3fms per %d, dims %dx%d)\n",
                g_model_matmul == nn_matmul_bf16_mac ? "accelerate-cblas" : "cpu-kernel",
                best_cpu * 1e3, best_mac * 1e3, ITERS, k1, k2);
    }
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
        const double tot = pf_embed + pf_attn_scores + pf_attn_mix +
                           pf_moe + pf_final;
        fprintf(stderr,
                "[NN_PROFILE] steps=%ld total=%.3fs | embed %.1f%% "
                "attn_scores %.1f%% attn_mix %.1f%% moe %.1f%% final %.1f%%\n",
                pf_steps, tot,
                100.0 * pf_embed / tot, 100.0 * pf_attn_scores / tot,
                100.0 * pf_attn_mix / tot, 100.0 * pf_moe / tot,
                100.0 * pf_final / tot);
    }
    for (int L = 0; L < m->n_layers; L++) {
        free(m->layers[L].w1);
        free(m->layers[L].w2);
    }
    free(m->layers);
    free(m->blob);
    free(m->k_cache); free(m->v_cache);
    free(m->x); free(m->xn); free(m->q); free(m->att);
    free(m->attn_out); free(m->moe_out); free(m->scores);
    free(m->rlog); free(m->sel); free(m->selw);
    free(m->hb); free(m->hb2); free(m->logits); free(m->teacher_out);
    if (m->ring) {
        if (m->ring->io) m->ring->io->close(m->ring->io);
        nn_ring_free(m->ring);
        free(m->ring);
    }
    free(m->w1_off); free(m->w2_off);
    memset(m, 0, sizeof *m);
}
