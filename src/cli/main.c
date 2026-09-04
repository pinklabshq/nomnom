#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include "nomnom/nomnom.h"
#include "model.h"
#include "pack.h"        /* F1: nnq_pack_dir / nnq_verify_path */
#include "engine.h"      /* F2: nomnom run */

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

/* iobench: SUSTAINED random large-block read bandwidth at queue depth >= 4.
 * Single-stream dd numbers lie about NVMe; this is the doctor's probe. */
#define IOBENCH_THREADS 4
#define IOBENCH_BLOCK (1u << 20)
#define IOBENCH_REPS_PER_THREAD 64

typedef struct {
    int fd;
    uint64_t file_bytes;
    unsigned long long seed;
    unsigned char *buf;
    double elapsed;
    long io_errors;
} iobench_arg_t;

static void *iobench_worker(void *argp) {
    iobench_arg_t *a = argp;
    uint32_t s = (uint32_t)a->seed;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < IOBENCH_REPS_PER_THREAD; i++) {
        s = s * 1664525u + 1013904223u;
        const uint64_t span = a->file_bytes > IOBENCH_BLOCK
                            ? a->file_bytes - IOBENCH_BLOCK : 0;
        const off_t off = span ? (off_t)((uint64_t)s % span) : 0;
        size_t done = 0;
        while (done < IOBENCH_BLOCK) {
            const ssize_t r = pread(a->fd, a->buf + done, IOBENCH_BLOCK - done,
                                    off + (off_t)done);
            if (r <= 0) { a->io_errors++; break; }
            done += (size_t)r;
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    a->elapsed = (double)(t1.tv_sec - t0.tv_sec)
               + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);
    return NULL;
}

static int cmd_iobench(const char *path) {
    pthread_t th[IOBENCH_THREADS];
    iobench_arg_t args[IOBENCH_THREADS];
    struct stat sb;
    int fd, rc = 0;

    fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "iobench: cannot open '%s'\n", path); return 1; }
    if (fstat(fd, &sb) != 0 || sb.st_size < IOBENCH_BLOCK) {
        fprintf(stderr, "iobench: '%s' too small (need >= %d bytes)\n",
                path, IOBENCH_BLOCK);
        close(fd);
        return 1;
    }

    /* >=3 repetitions -> publish noise floor; claims must exceed 2x floor */
    {
        double medians[8];
        const int runs = 3;
        for (int run = 0; run < runs; run++) {
            for (int ti = 0; ti < IOBENCH_THREADS; ti++) {
                args[ti].fd = fd;
                args[ti].file_bytes = (uint64_t)sb.st_size;
                args[ti].seed = 1234ull + (unsigned long long)run * 7919ull
                              + (unsigned long long)ti * 104729ull;
                args[ti].buf = malloc(IOBENCH_BLOCK);
                args[ti].elapsed = 0.0;
                args[ti].io_errors = 0;
            }
            const double w0 = now_s();
            double slowest = 0.0;
            long errs = 0;
            for (int ti = 0; ti < IOBENCH_THREADS; ti++)
                pthread_create(&th[ti], NULL, iobench_worker, &args[ti]);
            for (int ti = 0; ti < IOBENCH_THREADS; ti++) {
                pthread_join(th[ti], NULL);
                if (args[ti].elapsed > slowest) slowest = args[ti].elapsed;
                errs += args[ti].io_errors;
                free(args[ti].buf);
            }
            const double wall = now_s() - w0;
            const double gb = (double)IOBENCH_THREADS * IOBENCH_REPS_PER_THREAD
                            * IOBENCH_BLOCK / 1e9;
            medians[run] = gb / (wall > slowest ? wall : slowest);
            if (errs) { fprintf(stderr, "iobench: %ld short reads\n", errs); rc = 1; }
        }
        for (int i = 1; i < runs; i++) {   /* insertion sort, n=3 */
            const double keyv = medians[i];
            int j = i - 1;
            while (j >= 0 && medians[j] > keyv) { medians[j + 1] = medians[j]; j--; }
            medians[j + 1] = keyv;
        }
        const double med = medians[runs / 2];
        const double floor_pct = (medians[runs - 1] - medians[0]) / med * 100.0;
        printf("iobench %s: sustained %.2f GB/s (median of %d runs, "
               "noise floor %.1f%%, qdepth=%d, block=%d KiB)\n",
               path, med, runs, floor_pct, IOBENCH_THREADS, IOBENCH_BLOCK / 1024);
        printf("claims on this device are trustworthy only above %.2f GB/s "
               "(2x floor)\n", med * (floor_pct * 2.0 / 100.0));
    }
    close(fd);
    return rc;
}

/* generate: tokenized when the config points at a byte-level BPE ranks
 * file (model.vocab_kind=bpe + model.tokenizer_path), byte text otherwise
 * (oracle vocab 256 = bytes). ids out of vocab / tokenizer failure FAIL
 * LOUDLY - no silent byte truncation of model ids (contract #7). */
static int cmd_generate(const char *dir, const char *prompt_s, int n_gen) {
    char path[4096], cpath[4096], err[512];
    oracle_t m;
    memset(&m, 0, sizeof m);
    snprintf(path, sizeof path, "%s/oracle.safetensors", dir);
    snprintf(cpath, sizeof cpath, "%s/oracle_cfg.json", dir);
    err[0] = 0;
    if (n_gen < 0) n_gen = 0;
    if (n_gen > (1 << 20)) n_gen = (1 << 20);

    /* ---- optional byte-level BPE tokenizer from config ---- */
    nn_tok_t *tok = NULL;
    nn_tok_t *tok_keep = NULL;
    {
        nn_cfg_t *cfg = NULL;
        char terr[512]; terr[0] = 0;
        if (nn_cfg_load(&cfg, cpath, terr, sizeof terr) == 0) {
            const nn_jval_t *tp = nn_cfg_path(cfg, "model.tokenizer_path");
            const nn_jval_t *vk = nn_cfg_path(cfg, "model.vocab_kind");
            const int wants_bpe = vk && vk->t == NN_J_STR &&
                                  vk->u.s.len == 3 &&
                                  memcmp(vk->u.s.ptr, "bpe", 3) == 0;
            if (tp && tp->t == NN_J_STR && wants_bpe) {
                char rel[512], tokpath[4096];
                if (tp->u.s.len >= sizeof rel) {
                    fprintf(stderr, "generate: tokenizer_path too long\n");
                    nn_cfg_free(cfg);
                    return 1;
                }
                memcpy(rel, tp->u.s.ptr, tp->u.s.len);
                rel[tp->u.s.len] = '\0';
                snprintf(tokpath, sizeof tokpath, "%s/%s", dir, rel);
                if (nn_tok_load(&tok_keep, tokpath, err, sizeof err) != 0) {
                    fprintf(stderr, "generate: tokenizer load failed: %s\n",
                            err);
                    nn_cfg_free(cfg);
                    return 1;
                }
            }
        }
        nn_cfg_free(cfg);
    }
    tok = tok_keep;

    const int plen = (int)strlen(prompt_s);

    /* ---- A3/A8: size the context from the actual need (prompt + gen),
     * refusing loudly instead of dying mid-run with exit(70) at pos
     * max_ctx-1 (the pre-A8 path loaded a fixed 256). The load happens
     * AFTER encoding so max_ctx >= prompt ids + gen + slack. ---- */
    size_t preamble = 0;
    int32_t *ids = NULL;
    size_t n_ids = 0;
    if (tok) {
        if (nn_tok_encode(tok, (const unsigned char *)prompt_s,
                          (size_t)plen, &ids, &n_ids, err, sizeof err) != 0) {
            fprintf(stderr, "generate: encode failed: %s\n", err);
            nn_tok_free(tok);
            return 1;
        }
        preamble = n_ids;
    } else {
        preamble = (size_t)plen;
    }
    {
        int mctx = (int)preamble + n_gen + 8;
        if (mctx < 256) mctx = 256;
        const int resident = getenv("NN_RESIDENT") != NULL;
        int lrc;
        if (mctx > NN_MAX_CTX) {
            fprintf(stderr,
                    "generate: prompt (%zu ids) + %d gen needs max_ctx %d "
                    "> NN_MAX_CTX %d; refusing (A3/A8) - shorten the prompt "
                    "or raise NN_MAX_CTX\n",
                    preamble, n_gen, mctx, NN_MAX_CTX);
            if (tok) nn_tok_free(tok);
            if (ids) free(ids);
            return 1;
        }
        lrc = resident
            ? oracle_load(&m, path, cpath, mctx, err, sizeof err)
            : oracle_load_streamed(&m, path, cpath, mctx, err, sizeof err);
        if (lrc != 0) {
            fprintf(stderr, "generate: load failed: %s\n", err);
            if (tok) nn_tok_free(tok);
            if (ids) free(ids);
            oracle_free(&m);
            return 1;
        }
    }

    int pos = 0;
    int32_t *seq = NULL;
    size_t n_seq = 0, cap = 0;

    if (tok) {
        /* ids already encoded above (A3/A8 sizing); feed prompt through
         * the model FIRST (A1) - generation starts at pos = n_ids. */
        cap = n_ids + (size_t)n_gen;
        seq = malloc(cap * sizeof(int32_t));
        if (!seq) { fprintf(stderr, "generate: oom\n"); free(ids);
                    nn_tok_free(tok); oracle_free(&m); return 1; }
        for (size_t i = 0; i < n_ids; i++) {
            if (ids[i] < 0 || ids[i] >= m.vocab) {
                fprintf(stderr, "generate: prompt id %d out of vocab %d\n",
                        ids[i], m.vocab);
                free(ids); free(seq); nn_tok_free(tok); oracle_free(&m);
                return 1;
            }
            seq[n_seq++] = ids[i];
            /* A1: feed the prompt through the model FIRST - generated
             * tokens must be conditioned on it and start at pos = n_ids
             * (previously the first nn_argmax read UNINITIALIZED logits
             * and generation began at pos 0 = unconditioned garbage). */
            oracle_step(&m, ids[i], (int)i);
        }
        free(ids);
        for (int32_t gi = 0; gi < n_gen; gi++) {
            const int32_t nxt = nn_argmax_dispatch(&m);
            if (nxt < 0 || nxt >= m.vocab) {
                fprintf(stderr, "generate: model id %d out of vocab\n",
                        nxt);
                free(seq); nn_tok_free(tok); oracle_free(&m);
                return 1;
            }
            seq[n_seq++] = nxt;
            oracle_step(&m, nxt, (int)n_ids + gi);
        }
        unsigned char *dec = NULL;
        size_t dec_len = 0;
        if (nn_tok_decode(tok, seq, n_seq, &dec, &dec_len,
                          err, sizeof err) != 0) {
            fprintf(stderr, "generate: decode failed: %s\n", err);
            free(seq); nn_tok_free(tok); oracle_free(&m);
            return 1;
        }
        fwrite(dec, 1, dec_len, stdout);
        free(dec);
        free(seq);
        nn_tok_free(tok);
        fputc('\n', stdout);
        oracle_free(&m);
        return 0;
    }

    /* ---- byte path: oracle vocab 256 (unchanged semantics) ---- */
    if (m.vocab > 256) {
        /* a model with no usable tokenizer cannot be printed as bytes:
         * ids above 255 would be silently truncated (contract #7) */
        fprintf(stderr,
                "generate: vocab %d > 256 and no byte-level BPE tokenizer "
                "available (tokenizer not dumped: byte_fallback/non-byte "
                "vocab); refusing to guess\n",
                m.vocab);
        oracle_free(&m);
        return 1;
    }
    for (int i = 0; i < plen; i++)
        oracle_step(&m, (int32_t)(unsigned char)prompt_s[i], pos++);
    fwrite(prompt_s, 1, (size_t)plen, stdout);
    for (int gi = 0; gi < n_gen; gi++) {
        const int32_t nxt = nn_argmax_dispatch(&m);
        fputc((char)nxt, stdout);
        oracle_step(&m, nxt, pos++);
    }
    fputc('\n', stdout);
    oracle_free(&m);
    return 0;
}

/* prefill: batched dense forward of `n` tokens in ONE GEMM pass (gap D).
 * Prints prefill tok/s; the batch path requires a dense-clamp model and
 * falls back to per-token steps for MoE (with a note). Deterministic ids. */
static int cmd_prefill(const char *dir, int n) {
    char path[4096], cpath[4096], err[512];
    oracle_t m;
    snprintf(path, sizeof path, "%s/oracle.safetensors", dir);
    snprintf(cpath, sizeof cpath, "%s/oracle_cfg.json", dir);
    err[0] = 0;
    {
        const int stream = getenv("NN_STREAM") != NULL;
        const int lrc = stream
            ? oracle_load_streamed(&m, path, cpath, 2048, err, sizeof err)
            : oracle_load(&m, path, cpath, 2048, err, sizeof err);
        if (lrc != 0) {
            fprintf(stderr, "prefill: load failed: %s\n", err);
            return 1;
        }
    }
    /* A8: n may not exceed the loaded context (2048) - the old code
     * silently accepted up to 4096 and guaranteed exit(70) mid-run at
     * pos 2048. Refuse loudly listing the limit (contract #6). */
    if (n < 1 || n > NN_MAX_CTX) {
        fprintf(stderr,
                "prefill: n=%d out of range (1..%d = NN_MAX_CTX); refusing "
                "(A8 ctx-refusal)\n", n, NN_MAX_CTX);
        return 1;
    }
    int32_t *ids = malloc((size_t)n * sizeof(int32_t));
    if (!ids) { oracle_free(&m); return 1; }
    for (int i = 0; i < n; i++)
        ids[i] = (int32_t)(((uint32_t)(i * 2654435761u) >> 12) % (uint32_t)m.vocab);
    const int batched =
        (m.ffn_matrices == 2 || m.ffn_matrices == 3) &&
        ((m.n_experts == 1 && m.top_k == 1) ||
         (m.layers[0].router != NULL));
    if (!batched)
        fprintf(stderr, "prefill: streamed/MoE ring - per-token fallback (no batch)\n");
    if (batched)
        oracle_prefill_warm(&m);   /* lazy f32 widen = load work, untimed */
    const double t0 = now_s();
    if (batched) {
        int start = 0;
        while (start < n) {
            const int chunk = n - start < 512 ? n - start : 512;
            oracle_prefill_dense(&m, ids + start, (size_t)chunk, start);
            start += chunk;
        }
    } else {
        for (int i = 0; i < n; i++) oracle_step(&m, ids[i], i);
    }
    const double dt = now_s() - t0;
    printf("prefill %s: %d tokens in %.3fs -> %.1f tok/s (%s)\n", dir, n, dt,
           (double)n / dt, batched ? "GEMM batch" : "per-token fallback");
    if (batched) {
        /* logits_batch holds only the LAST chunk's rows; checksum those */
        const int last_chunk = n % 512 ? n % 512 : (n >= 512 ? 512 : n);
        unsigned long long chk = 0;
        for (int i = 0; i < last_chunk; i++) {
            const float *row = m.logits_batch + (size_t)i * m.vocab;
            int best = 0;
            for (int v = 1; v < m.vocab; v++) if (row[v] > row[best]) best = v;
            chk = chk * 1099511628211ull + (unsigned long long)(uint32_t)best;
        }
        printf("(batch argmax fnv=%llx - deterministic contract for this path)\n",
               (unsigned long long)chk);
    }
    free(ids);
    oracle_free(&m);
    return 0;
}

/* modelbench: sustained decode throughput for the oracle runtime.
 * Streams experts (the honest mode), runs `tokens` greedy steps, prints
 * tok/s. Used with sample(1) for profile-guided optimization. */
static int cmd_modelbench(const char *dir, int tokens) {
    char path[4096], cpath[4096], err[512];
    oracle_t m;
    snprintf(path, sizeof path, "%s/oracle.safetensors", dir);
    snprintf(cpath, sizeof cpath, "%s/oracle_cfg.json", dir);
    err[0] = 0;
    /* NN_MB_DEPTH=D: decode-at-depth mode (mirrors llama-bench -d): the
     * context is prefilled to D positions first (chunked GEMM when the
     * model supports the batch path, per-token steps otherwise) and ONLY
     * the decode steps after D are timed. */
    int depth = getenv("NN_MB_DEPTH") ? atoi(getenv("NN_MB_DEPTH")) : 0;
    if (depth < 0) depth = 0;
    if (depth > 2048 - tokens - 4) depth = 2048 - tokens - 4;
    const int mctx = (depth > 0 || tokens > 200) ? 2048 : 256;
    const int resident = getenv("NN_RESIDENT") != NULL;
    /* modelbench honored NN_RESIDENT like generate: previously it loaded
     * STREAMED unconditionally, so every resident/fp16 measurement through
     * it silently measured the streamed re-widen path (iter 24 fix). */
    const int lrc2 = resident
        ? oracle_load(&m, path, cpath, mctx, err, sizeof err)
        : oracle_load_streamed(&m, path, cpath, mctx, err, sizeof err);
    if (lrc2 != 0) {
        fprintf(stderr, "modelbench: load failed: %s\n", err);
        return 1;
    }
    const int passes = getenv("NN_MB_PASSES") ? atoi(getenv("NN_MB_PASSES")) : 1;
    if (passes > 1)
        fprintf(stderr, "modelbench: %d passes\n", passes);
    double total_dt = 0.0;
    long total_steps = 0;
    unsigned long long chk = 0;
    long pass_steps0 = 0;   /* per-pass step count (for per-pass tok/s) */
    float *depth_logits = NULL;   /* last prefill row: re-seeded every pass */
    /* NN_MB_E2E=1: END-TO-END mode - every pass re-prefills the depth and the
     * clock covers prefill + decode (a real request: prompt in, tokens out). */
    const int e2e = getenv("NN_MB_E2E") != NULL;
    for (int pass = 0; pass < passes; pass++) {
        oracle_reset(&m);
        int pos = 0;
        double t_pf0 = 0.0, t_pf = 0.0;
        if (depth > 0 && e2e) t_pf0 = now_s();
        if (depth > 0 && pass > 0 && !e2e) {
            /* iter 47b: the KV rows [0, depth) written by pass 0 are still
             * valid (decode only appends at pos >= depth and attention only
             * reads rows <= pos), so later passes rewind the position and
             * re-seed the logits instead of re-prefilling depth tokens - an
             * 1800-token chunked re-prefill cost ~80 s PER PASS before. */
            memcpy(m.logits, depth_logits, (size_t)m.vocab * sizeof(float));
            pos = depth;
        } else if (depth > 0) {
            /* fill the context to the requested depth (untimed, pass 0) */
            int32_t *pid = malloc((size_t)depth * sizeof(int32_t));
            if (!pid) { oracle_free(&m); return 1; }
            for (int i = 0; i < depth; i++)
                pid[i] = (int32_t)(((uint32_t)(i * 2654435761u) >> 12)
                                   % (uint32_t)m.vocab);
            const int batched =
                (m.ffn_matrices == 2 || m.ffn_matrices == 3) && !m.streamed &&
                ((m.n_experts == 1 && m.top_k == 1) ||
                 (m.layers[0].router != NULL));
            if (batched) {
                int start = 0;
                int last_chunk = 0;
                while (start < depth) {
                    const int chunk = depth - start < 512 ? depth - start : 512;
                    oracle_prefill_dense(&m, pid + start, (size_t)chunk, start);
                    last_chunk = chunk;
                    start += chunk;
                }
                /* seed decode logits from the last prefill row (the
                 * decode loop's first argmax must not read stale memory) */
                memcpy(m.logits,
                       m.logits_batch + (size_t)(last_chunk - 1) * m.vocab,
                       (size_t)m.vocab * sizeof(float));
            } else {
                for (int i = 0; i < depth; i++) oracle_step(&m, pid[i], pos + i);
            }
            pos = depth;
            free(pid);
            if (e2e) t_pf = now_s() - t_pf0;
            if (!depth_logits) {
                depth_logits = malloc((size_t)m.vocab * sizeof(float));
                if (!depth_logits) { oracle_free(&m); return 1; }
                memcpy(depth_logits, m.logits, (size_t)m.vocab * sizeof(float));
                fprintf(stderr, "modelbench: decode at depth %d (%s prefill%s)\n",
                        depth, batched ? "GEMM" : "stepwise",
                        e2e ? ", every pass: e2e" : ", once");
            }
        } else {
        const char *warm = "warm";
        for (int i = 0; i < 4; i++)
            oracle_step(&m, (int32_t)(unsigned char)warm[i], pos++);
        }
        const double t0 = now_s();
        if (getenv("NN_DUAL")) {
            int posa = pos, posb = pos;
            long steps2 = 0;
            for (int gi = 0; gi < tokens; gi++) {
                const int32_t nxta = nn_argmax(m.logits, m.vocab);
                const int32_t nxtb = nn_argmax(m.logits2, m.vocab);
                chk = chk * 1099511628211ull
                      + (unsigned long long)(uint32_t)nxta;
                oracle_step_dual(&m, nxta, posa++, nxtb, posb++);
                steps2 += 2;
            }
            /* D2 fix: dual work is 2*tokens forward steps, nothing more.
             * The old code ALSO ran the unconditional "+= tokens" below,
             * inflating every NN_DUAL tok/s print by 1.5x. */
            total_steps += steps2;
        } else {
        for (int gi = 0; gi < tokens; gi++) {
            const int32_t nxt = nn_argmax_dispatch(&m);
            chk = chk * 1099511628211ull + (unsigned long long)(uint32_t)nxt;
            oracle_step(&m, nxt, pos++);
        }
        total_steps += tokens;
        }
        {
            /* per-pass tok/s: noise floors need >=3 samples without paying
             * a full model load per sample (bench harness only) */
            const double pdt = now_s() - t0;
            total_dt += pdt;
            const long psteps = total_steps - pass_steps0;
            pass_steps0 = total_steps;
            if (passes > 1)
                printf("  pass %d: %ld steps in %.3fs -> %.1f tok/s\n",
                       pass, psteps, pdt, (double)psteps / pdt);
            if (e2e && depth > 0)
                printf("  e2e pass %d: %d+%ld tokens in %.3fs -> %.1f tok/s (prefill %.3fs, decode %.3fs)\n",
                       pass, depth, psteps, t_pf + pdt,
                       ((double)depth + (double)psteps) / (t_pf + pdt), t_pf, pdt);
        }
    }
    const double dt = total_dt;
    printf("modelbench %s: %ld steps in %.3fs -> %.1f tok/s | fnv=%llx\n",
           dir, total_steps, dt, total_steps / dt,
           (unsigned long long)chk);
    printf("(fnv over argmax ids must be identical across builds - contract #8)\n");
    free(depth_logits);
    oracle_free(&m);
    return 0;
}

/* F1: nomnom pack <oracle-dir> --class <policy.json> <out.nnq>
 * Quantize an oracle dir into a .nnq artifact (class policy per role,
 * receipts measured, deterministic bytes). */
static int cmd_pack(int argc, char **argv) {
    /* argv: pack <dir> --class <policy> <out>  (argc >= 6) */
    if (argc < 6 || strcmp(argv[3], "--class") != 0) {
        fprintf(stderr, "usage: nomnom pack <oracle-dir> --class <policy.json> <out.nnq>\n");
        return 2;
    }
    char err[512];
    if (nnq_pack_dir(argv[2], argv[4], argv[5], err, sizeof err) != 0) {
        fprintf(stderr, "pack FAILED: %s\n", err);
        return 1;
    }
    return 0;
}

/* F2: nomnom run <file.nnq> <prompt_len> <n_gen> - decode parity probe:
 * LCG prompt (same 0xC0FFEE convention as the gate), teacher-forced
 * prefill, then greedy decode; prints token ids + a logits checksum. */
int nn_engine_vocab(const nn_engine_t *e);
static int cmd_run(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: nomnom run <file.nnq> <prompt_len> <n_gen>\n");
        return 2;
    }
    const int P = atoi(argv[3]), N = atoi(argv[4]);
    nn_engine_opts opts;
    memset(&opts, 0, sizeof opts);
    opts.path = argv[2];
    nn_engine_t *e = NULL;
    if (nn_engine_open(&e, &opts) != 0) {
        fprintf(stderr, "run: open failed: %s\n", opts.err);
        return 1;
    }
    const int vocab = nn_engine_vocab(e);
    uint32_t seed = 0xC0FFEEu;
    int32_t *ids = malloc((size_t)(P + N) * sizeof(int32_t));
    for (int i = 0; i < P; i++) {
        seed = seed * 1664525u + 1013904223u;
        ids[i] = (int32_t)((seed >> 8) % (uint32_t)vocab);
    }
    for (int i = 0; i < P; i++)
        if (nn_engine_step(e, ids[i], i) != 0) return 1;
    unsigned long long chk = 1469598103934665603ull;
    for (int i = 0; i < N; i++) {
        const int32_t nxt = nn_engine_argmax(e);
        printf("%d\n", nxt);
        chk = (chk ^ (unsigned long long)(uint32_t)nxt) * 1099511628211ull;
        if (i + 1 < N)
            if (nn_engine_step(e, nxt, P + i) != 0) return 1;
    }
    double sum = 0.0;
    const float *lg = nn_engine_logits(e);
    for (int i = 0; i < vocab; i++) sum += lg[i];
    printf("run: fnv=%llx logits_sum=%.6f\n", chk, sum);
    free(ids);
    nn_engine_close(e);
    return 0;
}

/* F1: nomnom verify <file.nnq> — re-hash payloads, check the tensor
 * set, print the receipt table. THE RECEIPTS ARE THE PRODUCT. */
static int cmd_verify(const char *path) {
    char err[512];
    if (nnq_verify_path(path, err, sizeof err) != 0) {
        fprintf(stderr, "verify FAILED: %s\n", err);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "selftest") == 0) return cmd_selftest();
    if (argc >= 2 && strcmp(argv[1], "bench") == 0)    return cmd_bench();
    if (argc >= 3 && strcmp(argv[1], "index") == 0)    return cmd_index(argv[2]);
    if (argc >= 4 && strcmp(argv[1], "generate") == 0)
        return cmd_generate(argv[2], argv[3], atoi(argv[4]));
    if (argc >= 3 && strcmp(argv[1], "modelbench") == 0)
        return cmd_modelbench(argv[2], atoi(argv[3]));
    if (argc >= 3 && strcmp(argv[1], "prefill") == 0)
        return cmd_prefill(argv[2], atoi(argv[3]));
    if (argc >= 3 && strcmp(argv[1], "iobench") == 0)  return cmd_iobench(argv[2]);
    if (argc >= 5 && strcmp(argv[1], "run") == 0)      return cmd_run(argc, argv);
    if (argc >= 6 && strcmp(argv[1], "pack") == 0)     return cmd_pack(argc, argv);
    if (argc >= 3 && strcmp(argv[1], "verify") == 0)   return cmd_verify(argv[2]);
    printf("nomnom %s - om nom nom, disk-first LLM inference (PinkLabs HQ)\n", NOMNOM_VERSION);
    printf("usage: nomnom selftest | bench | index <st> | iobench <f> | generate <dir> <prompt> <n> | prefill <dir> <n> | pack <dir> --class <policy.json> <out.nnq> | verify <file.nnq>\nbackend: %s\n",
           nn_backend());
    return 0;
}
