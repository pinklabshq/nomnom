#include "arch.h"
#include "gpu/kernel_args.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

int nn_arch_from_nnq(const nnq_file_t *f, nn_arch_t *a, char *err, size_t errsz) {
    memset(a, 0, sizeof *a);
    snprintf(a->family, sizeof a->family, "%s", f->family);
    a->hidden = f->hidden; a->layers = f->layers; a->ffn = f->ffn;
    a->heads = f->heads; a->kv_heads = f->kv_heads; a->head_dim = f->head_dim;
    a->vocab = f->vocab; a->max_ctx = f->max_ctx;
    a->eps = (float)f->eps; a->rope_theta = (float)f->rope_theta;
    a->rope_mode = strcmp(f->rope_mode, "gptj") == 0 ? NN_ROPE_GPTJ : NN_ROPE_NEOX;
    a->rot = (int)a->head_dim;
    a->act = strcmp(f->act, "gelu_tanh") == 0 || strcmp(f->act, "gelu_pytorch_tanh") == 0 ? NN_ACT_GELU_TANH : NN_ACT_SILU;
    a->tie_embeddings = f->tie_embeddings;
    a->embed_scale = 1.0f;
    a->attn_scale = 1.0f / sqrtf((float)a->head_dim);
    a->qkv_rows = (a->heads + 2 * a->kv_heads) * a->head_dim;

    if (strcmp(a->family, "qwen2") == 0) {
        a->attn_bias = 1;
    } else if (strcmp(a->family, "qwen3") == 0) {
        a->qk_norm = 1;
    } else if (strcmp(a->family, "llama") == 0 || strcmp(a->family, "mistral") == 0 ||
               strcmp(a->family, "phi3") == 0) {
        /* base flags; scaling/window arrive with the family's header fields */
    } else if (strcmp(a->family, "gemma2") == 0 || strcmp(a->family, "gemma3") == 0) {
        a->norm_offset_one = 1; a->post_attn_norm = 1; a->post_ffn_norm = 1;
        a->embed_scale = sqrtf((float)a->hidden);
        a->act = NN_ACT_GELU_TANH;
        if (strcmp(a->family, "gemma3") == 0) a->qk_norm = 1;
    } else {
        snprintf(err, errsz, "family %s not supported; supported: qwen2, qwen3, llama, mistral, gemma2, gemma3, phi3", a->family);
        return -1;
    }

    char *e = err; size_t left = errsz; int bad = 0;
#define BAD(...) do { int w = snprintf(e, left, "%s", bad ? "; " : ""); if (w > 0 && (size_t)w < left) { e += w; left -= (size_t)w; } \
                      w = snprintf(e, left, __VA_ARGS__); if (w > 0 && (size_t)w < left) { e += w; left -= (size_t)w; } bad++; } while (0)
    if (a->hidden <= 0 || a->hidden % 64) BAD("hidden %lld must be a positive multiple of 64", (long long)a->hidden);
    if (a->ffn <= 0 || a->ffn % 64) BAD("ffn %lld must be a positive multiple of 64", (long long)a->ffn);
    if (a->heads <= 0 || a->kv_heads <= 0 || a->heads % a->kv_heads) BAD("heads %lld not a multiple of kv_heads %lld", (long long)a->heads, (long long)a->kv_heads);
    if (a->head_dim != 64 && a->head_dim != 96 && a->head_dim != 128 && a->head_dim != 256) BAD("head_dim %lld not in {64, 96, 128, 256}", (long long)a->head_dim);
    if (a->heads > 0 && a->kv_heads > 0) {
        int64_t g = a->heads / a->kv_heads;
        if (g != 1 && g != 2 && g != 3 && g != 4 && g != 6 && g != 8 && g != 16) BAD("heads/kv_heads = %lld not in {1, 2, 3, 4, 6, 8, 16}", (long long)g);
    }
    if (a->layers <= 0 || a->layers > 256) BAD("layers %lld out of range", (long long)a->layers);
    if (a->max_ctx <= 0 || a->max_ctx > (1 << 20)) BAD("max_ctx %lld out of range", (long long)a->max_ctx);
    if (a->vocab <= 0) BAD("vocab %lld", (long long)a->vocab);
    if (!(a->eps > 0)) BAD("eps %g", (double)a->eps);
    if (!(a->rope_theta > 0)) BAD("rope_theta %g", (double)a->rope_theta);
#undef BAD
    return bad ? -1 : 0;
}

void nn_arch_names(const nn_arch_t *a, nn_arch_names_t *n) {
    memset(n, 0, sizeof *n);
    n->embed = "embed";
    n->lm_head = a->tie_embeddings ? NULL : "lm_head";
    n->final_norm = "final_norm";
    n->input_norm = "blk.%d.input_norm";
    n->qkv = "blk.%d.qkv";
    n->qkv_bias = a->attn_bias ? "blk.%d.qkv_bias" : NULL;
    n->o = "blk.%d.o";
    n->post_norm = "blk.%d.post_norm";
    n->gate_up = "blk.%d.gate_up";
    n->down = "blk.%d.down";
    n->q_norm = a->qk_norm ? "blk.%d.q_norm" : NULL;
    n->k_norm = a->qk_norm ? "blk.%d.k_norm" : NULL;
    n->post_attn_norm = a->post_attn_norm ? "blk.%d.post_attn_norm" : NULL;
    n->post_ffn_norm = a->post_ffn_norm ? "blk.%d.post_ffn_norm" : NULL;
}

void nn_arch_rope_table(const nn_arch_t *a, int64_t ctx, float *table) {
    const int64_t D = a->head_dim, half = a->rot / 2;
    for (int64_t p = 0; p < ctx; p++) {
        float *row = table + p * D;
        for (int64_t i = 0; i < D / 2; i++) {
            if (i >= half) { row[i] = 1.0f; row[D / 2 + i] = 0.0f; continue; }
            double freq = pow((double)a->rope_theta, -2.0 * (double)i / (double)a->rot);
            if (a->rope_scale_type == NN_ROPE_SCALE_LLAMA3) {
                const double wavelen = 2.0 * M_PI / freq;
                const double low = (double)a->rope_original_ctx / a->rope_low_freq;
                const double high = (double)a->rope_original_ctx / a->rope_high_freq;
                if (wavelen > low) freq /= a->rope_factor;
                else if (wavelen > high) {
                    const double s = ((double)a->rope_original_ctx / wavelen - a->rope_low_freq) / (a->rope_high_freq - a->rope_low_freq);
                    freq = (1.0 - s) * freq / a->rope_factor + s * freq;
                }
            }
            double ang = (double)p * freq;
            row[i] = (float)cos(ang);
            row[D / 2 + i] = (float)sin(ang);
        }
    }
}
