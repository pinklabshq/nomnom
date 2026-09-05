// nomnom Metal kernels - Qwen2.5-1.5B decode path
#include <metal_stdlib>
using namespace metal;

static inline float deq_scale(uint w) { return (float)as_type<half>((uint16_t)(w & 0xFFFFu)); }
static inline float deq_biasv(uint w) { return (float)as_type<half>((uint16_t)(w >> 16)); }

kernel void embed_gather(
    device const uint32_t *a [[buffer(0)]],
    device const uint32_t *b [[buffer(1)]],
    device const int32_t *token [[buffer(2)]],
    device float *x [[buffer(3)]],
    uint ti [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]) {
    int tok = token[0];
    for (uint k = ti; k < 1536u; k += tpg) {
        uint word = a[(uint)tok * 192u + (k >> 3)];
        int q = (int)((word >> (4 * (k & 7u))) & 0xFu);
        uint bw = b[(uint)tok * 24u + (k / 64u)];
        x[k] = deq_scale(bw) * (float)q + deq_biasv(bw);
    }
}

kernel void gemv_q4(
    device const uint32_t *a [[buffer(0)]],
    device const uint32_t *b [[buffer(1)]],
    device const float    *x [[buffer(2)]],
    device const float    *bias [[buffer(3)]],
    device float          *y [[buffer(4)]],
    constant int64_t      &N [[buffer(5)]],
    constant int64_t      &K [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= (uint)N) return;
    float acc = 0;
    device const uint32_t *arow = a + (uint)gid * (uint)(K / 8);
    device const uint32_t *brow = b + (uint)gid * (uint)(K / 64);
    for (int64_t k = 0; k < K; k++) {
        uint word = arow[k >> 3];
        int q = (int)((word >> (4 * (uint)(k & 7))) & 0xFu);
        uint bw = brow[k / 64];
        acc += (deq_scale(bw) * (float)q + deq_biasv(bw)) * x[k];
    }
    y[gid] = acc + (bias ? bias[gid] : 0.0f);
}

kernel void gemv_q4_nb(
    device const uint32_t *a [[buffer(0)]],
    device const uint32_t *b [[buffer(1)]],
    device const float    *x [[buffer(2)]],
    device float          *y [[buffer(3)]],
    constant int64_t      &N [[buffer(4)]],
    constant int64_t      &K [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= (uint)N) return;
    float acc = 0;
    device const uint32_t *arow = a + (uint)gid * (uint)(K / 8);
    device const uint32_t *brow = b + (uint)gid * (uint)(K / 64);
    for (int64_t k = 0; k < K; k++) {
        uint word = arow[k >> 3];
        int q = (int)((word >> (4 * (uint)(k & 7))) & 0xFu);
        uint bw = brow[k / 64];
        acc += (deq_scale(bw) * (float)q + deq_biasv(bw)) * x[k];
    }
    y[gid] = acc;
}

kernel void silu_mul_interleave(
    device const float *raw [[buffer(0)]],
    device float *hb [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    uint j2 = gid / 64u, t = gid % 64u;
    float gate = raw[(2u * j2) * 64u + t];
    float up = raw[(2u * j2 + 1u) * 64u + t];
    hb[gid] = gate / (1.0f + exp(-gate)) * up;
}

kernel void resid_rms(
    device const float *y [[buffer(0)]],
    device float *x [[buffer(1)]],
    device const float *gamma [[buffer(2)]],
    device float *xn [[buffer(3)]],
    constant float &eps [[buffer(4)]],
    constant int64_t &H [[buffer(5)]],
    uint ti [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]) {
    float v = 0;
    for (uint k = ti; k < (uint)H; k += tpg) {
        if (y) x[k] += y[k];
        v += x[k] * x[k];
    }
    threadgroup float sh[256];
    sh[ti] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg / 2; s > 0; s /= 2) {
        if (ti < s) sh[ti] += sh[ti + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rms = 1.0f / sqrt(sh[0] / (float)H + eps);
    for (uint k = ti; k < (uint)H; k += tpg)
        xn[k] = x[k] * rms * gamma[k];
}

kernel void rope_qkv_store(
    device float *qkv [[buffer(0)]],
    device const float *cos_sin [[buffer(1)]],
    device const int32_t *posp [[buffer(2)]],
    device half *kcache [[buffer(3)]],
    device half *vcache [[buffer(4)]],
    constant int64_t &n_heads [[buffer(5)]],
    constant int64_t &n_kv [[buffer(6)]],
    constant int64_t &D [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
    int64_t pos = *posp;
    int64_t halfd = D / 2;
    int64_t total = (n_heads + n_kv) * halfd;
    for (int64_t idx = gid; idx < total; idx += 256) {
        int64_t head = idx / halfd;
        int64_t i = idx % halfd;
        float c = cos_sin[pos * halfd + i];
        float sn = cos_sin[pos * halfd + halfd + i];
        bool is_q = head < n_heads;
        if (is_q) {
            float a = qkv[head * D + i];
            float bq = qkv[head * D + i + halfd];
            qkv[head * D + i] = a * c - bq * sn;
            qkv[head * D + i + halfd] = a * sn + bq * c;
        } else {
            int64_t g = head - n_heads;
            int64_t krow = (n_heads + g) * D;
            float a = qkv[krow + i];
            float b2 = qkv[krow + i + halfd];
            qkv[krow + i] = a * c - b2 * sn;
            qkv[krow + i + halfd] = a * sn + b2 * c;
            kcache[(g * 4096 + pos) * D + i] = (half)qkv[krow + i];
            kcache[(g * 4096 + pos) * D + i + halfd] = (half)qkv[krow + i + halfd];
            int64_t vrow = (n_heads + n_kv + g) * D;
            vcache[(g * 4096 + pos) * D + i] = (half)qkv[vrow + i];
            vcache[(g * 4096 + pos) * D + i + halfd] = (half)qkv[vrow + i + halfd];
        }
    }
}

kernel void attn_dec(
    device const float *qkv [[buffer(0)]],
    device const half *kcache [[buffer(1)]],
    device const half *vcache [[buffer(2)]],
    device float *scores [[buffer(3)]],
    device float *att [[buffer(4)]],
    device const int32_t *posp [[buffer(5)]],
    constant int64_t &n_heads [[buffer(6)]],
    constant int64_t &n_kv [[buffer(7)]],
    constant int64_t &D [[buffer(8)]],
    uint ti [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
    int64_t pos = *posp;
    int64_t h = tg;
    int64_t g = h / (n_heads / n_kv);
    int64_t nkeys = pos + 1;
    for (int64_t p = ti; p < nkeys; p += tpg) {
        float dot = 0;
        for (int64_t d = 0; d < D; d++) {
            float qv = qkv[h * D + d];
            half kh = kcache[(g * 4096 + p) * D + d];
            dot += qv * (float)kh;
        }
        scores[h * 4096 + p] = dot / sqrt((float)D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti == 0) {
        float mx = scores[h * 4096 + 0];
        for (int64_t p = 1; p < nkeys; p++) mx = max(mx, scores[h * 4096 + p]);
        float sum = 0;
        for (int64_t p = 0; p < nkeys; p++) { scores[h * 4096 + p] = exp(scores[h * 4096 + p] - mx); sum += scores[h * 4096 + p]; }
        scores[h * 4096 + 4095] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int64_t d = ti; d < D; d += tpg) {
        float acc = 0;
        for (int64_t p = 0; p < nkeys; p++)
            acc += scores[h * 4096 + p] * (float)vcache[(g * 4096 + p) * D + d];
        att[h * D + d] = acc / scores[h * 4096 + 4095];
    }
}

kernel void argmax(
    device const float *logits [[buffer(0)]],
    device int32_t *ring [[buffer(1)]],
    constant int64_t &vocab [[buffer(2)]],
    uint ti [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]) {
    float best = -1e30f; uint besti = 0;
    for (uint i = ti; i < (uint)vocab; i += tpg)
        if (logits[i] > best) { best = logits[i]; besti = i; }
    threadgroup float bv[1024];
    threadgroup uint bi[1024];
    bv[ti] = best; bi[ti] = besti;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg / 2; s > 0; s /= 2) {
        if (ti < s) {
            if (bv[ti + s] > bv[ti]) { bv[ti] = bv[ti + s]; bi[ti] = bi[ti + s]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ti == 0) ring[0] = (int32_t)bi[0];
}
