
// ---- resid_rms: x += y; xn = rms(x) * gamma (f16-rounded in the ref) --------
// one threadgroup; H <= 8192
kernel void resid_rms(device const float *y     [[buffer(0)]],
                      device float       *x     [[buffer(1)]],
                      device const float *gamma [[buffer(2)]],
                      device float       *xn    [[buffer(3)]],
                      constant float     &eps   [[buffer(4)]],
                      constant int64_t   &H     [[buffer(5)]],
                      uint ti  [[thread_position_in_threadgroup]],
                      uint tpg [[threads_per_threadgroup]]) {
    float v = 0;
    for (uint k = ti; k < (uint)H; k += tpg) {
        float add = y ? y[k] : 0.0f;
        x[k] += add;
        v += x[k] * x[k];
    }
    // threadgroup reduce sum of squares
    // (simple: threadgroup memory reduction)
    threadgroup float sh[256];
    sh[ti] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tpg / 2; stride > 0; stride /= 2) {
        if (ti < stride) sh[ti] += sh[ti + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rms = 1.0f / sqrt(sh[0] / (float)H + eps);
    for (uint k = ti; k < (uint)H; k += tpg)
        xn[k] = x[k] * rms * gamma[k];
}

// ---- rope_qkv + kv store: rope q (12 heads) and k (2 kv heads), store k/v ---
// one threadgroup, 128 threads; each thread handles one (head, dim/2) pair
kernel void rope_qkv_store(device float       *qkv        [[buffer(0)]],
                            device const float *cos_sin   [[buffer(1)]],  // [pos][D/2] cos+sin
                            device const int32_t *posp    [[buffer(2)]],
                            device half        *kcache    [[buffer(3)]],
                            device half        *vcache    [[buffer(4)]],
                            constant int64_t   &n_heads   [[buffer(5)]],
                            constant int64_t   &n_kv      [[buffer(6)]],
                            constant int64_t   &D         [[buffer(7)]],
                            uint ti  [[thread_position_in_threadgroup]],
                            uint tpg [[threads_per_threadgroup]]) {
    int64_t pos = *posp;
    int64_t halfd = D / 2;
    // q heads: h in [0, n_heads); q rows at qkv[h*D .. h*D+D]
    // k heads: k rows at qkv[(n_heads + g)*D ..]; v at qkv[(n_heads+n_kv+g)*D ..]
    for (uint idx = ti; idx < (uint)(n_heads * halfd); idx += tpg) {
        int64_t h = idx / halfd;
        int64_t i = idx % halfd;
        float c = cos_sin[pos * halfd + i];
        float sn = cos_sin[pos * halfd + halfd + i];
        float a = qkv[h * D + i];
        float bq = qkv[h * D + i + halfd];
        qkv[h * D + i] = a * c - bq * sn;
        qkv[h * D + i + halfd] = a * sn + bq * c;
    }
    // k heads: rope + store (head-major cache [n_kv][ctx][D])
    for (uint idx = ti; idx < (uint)(n_kv * halfd); idx += tpg) {
        int64_t g = idx / halfd;
        int64_t i = idx % halfd;
        float c = cos_sin[pos * halfd + i];
        float sn = cos_sin[pos * halfd + halfd + i];
        int64_t krow = (n_heads + g) * D;
        float a = qkv[krow + i];
        float b2 = qkv[krow + i + halfd];
        qkv[krow + i] = a * c - b2 * sn;
        qkv[krow + i + halfd] = a * sn + b2 * c;
        kcache[(g * 4096 + pos) * D + i] = (half)qkv[krow + i];
        kcache[(g * 4096 + pos) * D + i + halfd] = (half)qkv[krow + i + halfd];
        vcache[(g * 4096 + pos) * D + i] = (half)qkv[(n_heads + n_kv + g) * D + i];
        vcache[(g * 4096 + pos) * D + i + halfd] = (half)qkv[(n_heads + n_kv + g) * D + i + halfd];
    }
}

// ---- attn_dec: one threadgroup per head; scores/softmax/weighted V ----------
kernel void attn_dec(device const float  *qkv     [[buffer(0)]],
                      device const half   *kcache  [[buffer(1)]],
                      device const half   *vcache  [[buffer(2)]],
                      device float        *scores  [[buffer(3)]],   // [heads][4096]
                      device float        *att     [[buffer(4)]],   // [heads*D]
                      constant int32_t    *posp    [[buffer(5)]],
                      constant int64_t    &n_heads [[buffer(6)]],
                      constant int64_t    &n_kv    [[buffer(7)]],
                      constant int64_t    &D       [[buffer(8)]],
                      uint ti  [[thread_position_in_threadgroup]],
                      uint tpg [[threads_per_threadgroup]],
                      uint tg  [[threadgroup_position_in_grid]]) {
    int64_t pos = *posp;
    int64_t h = tg;                    // one threadgroup per head
    int64_t g = h / (n_heads / n_kv);
    int64_t nkeys = pos + 1;
    // pass 1: scores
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
    // pass 2: max + sum (thread 0 serial over keys; pos <= 4095, fine for M1)
    if (ti == 0) {
        float mx = scores[h * 4096 + 0];
        for (int64_t p = 1; p < nkeys; p++) mx = max(mx, scores[h * 4096 + p]);
        float sum = 0;
        for (int64_t p = 0; p < nkeys; p++) { scores[h * 4096 + p] = exp(scores[h * 4096 + p] - mx); sum += scores[h * 4096 + p]; }
        scores[h * 4096 + 4095] = sum;   // stash sum (ctx >= 4096 not used for it)
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // pass 3: weighted V
    for (int64_t d = ti; d < D; d += tpg) {
        float acc = 0;
        for (int64_t p = 0; p < nkeys; p++)
            acc += scores[h * 4096 + p] * (float)vcache[(g * 4096 + p) * D + d];
        att[h * D + d] = acc / scores[h * 4096 + 4095];
    }
}

// ---- argmax: total order (strict >, ties -> smallest index) ------------------
kernel void argmax(device const float *logits [[buffer(0)]],
                   device int32_t     *ring   [[buffer(1)]],
                   constant int64_t   &vocab  [[buffer(2)]],
                   uint ti  [[thread_position_in_threadgroup]],
                   uint tpg [[threads_per_threadgroup]]) {
    float best = -1e30f; uint besti = 0;
    for (uint i = ti; i < (uint)vocab; i += tpg)
        if (logits[i] > best) { best = logits[i]; besti = i; }
    // threadgroup reduce
    threadgroup float bv[1024];
    threadgroup uint bi[1024];
    bv[ti] = best; bi[ti] = besti;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tpg / 2; stride > 0; stride /= 2) {
        if (ti < stride) {
            if (bv[ti + stride] > bv[ti]) { bv[ti] = bv[ti + stride]; bi[ti] = bi[ti + stride]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ti == 0) ring[0] = (int32_t)bi[0];
}
