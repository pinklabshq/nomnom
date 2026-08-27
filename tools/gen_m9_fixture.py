#!/usr/bin/env python3
"""M2 fixture: REAL-SHAPED model exercising multi-head attention, RoPE,
learned RMS gammas and SWiGLU — plus an INDEPENDENT float64 reference of
the forward pass (per token sequence) written to logits_ref.bin.

Layout (mirrors the tiny-Mixtral structure, dense-ish MoE n_experts=2,
top_k=1 for deterministic routing):
  1 layer, hidden 8, heads 2, head_dim 4, kv_heads 2
  embed [16,8] -> rms(gamma in) -> q/k/v/o [8,8] + RoPE(half-split)
  -> +res -> rms(gamma post) -> router [2,8] top-1
  -> SWiGLU w1/w3 [8,8], w2 [8,8] -> +res
  -> rms(gamma final) -> lm_head [16,8] -> logits

The C runtime (src/core/model.c M2) must reproduce these logits within
tolerance (float32 vs float64 reference). Everything stdlib-only and
deterministic (FNV-1a over names, LCG like gen_oracle.py).

Usage: gen_m9_fixture.py <outdir>
"""
import json
import math
import os
import struct
import sys

H = 8
HD = 4
NHEADS = 2
FF = 8
NEXP = 2
TOP_K = 1
VOCAB = 16
EPS = 1e-5
ROPE_THETA = 10000.0
SEQ = [1, 5, 2, 9]      # fixed token sequence for the reference


def lcg(seed):
    x = seed & 0xFFFFFFFF
    while True:
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        yield x


def fnv1a32(s):
    h = 2166136261
    for ch in s.encode('utf-8'):
        h ^= ch
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def bf16_stream(n, seed):
    g = lcg(seed)
    out = bytearray()
    for _ in range(n):
        h = (next(g) >> 17) & 0xFFFF
        if (h & 0x7F80) == 0x7F80:
            h ^= 0x4000
        exp_f = (h >> 7) & 0xFF
        if exp_f > 0x80:
            exp_f = 0x80
        elif exp_f < 0x70:
            exp_f = 0x70
        h = (h & 0x80) | (exp_f << 7) | (h & 0x7F)
        out += struct.pack('<H', h)
    return bytes(out)


def emit(outdir):
    os.makedirs(outdir, exist_ok=True)
    tensors = [('model.embed_tokens.weight', [VOCAB, H])]
    p = 'model.layers.0.'
    tensors += [
        (p + 'attn.q_proj.weight', [H, H]), (p + 'attn.k_proj.weight', [H, H]),
        (p + 'attn.v_proj.weight', [H, H]), (p + 'attn.o_proj.weight', [H, H]),
        (p + 'input_norm.weight', [H, 1]), (p + 'post_norm.weight', [H, 1]),
        (p + 'router.weight', [NEXP, H]),
    ]
    for Ex in range(NEXP):
        ep = p + 'experts.%d.' % Ex
        tensors += [(ep + 'w1', [FF, H]), (ep + 'w3', [FF, H]),
                    (ep + 'w2', [H, FF])]
    tensors += [('model.final_norm.weight', [H, 1]),
                ('model.lm_head.weight', [VOCAB, H])]

    hdr = {}
    body = bytearray()
    for name, shape in tensors:
        n = shape[0] * shape[1]
        raw = bf16_stream(n, fnv1a32(name) ^ 0x5EED)
        hdr[name] = {'dtype': 'BF16', 'shape': [n],
                     'data_offsets': [len(body), len(body) + len(raw)]}
        body += raw
    hb = json.dumps(hdr).encode()
    pad = (-len(hb)) % 8
    with open(os.path.join(outdir, 'oracle.safetensors'), 'wb') as f:
        f.write(struct.pack('<Q', len(hb) + pad))
        f.write(hb + b' ' * pad)
        f.write(bytes(body))

    cfg = {'model': {'dtype': 'bf16', 'hidden_size': H, 'n_layers': 1,
                     'vocab_size': VOCAB, 'eps': EPS, 'heads': NHEADS,
                     'kv_heads': NHEADS, 'head_dim': HD,
                     'rope_theta': ROPE_THETA, 'tie_word_embeddings': False,
                     'activation': 'silu', 'ffn_matrices': 3, 'norm': 'rms',
                     'moe': {'n_experts': NEXP, 'top_k': TOP_K,
                             'expert_hidden': FF}}}
    with open(os.path.join(outdir, 'oracle_cfg.json'), 'w') as f:
        json.dump(cfg, f, indent=1)
    return hdr, body


def b2f(h):
    return struct.unpack('<f', struct.pack('<I', (h & 0xFFFF) << 16))[0]


def load_w(hdr, body, name):
    o = hdr[name]['data_offsets']
    raw = body[o[0]:o[1]]
    return [b2f(struct.unpack('<H', raw[i:i + 2])[0])
            for i in range(0, len(raw), 2)]


def matmul(w, x, rows, cols):
    # y[rows] = W[rows][cols] . x[cols]
    return [sum(w[r * cols + c] * x[c] for c in range(cols))
            for r in range(rows)]


def rmsnorm(x, gamma, eps):
    ss = sum(v * v for v in x)
    inv = 1.0 / math.sqrt(ss / len(x) + eps)
    return [x[i] * inv * gamma[i] for i in range(len(x))]


def rope(v0, pos, hd, nheads, theta):
    v = list(v0)
    half = hd // 2
    for h in range(nheads):
        base = h * hd
        for i in range(half):
            ang = pos / (theta ** (2.0 * i / hd))
            c, s = math.cos(ang), math.sin(ang)
            a, b = v[base + i], v[base + half + i]
            v[base + i] = a * c - b * s
            v[base + half + i] = b * c + a * s
    return v


def silu(x):
    return x / (1.0 + math.exp(-x))


def forward(hdr, body, tokens):
    embed = load_w(hdr, body, 'model.embed_tokens.weight')
    qw = load_w(hdr, body, 'model.layers.0.attn.q_proj.weight')
    kw = load_w(hdr, body, 'model.layers.0.attn.k_proj.weight')
    vw = load_w(hdr, body, 'model.layers.0.attn.v_proj.weight')
    ow = load_w(hdr, body, 'model.layers.0.attn.o_proj.weight')
    in_g = load_w(hdr, body, 'model.layers.0.input_norm.weight')
    po_g = load_w(hdr, body, 'model.layers.0.post_norm.weight')
    rw = load_w(hdr, body, 'model.layers.0.router.weight')
    w1 = [load_w(hdr, body, 'model.layers.0.experts.%d.w1' % e)
          for e in range(NEXP)]
    w3 = [load_w(hdr, body, 'model.layers.0.experts.%d.w3' % e)
          for e in range(NEXP)]
    w2 = [load_w(hdr, body, 'model.layers.0.experts.%d.w2' % e)
          for e in range(NEXP)]
    fn_g = load_w(hdr, body, 'model.final_norm.weight')
    lm = load_w(hdr, body, 'model.lm_head.weight')

    k_cache, v_cache = [], []
    logits_seq = []
    for pos, tok in enumerate(tokens):
        x = embed[tok * H:(tok + 1) * H]
        xn = rmsnorm(x, in_g, EPS)
        q = rope(matmul(qw, xn, H, H), pos, HD, NHEADS, ROPE_THETA)
        k = rope(matmul(kw, xn, H, H), pos, HD, NHEADS, ROPE_THETA)
        v = matmul(vw, xn, H, H)
        k_cache.append(k)
        v_cache.append(v)
        attn = [0.0] * H
        for h in range(NHEADS):
            base = h * HD
            scores = []
            for j in range(pos + 1):
                kj = k_cache[j]
                d = sum(q[base + i] * kj[base + i] for i in range(HD))
                scores.append(d / math.sqrt(HD))
            mx = max(scores)
            ex = [math.exp(s - mx) for s in scores]
            sm = sum(ex)
            wts = [e2 / sm for e2 in ex]
            for j in range(pos + 1):
                vj = v_cache[j]
                for i in range(HD):
                    attn[base + i] += wts[j] * vj[base + i]
        o = matmul(ow, attn, H, H)
        x = [x[i] + o[i] for i in range(H)]
        xn = rmsnorm(x, po_g, EPS)
        rlog = matmul(rw, xn, NEXP, H)
        best = max(range(NEXP), key=lambda e2: rlog[e2])  # lowest index tie
        hh = [silu(a) * b for a, b in zip(matmul(w1[best], xn, FF, H),
                                          matmul(w3[best], xn, FF, H))]
        moe = matmul(w2[best], hh, H, FF)
        x = [x[i] + moe[i] for i in range(H)]
        xn = rmsnorm(x, fn_g, EPS)
        logits_seq.append(matmul(lm, xn, VOCAB, H))
    return logits_seq


def main(outdir):
    hdr, body = emit(outdir)
    ref = forward(hdr, body, SEQ)          # list of T x vocab logits
    with open(os.path.join(outdir, 'logits_ref.bin'), 'wb') as f:
        f.write(struct.pack('<I', len(SEQ)))
        for pos in ref:
            for v in pos:
                f.write(struct.pack('<f', v))
    print('m9: %d tensors, seq %s, reference logits written (%d x %d floats)'
          % (len(hdr), SEQ, len(ref), VOCAB))
    print('   ref[0:4] = [%.5f %.5f %.5f %.5f]' % tuple(ref[-1][:4]))
    return 0


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
