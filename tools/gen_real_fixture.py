#!/usr/bin/env python3
"""Deterministic REAL-SHAPED synthetic checkpoints for the M1 adapter tests.

Mirrors the verified real tiny-Mixtral layout (2L, hidden 32, 2 heads,
head_dim 16, 8 experts top-2, ff 32, vocab 99, F32) plus a dense Llama
variant (gate/up/down, n_experts=1 clamp) and a tied-embeddings variant.
Stdlib-only; same FNV-1a-name-seed + LCG discipline as gen_oracle.py so the
trees are deterministic across runs/machines (no PYTHONHASHSEED deps).

Usage: gen_real_fixture.py <outdir>
"""
import json
import os
import struct
import sys

LAYERS = 2
HIDDEN = 32
VOCAB = 99
HEADS = 2
HEAD_DIM = 16
KV_HEADS = 2
N_EXPERTS = 8
TOP_K = 2
FF = 32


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


def f32_stream(n, seed, scale=0.01):
    """Full-mantissa finite f32 patterns in [-2*scale, 2*scale].

    scale=0.01 keeps |w| <= 0.02, matching transformers fan-in init
    (initializer_range 0.02) so bf16 quantization stays negligible and the
    llama.cpp parity test measures ENGINE agreement, not weight-scale
    amplification."""
    g = lcg(seed)
    out = bytearray()
    for _ in range(n):
        u = next(g)
        exp = (u >> 23) & 0xFF
        if exp > 0x80:
            exp = 0x80
        elif exp < 0x70:
            exp = 0x70
        u = (u & 0x80000000) | (exp << 23) | (u & 0x7FFFFF)
        u = (u & 0x80000000) | (0x7E << 23) | (u & 0x7FFFFF)  # ~0.5 mag
        fv = struct.unpack('<f', struct.pack('<I', u))[0] * scale
        out += struct.pack('<f', fv)
    return bytes(out)


def emit_safetensors(path, hdr_names, shapes):
    """hdr_names: [(name, dtype, [n1, n2])] 2-D only (row-major)."""
    meta = {}
    body = bytearray()
    for name, dtype, shape in shapes:
        n = 1
        for d in shape:
            n *= d
        seed = fnv1a32(name) ^ 0x5EED
        if dtype == 'F32':
            raw = f32_stream(n, seed)
        elif dtype == 'BF16':
            # bf16 = f32 random, truncated (deterministic bit patterns)
            g = lcg(seed)
            raw = bytearray()
            for _ in range(n):
                u = next(g)
                hb = (u >> 16) & 0xFFFF
                if (hb & 0x7F80) == 0x7F80:
                    hb ^= 0x4000
                exp_f = (hb >> 7) & 0xFF
                if exp_f > 0x80:
                    exp_f = 0x80
                elif exp_f < 0x70:
                    exp_f = 0x70
                hb = (hb & 0x8000) | (exp_f << 7) | (hb & 0x7F)
                raw += struct.pack('<H', hb)
            raw = bytes(raw)
        else:  # F16: clamp exponent first, then narrow to half
            raw32 = f32_stream(n, seed)
            raw = bytearray()
            for i in range(0, n * 4, 4):
                f = struct.unpack('<f', raw32[i:i + 4])[0]
                raw += struct.pack('<e', f)
            raw = bytes(raw)
        meta[name] = {'dtype': dtype,
                      'shape': list(shape),
                      'data_offsets': [len(body), len(body) + len(raw)]}
        body += raw
    hb = json.dumps(meta).encode()
    pad = (-len(hb)) % 8
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(hb) + pad))
        f.write(hb + b' ' * pad)
        f.write(bytes(body))


def mixtral_shapes(hid, ff, n_exp, heads, head_dim, kv_heads,
                   dtype='F32'):
    rows = heads * head_dim
    krows = kv_heads * head_dim
    s = [('model.embed_tokens.weight', dtype, [VOCAB, hid])]
    for L in range(LAYERS):
        p = 'model.layers.%d' % L
        s += [
            (p + '.self_attn.q_proj.weight', dtype, [rows, hid]),
            (p + '.self_attn.k_proj.weight', dtype, [krows, hid]),
            (p + '.self_attn.v_proj.weight', dtype, [krows, hid]),
            (p + '.self_attn.o_proj.weight', dtype, [hid, rows]),
            (p + '.input_layernorm.weight', dtype, [hid]),
            (p + '.post_attention_layernorm.weight', dtype, [hid]),
            (p + '.block_sparse_moe.gate.weight', dtype, [n_exp, hid]),
        ]
        for Ex in range(n_exp):
            ep = p + '.block_sparse_moe.experts.%d' % Ex
            s += [
                (ep + '.w1.weight', dtype, [ff, hid]),
                (ep + '.w3.weight', dtype, [ff, hid]),
                (ep + '.w2.weight', dtype, [hid, ff]),
            ]
    s += [('model.norm.weight', dtype, [hid]),
          ('lm_head.weight', dtype, [VOCAB, hid])]
    return s


def llama_shapes(hid, ff, tie, dtype):
    s = [('model.embed_tokens.weight', dtype, [VOCAB - 2, hid])]
    for L in range(LAYERS):
        p = 'model.layers.%d' % L
        s += [
            (p + '.self_attn.q_proj.weight', dtype, [hid, hid]),
            (p + '.self_attn.k_proj.weight', dtype, [hid, hid]),
            (p + '.self_attn.v_proj.weight', dtype, [hid, hid]),
            (p + '.self_attn.o_proj.weight', dtype, [hid, hid]),
            (p + '.input_layernorm.weight', dtype, [hid]),
            (p + '.post_attention_layernorm.weight', dtype, [hid]),
            (p + '.mlp.gate_proj.weight', dtype, [ff, hid]),
            (p + '.mlp.up_proj.weight', dtype, [ff, hid]),
            (p + '.mlp.down_proj.weight', dtype, [hid, ff]),
        ]
    s += [('model.norm.weight', dtype, [hid])]
    if not tie:
        s.append(('lm_head.weight', dtype, [VOCAB - 2, hid]))
    return s


def write_model(outdir, name, shapes, cfg):
    os.makedirs(outdir, exist_ok=True)
    emit_safetensors(os.path.join(outdir, 'model.safetensors'), None, shapes)
    with open(os.path.join(outdir, 'config.json'), 'w') as f:
        json.dump(cfg, f, indent=1)
    print('%s: %d tensors' % (name, len(shapes)))


def main(outdir, llama_vocab=None):
    global VOCAB
    if llama_vocab is not None:
        VOCAB = llama_vocab
    # Mixtral-arch (matches real tiny-random-Mixtral dims) - F32
    mix_cfg = {'model_type': 'mixtral', 'architectures': ['MixtralForCausalLM'],
               'hidden_size': HIDDEN,
               'num_hidden_layers': LAYERS, 'vocab_size': VOCAB,
               'num_attention_heads': HEADS,
               'num_key_value_heads': KV_HEADS, 'head_dim': HEAD_DIM,
               'intermediate_size': FF, 'num_local_experts': N_EXPERTS,
               'num_experts_per_tok': TOP_K, 'rms_norm_eps': 1e-5,
               'tie_word_embeddings': False}
    write_model(os.path.join(outdir, 'src_mix_f32'),
                'mix_f32', mixtral_shapes(HIDDEN, FF, N_EXPERTS, HEADS,
                                          HEAD_DIM, KV_HEADS), mix_cfg)
    # Mixtral variant with BF16 weights (pass-through coverage)
    write_model(os.path.join(outdir, 'src_mix_bf16'),
                'mix_bf16', mixtral_shapes(HIDDEN, FF, N_EXPERTS, HEADS,
                                           HEAD_DIM, KV_HEADS, 'BF16'), mix_cfg)
    # GQA variant: 2 heads share 1 KV head (kv_rows < hidden) - M5 support
    gqa_cfg = dict(mix_cfg)
    gqa_cfg['num_key_value_heads'] = 1
    write_model(os.path.join(outdir, 'src_mix_gqa'),
                'mix_gqa', mixtral_shapes(HIDDEN, FF, N_EXPERTS, HEADS,
                                          HEAD_DIM, 1), gqa_cfg)
    # Dense Llama, F16 weights, tied embeddings (alias path)
    lla_cfg = {'model_type': 'llama', 'architectures': ['LlamaForCausalLM'],
               'hidden_size': HIDDEN,
               'num_hidden_layers': LAYERS, 'vocab_size': VOCAB - 2,
               'num_attention_heads': HEADS, 'head_dim': HEAD_DIM,
               'intermediate_size': FF, 'rms_norm_eps': 1e-5,
               'tie_word_embeddings': True}
    write_model(os.path.join(outdir, 'src_llama_tie_f16'),
                'llama_tie_f16', llama_shapes(HIDDEN, FF, True, 'F16'),
                lla_cfg)
    return 0


if __name__ == '__main__':
    argv = [a for a in sys.argv[1:] if not a.startswith('--')]
    if not argv:
        print(__doc__)
        sys.exit(2)
    lv = int(argv[1]) if len(argv) > 1 else None
    sys.exit(main(argv[0], lv))
