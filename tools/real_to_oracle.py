#!/usr/bin/env python3
"""Real-model -> oracle adapter (AGENT_LOOP gap #1, Card E milestone M1).

Reads a real HuggingFace checkpoint dir (config.json + model.safetensors,
single shard, stdlib-only) and emits the oracle layout the C runtime
consumes:
  <out>/oracle.safetensors   all tensors BF16, oracle names, row-major
  <out>/oracle_cfg.json      refuse-to-guess config, every dim READ

Architectures (fingerprinted from tensor names):
  mixtral  - real MoE (w1/w2/w3 SWiGLU experts, gate router, GQA ok)
  llama    - dense (gate/up/down SWiGLU; clamped to n_experts=1/top_k=1)

Rules honored:
  * refuse-to-guess: a missing tensor, wrong shape, or unsupported dtype
    aborts and LISTS all problems in one pass (AGENTS.md #6/#7/#8).
  * every weight emitted row-major [out x in] BF16; f32->bf16 uses
    round-to-nearest-even so the <<16 widen matches the value.
  * deterministic: same input -> bit-identical output (--check verifies).

Usage:
  real_to_oracle.py <src_dir> <out_dir> [--check]
"""
import json
import os
import struct
import sys
from base64 import b64encode as base64_b64encode

# ---------------------------------------------------------------- helpers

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


def f32_to_bf16_bits(u):
    """Round-to-nearest-even f32 bit pattern -> bf16 bit pattern."""
    lsb = (u >> 16) & 1
    return (u + 0x7FFF + lsb) >> 16 & 0xFFFF


def f16_to_bf16_bits(u):
    f = struct.unpack('<e', struct.pack('<H', u))[0]
    return f32_to_bf16_bits(struct.unpack('<I', struct.pack('<f', f))[0])


class Problems:
    def __init__(self):
        self.msgs = []

    def add(self, fmt, *a):
        self.msgs.append(fmt % a)

    def ok(self):
        return not self.msgs


def read_safetensors(path):
    """Return ({name: (dtype, shape, abs_off, nbytes)}, file_size)."""
    with open(path, 'rb') as f:
        head = f.read(8)
        n = struct.unpack('<Q', head)[0]
        raw = f.read(n)
        hdr = json.loads(raw.decode('utf-8'))
        data = {}
        for name, meta in hdr.items():
            if name == '__metadata__':
                continue
            data[name] = (meta['dtype'], tuple(meta['shape']),
                          8 + n + meta['data_offsets'][0],
                          meta['data_offsets'][1] - meta['data_offsets'][0])
        f.seek(0, 2)
        size = f.tell()
    return data, size


def load_to_bf16(path, abs_off, nbytes, dtype):
    """Read a tensor and return BF16 bytes (converting F16/F32)."""
    with open(path, 'rb') as f:
        f.seek(abs_off)
        raw = f.read(nbytes)
    if len(raw) != nbytes:
        return None
    if dtype == 'BF16':
        return raw
    if dtype == 'F16':
        out = bytearray()
        for i in range(0, nbytes, 2):
            u = struct.unpack('<H', raw[i:i + 2])[0]
            out += struct.pack('<H', f16_to_bf16_bits(u))
        return bytes(out)
    if dtype == 'F32':
        out = bytearray()
        for i in range(0, nbytes, 4):
            u = struct.unpack('<I', raw[i:i + 4])[0]
            out += struct.pack('<H', f32_to_bf16_bits(u))
        return bytes(out)
    return None  # unsupported


def piece_to_bytes(piece):
    """gpt2-style byte-BPE piece (str of chars) -> raw bytes. Every char is
    either ASCII (ord<256 -> byte=ord) or the extended byte char
    chr(256+b) -> byte=b. Returns None if any char violates this."""
    out = bytearray()
    for ch in piece:
        o = ord(ch)
        if o < 256:
            out.append(o)
        elif o < 512:
            out.append(o - 256)
        else:
            return None
    return bytes(out)


def dump_byte_bpe_ranks(src_dir, out_dir, vocab_size, probs):
    """If src has a CLEAN byte-level BPE tokenizer.json (every piece a
    byte-string, gpt2-style), dump out_dir/tokenizer.tiktoken ranks for the
    C tokenizer (bpe.c). Returns 'bpe' or 'byte'. Refuses to GUESS for
    non-byte tokenizers (sentencepiece/regex BPE): those get vocab_kind=byte
    so the CLI takes the honest byte path (Card E: regex pre-tokenization is
    not implemented)."""
    tj = os.path.join(src_dir, 'tokenizer.json')
    if not os.path.exists(tj):
        return 'byte'
    with open(tj) as f:
        t = json.load(f)
    model = t.get('model', {})
    vocab = model.get('vocab', {})
    if not isinstance(vocab, dict):
        return 'byte'
    lines = []
    max_id = -1
    seen_bytes = set()
    for piece, tid in vocab.items():
        if not isinstance(tid, int):
            return 'byte'
        b = piece_to_bytes(piece)
        if b is None:
            return 'byte'          # not a clean byte-level vocabulary
        if tid >= vocab_size:
            probs.add('tokenizer id %d >= model vocab %d', tid, vocab_size)
            return 'byte'
        # Duplicate byte strings (Llama-3 byte_fallback "<0x..>"/byte pieces
        # both mapping to the same bytes) are NOT a well-defined byte-level
        # BPE: refuse rather than guess which token the encoder should emit.
        if b in seen_bytes:
            return 'byte'
        seen_bytes.add(b)
        lines.append((tid, b))
        if tid > max_id:
            max_id = tid
    if max_id < 0:
        return 'byte'
    lines.sort(key=lambda x: x[0])
    with open(os.path.join(out_dir, 'tokenizer.tiktoken'), 'w') as f:
        for tid, b in lines:
            f.write(base64_b64encode(b).decode('ascii') + ' %d\n' % tid)
    return 'bpe'


def build_contract(cfg, names):
    """Return (req, dims). req = [(real_name, [rows, cols], emit)] where a
    real_name ending in '-aliased' means copy the embed_tokens bytes."""
    H = int(cfg.get('hidden_size', 0))
    L = int(cfg.get('num_hidden_layers', 0))
    V = int(cfg.get('vocab_size', 0))
    heads = int(cfg.get('num_attention_heads', 0))
    kv_heads = int(cfg.get('num_key_value_heads', heads))
    head_dim = int(cfg.get('head_dim', 0)) or (H // heads if heads else 0)
    n_ff = int(cfg.get('intermediate_size', 0))
    eps = float(cfg.get('rms_norm_eps', 1e-5))
    is_moe = any('block_sparse_moe' in k for k in names)
    is_dense = any('mlp.gate_proj' in k for k in names)
    # arch-aware rope default when the key is absent/null: mixtral=1e6,
    # llama/qwen=1e4 (matches HF + llama.cpp conversion defaults)
    rope_default = 1000000.0 if is_moe else 10000.0
    # accept top-level rope_theta OR the newer nested rope_parameters
    rt = cfg.get('rope_theta')
    if rt is None:
        rp = cfg.get('rope_parameters')
        if isinstance(rp, dict):
            rt = rp.get('rope_theta')
    rope_theta = float(rt) if rt is not None else rope_default
    tie = bool(cfg.get('tie_word_embeddings', False))
    if is_moe:
        n_exp = int(cfg.get('num_local_experts',
                            cfg.get('n_routed_experts', 0)))
        top_k = int(cfg.get('num_experts_per_tok',
                            cfg.get('num_experts_per_token', 0)))
    else:
        n_exp, top_k = 1, 1
    if head_dim * heads != H or not (H and L and V and heads and n_ff
                                     and (not is_moe or (n_exp and top_k))):
        return None, None
    qkv_rows = heads * head_dim
    kv_rows = kv_heads * head_dim

    req = []

    def add(real, rows, cols, emit):
        req.append((real + '.weight', [rows, cols], emit))

    def addb(real, n, emit):
        """Optional 1-D bias (attention_bias path; A6 fix: q/k/v biases were
        silently dropped before, making our oracle a DIFFERENT model than
        llama.cpp's (llama applies attn q/k/v bias; llama-graph.cpp
        ggml_add on Qcur/Kcur/Vcur). Absent when the checkpoint has no
        bias tensors (attention_bias=false)."""
        req.append((real + '.bias', [n], emit))

    has_attn_bias = any('.self_attn.q_proj.bias' in k for k in names)
    add('model.embed_tokens', V, H, 'model.embed_tokens.weight')
    for Lx in range(L):
        p = 'model.layers.%d' % Lx
        add(p + '.self_attn.q_proj', qkv_rows, H,
            'model.layers.%d.attn.q_proj.weight' % Lx)
        add(p + '.self_attn.k_proj', kv_rows, H,
            'model.layers.%d.attn.k_proj.weight' % Lx)
        add(p + '.self_attn.v_proj', kv_rows, H,
            'model.layers.%d.attn.v_proj.weight' % Lx)
        if has_attn_bias:
            addb(p + '.self_attn.q_proj', qkv_rows,
                 'model.layers.%d.attn.q_proj.bias' % Lx)
            addb(p + '.self_attn.k_proj', kv_rows,
                 'model.layers.%d.attn.k_proj.bias' % Lx)
            addb(p + '.self_attn.v_proj', kv_rows,
                 'model.layers.%d.attn.v_proj.bias' % Lx)
        add(p + '.self_attn.o_proj', H, qkv_rows,
            'model.layers.%d.attn.o_proj.weight' % Lx)
        add(p + '.input_layernorm', H, 1,
            'model.layers.%d.input_norm.weight' % Lx)
        add(p + '.post_attention_layernorm', H, 1,
            'model.layers.%d.post_norm.weight' % Lx)
        if is_moe:
            add(p + '.block_sparse_moe.gate', n_exp, H,
                'model.layers.%d.router.weight' % Lx)
            for Ex in range(n_exp):
                ep = p + '.block_sparse_moe.experts.%d' % Ex
                add(ep + '.w1', n_ff, H,
                    'model.layers.%d.experts.%d.w1' % (Lx, Ex))
                add(ep + '.w3', n_ff, H,
                    'model.layers.%d.experts.%d.w3' % (Lx, Ex))
                add(ep + '.w2', H, n_ff,
                    'model.layers.%d.experts.%d.w2' % (Lx, Ex))
        else:
            add(p + '.mlp.gate_proj', n_ff, H,
                'model.layers.%d.experts.0.w1' % Lx)
            add(p + '.mlp.up_proj', n_ff, H,
                'model.layers.%d.experts.0.w3' % Lx)
            add(p + '.mlp.down_proj', H, n_ff,
                'model.layers.%d.experts.0.w2' % Lx)
    add('model.norm', H, 1, 'model.final_norm.weight')
    if 'lm_head.weight' in names:
        add('lm_head', V, H, 'model.lm_head.weight')
    elif tie:
        req.append(('model.lm_head.weight-aliased', [V, H],
                    'model.lm_head.weight'))
    dims = (H, L, V, heads, kv_heads, head_dim, n_ff, eps, rope_theta, tie,
            is_moe, n_exp, top_k, has_attn_bias)
    return req, dims


def convert(src_dir, out_dir, probs):
    cfg_path = os.path.join(src_dir, 'config.json')
    st_path = os.path.join(src_dir, 'model.safetensors')
    if not os.path.exists(cfg_path) or not os.path.exists(st_path):
        probs.add('missing config.json or model.safetensors in %s', src_dir)
        return None
    with open(cfg_path) as f:
        cfg = json.load(f)
    data, _size = read_safetensors(st_path)

    names = set(data)
    is_moe = any('block_sparse_moe' in k for k in names)
    is_dense = any('mlp.gate_proj' in k for k in names)
    if is_moe and is_dense:
        probs.add('checkpoint mixes MoE and dense naming; ambiguous')
        return None
    if not is_moe and not is_dense:
        probs.add('unknown architecture: no block_sparse_moe.* or mlp.* '
                  'tensors found')
        return None

    req, dims = build_contract(cfg, names)
    if req is None:
        probs.add('config missing required dims or head_dim*heads != '
                  'hidden_size')
        return None

    # ---- validate every required tensor: shape + dtype (all at once) ----
    for real, shape, emit in req:
        if real.endswith('-aliased'):
            continue  # synthesized tied lm_head; embed validated below
        if real not in data:
            probs.add('missing tensor %s -> %s', real, emit)
            continue
        dtype, rshape, _off, nbytes = data[real]
        n_elem = 1
        for d in rshape:
            n_elem *= d
        # 1-D contract ([n]) = bias tensor; 2-D ([rows, cols]) = weight
        if len(shape) == 1:
            want = shape[0]
        else:
            want = shape[0] * shape[1]
        if n_elem != want or (len(shape) == 2 and len(rshape) != 1
                              and rshape[-1] != shape[1]):
            probs.add('%s shape %s does not match contract %s',
                      real, list(rshape), shape)
        if dtype not in ('BF16', 'F16', 'F32'):
            probs.add('%s dtype %s unsupported (BF16/F16/F32 only)',
                      real, dtype)
    if not probs.ok():
        return None

    # ---- emit oracle.safetensors (gen_oracle.py pattern) ----
    body = bytearray()
    hdr = {}
    emitted_offsets = {}
    for real, shape, emit in req:
        if real.endswith('-aliased'):
            # tied embeddings: lm_head shares embed's bytes, NO copy
            lo, hi = emitted_offsets['model.embed_tokens.weight']
            hdr[emit] = {'dtype': 'BF16',
                         'shape': [(hi - lo) // 2],
                         'data_offsets': [lo, hi]}
            continue
        dtype, rshape, off, nbytes = data[real]
        # A6: attention projection biases are emitted BF16 like every other
        # tensor (b2f widen at runtime is an EXACT shift, so the bias values
        # match llama.cpp's f32 storage bit-for-bit). The contract marks
        # them 1-D; weights are 2-D.
        raw = load_to_bf16(st_path, off, nbytes, dtype)
        if raw is None:
            probs.add('%s: could not read/convert tensor', real)
            return None
        lo, hi = len(body), len(body) + len(raw)
        emitted_offsets[emit] = (lo, hi)
        hdr[emit] = {'dtype': 'BF16', 'shape': [0],
                     'data_offsets': [lo, hi]}
        body += raw
    for emit in hdr:
        n = hdr[emit]['data_offsets'][1] - hdr[emit]['data_offsets'][0]
        dsz = 4 if hdr[emit]['dtype'] == 'F32' else 2
        hdr[emit]['shape'] = [n // dsz]

    os.makedirs(out_dir, exist_ok=True)
    hb = json.dumps(hdr, sort_keys=True).encode('utf-8')
    pad = (-len(hb)) % 8
    with open(os.path.join(out_dir, 'oracle.safetensors'), 'wb') as f:
        f.write(struct.pack('<Q', len(hb) + pad))
        f.write(hb + b' ' * pad)
        f.write(bytes(body))

    (H, L, V, heads, kv_heads, head_dim, n_ff, eps, rope_theta, tie,
     is_moe, n_exp, top_k, attn_bias) = dims
    moon = {
        'model': {
            'dtype': 'bf16',
            'hidden_size': H,
            'n_layers': L,
            'vocab_size': V,
            'eps': eps,
            'heads': heads,
            'kv_heads': kv_heads,
            'head_dim': head_dim,
            'rope_theta': rope_theta,
            'tie_word_embeddings': tie,
            'activation': 'silu',
            'ffn_matrices': 3,
            'norm': 'rms',
            'attention_bias': attn_bias,
            'moe': {'n_experts': n_exp, 'top_k': top_k,
                    'expert_hidden': n_ff},
        }
    }
    vk = dump_byte_bpe_ranks(src_dir, out_dir, V, probs)
    moon['model']['vocab_kind'] = vk
    if vk == 'bpe':
        moon['model']['tokenizer_path'] = 'tokenizer.tiktoken'

    with open(os.path.join(out_dir, 'oracle_cfg.json'), 'w') as f:
        json.dump(moon, f, indent=1)

    return {'src': src_dir, 'out': out_dir, 'arch': 'moe' if is_moe
            else 'dense', 'tensors': len(hdr), 'bytes': len(body),
            'dims': (H, L, V, heads, kv_heads, n_exp, top_k, n_ff),
            'attention_bias': attn_bias, 'vocab_kind': vk}


def do_check(src_dir, out_dir):
    """Determinism + numeric fidelity vs the source (M1 acceptance)."""
    import hashlib
    import tempfile
    probs = Problems()
    r1 = convert(src_dir, out_dir, probs)
    if r1 is None:
        return 1, 'convert failed: ' + '; '.join(probs.msgs)
    with tempfile.TemporaryDirectory() as td:
        r2 = convert(src_dir, td, Problems())
        if r2 is None:
            return 1, 'second conversion failed'
        for fn in ('oracle.safetensors', 'oracle_cfg.json'):
            a = hashlib.sha256(open(os.path.join(out_dir, fn), 'rb')
                               .read()).hexdigest()
            b = hashlib.sha256(open(os.path.join(td, fn), 'rb')
                               .read()).hexdigest()
            if a != b:
                return 1, 'NONDETERMINISTIC %s' % fn
    # numeric fidelity: emitted bf16 vs source f32 values
    data, _ = read_safetensors(os.path.join(src_dir, 'model.safetensors'))
    with open(os.path.join(out_dir, 'oracle.safetensors'), 'rb') as f:
        f.seek(0)
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n).decode('utf-8'))
    with open(os.path.join(out_dir, 'oracle.safetensors'), 'rb') as f:
        raw = f.read()
    st_path = os.path.join(src_dir, 'model.safetensors')
    maxerr = 0.0
    cnt = 0
    for emit, meta in hdr.items():
        boff = 8 + n + meta['data_offsets'][0]
        nbytes = meta['data_offsets'][1] - meta['data_offsets'][0]
        b16 = raw[boff:boff + nbytes]
        srcname = None
        for real, shape, emit2 in build_contract(
                json.load(open(os.path.join(src_dir, 'config.json'))),
                set(data))[0]:
            if emit2 == emit:
                srcname = real
        if srcname is None:
            return 1, 'no source mapping for emitted %s' % emit
        if srcname.endswith('-aliased'):
            srcname = 'model.embed_tokens.weight'
        dtype, rshape, off, nb = data[srcname]
        with open(st_path, 'rb') as f:
            f.seek(off)
            sraw = f.read(nb)
        if dtype == 'BF16':
            continue
        for i in range(0, nb, 4):
            fu = struct.unpack('<I', sraw[i:i + 4])[0]
            fv = struct.unpack('<f', struct.pack('<I', fu))[0]
            hb = struct.unpack('<H', b16[2 * (i // 4): 2 * (i // 4) + 2])[0]
            bv = struct.unpack('<f', struct.pack('<I', hb << 16))[0]
            e = abs(fv - bv)
            if e > maxerr:
                maxerr = e
            cnt += 1
    # bf16 round-to-nearest-even max error is ulp/2 at the largest |w|;
    # for the synthetic band |w| < 2 that is 2^(1-7)/2 = 0.0078125.
    bound = 0.008
    print('check: %d values, max-abs err %.6f (bf16 rne bound %.4f)'
          % (cnt, maxerr, bound))
    if maxerr >= bound:
        return 1, 'max-abs err %.6f >= %.4f bound' % (maxerr, bound)
    return 0, ''


def main(argv):
    pos = [a for a in argv if not a.startswith('--')]
    if len(pos) < 2:
        print(__doc__)
        return 2
    src_dir, out_dir = pos[0], pos[1]
    check = '--check' in argv
    probs = Problems()
    res = convert(src_dir, out_dir, probs)
    if res is None:
        print('real_to_oracle FAILED:')
        for m in probs.msgs:
            print('  -', m)
        return 1
    print('real_to_oracle: %s (%s) -> %s: %d tensors, %d bytes, dims %s, '
          'attention_bias=%s'
          % (res['src'], res['arch'], res['out'], res['tensors'],
             res['bytes'], res['dims'], res['attention_bias']))
    if check:
        rc, msg = do_check(src_dir, out_dir)
        if rc != 0:
            print('check FAILED:', msg)
        return rc
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
