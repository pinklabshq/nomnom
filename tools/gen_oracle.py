#!/usr/bin/env python3
"""Generate the SYNTHETIC 13-layer MoE oracle (AGENTS.md M5).

Architecture (decoder-only, causal):
  token embedding                       [256, 128] bf16
  x L=13 layers:
    rmsnorm -> causal single-head attention (q,k,v,o: [128,128]) -> +residual
    rmsnorm -> router [128,8] -> top-2 of 8 experts {w1 [128,192], w2 [192,128]}
  final rmsnorm -> lm_head [128,256] -> argmax (greedy only)

All weights are deterministic seeded bf16. The vocabulary IS bytes: token id
== byte value, so decoded output text is just the raw bytes back.

Outputs into <dir>:
  oracle.safetensors   all weights
  oracle_cfg.json      refuse-to-guess style config (every dimension READ)
"""
import json
import os
import struct
import sys

VOCAB = 256
HIDDEN = 128
LAYERS = 13
EXPERTS = 8
TOP_K = 2
FF = 192


def lcg(seed):
    x = seed & 0xFFFFFFFF
    while True:
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        yield x


def bf16_stream(n, seed):
    """Deterministic bf16 patterns folded finite; small magnitudes so softmax/
    argmax behavior stays sane."""
    g = lcg(seed)
    out = bytearray()
    for _ in range(n):
        v = next(g)
        h = (v >> 17) & 0xFFFF          # ~half the range: smaller values
        if (h & 0x7F80) == 0x7F80:
            h ^= 0x4000
        exp_f = (h >> 7) & 0xFF
        if exp_f > 0x80:                # |w| <= ~2.0 band
            exp_f = 0x80
        elif exp_f < 0x70:              # |w| >= ~1e-9
            exp_f = 0x70
        h = (h & 0x80) | (exp_f << 7) | (h & 0x7F)
        out += struct.pack("<H", h)
    return bytes(out)


def main(outdir, layers=None, hidden=None, vocab=None, experts=None,
          topk=None, ff=None):
    global LAYERS, HIDDEN, VOCAB, EXPERTS, TOP_K, FF
    if layers  is not None: LAYERS  = layers
    if hidden  is not None: HIDDEN  = hidden
    if vocab   is not None: VOCAB   = vocab
    if experts is not None: EXPERTS = experts
    if topk    is not None: TOP_K   = topk
    if ff      is not None: FF      = ff
    os.makedirs(outdir, exist_ok=True)
    hdr = {}
    body = bytearray()
    off = 0
    tensors = [("model.embed_tokens.weight", VOCAB * HIDDEN, 1)]
    for L in range(LAYERS):
        p = f"model.layers.{L}."
        tensors += [
            (p + "attn.q_proj.weight", HIDDEN, HIDDEN),
            (p + "attn.k_proj.weight", HIDDEN, HIDDEN),
            (p + "attn.v_proj.weight", HIDDEN, HIDDEN),
            (p + "attn.o_proj.weight", HIDDEN, HIDDEN),
            (p + "router.weight", EXPERTS * HIDDEN, 1),
        ]
        for e in range(EXPERTS):
            tensors += [
                (p + f"experts.{e}.w1", FF * HIDDEN, 1),
                (p + f"experts.{e}.w2", HIDDEN * FF, 1),
            ]
    tensors.append(("model.final_norm.weight", HIDDEN, 1))
    tensors.append(("model.lm_head.weight", VOCAB * HIDDEN, 1))

    meta_hdr = {}
    g = lcg(0x4E4F4D35)
    for name, n, _unused in tensors:
        # deterministic FNV-1a over the name: python's hash() is salted per
        # process (PYTHONHASHSEED), so fixtures MUST NOT depend on it or the
        # same command regenerates different weights every run (broke the
        # modelbench fnv fingerprint across builds).
        seed = 2166136261
        for ch in name.encode('utf-8'):
            seed ^= ch
            seed = (seed * 16777619) & 0xFFFFFFFF
        raw = bf16_stream(n, seed ^ 0x5EED)
        meta_hdr[name] = {"dtype": "BF16", "shape": [n],
                          "data_offsets": [off, off + len(raw)]}
        body += raw
        off += len(raw)

    hb = json.dumps(meta_hdr).encode()
    pad = (-len(hb)) % 8
    with open(os.path.join(outdir, "oracle.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(hb) + pad))
        f.write(hb + b" " * pad)
        f.write(bytes(body))

    cfg = {
        "model": {
            "dtype": "bf16",
            "hidden_size": HIDDEN,
            "n_layers": LAYERS,
            "vocab_size": VOCAB,
            "eps": 1e-5,
            "tie_word_embeddings": False,
            "moe": {"n_experts": EXPERTS, "top_k": TOP_K,
                    "expert_hidden": FF}
        }
    }
    with open(os.path.join(outdir, "oracle_cfg.json"), "w") as f:
        json.dump(cfg, f, indent=1)

    total_elems = sum(n for _, n, _ in tensors)
    print(f"oracle: {len(tensors)} tensors, {total_elems} elems "
          f"({total_elems * 2} B)")
    return 0


if __name__ == "__main__":
    argv = sys.argv[1:]
    layers = hidden = vocab = experts = topk = ff = None
    pos = []
    i = 0
    while i < len(argv):
        if argv[i] == "--layers" and i + 1 < len(argv):
            layers = int(argv[i + 1]); i += 2
        elif argv[i] == "--hidden" and i + 1 < len(argv):
            hidden = int(argv[i + 1]); i += 2
        elif argv[i] == "--vocab" and i + 1 < len(argv):
            vocab = int(argv[i + 1]); i += 2
        elif argv[i] == "--experts" and i + 1 < len(argv):
            experts = int(argv[i + 1]); i += 2
        elif argv[i] == "--topk" and i + 1 < len(argv):
            topk = int(argv[i + 1]); i += 2
        elif argv[i] == "--ff" and i + 1 < len(argv):
            ff = int(argv[i + 1]); i += 2
        else:
            pos.append(argv[i])
            i += 1
    if not pos:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(pos[0], layers, hidden, vocab, experts, topk, ff))
