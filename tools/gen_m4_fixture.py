#!/usr/bin/env python3
"""M4 fixture: small oracle checkpoint + quantization policy.

Tensors deliberately include fragile classes (norm, embed, lm_head) that the
policy must LOCK at full precision, plus expert tensors for mxfp4."""
import json
import os
import struct
import sys


def lcg(seed):
    x = seed & 0xFFFFFFFF
    while True:
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        yield x


def bf16_stream(n, seed):
    g = lcg(seed)
    out = bytearray()
    for _ in range(n):
        v = next(g)
        h = (v >> 16) & 0xFFFF
        if (h & 0x7F80) == 0x7F80:
            h ^= 0x4000          # inf/nan -> finite
        exp_f = (h >> 7) & 0xFF
        if exp_f > 140:
            exp_f = 140          # |w| <= ~8192
        elif exp_f < 100:
            exp_f = 100          # |w| >= ~2e-8
        h = (h & 0x80) | (exp_f << 7) | (h & 0x7F)
        out += struct.pack("<H", h)
    return bytes(out)


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    tensors = [
        ("model.embed_tokens.weight", 32, 32, 101),   # locked
        ("model.norm.weight",          1, 32, 102),   # locked
        ("model.lm_head.weight",      32, 32, 103),   # locked
        ("model.layers.0.experts.w13", 64, 32, 104),  # mxfp4
        ("model.layers.0.experts.w2",  32, 64, 105),  # mxfp4
    ]
    hdr = {}
    body = bytearray()
    off = 0
    for name, rows, cols, seed in tensors:
        n = rows * cols
        raw = bf16_stream(n, seed)
        hdr[name] = {"dtype": "BF16", "shape": [rows, cols],
                     "data_offsets": [off, off + len(raw)]}
        body += raw
        off += len(raw)
    hb = json.dumps(hdr).encode()
    pad = (-len(hb)) % 8
    with open(os.path.join(outdir, "oracle_src.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(hb) + pad))
        f.write(hb + b" " * pad)
        f.write(bytes(body))

    policy = {"expert_scheme": "mxfp4",
              "lock_patterns": ["norm", "embed", "lm_head", "bias"]}
    with open(os.path.join(outdir, "policy.json"), "w") as f:
        json.dump(policy, f, indent=1)
    print("m4 fixtures written")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    main(sys.argv[1])
