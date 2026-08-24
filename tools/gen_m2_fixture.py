#!/usr/bin/env python3
"""M2 fixtures: multi-shard layered checkpoints that pack_trunk.py consumes,
plus negative variants it must REFUSE, plus expected-run ground truth.

  gen_m2_fixture.py DIR            small suite (fast, CI)
  gen_m2_fixture.py --big DIR      192 MiB two-shard trunk source (overlap A/B)

Ground truth expected_runs.json lists every tensor's (layer, order) so the C
gate can verify streamed bytes independently of the packer."""
import json
import os
import struct
import sys


def bf16_bytes(n, seed):
    """Deterministic pseudo-random bf16 patterns (finite range)."""
    import struct as _s
    x = seed & 0xFFFFFFFF
    vals = []
    ap = vals.append
    for _ in range(n):
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        h = (x >> 16) & 0xFFFF
        if (h & 0x7F80) == 0x7F80:
            h ^= 0x4000
        ap(h)
    return _s.pack(f"<{n}H", *vals)


def f32_bytes(n, seed):
    import array
    x = seed & 0xFFFFFFFF
    vals = []
    for _ in range(n):
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        vals.append(((x >> 8) & 0xFFFF) / 65535.0 - 0.5)
    return struct.pack(f"<{n}f", *vals)


def write_st(path, tensors):
    """tensors: list of (name, dtype, shape, payload)."""
    hdr = {}
    off = 0
    body = bytearray()
    for name, dtype, shape, payload in tensors:
        nbytes = len(payload)
        hdr[name] = {"dtype": dtype, "shape": shape,
                     "data_offsets": [off, off + nbytes]}
        body += payload
        off += nbytes
    hb = json.dumps(hdr).encode()
    pad = (-len(hb)) % 8
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb) + pad))
        f.write(hb + b" " * pad)
        f.write(bytes(body))


def build(outdir, big=False):
    os.makedirs(outdir, exist_ok=True)
    # small: CI-fast (~100 KB).  big: ~110 MB payload for overlap A/B.
    n_layers = 13
    hidden = 32 if not big else 512

    def q_rows(): return 64 if not big else 4096
    def mlp_rows(): return 48 if not big else 3072

    truth = []
    shard_a, shard_b = [], []

    # head (ungrouped): embedding + first norm live in shard A
    emb = ("model.embed_tokens.weight", "BF16", [hidden * 4, hidden],
           bf16_bytes(hidden * 4 * hidden, 11))
    norm0 = ("model.norm.weight", "F32", [hidden], f32_bytes(hidden, 12))
    shard_a.append(emb)
    truth.append(("model.embed_tokens.weight", -1))
    if not big:
        shard_a.append(norm0)
        truth.append(("model.norm.weight", -1))

    for L in range(n_layers):
        dest = shard_a if L < 7 else shard_b
        q = (f"model.layers.{L}.self_attn.q_proj.weight", "BF16",
             [q_rows(), hidden], bf16_bytes(q_rows() * hidden, 100 + L))
        m = (f"model.layers.{L}.mlp.down_proj.weight", "BF16",
             [mlp_rows(), hidden], bf16_bytes(mlp_rows() * hidden, 500 + L))
        r = (f"model.layers.{L}.router.weight", "F32", [8],
             f32_bytes(8, 900 + L))
        dest.extend([q, m, r])
        truth.extend([(q[0], L), (m[0], L), (r[0], L)])

    # tail (ungrouped): final norm + lm_head in shard B
    fnorm = ("model.final_norm.weight", "F32", [hidden], f32_bytes(hidden, 77))
    lmh = ("model.lm_head.weight", "BF16", [hidden * 4, hidden],
           bf16_bytes(hidden * 4 * hidden, 78))
    shard_b.append(fnorm)
    truth.append(("model.final_norm.weight", -1))
    shard_b.append(lmh)
    truth.append(("model.lm_head.weight", -1))

    sa = os.path.join(outdir, "shard_a.safetensors")
    sb = os.path.join(outdir, "shard_b.safetensors")
    write_st(sa, shard_a)
    write_st(sb, shard_b)
    with open(os.path.join(outdir, "expected_runs.json"), "w") as f:
        json.dump({"layers": n_layers, "hidden": hidden,
                   "order": [{"name": n, "layer": l} for n, l in truth]},
                  f, indent=1)
    print(f"{outdir}: shard_a={len(shard_a)} shard_b={len(shard_b)} tensors")


def build_negatives(outdir):
    """neg_cross: layer 5 present in BOTH shards (must refuse).
       neg_gap:   layer 4's tensors separated inside ONE shard."""
    small = []
    for L in range(6):
        small.append((f"model.layers.{L}.w", "BF16", [8, 8],
                      bf16_bytes(64, 30 + L)))
    a = small[:6]
    b = [small[5]]                 # duplicate layer 5 in second shard
    write_st(os.path.join(outdir, "neg_cross_a.safetensors"), a)
    write_st(os.path.join(outdir, "neg_cross_b.safetensors"), b)

    g = [
        ("model.layers.4.a", "BF16", [8, 8], bf16_bytes(64, 41)),
        ("model.layers.3.b", "BF16", [8, 8], bf16_bytes(64, 42)),
        ("model.layers.4.c", "BF16", [8, 8], bf16_bytes(64, 43)),
    ]
    write_st(os.path.join(outdir, "neg_gap.safetensors"), g)


def main():
    args = sys.argv[1:]
    big = "--big" in args
    if big:
        args.remove("--big")
    if len(args) != 1:
        print(__doc__)
        return 2
    build(args[0], big)
    if not big:
        build_negatives(args[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
