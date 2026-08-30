#!/usr/bin/env python3
"""A6: Q8 quality investigation (docs/perf/SYSTEM_DESIGN.md section 5 A6).

1. Reproduce KL(bf16-tiled || q8) on q15 from the pinned gate refs: both
   q15_tiled and q15_q8 were captured with the SAME prompt (LCG 0xC0FFEE,
   P=8, probes at gen-steps 0/16/31), so the probe logit files are directly
   comparable - KL(ref=bf16 || cur=q8) per probe.
2. Per-tensor max |err| of our nn_repack_q8_tiles vs llama's
   quantize_row_q8_0 (block-32, scale d=amax/127 stored as f16) on the
   same q15 weights, computed in numpy with BOTH int roundings:
   - our path: lrintf (round-half-even), f32 scale
   - llama: roundf (round-half-away), f16 scale
   The compare shows whether the 0.239 KL is a genuine layout bug, a
   rounding-mode difference, or a f16-scale storage difference.
"""
import json
import math
import os
import struct
import sys

REF = os.path.join(os.path.dirname(__file__), "refs")
os.makedirs(REF, exist_ok=True)

def read_bin(path, n):
    with open(path, "rb") as f:
        return struct.unpack("<%df" % n, f.read(4 * n))

def softmax_kl(ref, cur):
    m = max(ref)
    za = sum(math.exp(x - m) for x in ref)
    m2 = max(cur)
    zb = sum(math.exp(x - m2) for x in cur)
    la = math.log(za) + m
    lb = math.log(zb) + m2
    k = 0.0
    for r, c in zip(ref, cur):
        pa = math.exp(r - la)
        k += pa * ((r - la) - (c - lb))
    return k if k > 0 else 0.0

def maxabs(ref, cur):
    return max(abs(r - c) for r, c in zip(ref, cur))

def part1():
    print("=== A6 part 1: KL(bf16-tiled || q8) on q15 from pinned refs ===")
    for probe in ("0", "16", "31"):
        base = "tests/perf/ref"
        tiled = os.path.join(base, "q15_tiled", f"logits_s_{probe}.bin")
        q8 = os.path.join(base, "q15_q8", f"logits_s_{probe}.bin")
        n = os.path.getsize(tiled) // 4
        a = read_bin(tiled, n)
        b = read_bin(q8, n)
        # sanity: vocabulary scale for context
        print(f"  probe s@{probe}: vocab={n} maxabs={maxabs(a,b):.4f} KL={softmax_kl(a,b):.6f}")

def bf16_bits_to_f32(h):
    return struct.unpack("<f", struct.pack("<I", (h << 16) & 0xFFFFFFFF))[0]

def quant_ours(row):
    """nn_repack_q8_tiles per 32-block: d=amax/127 f32, lrintf (half-even)."""
    out = []
    for b in range(0, len(row), 32):
        blk = row[b:b+32]
        amax = max(abs(x) for x in blk)
        d = amax / 127.0
        if d == 0:
            d = 1e-12
        q = [int(round(x / d)) for x in blk]  # python round = half-even
        q = [max(-128, min(127, v)) for v in q]
        out.append((d, q))
    return out

def quant_llama(row):
    """ggml quantize_row_q8_0: d=amax/127 stored as f16, roundf (half-away)."""
    out = []
    for b in range(0, len(row), 32):
        blk = row[b:b+32]
        amax = max(abs(x) for x in blk)
        d = amax / 127.0
        if d == 0:
            d = 1e-8  # llama uses FLT_MIN ordering; near-zero guard
        # roundf = half away from zero
        def roundf(x):
            return math.floor(x + 0.5) if x >= 0 else math.ceil(x - 0.5)
        q = [max(-128, min(127, int(roundf(x / d)))) for x in blk]
        # store scale as f16 (1 sign, 5 exp, 10 mantissa) - our path keeps f32
        import numpy as np
        d16 = np.float16(d)
        out.append((float(d16), q))
    return out

def part2():
    print("=== A6 part 2: per-tensor max-err, nn_repack_q8_tiles vs llama Q8_0 ===")
    import numpy as np
    mdir = os.path.expanduser("~/models/nomnom/qwen15_out")
    st = os.path.join(mdir, "oracle.safetensors")
    with open(st, "rb") as f:
        n8 = struct.unpack("<Q", f.read(8))[0]
        # header ends at 8 + n8; data offsets are relative to header end
        hdr = json.loads(f.read(n8))
        base = 8 + n8
    # layer 0 tensors of interest
    names = [
        "model.layers.0.attn.q_proj.weight",
        "model.layers.0.attn.o_proj.weight",
        "model.layers.0.experts.0.w1",
        "model.layers.0.experts.0.w2",
        "model.layers.0.experts.0.w3",
    ]
    any_name = list(hdr.keys())[-1]
    print("  sample tensor names present:", any_name)
    def load_halfs(name, nrows):
        """Seek-read only the first nrows rows (in-dim 1536) of a tensor."""
        ti = hdr[name]
        off, ln = ti["data_offsets"]
        row_bytes = 1536 * 2
        want = min(nrows * row_bytes, ln)
        with open(st, "rb") as f:
            f.seek(base + off)
            raw = f.read(want)
        n = want // 2
        return [bf16_bits_to_f32(struct.unpack("<H", raw[i:i+2])[0])
                for i in range(0, len(raw), 2)]
    for name in names:
        if name not in hdr:
            continue
        ln = hdr[name]["data_offsets"][1]
        # in-dim = hidden 1536 for these matrices
        ndim = ln // 2 // 1536
        row_all = load_halfs(name, 4)
        rows = [row_all[i*1536:(i+1)*1536] for i in range(4)]
        worst_ours, worst_llama = 0.0, 0.0
        for r in rows:
            our = quant_ours(r)
            ll = quant_llama(r)
            for (d, q) in our:
                for x, qi in zip(r, q):
                    e = abs((qi * d) - x) / (abs(x) + 1e-9)
                    if e > worst_ours: worst_ours = e
            for (d, q) in ll:
                for x, qi in zip(r, q):
                    e = abs((qi * d) - x) / (abs(x) + 1e-9)
                    if e > worst_llama: worst_llama = e
        print(f"  {name} (outdim={ndim}): worst REL err ours={worst_ours:.6f} "
              f"llama={worst_llama:.6f}")

def part2b():
    print("=== A6 part 2b: rounding-mode ablation (ours-with-roundf, llama-with-lrintf) ===")
    import numpy as np
    mdir = os.path.expanduser("~/models/nomnom/qwen15_out")
    st = os.path.join(mdir, "oracle.safetensors")
    with open(st, "rb") as f:
        n8 = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n8))
        base = 8 + n8
    name = "model.layers.0.experts.0.w1"
    if name not in hdr:
        print("  missing", name); return
    ti = hdr[name]
    off, ln = ti["data_offsets"]
    with open(st, "rb") as f:
        f.seek(base + off)
        raw = f.read(ln)
    row = [bf16_bits_to_f32(struct.unpack("<H", raw[i:i+2])[0]) for i in range(0, len(raw), 2)]
    row4 = row[:4*1536]
    def roundf(x):
        return math.floor(x + 0.5) if x >= 0 else math.ceil(x - 0.5)
    for label, rnd in (("lrintf(half-even)", lambda x: int(round(x))),
                       ("roundf(half-away)", lambda x: int(roundf(x)))):
        errs = []
        for b in range(0, len(row4), 32):
            blk = row4[b:b+32]
            amax = max(abs(x) for x in blk)
            d = amax / 127.0
            if d == 0: d = 1e-12
            for x in blk:
                q = max(-128, min(127, rnd(x / d)))
                e = abs((q * d) - x) / (abs(x) + 1e-9)
                errs.append(e)
        print(f"  gate_proj rows0-3: {label}: max rel err {max(errs):.6f}")

def part3_llama_control():
    """llama.cpp F16-vs-Q8 KL control + cross-engine model match (needs
    /tmp/ll16_*/llq8_* bins from tools/record_llama_logits.sh-style runs
    with the LCG 0xC0FFEE prompt; SKIPS loudly if absent)."""
    import glob
    files = sorted(glob.glob("/tmp/ll16_*_p*.bin"))
    if not files:
        print("=== A6 part 3: llama control - SKIP (no /tmp/ll16_* bins) ===")
        return
    print("=== A6 part 3: llama control + cross-engine ===")
    for f in files:
        q = f.replace("/tmp/ll16_", "/tmp/llq8_")
        if not os.path.exists(q):
            continue
        a = read_bin(f, os.path.getsize(f) // 4)
        b = read_bin(q, os.path.getsize(q) // 4)
        print("  llama F16 vs Q8 %s: maxabs=%.4f KL=%.6f"
              % (os.path.basename(f), maxabs(a, b), softmax_kl(a, b)))

if __name__ == "__main__":
    part1()
    print()
    part2()
    print()
    part2b()
    print()
    part3_llama_control()
