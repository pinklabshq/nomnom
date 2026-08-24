#!/usr/bin/env python3
"""M3 fixtures: expert payload blob + table + request traces.

  experts.bin   E contiguous expert payloads (deterministic bf16-ish noise)
  table.tsv     id <TAB> offset <TAB> len
  trace_hot.txt      skewed: most requests hit a few hot ids
  trace_cyclic.txt   round-robin over all ids - LRU's documented death
  trace_flat.txt     uniform random - flattened router usage
"""
import os
import struct
import sys


def lcg(seed):
    x = seed & 0xFFFFFFFF
    while True:
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        yield x


def main(outdir, n_experts=32, expert_kb=16, trace_len=2000):
    os.makedirs(outdir, exist_ok=True)
    expert_len = expert_kb * 1024

    g = lcg(0x4E4F4D33)
    with open(os.path.join(outdir, "experts.bin"), "wb") as f:
        for e in range(n_experts):
            # 4-byte words; keep bytes deterministic and finite-looking
            buf = bytearray()
            for _ in range(expert_len // 4):
                v = next(g)
                buf += struct.pack('<I', v & 0x3FFFFFFF)
            f.write(bytes(buf))
            del buf

    with open(os.path.join(outdir, "table.tsv"), "w") as f:
        for e in range(n_experts):
            f.write(f"{e}\t{e * expert_len}\t{expert_len}\n")

    gen = lcg(777)
    # hot: 80% from ids 0..3, rest uniform
    with open(os.path.join(outdir, "trace_hot.txt"), "w") as f:
        for i in range(trace_len):
            v = next(gen)
            eid = (v % 4) if (v % 10) < 8 else (v >> 3) % n_experts
            f.write(f"{eid}\n")
    # cyclic: strict round-robin kills LRU when capacity < n_experts
    with open(os.path.join(outdir, "trace_cyclic.txt"), "w") as f:
        for i in range(trace_len):
            f.write(f"{i % n_experts}\n")
    # flat: uniform random
    with open(os.path.join(outdir, "trace_flat.txt"), "w") as f:
        for i in range(trace_len):
            f.write(f"{next(gen) % n_experts}\n")

    print(f"m3 fixtures: {n_experts} experts x {expert_kb} KiB, "
          f"{trace_len}-request traces")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    main(sys.argv[1])
