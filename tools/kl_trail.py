#!/usr/bin/env python3
"""kl_trail - quality trail on a NATURAL prompt (Phase C0, plan section 4 C0.2).

Two gate ref dirs captured with the SAME NN_GATE_PROMPT_IDS prompt are
directly comparable (the pinned LCG cases are untouched): per probe,
  KL(ref || cur) in f64 softmax, max |delta logit|, top-1 agreement,
plus the mean over probes. Usage:

  python3 tools/kl_trail.py <ref_dir> <cur_dir> [--probes 0,16,31]

Capture pattern (bf16 authority vs candidate format, same prompt ids):

  NN_GATE_PROMPT_IDS=docs/perf/refs/trail_ids_q15.txt \
    ./build/test_perf_correctness capture ~/models/nomnom/qwen15_out \
    /tmp/trail_q15_bf16 decode <P> <N> 0,16,31

Class-fair external controls come from llama-perplexity --kl-divergence
on the SAME text (commands in docs/perf/phase_c_plan.md C0.2); our bar
(plan C1.6): ours bf16||q4 mean KL <= 1.5x llama F16||Q4_K_M.
Pattern: docs/perf/a6_analysis.py part 1.
"""
import argparse
import math
import os
import struct
import sys

def read_bin(path):
    n = os.path.getsize(path) // 4
    with open(path, "rb") as f:
        return struct.unpack("<%df" % n, f.read(4 * n))

def softmax_kl(ref, cur):
    """KL(ref || cur), f64 softmax - the gate's metric."""
    mr = max(ref)
    mc = max(cur)
    lr = mr + math.log(sum(math.exp(x - mr) for x in ref))
    lc = mc + math.log(sum(math.exp(x - mc) for x in cur))
    k = 0.0
    for r, c in zip(ref, cur):
        pr = math.exp(r - lr)
        k += pr * ((r - lr) - (c - lc))
    return k if k > 0 else 0.0

def top1(ref, cur):
    return 1 if max(range(len(ref)), key=lambda i: ref[i]) \
        == max(range(len(cur)), key=lambda i: cur[i]) else 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref_dir")
    ap.add_argument("cur_dir")
    ap.add_argument("--probes", default="0,16,31")
    a = ap.parse_args()
    probes = [p for p in a.probes.split(",") if p != ""]
    print("kl_trail: ref=%s cur=%s" % (a.ref_dir, a.cur_dir))
    print("  %-10s %12s %12s %8s" % ("probe", "KL(ref||cur)", "max|dlogit|", "top1"))
    kls = []
    agree = 0
    for p in probes:
        rp = os.path.join(a.ref_dir, "logits_s_%s.bin" % p)
        cp = os.path.join(a.cur_dir, "logits_s_%s.bin" % p)
        if not os.path.exists(rp) or not os.path.exists(cp):
            print("  %-10s  (missing - capture both dirs with the same prompt)" % p)
            continue
        ref = read_bin(rp)
        cur = read_bin(cp)
        if len(ref) != len(cur):
            print("  %-10s  (vocab mismatch %d vs %d)" % (p, len(ref), len(cur)))
            continue
        k = softmax_kl(ref, cur)
        mx = max(abs(r - c) for r, c in zip(ref, cur))
        t1 = top1(ref, cur)
        kls.append(k)
        agree += t1
        print("  %-10s %12.6f %12.4f %8s" % (p, k, mx, "yes" if t1 else "NO"))
    if kls:
        print("  mean KL over %d probes: %.6f" % (len(kls), sum(kls) / len(kls)))
    else:
        print("  no comparable probes")
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
