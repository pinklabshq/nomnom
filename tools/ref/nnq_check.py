"""Check the reference's .nnq path against `nomnom convert` output on a (tiny) checkpoint.

Converts CKPT with the nomnom binary twice, --quant native and --quant q4, then:

  native: every tensor the reference reads (dense, fused uq rows, sliced unembed, every expert dequantized in
          f32) comes back bit-identical from the .nnq, and the reference's float32 logits over random tokens are
          bit-identical to the checkpoint's, in the default and the --exact-dequant mode.
  q4:     the reference runs on the requantized weights; max |dlogit| and top-1 agreement against the checkpoint
          are reported, and the run fails only if the logits are not finite or top-1 agreement is below
          Q4_MIN_TOP1.

Usage: nnq_check.py CKPT [--nomnom build/nomnom] [--tokens 24] [--seed 0] [--threads 1]
"""

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inkling_ref import P, Checkpoint, InklingRef  # noqa: E402
from nnq import NnqCheckpoint  # noqa: E402

# A sanity floor, not a quality target. The tiny model's 48 visits amplify weight noise: Gaussian noise of q4's
# size (8.9% rms on the same dense weights) moves its logits by up to 4.5-5.8 and keeps 25-38% of the top-1
# tokens, while a broken reader keeps about none.
Q4_MIN_TOP1 = 0.2


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.contiguous().view(-1).view(torch.uint8),
                                                                      b.contiguous().view(-1).view(torch.uint8))


def check_tensors(ckpt, native):
    hf, nq = Checkpoint(ckpt), NnqCheckpoint(native)
    ref = InklingRef(ckpt, exact_dequant=True)
    vu = ref.cfg.Vu
    bad = []
    n = 0
    for name in sorted(hf.where):
        if not name.startswith(P) or ".mlp.experts." in name:
            continue
        want = hf.get(name)[:vu] if name == P + "unembed.weight" else hf.get(name)
        n += 1
        if name not in nq or not same(nq.get(name), want):
            bad.append(name)
    for l in range(ref.cfg.L):
        for which in ("w13", "w2"):
            for e in range(ref.cfg.E):
                n += 1
                if not same(nq.experts(l, which, [e], torch.float32), ref.experts(l, which, [e])):
                    bad.append(f"layers.{l}.experts.{which}[{e}]")
    print(f"native .nnq: {n - len(bad)}/{n} tensors and expert matrices bit-identical to the checkpoint"
          + (f"; first mismatch {bad[0]}" if bad else ""))
    return not bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--nomnom", default="build/nomnom")
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    with tempfile.TemporaryDirectory() as tmp:
        paths = {}
        for q in ("native", "q4"):
            paths[q] = os.path.join(tmp, f"{q}.nnq")
            subprocess.run([a.nomnom, "convert", a.ckpt, "-o", paths[q], "--quant", q], check=True,
                           stdout=subprocess.DEVNULL)
        ok = check_tensors(a.ckpt, paths["native"])
        vu = InklingRef(a.ckpt).cfg.Vu
        ids = torch.randint(0, vu, (a.tokens,), generator=torch.Generator().manual_seed(a.seed)).tolist()
        print(f"{a.tokens} tokens, seed {a.seed}")
        base = {}
        for exact in (False, True):
            mode = "exact-dequant" if exact else "default"
            base[exact], _ = InklingRef(a.ckpt, exact_dequant=exact).run(ids)
            got, _ = InklingRef(paths["native"], exact_dequant=exact).run(ids)
            eq = np.array_equal(got, base[exact])
            ok &= eq
            print(f"native .nnq vs checkpoint [{mode}]: logits bit-identical {eq} "
                  f"(max|dlogit| {np.abs(got - base[exact]).max():.3e})")
        for exact in (False, True):
            mode = "exact-dequant" if exact else "default"
            got, _ = InklingRef(paths["q4"], exact_dequant=exact).run(ids)
            d = np.abs(got - base[exact])
            top1 = (got.argmax(-1) == base[exact].argmax(-1)).mean()
            ok &= bool(np.isfinite(got).all()) and top1 >= Q4_MIN_TOP1
            print(f"q4 .nnq vs checkpoint [{mode}]: max|dlogit| {d.max():.3f}  mean|dlogit| {d.mean():.3f}  "
                  f"top-1 agreement {top1:.3f} ({int(round(top1 * len(ids)))}/{len(ids)}); "
                  f"|logit| max {np.abs(base[exact]).max():.2f}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
