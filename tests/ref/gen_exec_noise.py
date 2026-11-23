#!/usr/bin/env python3
"""Noise floor of the bf16 reference for tests/gpu/t_exec_tiny.m.

usage: gen_exec_noise.py CKPT FIXTURE_DIR OUT_DIR [--exact-dequant]

Reruns tools/ref/inkling_ref.py over FIXTURE_DIR/ids.i32 with every projection accumulated in another float32
order: four interleaved slices of the reduction summed separately, as a GPU kernel splits it. Every bf16 rounding
point stays where it is, so the run differs from the fixture only the way an independent correct implementation
does: f32 accumulation order flips an occasional bf16 rounding by one step, and the 48-visit stack amplifies
those flips. Writes logits.f32, router.i32 and visit_h.f32 in the
dump_fixtures.py layout; the engine test requires the engine to stay within a small multiple of this distance."""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "ref"))
from inkling_ref import InklingRef  # noqa: E402


def split_linear(W, x, n=4):
    y = None
    for s in range(n):
        p = F.linear(x[None, s::n], W[:, s::n].contiguous())[0]
        y = p if y is None else y + p
    return y


class InklingRefSplitAcc(InklingRef):
    def lin(self, W, x):
        if self.bf and self.exact and W.dtype == torch.float32:
            return split_linear(W, x.to(torch.bfloat16).float())
        if self.bf:
            return split_linear(W.to(torch.bfloat16).float(), x.to(torch.bfloat16).float())
        return super().lin(W, x)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 3:
        sys.exit(__doc__)
    ckpt, fx, out = args
    torch.set_num_threads(1)
    ids = np.fromfile(os.path.join(fx, "ids.i32"), dtype="<i4").tolist()
    ref = InklingRefSplitAcc(ckpt, exact_dequant="--exact-dequant" in sys.argv)
    logits, tr = ref.run(ids, record=True)
    os.makedirs(out, exist_ok=True)
    logits.astype("<f4").tofile(os.path.join(out, "logits.f32"))
    tr["router_ids"].astype("<i4").tofile(os.path.join(out, "router.i32"))
    tr["h"].astype("<f4").tofile(os.path.join(out, "visit_h.f32"))


if __name__ == "__main__":
    main()
