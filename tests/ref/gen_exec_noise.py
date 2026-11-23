#!/usr/bin/env python3
"""Noise floor and mutants of the bf16 reference for tests/gpu/t_exec_tiny.m.

usage: gen_exec_noise.py CKPT FIXTURE_DIR OUT_DIR [--exact-dequant] [--factor-after-sum] [--mutants DIR]

Reruns tools/ref/inkling_ref.py over FIXTURE_DIR/ids.i32 with every projection accumulated in another float32
order: four interleaved slices of the reduction summed separately, as a GPU kernel splits it. Every bf16 rounding
point stays where it is, so the run differs from the fixture only the way an independent correct implementation
does: f32 accumulation order flips an occasional bf16 rounding by one step, and the 48-visit stack amplifies
those flips. Writes logits.f32, router.i32 and visit_h.f32 in the dump_fixtures.py layout; the engine test requires
the engine to stay within a small multiple of this distance.

--factor-after-sum (with --exact-dequant) multiplies each NVFP4 matrix's factor f into the f32 dot product instead
of into every weight, as the engine's kernels do (docs/inkling2.md §5.2).

--mutants DIR also writes, under DIR/<name>/ in the same layout, the noise run with one deliberate bug each:
  alpha0         no log scaling (τ = 1)
  msg_p1p2       loop messages attend over [P1, P2] of the previous pass instead of [P2, P3]
  window_plus1   local attention keeps W + 1 keys (the extra key gets no relative bias)
  query_offset0  layer l reads attn_queries.l instead of attn_queries.(l-1)
The engine test requires each to land measurably further from the fixture than the noise run does."""
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "ref"))
from inkling_ref import P, InklingRef  # noqa: E402
from nnq import nvfp4_dequant  # noqa: E402

MUTANTS = ("alpha0", "msg_p1p2", "window_plus1", "query_offset0")


def split_linear(W, x, n=4):
    y = None
    for s in range(n):
        p = F.linear(x[None, s::n], W[:, s::n].contiguous())[0]
        y = p if y is None else y + p
    return y


class Scaled:
    """NVFP4 weights e2m1 * block scale, without the matrix factor f: [rows, K], or [n, rows, K] with f [n]."""

    def __init__(self, w, f):
        self.w, self.f = w, f

    def __getitem__(self, i):
        return Scaled(self.w[i], self.f[i])


class InklingRefSplitAcc(InklingRef):
    def __init__(self, *a, factor_after_sum=False, **k):
        super().__init__(*a, **k)
        self.fas = factor_after_sum and self.exact
        self.unscaled = {}

    def lin(self, W, x):
        if isinstance(W, Scaled):
            return split_linear(W.w, x.to(torch.bfloat16).float()) * W.f
        if self.bf and self.exact and W.dtype == torch.float32:
            return split_linear(W, x.to(torch.bfloat16).float())
        if self.bf:
            return split_linear(W.to(torch.bfloat16).float(), x.to(torch.bfloat16).float())
        return super().lin(W, x)

    def lin32(self, W, x):
        if isinstance(W, Scaled):
            return F.linear(x[None], W.w)[0] * W.f
        return super().lin32(W, x)

    def raw(self, name):
        """A dense NVFP4 matrix of a .nnq as Scaled; everything else as the reference reads it."""
        if not self.fas or not hasattr(self.ck, "f"):
            return super().raw(name)
        w = self.unscaled.get(name)
        if w is None:
            n, r0, r1 = self.ck._where(name)
            t = self.ck.f.tensors[n]
            if t["format"] != "nvfp4":
                return super().raw(name)
            K = t["shape"][1]
            r0, r1 = r0 or 0, t["shape"][0] if r1 is None else r1
            codes = self.ck.f._bytes(t["parts"]["data"], r0 * K // 2, (r1 - r0) * K // 2).reshape(r1 - r0, K // 2)
            scales = self.ck.f._bytes(t["parts"]["scales"], r0 * K // 16, (r1 - r0) * K // 16).reshape(r1 - r0, -1)
            w = Scaled(nvfp4_dequant(codes, scales, torch.tensor(1.0), torch.float32),
                       torch.tensor(t["factor"], dtype=torch.float32))
            self.unscaled[name] = w
        return w

    def unembed(self, y, chunk=32768):
        if not self.fas or not hasattr(self.ck, "f") or self.ck.f.tensors["unembed.weight"]["format"] != "nvfp4":
            return super().unembed(y, chunk)
        z = self.R(self.lin(self.raw(P + "unembed.weight"), y))
        return torch.tanh(z / self.cfg.cf) * self.cfg.cf

    def experts(self, l, which, ids):
        if not self.fas:
            return super().experts(l, which, ids)
        if hasattr(self.ck, "experts"):
            f = self.ck.f
            x = f.experts[l]
            if x["format"] != "nvfp4":
                return super().experts(l, which, ids)
            fac = f.tensor(x["factors"])[0 if which == "w13" else 1]
            rows = 2 * self.cfg.I if which == "w13" else self.cfg.D
            cs, ss = x[f"{which}_codes"], x[f"{which}_scales"]
            vals = []
            for e in ids:
                base = x["offset"] + e * x["stride"]
                codes = f._bytes((base + cs[0], cs[1])).reshape(rows, -1)
                scales = f._bytes((base + ss[0], ss[1])).reshape(rows, -1)
                vals.append(nvfp4_dequant(codes, scales, torch.tensor(1.0), torch.float32))
            return Scaled(torch.stack(vals), fac[ids])
        base = f"{P}layers.{l}.mlp.experts.{which}_weight"
        if base + "_amax" not in self.ck:
            return super().experts(l, which, ids)
        W = torch.stack([self.ck.slice(base, e) for e in ids])
        S = torch.stack([self.ck.slice(base + "_scale", e) for e in ids])
        amax, den = self.raw(base + "_amax")[ids], self.raw(base + "_outer_scale_denominator")
        if self.scale_round:
            amax, den = amax.to(torch.bfloat16), den.to(torch.bfloat16)
        codes = W.to(torch.int64)
        vals = self.lut[torch.stack([codes & 15, codes >> 4], -1)].reshape(*W.shape[:2], -1)
        vals = (vals.view(*S.shape, 16) * S.float()[..., None]).reshape(W.shape[0], W.shape[1], -1)
        return Scaled(vals, amax.float() / den.float())


class Mutant(InklingRefSplitAcc):
    def __init__(self, *a, mutant, **k):
        self.mutant = mutant
        super().__init__(*a, **k)
        if mutant == "alpha0":
            self.cfg.alpha = 0.0
        elif mutant == "window_plus1":
            self.cfg.W += 1

    def raw(self, name):
        w = super().raw(name)
        if self.mutant == "window_plus1" and name.endswith("rel_logits_proj.proj"):
            # the bias of the extra key reads a zero column past rel_extent
            w = torch.cat([w, torch.zeros_like(w[:, :1])], 1)
        return w

    def w(self, name):
        m = re.fullmatch(re.escape(P) + r"attn_res\.attn_queries\.(\d+)", name)
        if self.mutant != "query_offset0" or not m:
            return super().w(name)
        n = int(m.group(1))
        q = super().w(f"{P}attn_res.attn_queries.{min(n + 1, self.cfg.L - 2)}")
        if (n + 2) % 6 == 0:
            return q if q.dim() == 2 else q.expand(3, -1)
        return q if q.dim() == 1 else q[0]

    def layer(self, l, st, h, B, msgs, rec):
        if l == self.cfg.LS and msgs is None:
            self.p1 = h
        return super().layer(l, st, h, B, msgs, rec)

    def attnres(self, sources, q):
        if self.mutant == "msg_p1p2" and q.dim() == 2 and q.shape[0] == 4:
            sources = [self.p1, sources[0]]
        return super().attnres(sources, q)


def write(ref, ids, out):
    logits, tr = ref.run(ids, record=True)
    os.makedirs(out, exist_ok=True)
    logits.astype("<f4").tofile(os.path.join(out, "logits.f32"))
    tr["router_ids"].astype("<i4").tofile(os.path.join(out, "router.i32"))
    tr["h"].astype("<f4").tofile(os.path.join(out, "visit_h.f32"))


def main():
    argv = sys.argv[1:]
    mdir = None
    if "--mutants" in argv:
        i = argv.index("--mutants")
        if i + 1 >= len(argv):
            sys.exit(__doc__)
        mdir = argv[i + 1]
        del argv[i:i + 2]
    args = [a for a in argv if not a.startswith("--")]
    if len(args) != 3:
        sys.exit(__doc__)
    ckpt, fx, out = args
    torch.set_num_threads(1)
    ids = np.fromfile(os.path.join(fx, "ids.i32"), dtype="<i4").tolist()
    opts = {"exact_dequant": "--exact-dequant" in argv, "factor_after_sum": "--factor-after-sum" in argv}
    write(InklingRefSplitAcc(ckpt, **opts), ids, out)
    for name in MUTANTS if mdir else ():
        write(Mutant(ckpt, mutant=name, **opts), ids, os.path.join(mdir, name))


if __name__ == "__main__":
    main()
