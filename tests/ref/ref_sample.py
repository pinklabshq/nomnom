#!/usr/bin/env python3
"""ref_sample.py - numpy reference for the CPU sampler (src/sample/sampler.c).

'gen <outdir>' writes deterministic fixtures (fixed seeds):
  <outdir>/index.txt        one case per line:
                            name logits vocab seed temp top_k top_p min_p rep freq pres last_n n_recent n_draws
  <outdir>/<logits>.f32     logits, f32
  <outdir>/<name>.ids.i32   expected ids for n_draws consecutive draws (fresh RNG state per case)
  <outdir>/<name>.recent.i32  initial `recent` window (only when n_recent > 0)

When penalties are on (last_n > 0) each drawn id is appended to `recent` before the
next draw, so the sequence exercises the penalty path with a changing window.

Pipeline (identical in sampler.c and ref_sample.c): penalties → temperature (f32
division) → order by (logit desc, index asc) → top-k → top-p → min-p → softmax →
categorical draw. Every per-element op is IEEE f32, running sums are f64, exp is
exp32() below (the same Cephes polynomial the NEON path evaluates, no FMA), the RNG
is xoshiro256** seeded through splitmix64 and u = (next() >> 11) * 2^-53.
"""
import os
import sys
from dataclasses import dataclass

import numpy as np

F = np.float32
M64 = (1 << 64) - 1


def f32hex(h):
    return F(float.fromhex(h))


LOG2E = f32hex("0x1.715476p+0")
LN2_HI = f32hex("0x1.63p-1")
LN2_LO = f32hex("-0x1.bd0106p-13")
POLY = [f32hex(h) for h in ("0x1.a0d2cep-13", "0x1.6e879cp-10", "0x1.111210p-7",
                             "0x1.555382p-5", "0x1.555554p-3", "0x1p-1")]
EXP_LO = F(-87.3)
EXP_HI = F(88.0)


def exp32(x):
    x = np.asarray(x, dtype=F)
    zero = x < EXP_LO
    x = np.minimum(np.maximum(x, EXP_LO), EXP_HI)
    n = np.rint(x * LOG2E)
    r = x - n * LN2_HI
    r = r - n * LN2_LO
    y = np.full(x.shape, POLY[0], dtype=F)
    for c in POLY[1:]:
        y = y * r + c
    y = (y * (r * r) + r) + F(1.0)
    p2 = ((n.astype(np.int32) + np.int32(127)) << np.int32(23)).view(F)
    y = y * p2
    return np.where(zero, F(0.0), y).astype(F)


def rng_seed(seed):
    z = seed & M64
    st = []
    for _ in range(4):
        z = (z + 0x9e3779b97f4a7c15) & M64
        x = z
        x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & M64
        x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & M64
        st.append(x ^ (x >> 31))
    return st


def rotl(x, k):
    return ((x << k) | (x >> (64 - k))) & M64


def rng_next(s):
    r = (rotl((s[1] * 5) & M64, 7) * 9) & M64
    t = (s[1] << 17) & M64
    s[2] ^= s[0]
    s[3] ^= s[1]
    s[1] ^= s[2]
    s[0] ^= s[3]
    s[2] ^= t
    s[3] = rotl(s[3], 45)
    return r


def rng_u01(s):
    return (rng_next(s) >> 11) * 2.0 ** -53


@dataclass
class Params:
    seed: int
    temp: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    rep: float = 1.0
    freq: float = 0.0
    pres: float = 0.0
    last_n: int = 0

    def __post_init__(self):
        for k in ("temp", "top_p", "min_p", "rep", "freq", "pres"):
            setattr(self, k, float(F(getattr(self, k))))


def apply_penalties(l, p, recent):
    if p.last_n <= 0 or len(recent) == 0:
        return l
    win = np.asarray(recent[-p.last_n:], dtype=np.int64)
    win = win[(win >= 0) & (win < l.shape[0])]
    if win.size == 0:
        return l
    ids, cnt = np.unique(win, return_counts=True)
    v = l[ids]
    if p.rep != 1.0:
        v = np.where(v > F(0), v / F(p.rep), v * F(p.rep)).astype(F)
    v = v - F(p.freq) * cnt.astype(F)
    v = v - F(p.pres)
    out = l.copy()
    out[ids] = v
    return out


def argmax_total(l):
    return int(np.argmax(l))


def prepare(l, p):
    """Everything up to the draw: returns (ids in descending order, f64 cumulative e)."""
    vocab = l.shape[0]
    s = l / F(p.temp)
    order = np.lexsort((np.arange(vocab), -s))
    if 0 < p.top_k < vocab:
        order = order[:p.top_k]
    ss = s[order]
    e = exp32(ss - ss[0])
    if p.top_p < 1.0:
        cum = np.cumsum(e, dtype=np.float64)
        t = np.float64(F(p.top_p)) * cum[-1]
        hit = np.flatnonzero(cum >= t)
        if hit.size:
            order, e = order[:hit[0] + 1], e[:hit[0] + 1]
    if p.min_p > 0.0:
        keep = e >= F(p.min_p) * e[0]
        if keep.any():
            order, e = order[keep], e[keep]
        else:
            order, e = order[:1], e[:1]
    return order, np.cumsum(e, dtype=np.float64)


def draw(order, cum, u):
    tu = u * float(cum[-1])
    hit = np.flatnonzero(cum > tu)
    return int(order[hit[0]]) if hit.size else int(order[-1])


def sample_sequence(l, p, recent_init, n_draws):
    st = rng_seed(p.seed)
    recent = list(recent_init)
    ids = []
    prepared = None
    for _ in range(n_draws):
        if p.temp <= 0.0:
            ids.append(argmax_total(apply_penalties(l, p, recent)))
        else:
            if p.last_n > 0 or prepared is None:
                prepared = prepare(apply_penalties(l, p, recent), p)
            ids.append(draw(prepared[0], prepared[1], rng_u01(st)))
        if p.last_n > 0:
            recent.append(ids[-1])
    return np.asarray(ids, dtype=np.int32)


def logits_sets():
    rng = np.random.default_rng(20260906)
    out = {}

    full = rng.standard_normal(200058, dtype=F) * F(3.0)
    pos = rng.choice(200058, 12, replace=False)
    full[pos] = rng.uniform(12.0, 20.0, 12).astype(F)
    out["full_vocab"] = full

    mid = rng.standard_normal(32000, dtype=F) * F(3.0)
    pos = rng.choice(32000, 6, replace=False)
    mid[pos] = rng.uniform(8.0, 14.0, 6).astype(F)
    out["mid"] = mid

    ties = np.linspace(-3.0, -1.0, 64, dtype=F)
    ties[[3, 9, 20, 21, 40, 63]] = F(2.0)
    ties[[5, 6, 7]] = F(1.5)
    ties[[10, 11]] = F(1.0)
    out["ties"] = ties

    onep = rng.standard_normal(512, dtype=F)
    onep[100] = F(60.0)
    out["onep"] = onep

    out["flat"] = np.zeros(100, dtype=F)

    neginf = rng.standard_normal(256, dtype=F) * F(2.0)
    neginf[rng.choice(256, 100, replace=False)] = F(-np.inf)
    out["neginf"] = neginf

    out["pen"] = rng.standard_normal(4096, dtype=F) * F(2.0)
    out["negl"] = rng.standard_normal(512, dtype=F) - F(10.0)
    return out


def cases():
    P = Params
    yield "full_spec", "full_vocab", P(42, 0.8, 40, 0.95), []
    yield "full_p95", "full_vocab", P(7, 1.0, 0, 0.95), []
    yield "mid_k40", "mid", P(42, 1.0, 40, 0.95), []
    yield "mid_p90", "mid", P(1, 1.5, 0, 0.9), []
    yield "mid_minp", "mid", P(3, 0.8, 0, 1.0, 0.05), []
    yield "mid_alloff", "mid", P(11, 1.2, 0, 1.0, 0.0), []
    yield "mid_bigk", "mid", P(5, 0.7, 200000, 0.9, 0.02), []
    yield "mid_k1", "mid", P(9, 0.8, 1, 0.95), []
    yield "mid_kp_minp", "mid", P(13, 0.9, 100, 0.8, 0.1), []
    yield "ties_k4", "ties", P(2, 1.0, 4, 1.0), []
    yield "ties_p50", "ties", P(2, 1.0, 0, 0.5), []
    yield "ties_k7_p", "ties", P(4, 0.5, 7, 0.99, 0.01), []
    yield "onep_p95", "onep", P(6, 1.0, 0, 0.95), []
    yield "onep_k40", "onep", P(6, 1.0, 40, 0.95), []
    yield "flat_all", "flat", P(8, 1.0, 0, 1.0), []
    yield "neginf_all", "neginf", P(10, 1.0, 0, 1.0), []
    yield "neginf_k200", "neginf", P(10, 0.9, 200, 0.99), []
    yield "pen_full", "pen", P(21, 0.9, 50, 0.95, 0.0, 1.3, 0.5, 0.7, 64), [5, 5, 5, 17, 300, 300, 4095, 0]
    yield "pen_greedy", "pen", P(0, 0.0, 0, 1.0, 0.0, 1.5, 0.2, 0.0, 16), []
    yield "pen_rep", "pen", P(22, 1.0, 0, 0.9, 0.0, 1.5, 0.0, 0.0, 256), [1, 2, 3]
    yield "pen_neg", "negl", P(23, 0.8, 20, 0.9, 0.0, 1.4, 0.1, 0.3, 32), [7, 7, 8]


def main():
    if len(sys.argv) != 3 or sys.argv[1] != "gen":
        print(__doc__)
        return 2
    outdir = sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    sets = logits_sets()
    for name, l in sets.items():
        l.tofile(os.path.join(outdir, name + ".f32"))
    n_draws = 1000
    index = []
    for name, lname, p, recent in cases():
        l = sets[lname]
        ids = sample_sequence(l, p, recent, n_draws)
        ids.tofile(os.path.join(outdir, name + ".ids.i32"))
        if recent:
            np.asarray(recent, dtype=np.int32).tofile(os.path.join(outdir, name + ".recent.i32"))
        index.append(f"{name} {lname} {l.shape[0]} {p.seed} {p.temp!r} {p.top_k} {p.top_p!r} "
                     f"{p.min_p!r} {p.rep!r} {p.freq!r} {p.pres!r} {p.last_n} {len(recent)} {n_draws}")
        print(f"gen {name}: vocab {l.shape[0]}, distinct ids {len(set(ids.tolist()))}, first {ids[0]}")
    with open(os.path.join(outdir, "index.txt"), "w") as f:
        f.write("\n".join(index) + "\n")


if __name__ == "__main__":
    sys.exit(main() or 0)
