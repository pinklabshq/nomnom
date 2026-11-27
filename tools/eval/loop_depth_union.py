"""Expert bytes of loop-core reads: one batched step (every stream at the same pass) against continuous
depth batching (three cohorts at passes 1, 2, 3 sharing each read of a loop layer).

usage: tools/eval/loop_depth_union.py <routes_dump prefix> [trials]
Per loop layer l (6..17), a token's pass-p visit is v = l + 12 (p - 1). For 3n streams (random,
widely spaced token positions standing in for independent requests):
  standard: three reads of layer l (one per pass), each the union of the 3n tokens' experts at that pass
  CDB:      three reads of layer l (one per tick), each the union over cohort A at pass p_A, B at p_B,
            C at p_C, with the passes rotating so every cohort runs every pass once
Both read layer l three times for 3n tokens; the difference is only how many distinct experts each
read covers. Prints the mean distinct experts per read and their ratio, per n.
"""
import json
import sys

import numpy as np

prefix = sys.argv[1]
trials = int(sys.argv[2]) if len(sys.argv) > 2 else 400
ids = np.load(prefix + "_ids.npy")  # [N][48][k]
meta = json.load(open(prefix + "_meta.json"))
vl = meta["visit_layer"]
N = ids.shape[0]
rng = np.random.default_rng(1)
loop_layers = range(6, 18)
pass_visit = {}
for v, l in enumerate(vl):
    if 6 <= l <= 17:
        pass_visit.setdefault(l, []).append(v)
assert all(len(pass_visit[l]) == 3 for l in loop_layers), pass_visit


def experts(toks, visit):
    s = set()
    for t in toks:
        s.update(int(e) for e in ids[t, visit] if e >= 0)
    return s


print(f"{N} tokens, {trials} trials per n")
for n in (1, 2, 3, 4, 5):
    std = cdb = 0.0
    reads = 0
    for _ in range(trials):
        toks = rng.choice(N, size=3 * n, replace=False)
        coh = [toks[0:n], toks[n:2 * n], toks[2 * n:3 * n]]
        for l in loop_layers:
            vs = pass_visit[l]
            for p in range(3):
                std += len(experts(toks, vs[p]))
            for tick in range(3):
                u = set()
                for c in range(3):
                    u |= experts(coh[c], vs[(c + tick) % 3])
                cdb += len(u)
            reads += 3
    print(f"n={n} ({3 * n} streams): distinct experts per loop-layer read, batched {std / reads:.2f}, "
          f"depth-batched {cdb / reads:.2f}, ratio {cdb / std:.3f}")
