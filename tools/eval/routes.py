"""Routing statistics for Inkling-2-Mini's mixture-of-experts visits.

Reads the files that ``routes_dump <model> <prefix> --text FILE`` writes, for
one or more prefixes (their tokens are concatenated):

- ``<prefix>_ids.npy`` int32 [N][48][8]: the 8 selected expert ids per token and
  visit, ascending by id.
- ``<prefix>_w.npy`` float32 [N][48][8]: their routing weights in the same
  order, ``route_scale * s_e / sum_selected(s)`` with ``s = sigmoid(logit)``.
- ``<prefix>_z.npy`` float32 [N][48][128]: the router logits of all experts.
- ``<prefix>_meta.json``: ``{"text", "tokens", "window", "visit_layer"}``.

Weights are divided by their visit's sum, so the normalized weights of a visit
sum to 1.  Visits are grouped by layer kind: pre-loop (layers 0-5), loop pass
1, 2 and 3 (layers 6-17, pass = occurrence index of the layer in
``visit_layer``) and post-loop (layers 18-23).

Reports, as tables on stdout and as one JSON object with ``--json``:

1. the mean sorted weight profile w(1) >= ... >= w(8), overall, per visit and
   per group;
2. the mean and 10th percentile of the mass in the top m experts, m = 4..7;
3. the fraction of visits with w(8) < tau * w(1), tau = 0.05, 0.1, 0.2;
4. policy simulations (counting, no model run): fixed top-k, relative and
   absolute weight thresholds and mass prefixes, each with the mean experts
   kept, the mean and 99th percentile of the dropped mass and the fraction of
   visits that drop an expert;
5. per layer, the mean experts kept under the relative tau = 0.1 policy and the
   mean w(8)/w(1);
6. the Jaccard overlap of the selected id sets between loop passes 1, 2 and 3,
   per layer and overall, and the mean number of pass 2 experts also selected
   in pass 1;
7. per layer, 128 x 128 co-selection counts over unordered pairs of experts
   (symmetric, diagonal zero), the top 10 pairs and the share of co-selection
   events held by the highest-count 1% of the 8128 pairs (82 pairs); the
   matrices are in the JSON as nested lists keyed by layer;
8. the sigmoid score gap between the 8th and 9th ranked experts.

The engine selects on ``s + bias``; the bias is not in these files, so the
margin in item 8 ranks by ``s`` alone and is not exactly the engine's cutoff,
and the "8th selected" score is the smallest ``s`` among the ids it picked.
The within-0.01 count is the fraction of visits whose smallest selected ``s``
is less than 0.01 away from the 9th ranked ``s`` in absolute value.
Quantiles sort ascending and take index ``floor(q * (n - 1) + 0.5)``.

Example:

    python3 tools/eval/routes.py ~/models/evals/routes-1 --json routes.json
"""
import argparse
import json
import math
import pathlib

import numpy as np

PRE_MAX_LAYER = 5
POST_MIN_LAYER = 18
GROUPS = ("pre", "pass1", "pass2", "pass3", "post")
TOP_MS = (4, 5, 6, 7)
TAIL_TAUS = (0.05, 0.1, 0.2)
FIXED_KS = (7, 6, 5, 4)
REL_TAUS = (0.05, 0.1, 0.2, 0.3)
ABS_TAUS = (0.02, 0.05, 0.08)
MASS_PS = (0.8, 0.9, 0.95)
CLOSE_MARGIN = 0.01
CHUNK = 2048


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    out = np.empty(z.shape, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def quantile(values, q):
    v = np.sort(np.asarray(values, dtype=np.float64).ravel())
    if v.size == 0:
        return None
    i = int(math.floor(q * float(v.size - 1) + 0.5))
    return float(v[min(max(i, 0), v.size - 1)])


def mean_of(values):
    v = np.asarray(values, dtype=np.float64)
    return float(v.mean()) if v.size else None


def visit_groups(visit_layer):
    groups = []
    seen = {}
    for layer in visit_layer:
        if layer <= PRE_MAX_LAYER:
            groups.append("pre")
        elif layer >= POST_MIN_LAYER:
            groups.append("post")
        else:
            seen[layer] = seen.get(layer, 0) + 1
            groups.append(f"pass{seen[layer]}")
    return groups


def layer_kind(layer):
    if layer <= PRE_MAX_LAYER:
        return "pre"
    if layer >= POST_MIN_LAYER:
        return "post"
    return "loop"


def load_prefix(prefix):
    paths = {
        "ids": f"{prefix}_ids.npy",
        "w": f"{prefix}_w.npy",
        "z": f"{prefix}_z.npy",
        "meta": f"{prefix}_meta.json",
    }
    for path in paths.values():
        if not pathlib.Path(path).exists():
            raise SystemExit(f"{path}: not found")
    meta = json.loads(pathlib.Path(paths["meta"]).read_text())
    visit_layer = [int(layer) for layer in meta.get("visit_layer", [])]
    ids = np.load(paths["ids"])
    w = np.load(paths["w"])
    tokens = int(meta.get("tokens", -1))
    if ids.ndim != 3 or ids.shape[0] != tokens or ids.shape[1] != len(visit_layer):
        raise SystemExit(
            f"{paths['ids']}: shape {ids.shape} does not match meta tokens {tokens} "
            f"and {len(visit_layer)} visits"
        )
    if w.shape != ids.shape:
        raise SystemExit(f"{paths['w']}: shape {w.shape}, the ids are {ids.shape}")
    return {"prefix": prefix, "paths": paths, "meta": meta, "visit_layer": visit_layer, "ids": ids, "w": w}


def margins(prefix, ids):
    z = np.load(f"{prefix}_z.npy", mmap_mode="r")
    if z.ndim != 3 or z.shape[0] != ids.shape[0] or z.shape[1] != ids.shape[1]:
        raise SystemExit(f"{prefix}_z.npy: shape {z.shape}, the ids are {ids.shape}")
    experts = int(z.shape[2])
    if experts <= 9:
        raise SystemExit(f"{prefix}_z.npy: {experts} experts, the margin needs at least 10")
    n, visits = ids.shape[0], ids.shape[1]
    gap = np.empty((n, visits), dtype=np.float64)
    close = np.empty((n, visits), dtype=bool)
    for lo in range(0, n, CHUNK):
        hi = min(n, lo + CHUNK)
        zc = np.asarray(z[lo:hi])
        nine = np.partition(zc, experts - 9, axis=-1)[..., -9:]
        nine.sort(axis=-1)
        s9 = sigmoid(nine[..., 0])
        s8 = sigmoid(nine[..., 1])
        lowest = sigmoid(np.take_along_axis(zc, ids[lo:hi].astype(np.intp), axis=-1)).min(axis=-1)
        gap[lo:hi] = s8 - s9
        close[lo:hi] = np.abs(lowest - s9) < CLOSE_MARGIN
    return gap, close, experts


def keep_count(W, keep):
    keep = np.array(keep, dtype=bool, copy=True)
    keep[:, 0] = True
    count = keep.sum(axis=1).astype(np.int64)
    kept = (W * keep).sum(axis=1)
    return count, kept


def pair_overlap(X, Y):
    return (X[:, :, None] == Y[:, None, :]).sum(axis=(1, 2)).astype(np.float64)


def analyse(prefixes):
    loaded = [load_prefix(prefix) for prefix in prefixes]
    visit_layer = loaded[0]["visit_layer"]
    visits = len(visit_layer)
    selected = int(loaded[0]["ids"].shape[2])
    if selected != 8:
        raise SystemExit(f"{prefixes[0]}: {selected} experts per visit, this report is built for 8")
    for item in loaded[1:]:
        if item["visit_layer"] != visit_layer:
            raise SystemExit(f"{item['prefix']}: visit_layer differs from {loaded[0]['prefix']}")
        if item["ids"].shape[2] != selected:
            raise SystemExit(f"{item['prefix']}: {item['ids'].shape[2]} experts per visit, not {selected}")

    ids = np.concatenate([item["ids"] for item in loaded], axis=0).astype(np.int32)
    w = np.concatenate([item["w"] for item in loaded], axis=0).astype(np.float64)
    n = int(ids.shape[0])

    gaps = []
    closes = []
    experts = 0
    for item in loaded:
        gap, close, e = margins(item["prefix"], item["ids"])
        if experts and e != experts:
            raise SystemExit(f"{item['prefix']}: {e} router logits per visit, not {experts}")
        experts = e
        gaps.append(gap)
        closes.append(close)
    gap = np.concatenate(gaps, axis=0)
    close = np.concatenate(closes, axis=0)

    totals = w.sum(axis=-1, keepdims=True)
    if not np.all(totals > 0):
        raise SystemExit("a visit's routing weights sum to zero")
    ws = np.sort(w / totals, axis=-1)[..., ::-1]
    W = ws.reshape(-1, selected)
    m = W.shape[0]

    vgroup = visit_groups(visit_layer)
    gmask = {g: np.array([x == g for x in vgroup]) for g in GROUPS}

    weight_profile = {
        "overall": [float(x) for x in ws.reshape(-1, selected).mean(axis=0)],
        "per_visit": [[float(x) for x in row] for row in ws.mean(axis=0)],
        "groups": {
            g: (
                [float(x) for x in ws[:, gmask[g], :].reshape(-1, selected).mean(axis=0)]
                if gmask[g].any()
                else None
            )
            for g in GROUPS
        },
    }

    cum = np.cumsum(ws, axis=-1)
    top_mass = {}
    for top in TOP_MS:
        vals = cum[..., top - 1]
        top_mass[str(top)] = {
            "overall": {"mean": mean_of(vals), "p10": quantile(vals, 0.1)},
            "groups": {
                g: {"mean": mean_of(vals[:, gmask[g]]), "p10": quantile(vals[:, gmask[g]], 0.1)}
                for g in GROUPS
            },
        }

    w1 = ws[..., 0]
    ratio = np.divide(ws[..., -1], w1, out=np.zeros_like(w1), where=w1 > 0)
    small_tails = {}
    for tau in TAIL_TAUS:
        small_tails[f"{tau:g}"] = {
            "overall": mean_of(ratio < tau),
            "groups": {g: (mean_of(ratio[:, gmask[g]] < tau) if gmask[g].any() else None) for g in GROUPS},
        }

    flat_cum = np.cumsum(W, axis=1)
    policies = []

    def add_policy(kind, param, count, kept):
        dropped = 1.0 - kept
        policies.append(
            {
                "kind": kind,
                "param": param,
                "mean_kept": float(count.mean()),
                "mean_dropped": float(dropped.mean()),
                "p99_dropped": quantile(dropped, 0.99),
                "frac_dropped_any": float((count < selected).mean()),
            }
        )

    for kk in FIXED_KS:
        add_policy("fixed", f"k={kk}", np.full(m, kk, dtype=np.int64), flat_cum[:, kk - 1].copy())
    for tau in REL_TAUS:
        count, kept = keep_count(W, W >= tau * W[:, :1])
        add_policy("relative", f"tau={tau:g}", count, kept)
    for tau in ABS_TAUS:
        count, kept = keep_count(W, W >= tau)
        add_policy("absolute", f"tau={tau:g}", count, kept)
    for p in MASS_PS:
        reach = flat_cum >= p
        count = np.where(reach.any(axis=1), reach.argmax(axis=1) + 1, selected)
        kept = flat_cum[np.arange(m), count - 1]
        add_policy("mass", f"p={p:g}", count, kept)

    rel_count, _ = keep_count(W, W >= 0.1 * W[:, :1])
    rel_count = rel_count.reshape(n, visits)
    ratio_visit = ratio.reshape(n, visits)
    per_layer = []
    for layer in sorted(set(visit_layer)):
        mask = np.array(visit_layer) == layer
        per_layer.append(
            {
                "layer": int(layer),
                "kind": layer_kind(layer),
                "mean_kept": float(rel_count[:, mask].mean()),
                "mean_w8_w1": float(ratio_visit[:, mask].mean()),
            }
        )

    loop_layers = [layer for layer in sorted(set(visit_layer)) if layer_kind(layer) == "loop"]
    overlap_layers = []
    sums = {"12": 0.0, "23": 0.0, "13": 0.0}
    shared_sum = 0.0
    overlap_count = 0
    for layer in loop_layers:
        pos = [v for v, x in enumerate(visit_layer) if x == layer]
        if len(pos) < 3:
            continue
        first, second, third = (ids[:, p, :] for p in pos[:3])
        i12 = pair_overlap(first, second)
        i23 = pair_overlap(second, third)
        i13 = pair_overlap(first, third)
        j12 = i12 / (2.0 * selected - i12)
        j23 = i23 / (2.0 * selected - i23)
        j13 = i13 / (2.0 * selected - i13)
        overlap_layers.append(
            {
                "layer": int(layer),
                "jaccard_12": float(j12.mean()),
                "jaccard_23": float(j23.mean()),
                "jaccard_13": float(j13.mean()),
                "shared_21": float(i12.mean()),
            }
        )
        sums["12"] += float(j12.sum())
        sums["23"] += float(j23.sum())
        sums["13"] += float(j13.sum())
        shared_sum += float(i12.sum())
        overlap_count += int(i12.size)
    overlap = {
        "layers": overlap_layers,
        "overall": {
            "jaccard_12": sums["12"] / overlap_count if overlap_count else None,
            "jaccard_23": sums["23"] / overlap_count if overlap_count else None,
            "jaccard_13": sums["13"] / overlap_count if overlap_count else None,
            "shared_21": shared_sum / overlap_count if overlap_count else None,
        },
    }

    rows, cols = np.triu_indices(experts, 1)
    pair_total = int(rows.size)
    top_pairs_n = max(1, int(math.ceil(0.01 * pair_total)))
    slot_a, slot_b = np.triu_indices(selected, 1)
    coselection_layers = []
    matrices = {}
    for layer in sorted(set(visit_layer)):
        pos = [v for v, x in enumerate(visit_layer) if x == layer]
        matrix = np.zeros((experts, experts), dtype=np.int64)
        for p in pos:
            sel = ids[:, p, :].astype(np.int64)
            flat = (sel[:, slot_a] * experts + sel[:, slot_b]).ravel()
            matrix += np.bincount(flat, minlength=experts * experts).reshape(experts, experts)
        matrix = matrix + matrix.T
        counts = matrix[rows, cols]
        order = np.argsort(-counts, kind="stable")
        total = int(counts.sum())
        top10 = [[int(rows[j]), int(cols[j]), int(counts[j])] for j in order[:10]]
        coselection_layers.append(
            {
                "layer": int(layer),
                "kind": layer_kind(layer),
                "visits": int(n * len(pos)),
                "observed_pairs": int((counts > 0).sum()),
                "top_1pct_mass": float(counts[order[:top_pairs_n]].sum() / total) if total else None,
                "top_pairs": top10,
            }
        )
        matrices[str(layer)] = matrix.tolist()
    coselection = {
        "pair_total": pair_total,
        "top_1pct_pairs": top_pairs_n,
        "layers": coselection_layers,
        "matrices": matrices,
    }

    margin = {
        "overall": {"mean_gap": mean_of(gap), "p10_gap": quantile(gap, 0.1), "within_0.01": mean_of(close)},
        "groups": {
            g: {
                "mean_gap": mean_of(gap[:, gmask[g]]),
                "p10_gap": quantile(gap[:, gmask[g]], 0.1),
                "within_0.01": mean_of(close[:, gmask[g]]),
            }
            for g in GROUPS
        },
    }

    return {
        "prefixes": list(prefixes),
        "files": {item["prefix"]: [item["paths"][key] for key in ("ids", "w", "z", "meta")] for item in loaded},
        "tokens": n,
        "visits": int(n * visits),
        "visits_per_token": visits,
        "experts": experts,
        "selected": selected,
        "visit_layer": visit_layer,
        "visit_groups": vgroup,
        "weight_profile": weight_profile,
        "top_mass": top_mass,
        "small_tails": small_tails,
        "policies": policies,
        "per_layer": per_layer,
        "overlap": overlap,
        "coselection": coselection,
        "margin": margin,
    }


def fmt(x, digits=4):
    return "-" if x is None else f"{x:.{digits}f}"


def print_table(headers, rows, left=(0,)):
    widths = [max([len(headers[i])] + [len(row[i]) for row in rows]) for i in range(len(headers))]
    for row in [headers] + rows:
        out = []
        for i, cell in enumerate(row):
            out.append(cell.ljust(widths[i]) if i in left else cell.rjust(widths[i]))
        print("  ".join(out).rstrip())


def print_report(r):
    print(
        f"N={r['tokens']} tokens in {len(r['prefixes'])} prefix(es) | visits analysed {r['visits']} "
        f"({r['visits_per_token']} per token) | experts {r['experts']} | selected per visit {r['selected']}"
    )
    print("files:")
    for paths in r["files"].values():
        for path in paths:
            print(f"  {path}")
    print("weights normalized per visit to sum 1; groups: pre, pass1, pass2, pass3, post")
    print("score margin ranks s alone, the engine ranks s + bias")

    ranks = [f"w{i + 1}" for i in range(r["selected"])]
    print("\n1. sorted weight profile, mean normalized weight")
    rows = [["overall"] + [fmt(x) for x in r["weight_profile"]["overall"]]]
    for g in GROUPS:
        vals = r["weight_profile"]["groups"][g]
        rows.append([g] + (["-"] * r["selected"] if vals is None else [fmt(x) for x in vals]))
    print_table(["group"] + ranks, rows)

    print("\nper visit")
    rows = []
    for visit, (layer, group, vals) in enumerate(
        zip(r["visit_layer"], r["visit_groups"], r["weight_profile"]["per_visit"])
    ):
        rows.append([str(visit), str(layer), group] + [fmt(x) for x in vals])
    print_table(["visit", "layer", "group"] + ranks, rows, left=(2,))

    print("\n2. mass in the top m, mean / 10th percentile")
    rows = []
    for name in ("overall",) + GROUPS:
        cells = []
        for top in TOP_MS:
            entry = r["top_mass"][str(top)]["overall" if name == "overall" else "groups"]
            if name != "overall":
                entry = entry[name]
            cells += [fmt(entry["mean"]), fmt(entry["p10"])]
        rows.append([name] + cells)
    headers = ["group"]
    for top in TOP_MS:
        headers += [f"m={top} mean", f"m={top} p10"]
    print_table(headers, rows)

    print("\n3. small tails: fraction of visits with w8 < tau * w1")
    rows = []
    for tau in TAIL_TAUS:
        entry = r["small_tails"][f"{tau:g}"]
        rows.append([f"tau={tau:g}", fmt(entry["overall"])] + [fmt(entry["groups"][g]) for g in GROUPS])
    print_table(["threshold", "overall"] + list(GROUPS), rows)

    print("\n4. policy simulation, per visit")
    rows = [
        [
            entry["kind"],
            entry["param"],
            fmt(entry["mean_kept"], 3),
            fmt(entry["mean_dropped"]),
            fmt(entry["p99_dropped"]),
            fmt(entry["frac_dropped_any"]),
        ]
        for entry in r["policies"]
    ]
    print_table(["policy", "parameter", "mean kept", "mean dropped", "p99 dropped", "visits dropping"], rows,
                left=(0, 1))

    print("\n5. per layer: kept under the relative tau=0.1 policy, and w8/w1")
    rows = [
        [str(entry["layer"]), entry["kind"], fmt(entry["mean_kept"], 3), f"{entry['mean_w8_w1']:.5f}"]
        for entry in r["per_layer"]
    ]
    print_table(["layer", "kind", "mean kept", "w8/w1"], rows, left=(1,))

    print("\n6. overlap between loop passes, Jaccard of the selected id sets")
    rows = [
        [
            str(entry["layer"]),
            fmt(entry["jaccard_12"]),
            fmt(entry["jaccard_23"]),
            fmt(entry["jaccard_13"]),
            fmt(entry["shared_21"], 3),
        ]
        for entry in r["overlap"]["layers"]
    ]
    overall = r["overlap"]["overall"]
    rows.append(
        [
            "overall",
            fmt(overall["jaccard_12"]),
            fmt(overall["jaccard_23"]),
            fmt(overall["jaccard_13"]),
            fmt(overall["shared_21"], 3),
        ]
    )
    print_table(["layer", "1-2", "2-3", "1-3", "2 also in 1"], rows)

    print(f"\n7. co-selection of expert pairs per layer, top {r['coselection']['top_1pct_pairs']} of "
          f"{r['coselection']['pair_total']} pairs")
    rows = [
        [
            str(entry["layer"]),
            entry["kind"],
            str(entry["visits"]),
            str(entry["observed_pairs"]),
            fmt(entry["top_1pct_mass"]),
        ]
        for entry in r["coselection"]["layers"]
    ]
    print_table(["layer", "kind", "visits", "pairs", "top 1% mass"], rows, left=(1,))
    print("top 10 pairs as expert-expert:count")
    for entry in r["coselection"]["layers"]:
        pairs = " ".join(f"{a}-{b}:{c}" for a, b, c in entry["top_pairs"])
        print(f"  layer {entry['layer']:>2}: {pairs}")

    print("\n8. router score margin, 8th vs 9th ranked s, mean / 10th percentile")
    rows = []
    for name in ("overall",) + GROUPS:
        entry = r["margin"]["overall"] if name == "overall" else r["margin"]["groups"][name]
        rows.append([name, f"{entry['mean_gap']:.5f}", f"{entry['p10_gap']:.5f}", fmt(entry["within_0.01"])])
    print_table(["group", "mean gap", "p10 gap", "within 0.01"], rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("prefixes", nargs="+", metavar="PREFIX", help="a routes_dump output prefix")
    parser.add_argument("--json", metavar="OUT.json", help="write every number, including the matrices, to this file")
    args = parser.parse_args(argv)

    report = analyse(args.prefixes)
    print_report(report)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f)
            f.write("\n")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
