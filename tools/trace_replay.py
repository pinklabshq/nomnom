#!/usr/bin/env python3
"""trace_replay - cache-policy simulator over captured expert traces.

Capture (layer, expert) request traces ONCE, then replay offline at any
capacity under three policies:
  LRU        what the engine ships
  Belady     offline optimal - the CEILING no online policy can beat
  pin+LRU    first P ids pinned, rest LRU (the trunk finding applied to
             experts: determinism beats recency on cyclic scans)

EXPECT flat-zero retention when usage is flattened (uniform router): say so
plainly in the output instead of hiding it (AGENTS.md honest-null-results).

Acceptance check (--check DIR): replays each trace through pure-python LRU
and compares hit/miss/eviction counts against the C engine's stats files
(c_stats_<trace>.txt) produced by tests/test_m3.c - cross-language agreement
THROUGH FILES.

Retention definition used everywhere:
    retention = requested bytes served already-resident / total requested bytes
  For uniform-size experts this equals hits/requests exactly; the gates
  require the count-derived and byte-derived numbers to agree to 1e-9.
"""
import argparse
import json
import os
import sys


def load_table(path):
    table = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) != 3:
                continue
            eid, off, ln = int(parts[0]), int(parts[1]), int(parts[2])
            table[eid] = (off, ln)
    return table


def load_trace(path):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(int(line))
    return out


def replay_lru(trace, capacity):
    resident = {}          # id -> last_use stamp
    clock = 0
    hits = misses = evictions = 0
    hit_bytes = loaded_bytes = 0
    lens = TRACE_LENS      # global set by caller
    for eid in trace:
        clock += 1
        if eid in resident:
            hits += 1
            hit_bytes += lens[eid]
            resident[eid] = clock
        else:
            misses += 1
            loaded_bytes += lens[eid]
            if len(resident) >= capacity:
                victim = min(resident.items(), key=lambda kv: kv[1])[0]
                del resident[victim]
                evictions += 1
            resident[eid] = clock
    return stats(hits, misses, evictions, hit_bytes, loaded_bytes)


def replay_belady(trace, capacity):
    """Offline OPT: on a miss, evict the page whose next use is farthest."""
    next_use = {}
    for i, eid in enumerate(trace):
        next_use.setdefault(eid, []).append(i)
    cursor = {}
    for k in next_use:
        cursor[k] = 0

    def future(idv, from_i):
        lst = next_use[idv]
        j = cursor[idv]
        while j < len(lst) and lst[j] <= from_i:
            j += 1
        cursor[idv] = j
        return lst[j] if j < len(lst) else float("inf")

    resident = {}
    hits = misses = evictions = 0
    hit_bytes = loaded_bytes = 0
    for i, eid in enumerate(trace):
        # advance cursors lazily inside future()
        if eid in resident:
            hits += 1
            hit_bytes += TRACE_LENS[eid]
            continue
        misses += 1
        loaded_bytes += TRACE_LENS[eid]
        if len(resident) >= capacity:
            victim, far = None, -1.0
            for rid in resident:
                d = future(rid, i)
                if d > far:
                    far, victim = d, rid
            del resident[victim]
            evictions += 1
        resident[eid] = True
    return stats(hits, misses, evictions, hit_bytes, loaded_bytes)


def replay_pin_lru(trace, capacity, pin_p):
    pinned = set(range(min(pin_p, capacity)))
    resident = {}
    clock = 0
    hits = misses = evictions = 0
    hit_bytes = loaded_bytes = 0
    for eid in trace:
        clock += 1
        if eid in resident or eid in pinned:
            hits += 1
            hit_bytes += TRACE_LENS[eid]
            if eid in resident:
                resident[eid] = clock
            continue
        misses += 1
        loaded_bytes += TRACE_LENS[eid]
        free = capacity - len(pinned)
        if len(resident) >= max(free, 0):
            victim = min(resident.items(), key=lambda kv: kv[1])[0]
            del resident[victim]
            evictions += 1
        resident[eid] = clock
    return stats(hits, misses, evictions, hit_bytes, loaded_bytes)


def stats(hits, misses, evictions, hit_bytes, loaded_bytes):
    requests = hits + misses
    total_b = hit_bytes + loaded_bytes
    derived = hits / requests if requests else 0.0
    byte_ret = hit_bytes / total_b if total_b else 0.0
    churn = 1.0 - evictions / requests if requests else 0.0
    return {"hits": hits, "misses": misses, "evictions": evictions,
            "derived_retention": derived, "byte_retention": byte_ret,
            "churn": churn}


TRACE_LENS = {}


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", help="fixture dir: table.tsv + *.txt traces")
    ap.add_argument("--capacity", type=int, default=8)
    ap.add_argument("--pin", type=int, default=4)
    ap.add_argument("--check", action="store_true",
                    help="compare python LRU vs C engine c_stats_* files")
    args = ap.parse_args()

    d = args.dir
    global TRACE_LENS
    TRACE_LENS = {k: v[1] for k, v in load_table(os.path.join(d, "table.tsv")).items()}

    failures = 0
    for fname in sorted(os.listdir(d)):
        if not fname.endswith(".txt") or fname.startswith("c_stats"):
            continue
        trace = load_trace(os.path.join(d, fname))
        lru = replay_lru(trace, args.capacity)
        bel = replay_belady(trace, args.capacity)
        pinn = replay_pin_lru(trace, args.capacity, args.pin)

        # acceptance: count-derived and byte-derived retention agree exactly
        for name, st in (("LRU", lru), ("Belady", bel), ("pin+LRU", pinn)):
            if abs(st["derived_retention"] - st["byte_retention"]) > 1e-9:
                print(f"FAIL retention disagreement ({fname} {name}): "
                      f"{st['derived_retention']} vs {st['byte_retention']}")
                failures += 1

        flat_note = ""
        if lru["derived_retention"] < 0.02 and fname.startswith("trace_flat"):
            flat_note = "  <-- usage-flattened: ~zero retention, as predicted"

        print(f"{fname} cap={args.capacity}: "
              f"LRU ret={lru['derived_retention']:.4f} | "
              f"Belady(ceiling) ret={bel['derived_retention']:.4f} | "
              f"pin+LRU ret={pinn['derived_retention']:.4f}"
              f" | churn(LRU)={lru['churn']:.4f}{flat_note}")

        if args.check:
            cpath = os.path.join(d, f"c_stats_{fname}")
            if not os.path.exists(cpath):
                print(f"FAIL missing C stats file {cpath}")
                failures += 1
                continue
            with open(cpath) as cf:
                ch, cm, ce = (int(x) for x in cf.readline().split())
            if (ch, cm, ce) != (lru["hits"], lru["misses"], lru["evictions"]):
                print(f"FAIL C/python LRU disagreement on {fname}: "
                      f"C({ch},{cm},{ce}) vs py({lru['hits']},"
                      f"{lru['misses']},{lru['evictions']})")
                failures += 1
            else:
                print(f"  C engine agrees with python LRU on {fname}: "
                      f"h={ch} m={cm} e={ce}")

    if args.check:
        print("TRACE REPLAY CHECK " + ("GREEN" if failures == 0 else "RED"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
