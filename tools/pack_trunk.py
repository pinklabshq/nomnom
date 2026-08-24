#!/usr/bin/env python3
"""pack_trunk - build the page-aligned packed trunk from safetensors shards.

Why this tool exists (AGENTS.md M2):
- verify download PER SHARD: one total hash can be defeated by compensating
  bit flips across shards; per-shard digests cannot.
- assert each layer's tensors are contiguous WITHIN ONE shard, else die:
  a layer smeared across shards cannot become a single streaming run.
- align every run head+tail to the page size so the C ring moves whole pages
  without straddling.

Outputs <prefix>.trunk (binary header + offset table + page-aligned runs)
and <prefix>.offsets.json (receipts: names, shard, sha256, spans).

Trunk layout (little-endian):
  magic b"NNOMTRNK" | u32 version=1 | u32 page | u32 n_runs | u32 pad
  u64 data_start
  n_runs x { i32 layer(-1 ungrouped) | u32 pad | u64 off | u64 len }
  zero padding to data_start
  runs, head+tail page-aligned
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys

MAGIC = b"NNOMTRNK"
VERSION = 1
LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def layer_of(name):
    m = LAYER_RE.search(name)
    return int(m.group(1)) if m else -1


def read_safetensors(path):
    """stdlib reader; returns tensors in FILE ORDER as dicts."""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise SystemExit(f"{path}: too small for safetensors")
        hlen = struct.unpack("<Q", raw)[0]
        meta = json.loads(f.read(hlen).decode("utf-8"))
        data_start = 8 + hlen
    out = []
    for name, info in meta.items():
        if name == "__metadata__":
            continue
        b, e = info["data_offsets"]
        out.append({"name": name, "dtype": info["dtype"],
                    "shape": info["shape"], "off": data_start + b,
                    "len": e - b})
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--page-size", type=int, default=None)
    ap.add_argument("shards", nargs="+")
    args = ap.parse_args(argv)

    if args.page_size:
        page = args.page_size
    elif hasattr(os, "sysconf"):
        page = os.sysconf("SC_PAGESIZE")
    else:
        page = 4096
    if page <= 0 or page & (page - 1):
        raise SystemExit(f"bad page size {page}")
    print(f"page size {page}")

    # ---- receipts first: per-shard digests ---------------------------------
    digests = {}
    for shard in args.shards:
        h = hashlib.sha256()
        with open(shard, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        digests[shard] = h.hexdigest()
        print(f"sha256 {shard} {digests[shard]}")

    # ---- runs from consecutive same-layer tensors within ONE shard ----------
    parsed = []
    for shard in args.shards:
        for t in read_safetensors(shard):
            t["shard"] = shard
            parsed.append(t)

    # ---- runs from consecutive same-layer tensors within ONE shard ----------
    # Real layers must be contiguous inside one shard (die otherwise).
    # Ungrouped tensors (embeddings, norms, lm_head) are resident anyway;
    # each becomes its own run with no adjacency requirement.
    runs = []
    seen_layers_done = set()
    for t in parsed:
        lay = layer_of(t["name"])
        if lay == -1:
            runs.append({"layer": -1, "shard": t["shard"],
                         "tensors": [t], "len": t["len"]})
            continue
        if (runs and runs[-1]["layer"] == lay
                and runs[-1]["shard"] == t["shard"]):
            runs[-1]["tensors"].append(t)
            runs[-1]["len"] += t["len"]
            continue
        # any earlier run of this LAYER (any shard) breaks single-shard contiguity
        if any(rr["layer"] == lay for rr in runs):
            raise SystemExit(
                f"FATAL: layer {lay} re-appears at '{t['name']}' ({t['shard']}) "
                f"after its run was closed - layers must be contiguous in ONE shard")
        runs.append({"layer": lay, "shard": t["shard"], "tensors": [t],
                     "len": t["len"]})

    n_runs = len(runs)
    table_bytes = 32 * n_runs
    data_start = ((32 + table_bytes + page - 1) // page) * page

    out_trunk = args.out_prefix + ".trunk"
    tmp = out_trunk + ".tmp"
    with open(tmp, "wb") as out:
        out.write(MAGIC)
        out.write(struct.pack("<IIII", VERSION, page, n_runs, 0))
        out.write(struct.pack("<Q", data_start))
        off = data_start
        for r in runs:
            # 32-byte entry: layer | pad | off | len | reserved
            out.write(struct.pack("<iIQQQ", r["layer"], 0, off, r["len"], 0))
            r["trunk_off"] = off
            off += ((r["len"] + page - 1) // page) * page   # tail-aligned step
        out.write(b"\x00" * (data_start - (32 + table_bytes)))
        shard_files = {}
        try:
            for r in runs:
                sf = shard_files.setdefault(r["shard"], open(r["shard"], "rb"))
                sf.seek(r["tensors"][0]["off"])
                remaining = r["len"]
                while remaining > 0:
                    chunk = sf.read(min(1 << 20, remaining))
                    if not chunk:
                        raise SystemExit("short shard read during packing")
                    out.write(chunk)
                    remaining -= len(chunk)
                pad = ((r["len"] + page - 1) // page) * page - r["len"]
                if pad:
                    out.write(b"\x00" * pad)
        finally:
            for f in shard_files.values():
                f.close()

    shutil.move(tmp, out_trunk)
    total_bytes = sum(r["len"] for r in runs)
    print(f"wrote {out_trunk}: {n_runs} runs, {total_bytes} payload bytes, "
          f"data_start={data_start}")

    offsets_receipt = {
        "version": VERSION,
        "page": page,
        "runs": [
            {"layer": r["layer"], "shard": r["shard"],
             "sha256": digests[r["shard"]],
             "trunk_off": r["trunk_off"], "len": r["len"],
             "tensors": [{"name": t["name"], "dtype": t["dtype"],
                          "shape": t["shape"]} for t in r["tensors"]]}
            for r in runs
        ],
    }
    receipt_path = args.out_prefix + ".offsets.json"
    with open(receipt_path, "w") as jf:
        json.dump(offsets_receipt, jf, indent=1)
    print(f"wrote {receipt_path} ({n_runs} receipts)")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
