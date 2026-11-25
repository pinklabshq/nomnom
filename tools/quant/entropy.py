#!/usr/bin/env python3
"""Compressibility of the weight bytes in an .nnq q4 file.

    python3 tools/quant/entropy.py [--nnq PATH] [--rows N] [--expert-rows N]
                                  [--experts N] [--group-size N] [--bandwidth GBPS]

Reads the file read-only through tools/ref/nnq.py and prints, per tensor class,
the order-0 entropy of the NVFP4 codes, the order-1 entropy given the previous
code in the row, the entropy given the block's e4m3 scale, the entropy of the
code bytes under 64 KiB block tables, the entropy of the e4m3 scale bytes and of
within-row scale deltas, the zero-code fraction, the mean run length, the
implied best-case bits per weight of a lossless coder, and the bytes per decoded
token it would save. Scale entropies are averaged over per-tensor (per-expert)
tables. bf16 and f32 tensors are measured as raw bytes per byte position; other
formats are counted but skipped. Sampling is deterministic and printed.
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
from nnq import Nnq

NVFP4_BITS = 4.5
BLOCK_BYTES = 1 << 16
BLOCK_TABLE_BYTES = 384


def _h(p):
    p = np.asarray(p, dtype=np.float64)
    if not p.sum():
        return float("nan")
    p = p / p.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _cond(joint):
    joint = np.asarray(joint, dtype=np.float64)
    if not joint.sum():
        return float("nan")
    joint = joint / joint.sum()
    return _h(joint) - _h(joint.sum(axis=1))


def _blocks(nrows, want, max_blocks=4):
    want = min(want, nrows)
    nb = min(max_blocks, max(1, want // 64))
    size = want // nb
    starts = np.linspace(0, nrows - size, nb).round().astype(int)
    return [(int(s), int(s + size)) for s in starts]


class Codes:
    def __init__(self):
        self.hist = np.zeros(16, np.int64)
        self.prev = np.zeros(256, np.int64)
        self.by_scale = np.zeros(4096, np.int64)
        self.byte = np.zeros(256, np.int64)
        self.raw_pos = None
        self.runs = np.zeros(65, np.int64)
        self.n_codes = self.n_scale = self.n_zero = 0
        self.scale_bits = self.delta_bits = self.best_scale_bits = 0.0
        self.block_bits = self.block_bytes = 0

    def add_nvfp4(self, packed, scales, K):
        codes = np.empty((packed.shape[0], K), np.uint8)
        codes[:, 0::2] = packed & 0x0F
        codes[:, 1::2] = packed >> 4
        self.hist += np.bincount(codes.ravel(), minlength=16)
        self.n_codes += codes.size
        self.n_zero += int(np.count_nonzero((codes & 7) == 0))
        flat = packed.ravel()
        self.byte += np.bincount(flat, minlength=256)
        for i in range(0, flat.size, BLOCK_BYTES):
            chunk = flat[i:i + BLOCK_BYTES]
            self.block_bits += _h(np.bincount(chunk, minlength=256)) * chunk.size
            self.block_bytes += chunk.size
        self.prev += np.bincount(
            (codes[:, :-1].astype(np.uint16) * 16 + codes[:, 1:]).ravel(), minlength=256)
        start = np.ones(codes.shape, bool)
        start[:, 1:] = codes[:, 1:] != codes[:, :-1]
        lengths = np.minimum(np.diff(np.append(np.flatnonzero(start.ravel()), codes.size)), 64)
        self.runs += np.bincount(lengths, minlength=65)
        blocks = codes.reshape(codes.shape[0], -1, 16)
        self.by_scale += np.bincount(
            (scales.astype(np.uint16)[:, :, None] * 16 + blocks).ravel(), minlength=4096)
        d = np.diff(scales.astype(np.int16), axis=1)
        hs = _h(np.bincount(scales.ravel(), minlength=256))
        hd = _h(np.bincount((d + 255).ravel(), minlength=511))
        self.scale_bits += hs * scales.size
        self.delta_bits += hd * scales.size
        self.best_scale_bits += min(hs, hd) * scales.size
        self.n_scale += scales.size

    def add_raw(self, data, bpw):
        data = np.asarray(data).reshape(-1, bpw)
        if self.raw_pos is None:
            self.raw_pos = np.zeros((bpw, 256), np.int64)
        for j in range(bpw):
            self.raw_pos[j] += np.bincount(data[:, j], minlength=256)

    def metrics(self):
        h0 = _h(self.hist)
        h1 = _cond(self.prev.reshape(16, 16))
        hc = _cond(self.by_scale.reshape(256, 16))
        hs = self.scale_bits / self.n_scale if self.n_scale else float("nan")
        hd = self.delta_bits / self.n_scale if self.n_scale else float("nan")
        hbest = self.best_scale_bits / self.n_scale if self.n_scale else float("nan")
        hblk = self.block_bits / self.block_bytes if self.block_bytes else float("nan")
        if self.raw_pos is None:
            byte_ent = _h(self.byte)
            raw_bits = float("nan")
        else:
            ents = [_h(row) for row in self.raw_pos]
            byte_ent = sum(ents) / len(ents)
            raw_bits = sum(ents)
        nruns = self.runs.sum()
        return dict(h0=h0, h1=h1, hc=hc, hs=hs, hd=hd, hbest=hbest, hblk=hblk,
                    byte_ent=byte_ent, raw_bits=raw_bits,
                    zero=self.n_zero / self.n_codes if self.n_codes else float("nan"),
                    mean_run=self.n_codes / nruns if nruns else float("nan"),
                    run1=self.runs[1] / nruns if nruns else float("nan"),
                    n_codes=self.n_codes)


def _entry(classes, key, label, kind, bpw=None):
    e = classes.get(key)
    if e is None:
        e = classes[key] = dict(key=key, label=label, kind=kind, bpw=bpw, stats=Codes(),
                                stored=0, per_token=0.0, per_token_weights=0.0, samples=0)
    return e


def _visits(cfg, layer):
    cs, ce = cfg["loop_core_start"], cfg["loop_core_end"]
    return cfg["loop_num_passes"] if cs <= layer < ce else 1


def _layer_of(name):
    return int(name.split(".")[1]) if name.startswith("layers.") else None


def dense_class(name):
    if name == "embed.weight":
        return "embed", "embedding"
    if name == "unembed.weight":
        return "unembed", "unembedding"
    if name.endswith(".mlp.gate.weight"):
        return "router", "router (bf16)"
    if ".controllers." in name:
        return "controllers", "controllers (loop)"
    if name.endswith(".attn.wk_dv.weight"):
        return "attn.k", "attn.k"
    if name.endswith(".attn.wv_dv.weight"):
        return "attn.v", "attn.v"
    if name.endswith(".attn.wo_ud.weight"):
        return "attn.o", "attn.o"
    if name.endswith("sconv.weight_proj"):
        return "sconv", "sconv k/v proj"
    return None


def uq_ranges(cfg):
    H, d, R = cfg["num_attention_heads"], cfg["head_dim"], cfg["d_rel"]
    edges = np.cumsum([0, H * d, H * d, H * R, H])
    return [("attn.q", "attn.q (wq)", 0, int(edges[1])),
            ("attn.gate", "attn.gate (message)", int(edges[1]), int(edges[2])),
            ("attn.rel", "attn.rel+sink", int(edges[2]), int(edges[3]))]


def sample_nvfp4(f, off, scl, row_bytes, scale_bytes, row0, nrows, want):
    base_c = off + row0 * row_bytes
    base_s = scl + row0 * scale_bytes
    bl = _blocks(nrows, want)
    packed = np.concatenate([np.array(f.map[base_c + a * row_bytes: base_c + b * row_bytes])
                             for a, b in bl]).reshape(-1, row_bytes)
    scales = np.concatenate([np.array(f.map[base_s + a * scale_bytes: base_s + b * scale_bytes])
                             for a, b in bl]).reshape(-1, scale_bytes)
    return packed, scales


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nnq", default="~/models/inkling-2-mini-q4.nnq")
    ap.add_argument("--rows", type=int, default=512, help="rows sampled per dense tensor")
    ap.add_argument("--expert-rows", type=int, default=384, help="rows sampled per expert matrix")
    ap.add_argument("--experts", type=int, default=4, help="experts sampled per layer")
    ap.add_argument("--group-size", type=int, default=6, help="layers per expert group")
    ap.add_argument("--bandwidth", type=float, default=260.0, help="decode GB/s for the timing")
    ap.add_argument("--tensor-rate", type=float, default=490.0,
                    help="measured NVFP4 Gweight/s for the timing")
    args = ap.parse_args()

    t_start = time.perf_counter()
    path = os.path.expanduser(args.nnq)
    f = Nnq(path)
    cfg = f.config
    D, I = cfg["hidden_size"], cfg["intermediate_size"]
    L = cfg["num_hidden_layers"]

    classes = {}
    skipped = 0
    unsupported = []
    for name, t in f.tensors.items():
        fmt, shape = t["format"], list(t["shape"])
        rows, cols = shape[0], int(np.prod(shape[1:]))
        parts = t["parts"]
        stored = parts["data"][1] + parts["scales"][1] if fmt == "nvfp4" else parts["data"][1]
        layer = _layer_of(name)
        if name.endswith(".attn.uq_fused") and fmt == "nvfp4":
            K = shape[1]
            for key, label, r0, r1 in uq_ranges(cfg):
                e = _entry(classes, key, label, "nvfp4")
                nrows = r1 - r0
                packed, scales = sample_nvfp4(f, parts["data"][0], parts["scales"][0],
                                              K // 2, K // 16, r0, nrows, args.rows)
                e["stats"].add_nvfp4(packed, scales, K)
                size = nrows * K * 9 / 16
                visits = _visits(cfg, layer)
                e["stored"] += int(size)
                e["per_token"] += size * visits
                e["per_token_weights"] += nrows * K * visits
                e["samples"] += 1
            continue
        cls = dense_class(name)
        if cls is None or fmt not in ("nvfp4", "bf16", "f32"):
            skipped += stored
            if cls is not None:
                unsupported.append(f"{name} ({fmt})")
            continue
        key, label = cls
        visits = _visits(cfg, layer) if layer is not None else 1
        if fmt == "nvfp4":
            e = _entry(classes, key, label, "nvfp4")
            packed, scales = sample_nvfp4(f, parts["data"][0], parts["scales"][0],
                                          cols // 2, cols // 16, 0, rows, args.rows)
            e["stats"].add_nvfp4(packed, scales, cols)
            e["per_token_weights"] += rows * cols * visits
        else:
            bpw = 2 if fmt == "bf16" else 4
            e = _entry(classes, key, label, "raw", bpw)
            bl = _blocks(rows, args.rows)
            data = np.concatenate([np.array(f.map[parts["data"][0] + a * cols * bpw:
                                                  parts["data"][0] + b * cols * bpw])
                                   for a, b in bl]).reshape(-1, bpw)
            e["stats"].add_raw(data, bpw)
            e["per_token_weights"] += rows * cols * visits
        e["stored"] += stored
        e["per_token"] += stored * visits
        e["samples"] += 1

    n_experts = cfg["n_routed_experts"]
    top_k = cfg["num_experts_per_tok"]
    shapes = {"w13": (2 * I, D), "w2": (D, I)}
    for layer in range(L):
        x = f.experts[layer]
        group = layer // args.group_size
        lo = group * args.group_size
        visits = _visits(cfg, layer)
        ids = np.unique((np.linspace(0, n_experts - 1, args.experts).round().astype(int)
                         + layer) % n_experts)
        if x["format"] != "nvfp4":
            spans = sum(x[f"{w}_{p}"][1] for w in shapes for p in ("codes", "scales"))
            skipped += n_experts * spans
            unsupported.append(f"experts layer {layer} ({x['format']})")
            continue
        for which, (nrows, K) in shapes.items():
            e = _entry(classes, f"experts.{which}.g{group}",
                       f"experts.{which} L{lo}-{min(L - 1, lo + args.group_size - 1)}", "nvfp4")
            co, so = x[f"{which}_codes"][0], x[f"{which}_scales"][0]
            rb, sb = K // 2, K // 16
            for ex in ids:
                base = x["offset"] + int(ex) * x["stride"]
                bl = _blocks(nrows, args.expert_rows)
                packed = np.concatenate([np.array(f.map[base + co + a * rb: base + co + b * rb])
                                         for a, b in bl]).reshape(-1, rb)
                scales = np.concatenate([np.array(f.map[base + so + a * sb: base + so + b * sb])
                                         for a, b in bl]).reshape(-1, sb)
                e["stats"].add_nvfp4(packed, scales, K)
            size = nrows * K * 9 / 16
            e["stored"] += int(size * n_experts)
            e["per_token"] += size * top_k * visits
            e["per_token_weights"] += nrows * K * top_k * visits
            e["samples"] += len(ids)

    if "embed" in classes:
        classes["embed"]["per_token"] = 0.0
        classes["embed"]["per_token_weights"] = 0.0

    order = sorted(classes, key=lambda k: (k.startswith("experts"), k))
    metrics = {k: classes[k]["stats"].metrics() for k in order}

    print(f"file      {path}")
    print(f"quant     {f.quant}   tensors {len(f.tensors)}   expert layers {L}   "
          f"experts/token {top_k}/{n_experts}   visits/token "
          f"{sum(_visits(cfg, l) for l in range(L))}")
    print(f"sample    dense {args.rows} rows/tensor, experts {args.experts}/layer x "
          f"{args.expert_rows} rows/matrix; classes pooled, scale tables per tensor/expert")
    print(f"model     bits/wt = best of H0, H1, H(c|s), 64 KiB byte tables "
          f"(+{8 * BLOCK_TABLE_BYTES / BLOCK_BYTES:.3f} bits/byte) + best of H(scale), "
          f"H(dscale) per 16 weights")
    print()
    head = ("class", "n", "codes(M)", "H0", "H1", "H(c|s)", "H(byte)", "H(blk)",
            "P(w=0)", "run", "run=1")
    print("{:<22} {:>4} {:>9} {:>6} {:>6} {:>7} {:>7} {:>7} {:>6} {:>6} {:>6}".format(*head))
    for key in order:
        e, m = classes[key], metrics[key]
        if e["kind"] == "nvfp4":
            print("{:<22} {:>4} {:>9.1f} {:>6.3f} {:>6.3f} {:>7.3f} {:>7.3f} {:>7.3f} "
                  "{:>6.1%} {:>6.3f} {:>6.1%}".format(
                      e["label"], e["samples"], m["n_codes"] / 1e6, m["h0"], m["h1"],
                      m["hc"], m["byte_ent"], m["hblk"], m["zero"], m["mean_run"],
                      m["run1"]))
        else:
            print("{:<22} {:>4} {:>9} {:>6} {:>6} {:>7} {:>7.3f} {:>7} {:>6} {:>6} {:>6}".format(
                e["label"], e["samples"], "-", "-", "-", "-", m["byte_ent"], "-", "-", "-", "-"))

    print()
    head2 = ("class", "H(scale)", "H(dscale)", "bits/wt", "now", "gain", "MB/tok", "save MB/tok")
    print("{:<22} {:>9} {:>9} {:>8} {:>5} {:>7} {:>9} {:>11}".format(*head2))
    total_tok = total_saved = total_stored = total_weights = 0.0
    for key in order:
        e, m = classes[key], metrics[key]
        if e["kind"] == "nvfp4":
            table = 8 * BLOCK_TABLE_BYTES / BLOCK_BYTES
            code = min(m["h0"], m["h1"], m["hc"], m["hblk"] / 2 + table)
            bits = code + m["hbest"] / 16
            now = NVFP4_BITS
            hs, hd = f"{m['hs']:.3f}", f"{m['hd']:.3f}"
        else:
            bits = m["raw_bits"]
            now = e["bpw"] * 8
            hs = hd = "-"
        gain = 1 - bits / now
        save = e["per_token"] * gain
        total_tok += e["per_token"]
        total_saved += save
        total_stored += e["stored"]
        total_weights += e["per_token_weights"]
        print("{:<22} {:>9} {:>9} {:>8.3f} {:>5.2f} {:>6.1%} {:>9.1f} {:>11.1f}".format(
            e["label"], hs, hd, bits, now, gain, e["per_token"] / 1e6, save / 1e6))
    print("{:<22} {:>9} {:>9} {:>8} {:>5} {:>6.1%} {:>9.1f} {:>11.1f}".format(
        "total", "", "", "", "", total_saved / total_tok, total_tok / 1e6, total_saved / 1e6))

    gb = total_tok / 1e9
    ms = gb / args.bandwidth * 1e3
    ms2 = (total_tok - total_saved) / 1e9 / args.bandwidth * 1e3
    gweights = total_weights / 1e9
    ims = gweights / args.tensor_rate * 1e3
    print()
    print(f"streamed  {gb:.2f} GB/token, {gweights:.2f} Gweight/token, "
          f"{total_stored / 2**30:.2f} GiB in classes "
          f"({skipped / 2**20:.1f} MiB in other tensors: norms, taps, clips, queries, "
          f"biases)")
    print(f"limits    {ms:.2f} ms/token at {args.bandwidth:.0f} GB/s, "
          f"{ims:.2f} ms/token at {args.tensor_rate:.0f} Gweight/s")
    print(f"best case {total_saved / 1e6:.0f} MB/token saved, {total_saved / total_tok:.1%} "
          f"of streamed bytes, {ms - ms2:.2f} ms of the {ms:.2f} ms bandwidth time")
    if unsupported:
        print(f"skipped   {len(unsupported)} unsupported tensors, e.g. {unsupported[0]}")
    print(f"runtime   {time.perf_counter() - t_start:.1f} s")


if __name__ == "__main__":
    main()
