#!/usr/bin/env python3
"""pack_model - policy-driven mixed precision packer (M4).

THE RECEIPTS ARE THE PRODUCT: every tensor ships its dtype, layout offsets,
payload sha256, provenance (source shard+offset) and MEASURED mean/worst-row
relative error. Fragile classes (norm/embed/lm_head/bias) are LOCKED at full
precision by policy - never silently degraded.

Usage:
  pack_model.py --checkpoint ckpt.safetensors --policy policy.json \\
                --out-prefix out/model
  pack_model.py --verify out/model.pack out/model.manifest.json \\
                ckpt.safetensors

Quantization math mirrors src/core/quant.c bit-for-bit (half-away-from-zero).
"""
import argparse
import hashlib
import json
import math
import os
import struct
import sys

MAGIC = b"NNMOPACK"
VERSION = 1
MX = 32


def read_safetensors(path):
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(hlen).decode("utf-8"))
        data_start = 8 + hlen
    out = []
    for name, info in meta.items():
        if name == "__metadata__":
            continue
        b, e = info["data_offsets"]
        out.append({"name": name, "dtype": info["dtype"],
                    "shape": info["shape"], "off": data_start + b,
                    "nbytes": e - b})
    return out


def bf16_to_f32(raw):
    n = len(raw) // 2
    vals = struct.unpack(f"<{n}H", raw)
    return [struct.unpack("<f", struct.pack("<I", v << 16))[0] for v in vals]


def qround(x):
    """half away from zero - matches qround() in quant.c"""
    return int(x + 0.5) if x >= 0 else -int(-x + 0.5)


def quant_i8(vals):
    mx = max((abs(v) for v in vals), default=0.0)
    s = mx / 127.0
    qs = [qround(v / s) if s > 0 else 0 for v in vals]
    qs = [max(-127, min(127, q)) for q in qs]
    return qs, s


def dequant_i8(qs, s):
    return [q * s for q in qs]


def quant_i4(vals):
    mx = max((abs(v) for v in vals), default=0.0)
    s = mx / 7.0
    qs = [qround(v / s) if s > 0 else 0 for v in vals]
    qs = [max(-7, min(7, q)) for q in qs]
    packed = bytearray((len(qs) + 1) // 2)
    for i, q in enumerate(qs):
        if i % 2 == 0:
            packed[i // 2] |= q & 0xF
        else:
            packed[i // 2] |= (q & 0xF) << 4
    return bytes(packed), qs, s


def dequant_i4_packed(packed, n, s):
    out = []
    for i in range(n):
        b = packed[i // 2]
        v = (b & 0xF) if i % 2 == 0 else (b >> 4)
        if v >= 8:
            v -= 16
        out.append(v * s)
    return out


MX_VAL = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def quant_mxfp4(vals):
    assert len(vals) % MX == 0
    scales = bytearray()
    packed = bytearray(len(vals) // 2)
    qs_all = []
    for blk_i in range(0, len(vals), MX):
        blk = vals[blk_i:blk_i + MX]
        mx = max((abs(v) for v in blk), default=0.0)
        if mx > 0:
            _f, e = math.frexp(mx / 6.0)
            if _f == 0.5:
                e -= 1   # exact power of two: frexp overshoots by 2x
            scale = math.ldexp(1.0, e)
        else:
            scale = 1.0
            e = 0
        scales.append((e + 127) & 0xFF)
        qs = []
        for v in blk:
            av = abs(v / scale)
            code, best = 0, float("inf")
            for c in range(8):
                dd = abs(av - MX_VAL[c])
                if dd < best:
                    best, code = dd, c
            qv = MX_VAL[code]
            qs.append(qv * scale)
            nib = ((1 << 3) if v < 0 else 0) | code
            gi = blk_i + (len(qs) - 1)
            if gi % 2 == 0:
                packed[gi // 2] |= nib
            else:
                packed[gi // 2] |= nib << 4
        qs_all.extend(qs)
    return bytes(scales), bytes(packed)


def dequant_mxfp4(scales, packed, n):
    out = []
    for i in range(n):
        scale = math.ldexp(1.0, scales[i // MX] - 127)
        byte = packed[i // 2]
        nib = (byte & 0xF) if i % 2 == 0 else (byte >> 4)
        mag = MX_VAL[nib & 0x7]
        out.append(-mag * scale if (nib & 0x8) else mag * scale)
    return out


def rel_error(orig, dq):
    """mean per-element relative error, NO epsilon: outlier-driven row
    scales make tiny weights quantize to nothing and those elements show
    ~100% error - exactly what the worst-row receipt must expose.
    Mirrors nn_quant_profile in quant.c exactly."""
    num = 0.0
    den = 0
    for a, b in zip(orig, dq):
        aw = abs(a)
        if aw == 0:
            continue
        num += abs(a - b) / aw
        den += 1
    return num / den if den else 0.0


def profile_rows(vals, rows, cols, scheme):
    nsample = min(rows, 64)
    rels = []
    for si in range(nsample):
        r = si if rows <= nsample else si * rows // nsample
        row = vals[r * cols:(r + 1) * cols]
        if scheme == "i8":
            qs, sc = quant_i8(row)
            dq = dequant_i8(qs, sc)
        elif scheme == "i4":
            packed, qs, sc = quant_i4(row)
            dq = dequant_i4_packed(packed, cols, sc)
        else:
            sa, pk = quant_mxfp4(row)
            dq = dequant_mxfp4(sa, pk, cols)
        rels.append(rel_error(row, dq))
    mean = sum(rels) / len(rels)
    worst = max(rels)
    return mean, worst




def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint")
    ap.add_argument("--policy")
    ap.add_argument("--out-prefix")
    ap.add_argument("--verify", nargs=3)
    args = ap.parse_args(argv)

    if args.verify:
        return verify(args.verify[0], args.verify[1], args.verify[2])

    policy = json.load(open(args.policy))
    expert_scheme = policy.get("expert_scheme", "mxfp4")
    import re as _re
    lock_re = _re.compile("|".join(policy.get("lock_patterns",
                                                   ["norm", "embed", "lm_head", "bias"])))

    tensors = read_safetensors(args.checkpoint)
    records = []
    payload = bytearray()
    names_blob = bytearray()

    for t in tensors:
        with open(args.checkpoint, "rb") as f:
            f.seek(t["off"])
            raw = f.read(t["nbytes"])
        shape = t["shape"]
        rows = shape[0] if len(shape) >= 1 else 1
        cols = 1
        for d in shape[1:]:
            cols *= d
        vals = bf16_to_f32(raw)

        if lock_re.search(t["name"]) or len(shape) < 2:
            # fragile classes stay FULL PRECISION - verbatim bf16 copies
            entry = {"name": t["name"], "dtype": "BF16", "rows": rows,
                     "cols": int(t["nbytes"] / 2), "locked": True,
                     "mean_rel": 0.0, "worst_rel": 0.0}
            body = raw
            aux = b""
            entry["cols"] = int(t["nbytes"] / 2)
        else:
            scheme = expert_scheme
            if scheme not in ("i8", "i4", "mxfp4"):
                raise SystemExit(f"unknown expert_scheme {scheme}")
            if scheme == "mxfp4" and t["nbytes"] % MX:
                raise SystemExit(f"{t['name']}: not block aligned")
            body = bytearray()
            aux = bytearray()
            dt = {"i8": "I8", "i4": "I4", "mxfp4": "MXFP4"}[scheme]
            for r in range(rows):
                row = vals[r * cols:(r + 1) * cols]
                if scheme == "i8":
                    qs, sc = quant_i8(row)
                    aux += struct.pack("<f", sc)
                    body += struct.pack(f"<{len(qs)}b", *qs)
                elif scheme == "i4":
                    pkb, _qs, sc = quant_i4(row)
                    aux += struct.pack("<f", sc)
                    body += pkb
                else:
                    sa, pk = quant_mxfp4(row)
                    aux += sa
                    body += pk
            mean_rel, worst_rel = profile_rows(vals, rows, cols, scheme)
            entry = {"name": t["name"], "dtype": dt, "rows": rows,
                     "cols": cols, "locked": False,
                     "mean_rel": mean_rel, "worst_rel": worst_rel}

        entry["data_off"] = len(payload)
        entry["data_len"] = len(body)
        entry["aux_off"] = len(payload) + len(body)
        entry["aux_len"] = len(aux)
        payload += body + aux
        entry["sha256"] = hashlib.sha256(bytes(body) + aux).hexdigest()
        entry["name_off"] = len(names_blob)
        nb = t["name"].encode()
        names_blob += nb
        entry["name_len"] = len(nb)
        entry["src_shard"] = os.path.basename(args.checkpoint)
        entry["src_off"] = t["off"]
        records.append(entry)

    payload_base = 16 + 70 * len(records) + len(names_blob)  # records are 70B
    out_pack = args.out_prefix + ".pack"
    # Build the pre-payload prefix FIRST so payload_base is measured, never
    # computed from assumptions about struct sizes.
    prefix = bytearray()
    prefix += MAGIC
    prefix += struct.pack("<II", VERSION, len(records))
    for e in records:
        prefix += struct.pack("<BBHHiIIQQQQdd",
                              0, 0,
                              e["name_off"], e["name_len"],
                              e["rows"], e["cols"],
                              e["data_off"], e["data_len"],
                              e["aux_off"], e["aux_len"],
                              e["src_off"], e["mean_rel"], e["worst_rel"])
    prefix += names_blob
    payload_base = len(prefix)
    for e in records:
        e["payload_base"] = payload_base
    with open(out_pack, "wb") as f:
        f.write(bytes(prefix))
        f.write(bytes(payload))   # offsets recorded relative to its start
    manifest = {"version": VERSION, "pack": os.path.basename(out_pack),
                "source": os.path.basename(args.checkpoint),
                "payload_base": payload_base,
                "tensors": records}
    with open(args.out_prefix + ".manifest.json", "w") as jf:
        json.dump(manifest, jf, indent=1)

    n_locked = sum(1 for e in records if e["locked"])
    print(f"packed {len(records)} tensors ({n_locked} locked at full "
          f"precision) -> {out_pack}")
    return 0


def verify(pack_path, manifest_path, checkpoint):
    man = json.load(open(manifest_path))
    blob = open(pack_path, "rb").read()
    failures = 0
    orig = {t["name"]: t for t in read_safetensors(checkpoint)}
    with open(checkpoint, "rb") as f:
        for e in man["tensors"]:
            base = man.get("payload_base", 0)
            lo = base + e["data_off"]
            chunk = blob[lo:lo + e["data_len"] + e["aux_len"]]
            digest = hashlib.sha256(chunk).hexdigest()
            if digest != e["sha256"]:
                print(f"FAIL sha256 '{e['name']}'")
                failures += 1
                continue
            o = orig[e["name"]]
            f.seek(o["off"])
            vals = bf16_to_f32(f.read(o["nbytes"]))
            if e["locked"]:
                continue
            rows, cols = e["rows"], e["cols"]
            mean_rel, worst_rel = profile_rows(vals, rows, cols,
                                               e["dtype"].lower())
            if abs(mean_rel - e["mean_rel"]) > 1e-9 or \
               abs(worst_rel - e["worst_rel"]) > 1e-9:
                print(f"FAIL receipt mismatch '{e['name']}': "
                      f"{mean_rel:.9f}/{worst_rel:.9f} vs manifest "
                      f"{e['mean_rel']:.9f}/{e['worst_rel']:.9f}")
                failures += 1
    print("RECEIPTS " + ("REPRODUCE" if failures == 0 else "MISMATCH"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
