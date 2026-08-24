#!/usr/bin/env python3
"""Generate safetensors fixtures for the M1 gates (stdlib only).

Outputs into <dir>:
  ok.safetensors        valid multi-dtype checkpoint (weird names, metadata,
                        padded header, shuffled keys)
  expected.tsv          ground truth rows: name<TAB>dtype<TAB>shape<TAB>abs_off<TAB>nbytes
  dup/trunc/bad_*.safetensors   negative fixtures - each must be REJECTED loudly
  perf500k.safetensors  500k zero-span tensors: index <1s reading zero weight bytes

Every negative fixture carries a .why file naming what must appear in the
error text, so the C gate checks refusal quality, not just exit codes.
"""
import json
import os
import struct
import sys

DTYPES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F16": 2, "BF16": 2,
    "F32": 4, "I32": 4, "F64": 8, "I64": 8,
}


def pack(header_obj, payload: bytes, pad_to: int = 8):
    hdr = json.dumps(header_obj, separators=(",", ":")).encode()
    pad = (-len(hdr)) % pad_to
    hdr += b" " * pad                      # spec-conformant space padding
    return struct.pack("<Q", len(hdr)) + hdr + payload


def build_ok(path):
    tensors = [
        # (name, dtype, shape, filler bytes count computed from real sizes)
        ("model.embed_tokens.weight", "BF16", [128, 64]),
        ('layer."quoted".weight', "F32", [4]),           # escaped quote in name
        ("model.layers.0.self_attn.q_proj.weight", "BF16", [16, 16]),
        ("model.layers.0.mlp.gate.weight", "F32", [3, 5]),
        ("model.norm.weight", "F32", []),                # scalar tensor
        ("tiny.u8", "U8", [9]),
        ("café.cup", "F16", [2, 2]),                     # raw UTF-8 name
        ("esc\\ape.path", "I32", [2]),                   # backslash in name
        ("model.lm_head.weight_z", "I64", [2, 2]),
    ]
    meta = {"format": "pt", "generator": "gen_st_fixture.py"}
    obj = {}
    off = 0
    truth = []
    body = bytearray()
    obj["__metadata__"] = meta
    for name, dt, shape in tensors:
        nbytes = DTYPES[dt]
        for d in shape:
            nbytes *= d
        obj[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + nbytes]}
        truth.append((name, dt, shape, off, nbytes))
        body += bytes((i * 7 + 3) % 256 for i in range(nbytes))
        off += nbytes
    blob = pack(obj, bytes(body))
    with open(path, "wb") as f:
        f.write(blob)
    data_start = 8 + struct.unpack("<Q", blob[:8])[0]
    with open(os.path.join(os.path.dirname(path), "expected.tsv"), "w") as f:
        for name, dt, shape, o, nb in truth:
            dims = ",".join(str(d) for d in shape) if shape else ""
            abs_off = data_start + o
            f.write(f"{name}\t{dt}\t{dims}\t{abs_off}\t{nb}\n")
    return len(truth)


def write_negative(path, why_substring):
    # .why first - opening the fixture itself with "wb" would truncate it
    with open(path + ".why", "w") as f:
        f.write(why_substring)


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    n = build_ok(os.path.join(outdir, "ok.safetensors"))

    # duplicate tensor name (raw JSON with a repeated key)
    dup_raw = ('{"a.weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}, '
               '"a.weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}').encode()
    blob = pack({}, b"\x00" * 8)[:8] + dup_raw  # length field = len(dup_raw), no padding
    blob = struct.pack("<Q", len(dup_raw)) + dup_raw + b"\x00" * 8
    with open(os.path.join(outdir, "dup.safetensors"), "wb") as f:
        f.write(blob)
    write_negative(os.path.join(outdir, "dup.safetensors"), "duplicate")

    # header length claims beyond EOF
    with open(os.path.join(outdir, "trunc.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", 999999) + b'{"x": ')
    write_negative(os.path.join(outdir, "trunc.safetensors"), "header")

    def neg(name, hdr_text, payload=b"", why="rejected"):
        h = hdr_text.encode()
        pad = (-len(h)) % 8
        h += b" " * pad
        with open(os.path.join(outdir, name), "wb") as f:
            f.write(struct.pack("<Q", len(h)) + h + payload)
        write_negative(os.path.join(outdir, name), why)

    neg("bad_unclosed.safetensors",
        '{"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}',
        b"\x00" * 8, "unterminated")
    neg("bad_dtype.safetensors",
        '{"a": {"dtype": "F16x", "shape": [2], "data_offsets": [0, 8]}}',
        b"\x00" * 8, "dtype")
    neg("bad_negdim.safetensors",
        '{"a": {"dtype": "F32", "shape": [-2], "data_offsets": [0, 8]}}',
        b"\x00" * 8, "non-negative")
    neg("bad_revoffsets.safetensors",
        '{"a": {"dtype": "F32", "shape": [2], "data_offsets": [8, 0]}}',
        b"\x00" * 8, "reversed")
    neg("bad_span.safetensors",
        '{"a": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 4]}}',
        b"\x00" * 8, "span")
    neg("bad_pasteof.safetensors",
        '{"a": {"dtype": "U8", "shape": [1024], "data_offsets": [0, 1024]}}',
        b"\x00" * 8, "beyond")
    neg("bad_missing_dtype.safetensors",
        '{"a": {"shape": [2], "data_offsets": [0, 8]}}',
        b"\x00" * 8, "missing")
    neg("bad_trailing.safetensors",
        '{"a": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}x',
        b"\x00", "garbage")

    # 500k-tensor perf fixture: zero-span U8 keeps the FILE tiny while the
    # HEADER is huge; indexing must still finish <1s and read only the header.
    N = 500_000
    parts = []
    off = 0
    for k in range(N):
        parts.append(f'"blk.{k}.w":{{"dtype":"U8","shape":[0],"data_offsets":[{off},{off}]}}')
    hdr = ("{" + ",".join(parts) + "}").encode()
    with open(os.path.join(outdir, "perf500k.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(hdr)) + hdr)
    with open(os.path.join(outdir, "perf500k.count"), "w") as f:
        f.write(str(N))
    print(f"generated {n}-tensor ok fixture, {len(os.listdir(outdir))} files total")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    main(sys.argv[1])
