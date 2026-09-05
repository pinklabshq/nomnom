#!/usr/bin/env python3
"""ref_quant.py - numpy reference for the MLX-exact affine quantizer.

'gen <outdir>' writes deterministic fixtures (fixed seed):
  <outdir>/index.txt           one 'name N K' per case
  <outdir>/<name>.f32          input weights, row-major f32
  <outdir>/<name>.q4.u32       expected region A, packed uint32 words
  <outdir>/<name>.q4.sb.u32    expected region B, (f16 bias<<16)|f16 scale
  <outdir>/<name>.q8.u8        expected region A, bytes
  <outdir>/<name>.q8.sb.u32    expected region B

The quantizer below is a direct port of MLX affine_quantize
(mlx/backend/metal/kernels/quantized.h) in float32 with
round-to-nearest-even; tests/t_quant.c must reproduce it bit-for-bit.
"""
import os
import struct
import sys

import numpy as np

GROUP = 64


def affine_quantize(w: np.ndarray, bits: int):
    """w: (N, K) float32. Returns (q uint8/int array, scale f32 (N,K/64), bias f32 (N,K/64))."""
    N, K = w.shape
    assert K % GROUP == 0
    ng = K // GROUP
    g = w.reshape(N, ng, GROUP)
    w_max = g.max(axis=-1).astype(np.float32)
    w_min = g.min(axis=-1).astype(np.float32)
    scale = np.maximum((w_max - w_min) / np.float32((1 << bits) - 1),
                       np.float32(1e-7)).astype(np.float32)
    side = np.abs(w_min) > np.abs(w_max)
    scale = np.where(side, scale, -scale).astype(np.float32)
    edge = np.where(side, w_min, w_max).astype(np.float32)
    e_d = edge / scale
    q0 = np.trunc(e_d + np.copysign(np.float32(0.5), e_d)).astype(np.float32)
    q0nz = q0 != 0
    scale2 = np.where(q0nz, edge / q0, scale).astype(np.float32)
    bias = np.where(q0nz, edge, np.float32(0)).astype(np.float32)

    scale_b = np.repeat(scale2, GROUP, axis=1)
    bias_b = np.repeat(bias, GROUP, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = (w - bias_b) / scale_b
        q = np.trunc(d + np.copysign(np.float32(0.5), d)).astype(np.float32)
    q = np.minimum(q, np.float32((1 << bits) - 1))
    q = q.astype(np.int64) & ((1 << bits) - 1)
    return q.reshape(N, K), scale2, bias


def pack_q4(q: np.ndarray) -> np.ndarray:
    """(N,K) values 0..15 -> (N,K/8) uint32 words, value k at bits 4*(k%%8)."""
    N, K = q.shape
    assert K % 8 == 0
    nib = (q.astype(np.uint32) & 0xF).reshape(N, K // 8, 8)
    words = np.zeros((N, K // 8), dtype=np.uint32)
    for j in range(8):
        words |= nib[:, :, j] << np.uint32(4 * j)
    return words


def pack_q8(q: np.ndarray) -> np.ndarray:
    return (q.astype(np.uint32) & 0xFF).astype(np.uint8)


def pack_sb(scale: np.ndarray, bias: np.ndarray) -> np.ndarray:
    s16 = scale.astype(np.float16).view(np.uint16).astype(np.uint32)
    b16 = bias.astype(np.float16).view(np.uint16).astype(np.uint32)
    return (b16 << np.uint32(16)) | s16


def cases():
    rng = np.random.default_rng(20260905)
    # 1. random groups: 1e6 total across magnitudes (the 10^6 gate)
    for mag, cnt in ((0.01, 250000), (1.0, 500000), (100.0, 250000)):
        w = (rng.standard_normal((cnt, GROUP), dtype=np.float32) * np.float32(mag))
        yield f"rand_{mag:g}", w
    # 2. all-equal groups (incl. 0, tiny, huge, -x)
    vals = np.array([0.0, 1.0, -3.5, 1e-30, 1e30, 65504.0, -65504.0, 1234.5],
                    dtype=np.float32)
    w = np.repeat(vals[:, None], GROUP, axis=1).astype(np.float32)
    yield "all_equal", w
    # 3. single outlier: 63 equal + 1 outlier
    rows = [
        [1.0] * 63 + [100.0],
        [-2.0] * 63 + [-500.0],
        [0.0] * 63 + [1e-20],
        [7.25] * 63 + [1e20],
    ]
    yield "outlier", np.array(rows, dtype=np.float32)
    # 4. denormals / subnormals and the 1e-7 scale floor
    w = rng.standard_normal((500, GROUP), dtype=np.float32) * np.float32(1e-38)
    w[100:] = rng.standard_normal((400, GROUP), dtype=np.float32) * np.float32(1e-6)
    yield "denormal", w
    # 5. sign-flip symmetric groups (side selection both ways)
    w = rng.standard_normal((1000, GROUP), dtype=np.float32)
    w[:500] = -np.abs(w[:500]) - np.float32(0.001)   # w_min dominates
    w[500:] = np.abs(w[500:]) + np.float32(0.001)    # w_max dominates
    yield "signflip", w
    # 6. multi-group rows (K=128, 192) to exercise group/word indexing
    w128 = rng.standard_normal((64, 128), dtype=np.float32)
    yield "k128", w128
    w192 = rng.standard_normal((64, 192), dtype=np.float32)
    w192[32:] *= np.float32(50.0)
    yield "k192", w192


def main():
    if len(sys.argv) != 3 or sys.argv[1] != "gen":
        print(__doc__)
        return 2
    outdir = sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    index = []
    for name, w in cases():
        assert w.dtype == np.float32
        N, K = w.shape
        q4, s4, b4 = affine_quantize(w, 4)
        q8, s8, b8 = affine_quantize(w, 8)
        base = os.path.join(outdir, name)
        w.tofile(base + ".f32")
        pack_q4(q4).tofile(base + ".q4.u32")
        pack_sb(s4, b4).tofile(base + ".q4.sb.u32")
        pack_q8(q8).tofile(base + ".q8.u8")
        pack_sb(s8, b8).tofile(base + ".q8.sb.u32")
        index.append(f"{name} {N} {K}")
        print(f"gen {name}: {N}x{K}")
    with open(os.path.join(outdir, "index.txt"), "w") as f:
        f.write("\n".join(index) + "\n")
    print("total groups:", sum(int(r.split()[1]) for r in index))


if __name__ == "__main__":
    main()