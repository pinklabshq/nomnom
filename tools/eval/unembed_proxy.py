"""Recall of cheap unembedding proxies against the exact NVFP4 unembedding.

Purpose
-------
Decode ends with ``logits = W y``, W the unembedding [V, D] stored as NVFP4.
This script measures, offline, how often a cheap proxy ``P = Y W_p^T`` ranks
a token's true top-1 and its true top-64 inside the proxy's own top-K, so the
exact NVFP4 rows only need to be computed for K candidate tokens.

Inputs
------
``--y PREFIX_y.npy``
    float32 [N, D], the final normed hidden states, one row per token.
``--ids PREFIX_ids_tok.npy``
    optional int32 [N], the token ids; reported, not used for recall.
``--nnq MODEL.nnq``
    the model file.  Its unembedding tensor (2-D, name containing
    ``unembed``, shape [V, D], NVFP4) is read with ``tools/ref/nnq.py`` and
    dequantized to float32 one row chunk at a time; no other tensor is read.
``--n N``
    use the first N rows of ``y`` (default 2048).

Method
------
Exact logits ``Z = Y W^T`` are streamed over vocabulary blocks, keeping only
each row's true top-64 ids, so Z is never held in memory.  Proxies:

- low rank r: randomized SVD of W (Halko et al.: Gaussian test matrix with
  r + 16 columns, 2 power iterations, QR, small SVD), seeded;
  ``P = (Y V_r)(U_r S_r)^T`` without forming ``W_p``; stored size
  ``(V + D) r * 2`` bytes in bf16, for r in {64, 128, 256, 512};
- low bit b: per-row symmetric uniform quantization in blocks of 16 with one
  scale per block, ``scale = max|w| / (2^(b-1) - 0.5)`` and levels
  ``+-(i + 0.5) * scale``; size ``V D b / 8 + V D / 16`` bytes, for
  b in {2, 3, 4}.

For each proxy and K in {16, 64, 256, 1024, 4096} the script reports the
recall of the true top-1 (the true top-1 id inside the proxy's top-K), the
mean recall of the true top-64 set (fraction of the 64 found, at most
``min(1, K/64)``), and how often the proxy's own top-1 equals the true top-1.
Only the ranking is used: no softcap, which is monotonic.

Output
------
A table on stdout: proxy, bytes in MB (1e6 bytes), top-1 agreement, then
``top1/top64`` recall per K.  ``--json OUT`` writes the same numbers with
shapes and stage timings; timings are also printed on stderr as they happen.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_NNQ = "~/models/inkling-2-mini-q4.nnq"
DEFAULT_RANKS = (64, 128, 256, 512)
DEFAULT_BITS = (2, 3, 4)
DEFAULT_KS = (16, 64, 256, 1024, 4096)
TOP_TRUE = 64


def log(msg):
    print(f"unembed_proxy: {msg}", file=sys.stderr, flush=True)


def load_unembed(path, tensor=None, chunk=8192):
    """Dequantize the unembedding tensor of `path` to float32 [V, D], row by row."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ref"))
    import nnq

    f = nnq.Nnq(str(Path(path).expanduser()))
    if tensor is None:
        cands = [n for n, t in f.tensors.items() if len(t["shape"]) == 2 and "unembed" in n]
        if "unembed.weight" in cands:
            tensor = "unembed.weight"
        elif len(cands) == 1:
            tensor = cands[0]
        else:
            raise ValueError(f"{path}: cannot pick the unembedding tensor from {cands}")
    shape = f.tensors[tensor]["shape"]
    V, D = int(shape[0]), int(shape[1])
    W = np.empty((V, D), np.float32)
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        W[r0:r1] = f.tensor(tensor, r0, r1).float().numpy()
    return W, tensor


def randomized_svd(W, rank, seed=0, oversample=16, n_iter=2):
    """Truncated SVD of W [V, D]: (U [V, r], S [r], V [D, r]) with W ~ U S V^T."""
    V, D = W.shape
    rank = int(min(rank, V, D))
    p = int(min(rank + oversample, V, D))
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(W @ rng.standard_normal((D, p), dtype=np.float32), mode="reduced")[0]
    for _ in range(n_iter):
        Z = np.linalg.qr(W.T @ Q, mode="reduced")[0]
        Q = np.linalg.qr(W @ Z, mode="reduced")[0]
    Ub, S, Vt = np.linalg.svd(Q.T @ W, full_matrices=False)
    U = (Q @ Ub[:, :rank]).astype(np.float32)
    return U, S[:rank].astype(np.float32), np.ascontiguousarray(Vt[:rank].T)


def quantize_blocks(W, bits, block=16):
    """Per-row, per-block symmetric uniform quantization, dequantized to float32."""
    V, D = W.shape
    if D % block:
        raise ValueError(f"row length {D} is not a multiple of {block}")
    Wb = W.reshape(V, D // block, block)
    amax = np.abs(Wb).max(axis=2, keepdims=True)
    qmax = np.float32(2 ** (bits - 1) - 0.5)
    scale = np.where(amax > 0, amax / qmax, np.float32(1.0)).astype(np.float32)
    u = np.abs(Wb) / scale
    mag = np.minimum(np.floor(u) + np.float32(0.5), qmax)
    return (np.sign(Wb) * mag * scale).reshape(V, D)


def low_rank_bytes(V, D, rank):
    return int((V + D) * rank * 2)


def low_bit_bytes(V, D, bits):
    return int(V * D * bits / 8 + V * D / 16)


def top_ids(Y, columns, V, kmax, vblock=16384):
    """Top `kmax` ids and values of each row of the [N, V] matrix `columns` yields.

    `columns(v0, v1)` must return the [N, v1 - v0] block of the matrix's
    columns [v0, v1); the running top-kmax is merged block by block, so the
    full [N, V] matrix is never materialized.
    """
    n = Y.shape[0]
    kmax = int(min(kmax, V))
    bv = np.full((n, kmax), -np.inf, np.float32)
    bi = np.zeros((n, kmax), np.int32)
    for v0 in range(0, V, vblock):
        v1 = min(V, v0 + vblock)
        Pb = np.asarray(columns(v0, v1), dtype=np.float32)
        if Pb.shape != (n, v1 - v0):
            raise ValueError(f"columns({v0}, {v1}) returned {Pb.shape}, expected {(n, v1 - v0)}")
        cv = np.concatenate((bv, Pb), axis=1)
        ci = np.concatenate((bi, np.broadcast_to(np.arange(v0, v1, dtype=np.int32), (n, v1 - v0))), axis=1)
        kth = cv.shape[1] - kmax
        keep = np.argpartition(cv, kth, axis=1)[:, kth:]
        bv = np.take_along_axis(cv, keep, axis=1)
        bi = np.take_along_axis(ci, keep, axis=1)
    order = np.argsort(-bv, axis=1, kind="stable")
    return np.take_along_axis(bi, order, axis=1), np.take_along_axis(bv, order, axis=1)


def membership(cand, true, V):
    """[N, k] bool: cand[i, j] is one of the ids in true[i]."""
    n = cand.shape[0]
    base = (np.arange(n, dtype=np.int64) * int(V))[:, None]
    flat_true = (np.sort(true.astype(np.int64), axis=1) + base).reshape(-1)
    cf = (cand.astype(np.int64) + base).reshape(-1)
    pos = np.searchsorted(flat_true, cf)
    hit = np.zeros(cf.size, bool)
    ok = pos < flat_true.size
    hit[ok] = flat_true[pos[ok]] == cf[ok]
    return hit.reshape(cand.shape)


def recall_report(true_ids, cand_ids, V, ks):
    """Recall numbers of one proxy's top-ids [N, kmax] against the true top-ids."""
    n = true_ids.shape[0]
    out = {"top1_agreement": 0.0, "recall_top1": {}, "recall_top64": {}}
    if n == 0:
        for k in ks:
            out["recall_top1"][str(k)] = 0.0
            out["recall_top64"][str(k)] = 0.0
        return out
    t1 = true_ids[:, 0]
    t64 = true_ids[:, :min(TOP_TRUE, true_ids.shape[1])]
    hit1 = cand_ids == t1[:, None]
    hit64 = membership(cand_ids, t64, V)
    out["top1_agreement"] = float(np.mean(cand_ids[:, 0] == t1))
    for k in ks:
        kk = min(int(k), cand_ids.shape[1])
        out["recall_top1"][str(k)] = float(np.mean(hit1[:, :kk].any(axis=1)))
        out["recall_top64"][str(k)] = float(hit64[:, :kk].sum(axis=1).mean() / t64.shape[1])
    return out


def evaluate(y, W, ranks, bits, ks, ids_path=None, seed=0, vblock=16384):
    """Exact top ids and every proxy's recall on y [N, D] against W [V, D]."""
    Y = np.ascontiguousarray(y, dtype=np.float32)
    V, D = W.shape
    if Y.ndim != 2 or Y.shape[1] != D:
        raise ValueError(f"y has shape {Y.shape}, expected [N, {D}]")
    n = Y.shape[0]
    kmax = max(int(k) for k in ks) if ks else TOP_TRUE
    timings = {}
    report = {"shape": {"N": n, "V": V, "D": D}, "proxies": [], "timings": timings}

    if ids_path is not None:
        ids = np.load(ids_path).reshape(-1)
        report["ids"] = {
            "path": str(ids_path),
            "count": int(ids.size),
            "used": int(min(ids.size, n)),
            "dtype": str(ids.dtype),
            "unique": int(np.unique(ids[:n]).size),
            "first": [int(x) for x in ids[:8]],
        }

    t0 = time.perf_counter()
    true_ids, _ = top_ids(Y, lambda v0, v1: Y @ W[v0:v1].T, V, TOP_TRUE, vblock)
    timings["exact_logits_s"] = time.perf_counter() - t0
    log(f"exact top-{TOP_TRUE} ids over {n} rows: {timings['exact_logits_s']:.2f} s")

    for b in bits:
        t0 = time.perf_counter()

        def columns(v0, v1, b=b):
            return Y @ quantize_blocks(W[v0:v1], b).T

        cand, _ = top_ids(Y, columns, V, kmax, vblock)
        timings[f"eval_low_bit_{b}_s"] = time.perf_counter() - t0
        rep = recall_report(true_ids, cand, V, ks)
        rep.update(
            name=f"low_bit {b}-bit",
            kind="low_bit",
            bits=b,
            bytes=low_bit_bytes(V, D, b),
            mb=low_bit_bytes(V, D, b) / 1e6,
        )
        report["proxies"].append(rep)
        log(f"low_bit {b}-bit: {timings[f'eval_low_bit_{b}_s']:.2f} s")

    for rank in ranks:
        rank = int(min(rank, V, D))
        t0 = time.perf_counter()
        U, S, Vr = randomized_svd(W, rank, seed=seed)
        timings[f"svd_r{rank}_s"] = time.perf_counter() - t0
        log(f"randomized SVD rank {rank}: {timings[f'svd_r{rank}_s']:.2f} s")
        t0 = time.perf_counter()
        YV = Y @ Vr
        cand, _ = top_ids(Y, lambda v0, v1: YV @ (U[v0:v1] * S).T, V, kmax, vblock)
        timings[f"eval_low_rank_r{rank}_s"] = time.perf_counter() - t0
        rep = recall_report(true_ids, cand, V, ks)
        rep.update(
            name=f"low_rank r={rank}",
            kind="low_rank",
            rank=rank,
            bytes=low_rank_bytes(V, D, rank),
            mb=low_rank_bytes(V, D, rank) / 1e6,
        )
        report["proxies"].append(rep)
        log(f"low_rank r={rank}: {timings[f'eval_low_rank_r{rank}_s']:.2f} s")
        del U, S, Vr, YV, cand

    return report


def format_table(report, ks):
    head = f"{'proxy':<18}{'MB':>9}{'top1=':>7}" + "".join(f"{'K=' + str(k):>13}" for k in ks)
    lines = [head, " " * 34 + "".join(f"{'1/64':>13}" for _ in ks)]
    for p in report["proxies"]:
        cells = "".join(
            f"{p['recall_top1'][str(k)]:>6.3f}/{p['recall_top64'][str(k)]:<6.3f}" for k in ks
        )
        lines.append(f"{p['name']:<18}{p['mb']:>9.1f}{p['top1_agreement']:>7.3f}{cells}")
    return "\n".join(lines)


def parse_list(text, cast):
    return tuple(cast(x) for x in str(text).split(",") if x.strip())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--y", required=True, help="float32 [N, D] hidden states (.npy)")
    ap.add_argument("--ids", help="optional int32 [N] token ids (.npy), reported only")
    ap.add_argument("--nnq", default=DEFAULT_NNQ, help="model file with the unembedding")
    ap.add_argument("--tensor", help="unembedding tensor name (default: the one containing 'unembed')")
    ap.add_argument("--n", type=int, default=2048, help="use the first N rows of --y")
    ap.add_argument("--ranks", default=",".join(str(r) for r in DEFAULT_RANKS), help="low-rank proxies")
    ap.add_argument("--bits", default=",".join(str(b) for b in DEFAULT_BITS), help="low-bit proxies")
    ap.add_argument("--ks", default=",".join(str(k) for k in DEFAULT_KS), help="top-K values")
    ap.add_argument("--seed", type=int, default=0, help="randomized SVD seed")
    ap.add_argument("--vblock", type=int, default=16384, help="vocabulary block of the logit scans")
    ap.add_argument("--json", help="write the numbers to this path")
    args = ap.parse_args(argv)

    ks = parse_list(args.ks, int)
    ranks = parse_list(args.ranks, int)
    bits = parse_list(args.bits, int)

    y = np.load(args.y, mmap_mode="r")
    if y.ndim != 2:
        ap.error(f"--y must be 2-D, got shape {y.shape}")
    n = min(args.n, y.shape[0])
    if n <= 0:
        ap.error(f"--n {args.n} selects no rows of {y.shape[0]}")
    y = y[:n]

    t0 = time.perf_counter()
    W, tensor = load_unembed(args.nnq, args.tensor)
    load_s = time.perf_counter() - t0
    log(f"unembedding {tensor} {W.shape} dequantized in {load_s:.2f} s")

    report = evaluate(y, W, ranks, bits, ks, ids_path=args.ids, seed=args.seed, vblock=args.vblock)
    report["tensor"] = tensor
    report["nnq"] = args.nnq
    report["timings"] = {"load_unembed_s": load_s, **report["timings"]}
    del W

    print(format_table(report, ks))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=2)
        log(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
