"""Compare llama.cpp's distributions for Inkling-2-Mini with a nomnom ppl reference.

llama.cpp's ``llama-perplexity`` writes the file named by ``--kl-divergence-base``
(when it is run without ``--kl-divergence``) as, in little-endian order:

- ``"_logits_"`` (8 bytes), int32 ``n_ctx``, int32 ``n_vocab``, int32 ``n_chunk``,
  then int32 ``tokens[n_chunk * n_ctx]``.
- per chunk, ``n_ctx - 1 - n_ctx/2`` rows of ``nv = 2*((n_vocab + 1)/2) + 4``
  uint16: two float32 (``scale``, ``min_log_prob``), then one uint16 code per
  vocabulary entry.  The file's log-probability of token ``t`` is
  ``min_log_prob + scale * code[t]``.  ``scale`` is
  ``(max_logit - min_logit) / 65535`` with ``min_logit`` raised to at least
  ``max_logit - 16``, and a code of 0 marks a logit at or below that floor,
  which reconstructs to ``min_log_prob``.

The reference directory is the one written by ``nomnom ppl --save-ref DIR``:

- ``meta.json``: model, text, knobs, tokens (N), rows (R), ctx (C), chunk, topk (K).
- ``ids.i32``: N int32; ``lse.f64`` and ``nll.f64``: R float64.
- ``topk_ids.i32`` and ``topk_logits.f32``: [R][K], each row descending.

nomnom cuts the ids into non-overlapping windows of C tokens from the start
(``for w0 in range(0, N - 1, C)``), each window from an empty context.  Row i of
a window (i = 0 .. L-2) predicts token i+1, and rows are numbered consecutively
across windows.  llama.cpp's chunk k also starts from an empty KV cache and
covers tokens ``k*C .. (k+1)*C`` when the token streams agree.  It scores the
second half only: its row at chunk position ``pos`` (``pos = C/2 .. C-2``)
predicts the token at ``pos + 1``, so it maps to reference row
``k*(C - 1) + pos`` in a full window.  llama.cpp never writes the first half of
a window.  The stored rows are paired per chunk and position; a chunk whose
tokens do not equal ``ids[k*C:(k+1)*C]`` is skipped and reported.  If the file's
tokens are the reference ids shifted by one (llama.cpp prepended a BOS token),
no chunk can be scored, and the tool reports that and stops.

The KL uses the reference's top-K plus one tail bin, exactly as nomnom's ``--kl``
does, with ``lp_i = ref_logit_i - ref_lse`` and ``lq_i = lq[id_i]``:

    kl = sum_i exp(lp_i) (lp_i - lq_i) + p_tail log(p_tail / q_tail)

where ``p_tail = max(0, 1 - sum exp(lp_i))`` and
``q_tail = max(1e-12, 1 - sum exp(lq_i))``; the tail term is dropped when
``p_tail`` is zero.  It is a lower bound on the full KL, tight when the top-K
holds nearly all of the mass, so the mean ``p_tail`` is reported too.  All
arithmetic is float64.  Quantiles sort ascending and take index
``floor(q * (n - 1) + 0.5)``.

llama.cpp's vocabulary may be padded beyond nomnom's 200058 entries; top-1 is
taken over the first 200058 ids (lowest index on ties) and the larger
``n_vocab`` is reported.

The file is several GB, so it is memory-mapped and scored one chunk at a time.

Example:

    python3 tools/eval/llama_kl.py \\
        --logits logits.bin --ref ~/models/evals/ref-q4-99b0ca2/prefill [--json]
"""
import argparse
import json
import math
import pathlib
import struct
import sys

import numpy as np

DEFAULT_VOCAB = 200058
MAGIC = b"_logits_"


def windows(tokens, ctx):
    """The (start, length) of each non-overlapping window of ctx tokens."""
    return [(w0, min(ctx, tokens - w0)) for w0 in range(0, tokens - 1, ctx)]


def row_offsets(tokens, ctx):
    """The first reference row index of each window."""
    offsets = []
    total = 0
    for _, length in windows(tokens, ctx):
        offsets.append(total)
        total += length - 1
    return offsets


def quantile(values, q):
    """nomnom's quantile: sort ascending, take index floor(q * (n - 1) + 0.5)."""
    v = np.sort(np.asarray(values, dtype=np.float64))
    i = int(math.floor(q * float(v.size - 1) + 0.5))
    return float(v[min(max(i, 0), v.size - 1)])


def load_ref(directory):
    """Read a nomnom reference directory into a meta dict and numpy arrays."""
    directory = pathlib.Path(directory).expanduser()
    meta = json.loads((directory / "meta.json").read_text())
    rows = int(meta["rows"])
    topk = int(meta["topk"])
    ref = {
        "meta": meta,
        "ids": np.fromfile(directory / "ids.i32", dtype="<i4"),
        "lse": np.fromfile(directory / "lse.f64", dtype="<f8"),
        "nll": np.fromfile(directory / "nll.f64", dtype="<f8"),
        "topk_ids": np.fromfile(directory / "topk_ids.i32", dtype="<i4").reshape(rows, topk),
        "topk_logits": np.fromfile(directory / "topk_logits.f32", dtype="<f4").reshape(rows, topk),
    }
    tokens = int(meta["tokens"])
    if ref["ids"].size != tokens:
        raise SystemExit(f"{directory}/ids.i32 holds {ref['ids'].size} ids, not {tokens}")
    for name in ("lse", "nll"):
        if ref[name].size != rows:
            raise SystemExit(f"{directory}/{name}.f64 holds {ref[name].size} rows, not {rows}")
    return ref


class Logits:
    """Header, tokens and memory-mapped rows of a llama-perplexity logits file."""

    def __init__(self, path):
        self.path = pathlib.Path(path).expanduser()
        with open(self.path, "rb") as f:
            head = f.read(20)
        if len(head) != 20 or head[:8] != MAGIC:
            raise SystemExit(f"{self.path}: not a llama-perplexity logits file")
        _, self.n_ctx, self.n_vocab, self.n_chunk = struct.unpack("<8siii", head)
        if self.n_ctx < 2 or self.n_vocab < 1 or self.n_chunk < 1:
            raise SystemExit(
                f"{self.path}: bad header n_ctx={self.n_ctx} n_vocab={self.n_vocab} n_chunk={self.n_chunk}"
            )
        ntokens = self.n_chunk * self.n_ctx
        self.tokens = np.fromfile(self.path, dtype="<i4", count=ntokens, offset=20)
        if self.tokens.size != ntokens:
            raise SystemExit(f"{self.path}: truncated token table")
        self.first = self.n_ctx // 2
        self.nrows = self.n_ctx - 1 - self.first
        self.nv = 2 * ((self.n_vocab + 1) // 2) + 4
        data = 20 + 4 * ntokens
        need = data + self.n_chunk * self.nrows * self.nv * 2
        size = self.path.stat().st_size
        if size != need:
            raise SystemExit(
                f"{self.path}: {size} bytes, but the header implies {need} "
                f"({self.n_chunk} chunks of {self.nrows} rows of {self.nv} uint16)"
            )
        self.data = np.memmap(self.path, dtype="<u2", mode="r", offset=data, shape=(self.n_chunk, self.nrows, self.nv))

    def row(self, chunk, row):
        """(scale, min_log_prob, uint16 codes) of one stored row."""
        raw = self.data[chunk, row]
        scale, min_log_prob = struct.unpack("<ff", raw[:4].tobytes())
        return scale, min_log_prob, raw[4 : 4 + self.n_vocab]

    def close(self):
        del self.data


def kl_row(ref_vals, ref_lse, lq_ids):
    """nomnom's KL(reference || llama) from the reference's top-K, plus the reference tail mass."""
    lp = np.asarray(ref_vals, dtype=np.float64) - float(ref_lse)
    lq = np.asarray(lq_ids, dtype=np.float64)
    p = np.exp(lp)
    q = np.exp(lq)
    p_tail = max(0.0, 1.0 - float(p.sum()))
    q_tail = max(1e-12, 1.0 - float(q.sum()))
    kl = float(np.sum(p * (lp - lq)))
    if p_tail > 0.0:
        kl += p_tail * math.log(p_tail / q_tail)
    return kl, p_tail


def summarize(kl, p_tail, new_nll, new_arg, positions, targets, ref_arg, ref_nll):
    """The fields nomnom ppl --kl reports, from per-row arrays."""
    rows = int(kl.size)
    ref_mean_nll = float(ref_nll.mean())
    new_mean_nll = float(new_nll.mean())
    dnll = new_mean_nll - ref_mean_nll
    same_top1 = float(np.mean(new_arg == ref_arg))
    ref_top1 = float(np.mean(ref_arg == targets))
    new_top1 = float(np.mean(new_arg == targets))
    order = np.argsort(-kl, kind="stable")[: min(10, rows)]
    worst = [
        {
            "pos": int(positions[j]),
            "target": int(targets[j]),
            "ref_top1": int(ref_arg[j]),
            "new_top1": int(new_arg[j]),
            "kl": float(kl[j]),
        }
        for j in order
    ]
    return {
        "mean": float(kl.mean()),
        "median": quantile(kl, 0.5),
        "p90": quantile(kl, 0.9),
        "p99": quantile(kl, 0.99),
        "p999": quantile(kl, 0.999),
        "max": float(kl.max()),
        "same_top1": same_top1,
        "mean_p_tail": float(p_tail.mean()),
        "ref_nll": ref_mean_nll,
        "new_nll": new_mean_nll,
        "dnll": dnll,
        "dnll_pct": 100.0 * dnll / ref_mean_nll,
        "ref_ppl": math.exp(ref_mean_nll),
        "new_ppl": math.exp(new_mean_nll),
        "ref_top1": ref_top1,
        "new_top1": new_top1,
        "worst": worst,
    }


def print_report(summary, rows, ref_name):
    print(
        f"kl vs {ref_name}: {rows} rows | mean {summary['mean']:.6f} | "
        f"median {summary['median']:.6f} | p90 {summary['p90']:.6f} | "
        f"p99 {summary['p99']:.6f} | p99.9 {summary['p999']:.6f} | "
        f"max {summary['max']:.6f} | same top-1 {100 * summary['same_top1']:.2f}% | "
        f"mean tail mass {summary['mean_p_tail']:.3g}"
    )
    print(
        f"nll ref {summary['ref_nll']:.5f} llama {summary['new_nll']:.5f} "
        f"({summary['dnll']:+.5f} nats, {summary['dnll_pct']:+.3f}%) | "
        f"ppl ref {summary['ref_ppl']:.4f} llama {summary['new_ppl']:.4f} "
        f"({100 * (summary['new_ppl'] / summary['ref_ppl'] - 1):+.3f}%) | "
        f"top-1 ref {100 * summary['ref_top1']:.2f}% llama {100 * summary['new_top1']:.2f}%"
    )
    print("worst rows: position target ref-top-1 llama-top-1 kl")
    for row in summary["worst"]:
        print(f"  {row['pos']} {row['target']} {row['ref_top1']} {row['new_top1']} {row['kl']:.6f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--logits", required=True, help="a llama-perplexity --kl-divergence-base file")
    parser.add_argument("--ref", required=True, help="a nomnom ppl --save-ref directory")
    parser.add_argument("--json", action="store_true", help="print one JSON line")
    args = parser.parse_args(argv)

    ref = load_ref(args.ref)
    meta = ref["meta"]
    ids = ref["ids"].astype(np.int64)
    tokens = int(meta["tokens"])
    ctx = int(meta["ctx"])
    ref_rows = int(meta["rows"])
    offsets = row_offsets(tokens, ctx)
    counted_rows = sum(length - 1 for _, length in windows(tokens, ctx))
    if ref_rows != counted_rows:
        raise SystemExit(f"{args.ref}: meta.json says {ref_rows} rows, the ids and ctx give {counted_rows}")

    logits = Logits(args.logits)
    if logits.n_ctx != ctx:
        raise SystemExit(
            f"{logits.path} was written with n_ctx={logits.n_ctx}, the reference with ctx={ctx}; "
            "the row mapping needs equal windows"
        )

    m = min(logits.tokens.size, tokens)
    if m and not np.array_equal(logits.tokens[:m].astype(np.int64), ids[:m]):
        q = min(logits.tokens.size - 1, tokens)
        if q > 0 and np.array_equal(logits.tokens[1 : 1 + q].astype(np.int64), ids[:q]):
            raise SystemExit(
                f"{logits.path}: its tokens are the reference ids shifted by one, so llama.cpp prepended a BOS "
                "token; no chunk can be scored. Feed the text with BOS disabled, or strip the BOS from both sides, "
                "and rerun"
            )

    chunks = logits.tokens.reshape(logits.n_chunk, logits.n_ctx).astype(np.int64)
    matched = []
    skipped = []
    for k in range(logits.n_chunk):
        lo = k * ctx
        if k >= len(offsets) or lo + ctx > tokens or not np.array_equal(chunks[k], ids[lo : lo + ctx]):
            skipped.append(k)
            if k >= len(offsets) or lo + ctx > tokens:
                print(f"chunk {k}: no full reference window at ids[{lo}:{lo + ctx}], skipped", file=sys.stderr)
            else:
                print(f"chunk {k}: tokens differ from ids[{lo}:{lo + ctx}], skipped", file=sys.stderr)
            continue
        matched.append(k)
    if not matched:
        raise SystemExit(f"{logits.path}: no chunk's tokens match the reference ids; nothing to score")

    limit = min(DEFAULT_VOCAB, logits.n_vocab)
    rows = len(matched) * logits.nrows
    kl = np.empty(rows, dtype=np.float64)
    p_tail = np.empty(rows, dtype=np.float64)
    new_nll = np.empty(rows, dtype=np.float64)
    new_arg = np.empty(rows, dtype=np.int64)
    positions = np.empty(rows, dtype=np.int64)
    targets = np.empty(rows, dtype=np.int64)
    ref_arg = np.empty(rows, dtype=np.int64)
    ref_nll = np.empty(rows, dtype=np.float64)

    j = 0
    for k in matched:
        lo = k * ctx
        base = offsets[k]
        for r in range(logits.nrows):
            pos = logits.first + r
            g = base + pos
            target = int(ids[lo + pos + 1])
            if g >= ref_rows:
                raise SystemExit(f"chunk {k} position {pos} maps to reference row {g}, but meta.json has {ref_rows}")
            if target >= limit:
                raise SystemExit(f"target id {target} is outside the first {limit} llama.cpp columns")
            scale, min_log_prob, codes = logits.row(k, r)
            ids_row = ref["topk_ids"][g].astype(np.int64)
            if int(ids_row.max()) >= logits.n_vocab or int(ids_row.min()) < 0:
                raise SystemExit(f"reference row {g} names an id outside llama.cpp's {logits.n_vocab} columns")
            lq_ids = float(min_log_prob) + float(scale) * codes[ids_row].astype(np.float64)
            lq_target = float(min_log_prob) + float(scale) * float(codes[target])
            kl[j], p_tail[j] = kl_row(ref["topk_logits"][g], ref["lse"][g], lq_ids)
            new_nll[j] = -lq_target
            new_arg[j] = int(np.argmax(codes[:limit]))
            positions[j] = lo + pos
            targets[j] = target
            ref_arg[j] = int(ids_row[0])
            ref_nll[j] = float(ref["nll"][g])
            j += 1
    logits.close()
    if j != rows:
        raise SystemExit(f"scored {j} rows, expected {rows}")

    summary = summarize(kl, p_tail, new_nll, new_arg, positions, targets, ref_arg, ref_nll)
    if args.json:
        result = {
            "engine": "llama.cpp",
            "logits": str(logits.path),
            "ref": str(pathlib.Path(args.ref).expanduser()),
            "chunks": {"matched": len(matched), "total": logits.n_chunk, "skipped": skipped},
            "rows": rows,
            "kl": summary,
        }
        print(json.dumps(result))
    else:
        print(f"{logits.path}: llama.cpp n_vocab {logits.n_vocab}, scoring the first {limit}")
        print(f"chunks matched {len(matched)}/{logits.n_chunk}, rows scored {rows}")
        if skipped:
            print(f"skipped chunks: {', '.join(str(k) for k in skipped)}")
        print_report(summary, rows, args.ref)


if __name__ == "__main__":
    main()
