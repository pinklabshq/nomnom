"""Score an MLX build of Inkling-2-Mini on a nomnom ppl reference and compare distributions.

The reference directory is the one written by ``nomnom ppl --save-ref DIR``:

- ``meta.json``: model, text, knobs, tokens, rows, ctx, chunk and topk.
- ``ids.i32``: the text's token ids, little-endian int32.
- ``lse.f64``, ``nll.f64``: per scored row, the reference log-sum-exp and NLL.
- ``topk_ids.i32``, ``topk_logits.f32``: [rows][topk], the reference's largest
  logits per row in descending order.

The ids are cut into consecutive non-overlapping windows of ``ctx`` tokens
(``for w0 in range(0, N - 1, ctx)``), each window starts from an empty context,
and within a window of length L, row i (0 .. L-2) predicts token i+1.  Each
window therefore scores L-1 rows, numbered consecutively across windows.

This script loads the model with ``mlx_lm.load``, runs one forward pass per
window, and reports the KL of the reference from the MLX model over the
reference's top-K plus the tail, top-1 agreement and the change in NLL.  The
KL formula is nomnom's ``apps/nomnom/kl.c``: with ``lp_i = ref_logit_i -
ref_lse`` and ``lq_i = x[id_i] - lse``,

    kl = sum_i exp(lp_i) (lp_i - lq_i) + p_tail log(p_tail / q_tail)

where ``p_tail = max(0, 1 - sum exp(lp_i))`` and ``q_tail = max(1e-12, 1 -
sum exp(lq_i))``; the tail term is dropped when ``p_tail`` is zero.  As in
nomnom, all of the arithmetic is done in float64 from float32 logits.

The quantile rule is also nomnom's: sort ascending and take the element at
index ``floor(q * (n - 1) + 0.5)``.

Vocabulary note: the MLX model's logits may have more columns than nomnom's
(padded vocabulary).  nomnom's unpadded vocabulary for this model is 200058,
so only the first ``--vocab`` columns (default 200058) are scored and every
reference id must fall in that range.

Example:

    ~/src/mlx-pr2086/bin/python tools/eval/mlx_ppl.py \\
        --model <mlx-model-dir-or-hf-id> \\
        --ref ~/models/evals/ref-q4-99b0ca2/prefill [--json] [--limit-windows N]

Nothing here imports mlx at module import time, and the scoring math only
needs numpy, so the pure functions can be tested on CPU arrays.
"""
import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np

DEFAULT_VOCAB = 200058
ROW_BLOCK = 256


def windows(tokens, ctx):
    """The (start, length) of each non-overlapping window of ctx tokens."""
    return [(w0, min(ctx, tokens - w0)) for w0 in range(0, tokens - 1, ctx)]


def scored_positions(tokens, ctx):
    """The index in ids of the token that predicts, for every scored row."""
    return [w0 + i for w0, length in windows(tokens, ctx) for i in range(length - 1)]


def row_lse(x):
    """log(sum(exp(x))) in float64: the max plus the log of the sum of exp(x - max)."""
    x = np.asarray(x, dtype=np.float64)
    top = float(x.max())
    return top + float(np.log(np.exp(x - top).sum()))


def score_row(x, target):
    """(nll, lse, argmax) of one float64 logit row; ties go to the lowest index."""
    x = np.asarray(x, dtype=np.float64)
    lse = row_lse(x)
    argmax = int(np.argmax(x))
    return lse - float(x[target]), lse, argmax


def kl_ref(ref_ids, ref_vals, ref_lse, x, new_lse):
    """KL(reference || new) from the reference's top-K, plus the reference tail mass."""
    ids = np.asarray(ref_ids, dtype=np.int64)
    lp = np.asarray(ref_vals, dtype=np.float64) - float(ref_lse)
    lq = np.asarray(x, dtype=np.float64)[ids] - float(new_lse)
    p = np.exp(lp)
    p_sum = float(p.sum())
    q_sum = float(np.exp(lq).sum())
    p_tail = max(0.0, 1.0 - p_sum)
    q_tail = max(1e-12, 1.0 - q_sum)
    kl = float(np.sum(p * (lp - lq)))
    if p_tail > 0.0:
        kl += p_tail * math.log(p_tail / q_tail)
    return kl, p_tail


def quantile(values, q):
    """nomnom's quantile: sort ascending, take index floor(q * (n - 1) + 0.5)."""
    v = np.sort(np.asarray(values, dtype=np.float64))
    i = int(math.floor(q * float(v.size - 1) + 0.5))
    return float(v[min(max(i, 0), v.size - 1)])


def load_ref(directory):
    """Read a nomnom reference directory into a meta dict and numpy arrays."""
    directory = pathlib.Path(directory)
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
        raise ValueError(f"{directory}/ids.i32 holds {ref['ids'].size} ids, not {tokens}")
    for name in ("lse", "nll"):
        if ref[name].size != rows:
            raise ValueError(f"{directory}/{name}.f64 holds {ref[name].size} rows, not {rows}")
    return ref


def model_logits(model, mx, make_prompt_cache, token_ids):
    """One forward pass over a whole window with a fresh cache."""
    x = mx.array(np.asarray(token_ids, dtype=np.int32))[None]
    try:
        out = model(x)
    except TypeError:
        out = model(x, cache=make_prompt_cache(model))
    if isinstance(out, (tuple, list)):
        out = out[0]
    if hasattr(out, "logits"):
        out = out.logits
    if out.ndim == 2:
        out = out[None]
    return out


def model_vocab_size(model, tokenizer):
    args = getattr(model, "args", None)
    for holder in (args, getattr(args, "text_config", None)):
        size = holder.get("vocab_size") if isinstance(holder, dict) else getattr(holder, "vocab_size", None)
        if size is not None:
            return size
    return None


def tokenizer_check(tokenizer, meta, ids):
    """Compare the MLX tokenizer's encoding of the reference text with ids.i32; informational."""
    text_path = meta.get("text")
    if not text_path:
        print("tokenizer: meta.json names no text", file=sys.stderr)
        return
    try:
        text = pathlib.Path(text_path).read_text()
    except OSError as exc:
        print(f"tokenizer: cannot read {text_path}: {exc}", file=sys.stderr)
        return
    try:
        encoded = np.asarray(tokenizer.encode(text, add_special_tokens=False), dtype=np.int64)
    except TypeError:
        encoded = np.asarray(tokenizer.encode(text), dtype=np.int64)
    head = min(200, encoded.size, ids.size)
    agree = int(np.sum(encoded[:head] == ids[:head].astype(np.int64)))
    whole = encoded.size == ids.size and bool(np.array_equal(encoded, ids.astype(np.int64)))
    print(
        f"tokenizer: {agree}/{head} of the first {head} ids match, "
        f"{'the whole sequence matches' if whole else f'the whole sequence differs ({encoded.size} vs {ids.size} ids)'}",
        file=sys.stderr,
    )


def summarize(kl, p_tail, new_nll, new_arg, positions, targets, ref):
    """The fields nomnom ppl --kl reports, from per-row arrays."""
    rows = int(kl.size)
    ref_nll = float(ref["nll"].mean())
    mean_nll = float(new_nll.mean())
    same_top1 = float(np.mean(new_arg == ref["topk_ids"][:, 0]))
    ref_top1 = float(np.mean(ref["topk_ids"][:, 0] == targets))
    new_top1 = float(np.mean(new_arg == targets))
    order = np.argsort(-kl, kind="stable")[: min(10, rows)]
    worst = [
        {
            "pos": int(positions[j]),
            "target": int(targets[j]),
            "ref_top1": int(ref["topk_ids"][j, 0]),
            "new_top1": int(new_arg[j]),
            "kl": float(kl[j]),
        }
        for j in order
    ]
    return {
        "rows": rows,
        "mean": float(kl.mean()),
        "median": quantile(kl, 0.5),
        "p90": quantile(kl, 0.9),
        "p99": quantile(kl, 0.99),
        "p999": quantile(kl, 0.999),
        "max": float(kl.max()),
        "same_top1": same_top1,
        "mean_p_tail": float(p_tail.mean()),
        "ref_nll": ref_nll,
        "new_nll": mean_nll,
        "dnll": mean_nll - ref_nll,
        "dnll_pct": 100.0 * (mean_nll - ref_nll) / ref_nll,
        "ref_ppl": math.exp(ref_nll),
        "new_ppl": math.exp(mean_nll),
        "ref_top1": ref_top1,
        "new_top1": new_top1,
        "worst": worst,
    }


def print_report(summary, ref_name):
    print(
        f"kl vs {ref_name}: {summary['rows']} rows | mean {summary['mean']:.6f} | "
        f"median {summary['median']:.6f} | p90 {summary['p90']:.6f} | "
        f"p99 {summary['p99']:.6f} | p99.9 {summary['p999']:.6f} | "
        f"max {summary['max']:.6f} | same top-1 {100 * summary['same_top1']:.2f}% | "
        f"mean tail mass {summary['mean_p_tail']:.3g}"
    )
    print(
        f"nll ref {summary['ref_nll']:.5f} new {summary['new_nll']:.5f} "
        f"({summary['dnll']:+.5f} nats, {summary['dnll_pct']:+.3f}%) | "
        f"ppl ref {summary['ref_ppl']:.4f} new {summary['new_ppl']:.4f} "
        f"({100 * (summary['new_ppl'] / summary['ref_ppl'] - 1):+.3f}%) | "
        f"top-1 ref {100 * summary['ref_top1']:.2f}% new {100 * summary['new_top1']:.2f}%"
    )
    print("worst rows: position target ref-top-1 new-top-1 kl")
    for row in summary["worst"]:
        print(f"  {row['pos']} {row['target']} {row['ref_top1']} {row['new_top1']} {row['kl']:.6f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="MLX model directory or Hugging Face id")
    parser.add_argument("--ref", required=True, help="a nomnom ppl --save-ref directory")
    parser.add_argument("--json", action="store_true", help="print one JSON line")
    parser.add_argument("--limit-windows", type=int, help="score only the first N windows")
    parser.add_argument("--vocab", type=int, default=DEFAULT_VOCAB, help="unpadded vocabulary to score")
    args = parser.parse_args(argv)
    vocab = args.vocab

    ref = load_ref(args.ref)
    meta = ref["meta"]
    ids = ref["ids"]
    tokens = int(meta["tokens"])
    ctx = int(meta["ctx"])
    rows = int(meta["rows"])
    all_positions = scored_positions(tokens, ctx)
    if rows != len(all_positions):
        raise SystemExit(f"{args.ref}: meta.json says {rows} rows, the ids and ctx give {len(all_positions)}")
    windows_used = windows(tokens, ctx)
    if args.limit_windows is not None:
        windows_used = windows_used[: max(0, args.limit_windows)]
    positions = [p for w0, length in windows_used for p in range(w0, w0 + length - 1)]
    scored = len(positions)
    if scored < 1:
        raise SystemExit(f"{args.ref}: nothing to score")
    if scored < rows:
        ref = dict(ref)
        ref["topk_ids"] = ref["topk_ids"][:scored]
        ref["topk_logits"] = ref["topk_logits"][:scored]
        ref["lse"] = ref["lse"][:scored]
        ref["nll"] = ref["nll"][:scored]
    targets = ids[np.asarray(positions, dtype=np.int64) + 1].astype(np.int64)
    if targets.min() < 0 or targets.max() >= vocab:
        raise SystemExit(f"{args.ref}: a target id lies outside the first {vocab} columns")
    if ref["topk_ids"].size and (ref["topk_ids"].min() < 0 or ref["topk_ids"].max() >= vocab):
        raise SystemExit(f"{args.ref}: a reference top-K id lies outside the first {vocab} columns")

    import mlx.core as mx
    import mlx_lm
    from mlx_lm.models.cache import make_prompt_cache

    model, tokenizer = mlx_lm.load(args.model)
    model_vocab = model_vocab_size(model, tokenizer)
    print(
        f"model vocabulary: {model_vocab} columns; scoring the first {vocab} "
        "(nomnom's unpadded vocabulary)",
        file=sys.stderr,
    )
    if model_vocab is not None and vocab > int(model_vocab):
        raise SystemExit(f"--vocab {vocab} exceeds the model's {model_vocab} logits")
    tokenizer_check(tokenizer, meta, ids)

    new_nll = np.empty(scored, dtype=np.float64)
    new_arg = np.empty(scored, dtype=np.int64)
    kl = np.empty(scored, dtype=np.float64)
    p_tail = np.empty(scored, dtype=np.float64)
    started = time.time()
    j = 0
    for w0, length in windows_used:
        logits = model_logits(model, mx, make_prompt_cache, ids[w0 : w0 + length])
        if int(logits.shape[1]) != length:
            raise SystemExit(f"window at {w0}: model returned {logits.shape[1]} rows, not {length}")
        columns = int(logits.shape[2])
        if columns < vocab:
            raise SystemExit(f"window at {w0}: model returned {columns} logits, fewer than --vocab {vocab}")
        for start in range(0, length - 1, ROW_BLOCK):
            stop = min(start + ROW_BLOCK, length - 1)
            block = np.array(logits[0, start:stop, :vocab].astype(mx.float32))
            for i in range(stop - start):
                x = block[i].astype(np.float64)
                row = j
                nll, lse, argmax = score_row(x, int(targets[row]))
                new_nll[row] = nll
                new_arg[row] = argmax
                kl[row], p_tail[row] = kl_ref(
                    ref["topk_ids"][row], ref["topk_logits"][row], ref["lse"][row], x, lse
                )
                j += 1
    seconds = time.time() - started
    if j != scored:
        raise SystemExit(f"scored {j} rows, expected {scored}")

    summary = summarize(kl, p_tail, new_nll, new_arg, positions, targets, ref)
    if args.json:
        result = {
            "model": args.model,
            "ref": args.ref,
            "rows": scored,
            "mean_nll": float(new_nll.mean()),
            "ppl": math.exp(float(new_nll.mean())),
            "top1": float(np.mean(new_arg == targets)),
            "seconds": seconds,
            "kl": summary,
        }
        print(json.dumps(result))
    else:
        print(f"{args.model}: {scored} rows from {len(windows_used)} windows | {seconds:.1f} s")
        print_report(summary, args.ref)


if __name__ == "__main__":
    main()
