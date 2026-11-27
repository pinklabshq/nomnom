#!/usr/bin/env python3
"""Measure speculative decoding against plain decoding on five fixed workloads.

Every request is a chat completion with temperature 0 (greedy) unless
--temperature sets one, then sampled with a fixed seed (--seed), and
reasoning_effort none, streamed with stream_options.include_usage.  The client
timestamps the first delta that carries content or reasoning, so a sample
records time to first token (TTFT), decode speed as
(completion_tokens - 1) / (stream end - first delta), and end-to-end speed as
completion_tokens / (stream end - request start).  The table and --compare
report decode speed.

The workloads are copy (rewrite a pinned 289-line C file), edit (add the
missing error handling to a pinned C parser), chat (three exchanges, only the
last answer generated), prose1 and prose2 (one explanation question each).
--order sets the run order and --reps repetitions run round-robin over it after
one discarded warm-up request, so no workload always runs first or last.  Each
workload's JSON file keeps every sample plus the median, min and max of its
decode speed.

A run uses one server.  Start the server once per label and alternate the runs
A B B A rather than comparing two servers in one process, so server and machine
drift cannot favour A.

A sample is valid when the request succeeds, usage is present, it produced
content or reasoning, and finish_reason is "stop" or "length" (the model may
think even at reasoning_effort "none"; its reasoning tokens are generated tokens
and are compared like the content).  Any invalid sample makes the run exit
non-zero.
--compare prints a speed ratio only when both labels are valid and their text
and token count are identical; it refuses records whose model, prompt hashes,
source hashes or request parameters differ.  Standard library only.
"""
import argparse
import datetime
import hashlib
import json
import os
import pathlib
import statistics
import sys
import time
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "spec_data"
DEFAULT_MODEL = "inkling-2-mini"
TEMPERATURE = 0
SEED = 1
REASONING = "none"
TIMEOUT = 1800
DEFAULT_ORDER = ("copy", "edit", "chat", "prose1", "prose2")
DATA_SHA256 = {
    "copy_src.c": "e4778e801d9ac4c9a880900f638c2a18cf10dea36cde917a9724e2449a588888",
    "edit_fn.c": "958ea8811a8bc4fbea11c360582fbc5a8bc8147385427307866fc1bc23fa0a02",
}
WARMUP_MESSAGES = [{"role": "user", "content": "Reply with the single word ready."}]


def _source(name):
    raw = (DATA / name).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != DATA_SHA256[name]:
        raise SystemExit(f"{DATA / name}: sha256 {digest}, expected {DATA_SHA256[name]}")
    return raw.decode("utf-8").rstrip("\n"), {"file": name, "sha256": digest, "bytes": len(raw)}


def workloads():
    copy_src, copy_meta = _source("copy_src.c")
    edit_src, edit_meta = _source("edit_fn.c")
    return {
        "copy": {
            "max_tokens": 6144,
            "messages": [{
                "role": "user",
                "content": (
                    "Rewrite this C file with the function jl_skip_ws renamed "
                    "to jl_skip_space; output the whole file.\n\n"
                    f"```c\n{copy_src}\n```"
                ),
            }],
            "source": copy_meta,
        },
        "edit": {
            "max_tokens": 2048,
            "messages": [{
                "role": "user",
                "content": (
                    "Add error handling to this function. Keep the signature "
                    "and the behavior on valid input. Check the five allocation "
                    "results, the length of the rank field before it is copied "
                    "into the fixed buffer, the base64 decoder's return value, "
                    "the destination offsets and arena bounds, and the size "
                    "arithmetic that can overflow. Reject a rank that is "
                    "missing, duplicated or outside the line count instead of "
                    "indexing with it. Report every failure through the existing "
                    "\"convert: ...\" stderr convention and return -1 after "
                    "freeing what the function allocated.\n\n"
                    f"```c\n{edit_src}\n```"
                ),
            }],
            "source": edit_meta,
        },
        "chat": {
            "max_tokens": 1536,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "I have a fixed-size ring buffer in C. Should the head "
                        "index point at the next write slot or at the oldest "
                        "item?"
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "Point head at the oldest item and keep a separate "
                        "count for occupancy. push writes at "
                        "(head + count) % capacity and increments count; pop "
                        "reads head and advances it. Full and empty stay "
                        "distinguishable without wasting a slot, and both "
                        "operations are one addition and one modulo."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Show me how to make push overwrite the oldest item "
                        "when the buffer is full."
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "Advance head before writing when count already equals "
                        "capacity:\n\n"
                        "```c\nif (count == cap) {\n"
                        "    head = (head + 1) % cap;\n"
                        "    count--;\n"
                        "}\n"
                        "buf[(head + count) % cap] = value;\n"
                        "count++;\n```\n\n"
                        "With a power-of-two capacity, replace % cap with "
                        "& (cap - 1)."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Now make pop return an int status and write the value "
                        "through an out pointer. Keep it lock-free for one "
                        "producer and one consumer."
                    ),
                },
            ],
        },
        "prose1": {
            "max_tokens": 1024,
            "messages": [{
                "role": "user",
                "content": (
                    "Answer in plain prose, without code. Why can a 64-bit "
                    "process fail to allocate a large contiguous buffer even "
                    "when the machine has plenty of free memory?"
                ),
            }],
        },
        "prose2": {
            "max_tokens": 1024,
            "messages": [{
                "role": "user",
                "content": (
                    "Answer in plain prose, without code. What is the "
                    "difference between latency and throughput for a service "
                    "that handles many small requests?"
                ),
            }],
        },
    }


def check_server(url, model):
    endpoint = url.rstrip("/") + "/v1/models"
    try:
        with urllib.request.urlopen(endpoint, timeout=30) as response:
            payload = json.loads(response.read().decode())
    except Exception as exc:
        raise SystemExit(f"server not reachable at {url}: {exc}")
    ids = [entry.get("id") for entry in payload.get("data") or [] if isinstance(entry, dict)]
    listed = ", ".join(str(item) for item in ids if item) or "none listed"
    print(f"server: {url} models: {listed}", flush=True)
    if model not in ids:
        raise SystemExit(f"server does not list model {model!r} at /v1/models")


def request_payload(model, spec):
    payload = {
        "model": model,
        "messages": spec["messages"],
        "temperature": TEMPERATURE,
        "max_tokens": spec["max_tokens"],
        "reasoning_effort": REASONING,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if TEMPERATURE > 0:
        payload["seed"] = SEED
    return payload


def _failed(error, started):
    end = time.monotonic()
    return {
        "content": "",
        "reasoning": "",
        "finish": None,
        "usage": None,
        "error": error,
        "t_start": started,
        "t_first": None,
        "t_end": end,
    }


def _read_stream(response, started):
    content, reasoning = [], []
    finish = usage = first = None
    error = None
    end = None
    for raw in response:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            end = time.monotonic()
            break
        try:
            event = json.loads(body)
        except json.JSONDecodeError:
            error = error or f"malformed SSE event: {body[:120]}"
            continue
        if isinstance(event.get("error"), dict):
            message = event["error"].get("message") or "error event"
            error = error or f"stream error: {message}"
            continue
        if isinstance(event.get("usage"), dict):
            usage = event["usage"]
        for choice in event.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") or {}
            piece = delta.get("content")
            think = delta.get("reasoning_content")
            if isinstance(piece, str) and piece:
                content.append(piece)
            if isinstance(think, str) and think:
                reasoning.append(think)
            arrived = (isinstance(piece, str) and piece) or (isinstance(think, str) and think)
            if first is None and arrived:
                first = time.monotonic()
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    if end is None:
        end = time.monotonic()
    return {
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "finish": finish,
        "usage": usage,
        "error": error,
        "t_start": started,
        "t_first": first,
        "t_end": end,
    }


def stream_post(url, payload, attempts=3):
    data = json.dumps(payload).encode()
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    error = None
    for attempt in range(attempts):
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                return _read_stream(response, started)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")[:500]
            return _failed(f"HTTP {exc.code}: {body}", started)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            error = exc
            if attempt + 1 < attempts:
                time.sleep(3)
    return _failed(f"connection failed after {attempts} attempts: {error}", started)


def measure(url, model, name, spec):
    result = stream_post(url, request_payload(model, spec))
    usage = result["usage"]
    tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    if not isinstance(tokens, int):
        tokens = None
    ttft = result["t_first"] - result["t_start"] if result["t_first"] is not None else None
    decode_seconds = result["t_end"] - result["t_first"] if result["t_first"] is not None else None
    e2e_seconds = result["t_end"] - result["t_start"]
    decode_rate = None
    if tokens is not None and tokens >= 1 and decode_seconds and decode_seconds > 0:
        decode_rate = (tokens - 1) / decode_seconds
    e2e_rate = tokens / e2e_seconds if tokens is not None and e2e_seconds > 0 else None
    invalid = []
    if result["error"]:
        invalid.append(result["error"])
    else:
        if not isinstance(usage, dict):
            invalid.append("missing usage")
        elif tokens is None:
            invalid.append("missing completion_tokens")
        if not result["content"] and not result["reasoning"]:
            invalid.append("no content or reasoning")
        if result["finish"] not in ("stop", "length"):
            invalid.append(f"finish_reason {result['finish']!r}")
    return {
        "workload": name,
        "valid": not invalid,
        "invalid_reason": "; ".join(invalid) or None,
        "ttft_seconds": None if ttft is None else round(ttft, 6),
        "decode_seconds": None if decode_seconds is None else round(decode_seconds, 6),
        "end_to_end_seconds": round(e2e_seconds, 6),
        "decode_tok_per_sec": None if decode_rate is None else round(decode_rate, 3),
        "end_to_end_tok_per_sec": None if e2e_rate is None else round(e2e_rate, 3),
        "completion_tokens": tokens,
        "prompt_tokens": usage.get("prompt_tokens") if isinstance(usage, dict) else None,
        "finish_reason": result["finish"],
        "reasoning_content": result["reasoning"],
        "content": result["content"],
        "usage": usage or {},
        "error": result["error"],
    }


def _median(values):
    numbers = [value for value in values if value is not None]
    return round(statistics.median(numbers), 3) if numbers else None


def summarize(samples):
    good = [sample for sample in samples if sample["valid"]]
    rates = [sample["decode_tok_per_sec"] for sample in good if sample["decode_tok_per_sec"] is not None]
    ttfts = [sample["ttft_seconds"] for sample in good if sample["ttft_seconds"] is not None]
    e2es = [sample["end_to_end_tok_per_sec"] for sample in good if sample["end_to_end_tok_per_sec"] is not None]
    tokens = [sample["completion_tokens"] for sample in good if sample["completion_tokens"] is not None]
    return {
        "valid": bool(samples) and len(good) == len(samples),
        "valid_samples": len(good),
        "invalid_samples": len(samples) - len(good),
        "decode_tok_per_sec": {
            "median": _median(rates),
            "min": round(min(rates), 3) if rates else None,
            "max": round(max(rates), 3) if rates else None,
        },
        "ttft_seconds": {"median": _median(ttfts)},
        "end_to_end_tok_per_sec": {"median": _median(e2es)},
        "completion_tokens": {"median": _median(tokens)},
    }


def _prompt_digest(messages):
    canonical = json.dumps(messages, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def warm_up(url, model):
    payload = {
        "model": model,
        "messages": WARMUP_MESSAGES,
        "temperature": TEMPERATURE,
        "max_tokens": 8,
        "reasoning_effort": REASONING,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    result = stream_post(url, payload)
    if result["error"]:
        print(f"warm-up: {result['error']} (discarded)", flush=True)
    else:
        text = result["content"].strip()[:40] or "(empty)"
        print(f"warm-up: {text} (discarded)", flush=True)


def _sample_line(sample, rep, reps):
    head = f"{sample['workload']}: rep {rep}/{reps} "
    if not sample["valid"]:
        return head + "invalid: " + (sample["invalid_reason"] or "unknown")
    return (
        head
        + f"decode {_fmt(sample['decode_tok_per_sec'])} tok/s "
        + f"ttft {_fmt(sample['ttft_seconds'], 3)}s "
        + f"{sample['completion_tokens']} tokens ok"
    )


def run(url, out, label, model, names, reps):
    specs = workloads()
    check_server(url, model)
    warm_up(url, model)
    records = {}
    for name in names:
        spec = specs[name]
        record = {
            "label": label,
            "workload": name,
            "url": url,
            "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": model,
            "request": {
                "temperature": TEMPERATURE,
                "seed": SEED if TEMPERATURE > 0 else None,
                "max_tokens": spec["max_tokens"],
                "reasoning_effort": REASONING,
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": len(spec["messages"]),
            },
            "prompt_sha256": _prompt_digest(spec["messages"]),
            "reps": reps,
            "samples": [],
        }
        if spec.get("source"):
            record["source"] = spec["source"]
        records[name] = record

    for rep in range(1, reps + 1):
        for name in names:
            sample = measure(url, model, name, specs[name])
            sample["rep"] = rep
            records[name]["samples"].append(sample)
            print(_sample_line(sample, rep, reps), flush=True)

    for name in names:
        record = records[name]
        record["summary"] = summarize(record["samples"])
        (out / f"{label}_{name}.json").write_text(json.dumps(record, indent=2) + "\n")

    print(
        f"\n{'workload':<10}{'decode tok/s':>14}{'min':>8}{'max':>8}"
        f"{'TTFT s':>9}{'e2e tok/s':>11}{'tokens':>8}  valid"
    )
    for name in names:
        summary = records[name]["summary"]
        rates = summary["decode_tok_per_sec"]
        valid = "yes" if summary["valid"] else f"no ({summary['invalid_samples']})"
        print(
            f"{name:<10}"
            f"{_fmt(rates['median']):>14}{_fmt(rates['min']):>8}{_fmt(rates['max']):>8}"
            f"{_fmt(summary['ttft_seconds']['median'], 3):>9}"
            f"{_fmt(summary['end_to_end_tok_per_sec']['median']):>11}"
            f"{_fmt(summary['completion_tokens']['median'], 0):>8}  {valid}"
        )
    print(f"\nwrote {len(names)} files to {out}")
    invalid = sum(
        1 for name in names for sample in records[name]["samples"] if not sample["valid"]
    )
    if invalid:
        print(f"{invalid} invalid sample(s)")
        return 1
    print("all samples valid")
    return 0


def _fmt(value, digits=1):
    return "-" if value is None else f"{value:.{digits}f}"


def _load(out, label, name):
    path = out / f"{label}_{name}.json"
    if not path.is_file():
        return None
    with open(path) as handle:
        return json.load(handle)


def _incompatible(a, b):
    if a.get("model") != b.get("model"):
        return f"model {a.get('model')!r} != {b.get('model')!r}"
    if a.get("prompt_sha256") != b.get("prompt_sha256"):
        return "prompt hashes differ"
    if a.get("source") != b.get("source"):
        return "source hashes differ"
    if a.get("request") != b.get("request"):
        return "request parameters differ"
    return None


def _rates(record):
    summary = record.get("summary") or {}
    rates = summary.get("decode_tok_per_sec") or {}
    return rates.get("median")


def compare(out, label_a, label_b, names):
    print(f"A: {label_a}  B: {label_b}  dir: {out}")
    print(f"{'workload':<10}{'check':>12}{'A tok/s':>10}{'B tok/s':>10}{'B/A':>8}")
    bad = False
    for name in names:
        a = _load(out, label_a, name)
        b = _load(out, label_b, name)
        if a is None or b is None:
            print(f"{name:<10}{'missing':>12}")
            bad = True
            continue
        problem = _incompatible(a, b)
        if problem:
            print(f"{name:<10}{'refused':>12}  {problem}")
            bad = True
            continue
        samples_a = a.get("samples") or []
        samples_b = b.get("samples") or []
        if not samples_a or not samples_b or not all(
            sample.get("valid") for sample in samples_a + samples_b
        ):
            print(f"{name:<10}{'invalid':>12}{_fmt(_rates(a)):>10}{_fmt(_rates(b)):>10}{'-':>8}")
            bad = True
            continue
        texts = {sample.get("content") for sample in samples_a + samples_b}
        tokens = {sample.get("completion_tokens") for sample in samples_a + samples_b}
        thoughts = {sample.get("reasoning_content") for sample in samples_a + samples_b}
        finishes = {sample.get("finish_reason") for sample in samples_a + samples_b}
        same = len(texts) == 1 and len(tokens) == 1 and len(thoughts) == 1 and len(finishes) == 1
        rate_a = _rates(a)
        rate_b = _rates(b)
        ratio = rate_b / rate_a if same and rate_a and rate_b else None
        print(
            f"{name:<10}{('identical' if same else 'differs'):>12}"
            f"{_fmt(rate_a):>10}{_fmt(rate_b):>10}{_fmt(ratio, 2):>8}"
        )
        if not same:
            bad = True
    if bad:
        print("\nsome workloads are missing, invalid, incompatible or produced different text")
        return 1
    print("\nall workloads produced identical text and token count")
    print("B/A is B's median decode tok/s divided by A's; above 1 means B decodes faster.")
    return 0


def _names(text):
    names = [name.strip() for name in text.split(",") if name.strip()]
    unknown = [name for name in names if name not in DEFAULT_ORDER]
    if unknown:
        raise SystemExit(f"unknown workload(s): {', '.join(unknown)}; available: {', '.join(DEFAULT_ORDER)}")
    if len(set(names)) != len(names):
        raise SystemExit("--order repeats a workload")
    if not names:
        raise SystemExit("--order selected no workloads")
    return names


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Measure speculative decoding against plain decoding on fixed workloads.",
        epilog=(
            "One server per run: start it once per label and alternate runs A B B A, "
            "then compare the labels with --compare A B."
        ),
    )
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--out", default="~/models/evals/spec")
    parser.add_argument("--only", help="comma-separated subset of the workloads")
    parser.add_argument("--order", default=",".join(DEFAULT_ORDER), help="run order (default: %(default)s)")
    parser.add_argument("--reps", type=int, default=3, help="repetitions per workload (default: %(default)s)")
    parser.add_argument("--label", default="run")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (default)")
    parser.add_argument("--seed", type=int, default=1, help="sampling seed when --temperature > 0")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="expected model id (default: %(default)s)")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = parser.parse_args(argv)

    global TEMPERATURE, SEED
    if args.temperature < 0:
        raise SystemExit("--temperature must be at least 0")
    TEMPERATURE, SEED = args.temperature, args.seed
    out = pathlib.Path(os.path.expanduser(args.out))
    names = _names(args.order)
    if args.only:
        chosen = {name.strip() for name in args.only.split(",") if name.strip()}
        unknown = [name for name in chosen if name not in DEFAULT_ORDER]
        if unknown:
            parser.error(f"unknown workload(s): {', '.join(sorted(unknown))}")
        names = [name for name in names if name in chosen]
        if not names:
            parser.error("--only selected no workloads")

    if args.compare:
        return compare(out, *args.compare, names)
    if args.reps < 1:
        parser.error("--reps must be at least 1")

    for name in ("copy_src.c", "edit_fn.c"):
        if not (DATA / name).is_file():
            raise SystemExit(f"missing workload data: {DATA / name}")

    out.mkdir(parents=True, exist_ok=True)
    return run(args.url, out, args.label, args.model, names, args.reps)


if __name__ == "__main__":
    sys.exit(main())
