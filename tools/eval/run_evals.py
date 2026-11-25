#!/usr/bin/env python3
"""Run a fixed task-eval battery against a nomnom OpenAI-compatible server.

Suites live in evals/ and expose download(), items() and score().  Each request
is a greedy chat completion with the suite's max_tokens and reasoning_effort.
One JSON file per run records per-suite totals and per-item results, and
--compare diffs two such files.  Standard library only.
"""
import argparse
import concurrent.futures
import datetime
import importlib
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
MODEL = "inkling-2-mini"
TIMEOUT = 1800


def available_suites():
    return sorted(p.stem for p in (HERE / "evals").glob("*.py") if p.stem != "__init__")


def load_suites(names):
    sys.path.insert(0, str(HERE))
    known = available_suites()
    modules = []
    for name in names:
        if name not in known:
            raise SystemExit(f"unknown suite {name!r}; available: {', '.join(known) or 'none'}")
        modules.append(importlib.import_module(f"evals.{name}"))
    return modules


def check_server(url):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=30) as response:
            models = json.loads(response.read().decode())
    except Exception as exc:
        raise SystemExit(f"server not reachable at {url}: {exc}")
    ids = [m.get("id") for m in models.get("data", []) if isinstance(m, dict)]
    print(f"server: {url} models: {', '.join(filter(None, ids)) or 'none listed'}", flush=True)


def post(url, payload, attempts=4):
    data = json.dumps(payload).encode()
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    error = None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                return json.loads(response.read().decode())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")[:500]
            raise RuntimeError(f"HTTP {exc.code}: {body}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            error = exc
            if attempt + 1 < attempts:
                time.sleep(5)
    raise RuntimeError(f"connection failed after {attempts} attempts: {error}")


def complete(url, module, item):
    payload = {
        "model": MODEL,
        "messages": item["messages"],
        "temperature": 0,
        "max_tokens": module.MAX_TOKENS,
        "reasoning_effort": module.REASONING,
    }
    if item.get("tools"):
        payload["tools"] = item["tools"]
    try:
        response = post(url, payload)
    except Exception as exc:
        return {
            "id": item["id"],
            "correct": False,
            "error": str(exc),
            "finish_reason": None,
            "completion_tokens": None,
            "content": "",
        }
    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    scored = module.score(item, message)
    record = {"id": item["id"], "correct": bool(scored.get("correct"))}
    record.update({k: v for k, v in scored.items() if k != "correct"})
    record["finish_reason"] = choice.get("finish_reason")
    record["completion_tokens"] = (response.get("usage") or {}).get("completion_tokens")
    record["content"] = (message.get("content") or "")[:4000]
    return record


def run_suite(url, module, data, limit, concurrency):
    suite_items = module.items(data)
    if limit is not None:
        suite_items = suite_items[:limit]
    print(f"{module.NAME}: {len(suite_items)} items", flush=True)
    started = time.monotonic()
    records = [None] * len(suite_items)
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {
            pool.submit(complete, url, module, item): i
            for i, item in enumerate(suite_items)
        }
        done = 0
        for future in concurrent.futures.as_completed(futures):
            records[futures[future]] = future.result()
            done += 1
            if done % 10 == 0 or done == len(suite_items):
                print(f"  {module.NAME}: {done}/{len(suite_items)}", flush=True)
    seconds = time.monotonic() - started
    correct = sum(1 for r in records if r["correct"])
    errors = sum(1 for r in records if r.get("error"))
    return {
        "n": len(records),
        "correct": correct,
        "accuracy": correct / len(records) if records else 0.0,
        "errors": errors,
        "seconds": round(seconds, 3),
        "max_tokens": module.MAX_TOKENS,
        "reasoning": module.REASONING,
        "items": records,
    }


def compare(path_a, path_b):
    runs = []
    for path in (path_a, path_b):
        with open(path) as handle:
            runs.append(json.load(handle))
    a, b = runs
    print(f"A: {path_a} ({a.get('label')})")
    print(f"B: {path_b} ({b.get('label')})")
    header = f"{'suite':<16}{'A %':>8}{'B %':>8}{'diff pt':>9}{'A>B':>6}{'B>A':>6}"
    print(header)
    for name in sorted(set(a["suites"]) | set(b["suites"])):
        sa, sb = a["suites"].get(name), b["suites"].get(name)
        if not sa or not sb:
            print(f"{name:<16}{'-':>8}{'-':>8}{'-':>9}{'-':>6}{'-':>6}")
            continue
        right_a = {r["id"]: r["correct"] for r in sa["items"]}
        right_b = {r["id"]: r["correct"] for r in sb["items"]}
        shared = set(right_a) & set(right_b)
        a_only = sum(1 for key in shared if right_a[key] and not right_b[key])
        b_only = sum(1 for key in shared if right_b[key] and not right_a[key])
        acc_a, acc_b = sa["accuracy"] * 100, sb["accuracy"] * 100
        print(f"{name:<16}{acc_a:>8.1f}{acc_b:>8.1f}{acc_b - acc_a:>+9.1f}{a_only:>6}{b_only:>6}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run fixed task evals against nomnom serve.")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--suites", default="gsm8k,humaneval,mmlu,ifeval,needle,toolcall")
    parser.add_argument("--data", default="~/models/evals/data")
    parser.add_argument("--out", default="~/models/evals/results")
    parser.add_argument("--label", default="run")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = parser.parse_args(argv)

    if args.compare:
        compare(*args.compare)
        return 0
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")

    names = [name.strip() for name in args.suites.split(",") if name.strip()]
    modules = load_suites(names)
    data = pathlib.Path(os.path.expanduser(args.data))

    if args.download_only:
        for module in modules:
            module.download(data)
            print(f"{module.NAME}: data ready", flush=True)
        return 0

    check_server(args.url)
    suites = {}
    for module in modules:
        suites[module.NAME] = run_suite(args.url, module, data, args.limit, args.concurrency)

    now = datetime.datetime.now(datetime.timezone.utc)
    document = {
        "label": args.label,
        "url": args.url,
        "date": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "suites": suites,
    }
    out = pathlib.Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{args.label}-{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    target.write_text(json.dumps(document, indent=2) + "\n")

    print(f"\n{'suite':<16}{'n':>6}{'accuracy %':>12}{'errors':>8}{'seconds':>10}")
    for name, summary in suites.items():
        print(
            f"{name:<16}{summary['n']:>6}{summary['accuracy'] * 100:>12.1f}"
            f"{summary['errors']:>8}{summary['seconds']:>10.1f}"
        )
    print(f"\nwrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
