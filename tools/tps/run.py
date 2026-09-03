#!/usr/bin/env python3
"""tools/tps/run.py - the benchmark harness that feeds the live TPS dashboard.

Every measurement is appended to tools/tps/runs.jsonl (one JSON record per
line: the durable ledger the dashboard graphs) and the job in flight is
mirrored into tools/tps/live.json (what the dashboard shows as "running now",
with the streaming output lines). Optionally appends a row per model to
docs/perf/TPS.md for the given --change.

  python3 tools/tps/run.py --change "what changed" [--models q15,smol]
      [--configs cpu_tiled_q8,metal_tiled_q8] [--metrics decode,prefill,d1800]
      [--reps 3] [--llama] [--mlx] [--no-tpsmd] [--dry]

Metrics: decode (tg128), prefill (pp512), prefill256, d1800 (decode at depth
1800: modelbench prefills the context once and rewinds the KV position per pass).

Engines: nomnom (build/nomnom on this tree), llama.cpp (llama-bench on the
GGUFs in models.json; --llama), MLX (mlx_lm.generate; --mlx). llama.cpp rows
are the BASELINE the graphs draw: the most optimized llama.cpp configuration
per model x metric is the line to beat.
"""
import argparse, datetime, json, os, re, shutil, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RUNS = os.path.join(HERE, "runs.jsonl")
LIVE = os.path.join(HERE, "live.json")
TPSMD = os.path.join(ROOT, "docs", "perf", "TPS.md")
CFG = json.load(open(os.path.join(HERE, "models.json")))

def expand(p): return os.path.expanduser(p)
def now_iso(): return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def git_info():
    def g(*a):
        try: return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()
        except Exception: return "?"
    dirty = g("status", "--porcelain") != ""
    return g("rev-parse", "--short", "HEAD") + ("+" if dirty else ""), g("rev-parse", "--abbrev-ref", "HEAD")

def write_live(state):
    tmp = LIVE + ".tmp"
    with open(tmp, "w") as f: json.dump(state, f)
    os.replace(tmp, LIVE)

def append_run(rec):
    with open(RUNS, "a") as f: f.write(json.dumps(rec, separators=(",", ":")) + "\n")

class Live:
    def __init__(self, change, total):
        self.state = {"running": True, "change": change, "started": now_iso(), "total": total,
                      "done": 0, "job": None, "lines": [], "results": []}
        write_live(self.state)
    def job(self, **j):
        self.state["job"] = dict(j, started=now_iso()); self.state["lines"] = []; write_live(self.state)
    def line(self, s):
        self.state["lines"].append(s.rstrip()[:200]); self.state["lines"] = self.state["lines"][-40:]; write_live(self.state)
    def done(self, rec):
        self.state["done"] += 1; self.state["job"] = None
        self.state["results"].append(rec); self.state["results"] = self.state["results"][-20:]; write_live(self.state)
    def finish(self):
        self.state["running"] = False; self.state["job"] = None; self.state["finished"] = now_iso(); write_live(self.state)

def run_cmd(cmd, env, live, timeout=1800):
    """Run cmd (list), stream merged stdout/stderr lines into live, return (rc, lines, wall)."""
    live.line("$ " + " ".join(f"{k}={v}" for k, v in sorted(env.items()) if k.startswith("NN_")) + " " + " ".join(cmd))
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, **env}, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    for ln in p.stdout:
        lines.append(ln.rstrip("\n")); live.line(ln)
    rc = p.wait(timeout=timeout)
    return rc, lines, time.time() - t0

TOKS = re.compile(r"->\s*([0-9.]+)\s*tok/s")
RSS = re.compile(r"\s*([0-9]+)\s+maximum resident set size")

def bench_nomnom(model, config, metric, reps, live, meta):
    m = CFG["models"][model]; env = dict(CFG["configs"][config]["env"]); mdir = expand(m["dir"])
    if not os.path.isdir(mdir): return None
    samples, rss, fnv, notes = [], None, None, ""
    if metric in ("decode_tg128", "decode_d1800"):
        env["NN_MB_PASSES"] = str(reps + 1)
        n = "128"
        if metric == "decode_d1800": env["NN_MB_DEPTH"] = "1800"; n = "32"
        rc, lines, wall = run_cmd(["./build/nomnom", "modelbench", mdir, n], env, live)
        for ln in lines:
            mm = re.search(r"pass (\d+): .*-> ([0-9.]+) tok/s", ln)
            if mm and int(mm.group(1)) > 0: samples.append(float(mm.group(2)))
            mf = re.search(r"fnv=([0-9a-f]+)", ln)
            if mf: fnv = mf.group(1)
        notes = "median of passes 1..%d (pass 0 = warm-up)" % reps + (f"; fnv={fnv}" if fnv else "")
    elif metric in ("prefill_pp512", "prefill_pp256", "prefill_pp1800"):
        T = {"prefill_pp512": "512", "prefill_pp256": "256", "prefill_pp1800": "1800"}[metric]
        timecmd = ["/usr/bin/time", "-l"] if sys.platform == "darwin" and os.path.exists("/usr/bin/time") else []
        for r in range(reps):
            rc, lines, wall = run_cmd(timecmd + ["./build/nomnom", "prefill", mdir, T], env, live)
            for ln in lines:
                mt = TOKS.search(ln)
                if mt and "prefill" in ln: samples.append(float(mt.group(1)))
                mr = RSS.search(ln)
                if mr: rss = max(rss or 0, int(mr.group(1)) / 1073741824.0)
        notes = "median of %d process runs" % reps
    else:
        return None
    if not samples: return None
    rec = dict(meta, engine="nomnom", model=model, config=config, metric=metric,
               value=round(statistics.median(samples), 2), unit="tok/s",
               samples=[round(s, 2) for s in samples], rss_gb=round(rss, 2) if rss else None, notes=notes)
    return rec

def bench_llama(model, quant, backend, metric, live, meta):
    m = CFG["models"][model]; gguf = expand(m.get("gguf", {}).get(quant, ""))
    if not gguf or not os.path.exists(gguf) or not shutil.which("llama-bench"): return None
    ngl = ["-ngl", "99"] if backend == "metal" else ["-ngl", "0", "-t", "8"]
    if metric == "decode_tg128": args = ["-p", "0", "-n", "128"]
    elif metric == "prefill_pp512": args = ["-p", "512", "-n", "0"]
    elif metric == "prefill_pp256": args = ["-p", "256", "-n", "0"]
    elif metric == "prefill_pp1800": args = ["-p", "1800", "-n", "0"]
    elif metric == "decode_d1800": args = ["-p", "0", "-n", "128", "-d", "1800"]
    else: return None
    rc, lines, wall = run_cmd(["llama-bench", "-m", gguf, *args, "-r", "3", *ngl, "-o", "json"], {}, live)
    txt = "\n".join(lines); i = txt.find("["); j = txt.rfind("]")
    try: arr = json.loads(txt[i:j + 1]) if i >= 0 else []
    except Exception: arr = []
    if not arr: return None
    e = arr[-1]; val = float(e.get("avg_ts", 0)); sd = float(e.get("stddev_ts", 0))
    ver = str(e.get("build_commit", "")) + " (" + str(e.get("build_number", "")) + ")"
    rec = dict(meta, engine="llama.cpp", model=model, config=f"{backend}_{quant}" + ("" if backend == "metal" else "_t8"),
               metric=metric, value=round(val, 2), unit="tok/s", samples=[round(val, 2)], rss_gb=None,
               notes=f"llama-bench {ver} r=3 mean, sd={sd:.2f}")
    rec["commit"] = ver
    return rec

def bench_mlx(model, variant, live, meta):
    m = CFG["models"][model]; repo = m.get("mlx", {}).get(variant)
    if not repo: return None
    rc, lines, wall = run_cmd([sys.executable, "-m", "mlx_lm.generate", "--model", repo, "--max-tokens", "256",
                               "--prompt", "Write a long story about a dragon who learns to code in C. Be verbose and detailed."], {}, live)
    val = None
    for ln in lines:
        mm = re.search(r"Generation: \d+ tokens, ([0-9.]+) tokens-per-sec", ln)
        if mm: val = float(mm.group(1))
    if val is None: return None
    return dict(meta, engine="mlx", model=model, config=variant, metric="decode_tg128", value=round(val, 2), unit="tok/s",
                samples=[round(val, 2)], rss_gb=None, notes="mlx_lm.generate 256 tokens (Instruct variant); context only", commit="mlx")

def tpsmd_rows(change, recs):
    """One row per (model, config) with decode / prefill medians."""
    by = {}
    for r in recs:
        if r["engine"] != "nomnom": continue
        by.setdefault((r["model"], r["config"]), {})[r["metric"]] = r
    rows = []
    for (model, config), ms in sorted(by.items()):
        d = ms.get("decode_tg128"); p = ms.get("prefill_pp512") or ms.get("prefill_pp256")
        rss = max([x["rss_gb"] for x in ms.values() if x.get("rss_gb")] or [0])
        rows.append("| %s | %s | %s | %s | %s | %s | %s | %s | harness run (tools/tps/run.py) |" % (
            recs[0]["ts"][:10], recs[0]["commit"], change, model, config,
            d["value"] if d else "—", (str(p["value"]) + (" (T=256)" if p["metric"].endswith("256") else "")) if p else "—",
            ("%.1f GB" % rss) if rss else "—"))
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--change", required=True, help="what changed (one phrase; becomes the x-axis label)")
    ap.add_argument("--models", default="q15")
    ap.add_argument("--configs", default="cpu_tiled_q8,metal_tiled_q8")
    ap.add_argument("--metrics", default="decode,prefill", help="decode,prefill,prefill256,prefill1800,d1800")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--llama", action="store_true", help="also run llama.cpp anchors (metal + cpu) for the models")
    ap.add_argument("--mlx", action="store_true")
    ap.add_argument("--no-tpsmd", action="store_true")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    metric_map = {"decode": "decode_tg128", "prefill": "prefill_pp512", "prefill256": "prefill_pp256",
                  "prefill1800": "prefill_pp1800", "d1800": "decode_d1800"}
    metrics = [metric_map[x] for x in a.metrics.split(",") if x]
    models = [x for x in a.models.split(",") if x]; configs = [x for x in a.configs.split(",") if x]
    commit, branch = git_info()
    meta = {"ts": now_iso(), "commit": commit, "branch": branch, "change": a.change, "host": CFG["host"]}
    jobs = []
    for mo in models:
        for c in configs:
            for me in metrics: jobs.append(("nomnom", mo, c, me))
        if a.llama:
            for q in CFG["models"][mo].get("gguf", {}):
                for me in metrics: jobs.append(("llama", mo, ("metal", q), me))
            if "q8_0" in CFG["models"][mo].get("gguf", {}):
                for me in metrics: jobs.append(("llama", mo, ("cpu", "q8_0"), me))
        if a.mlx:
            for v in CFG["models"][mo].get("mlx", {}): jobs.append(("mlx", mo, v, "decode_tg128"))
    if a.dry:
        for j in jobs: print(j)
        return 0
    if not os.path.exists(os.path.join(ROOT, "build", "nomnom")):
        subprocess.check_call(["make", "build/nomnom"], cwd=ROOT)
    live = Live(a.change, len(jobs)); recs = []
    import signal
    def _abort(signum, frame):
        live.state["finished"] = f"aborted (signal {signum})"; live.finish(); sys.exit(128 + signum)
    signal.signal(signal.SIGINT, _abort); signal.signal(signal.SIGTERM, _abort)
    print(f"tps: {len(jobs)} jobs, commit {commit} ({branch}): {a.change}")
    for eng, mo, c, me in jobs:
        label = f"{eng} {mo} {c if isinstance(c, str) else '/'.join(c)} {me}"
        live.job(engine=eng, model=mo, config=c if isinstance(c, str) else "_".join(c), metric=me)
        t0 = time.time()
        try:
            if eng == "nomnom": rec = bench_nomnom(mo, c, me, a.reps, live, meta)
            elif eng == "llama": rec = bench_llama(mo, c[1], c[0], me, live, meta)
            else: rec = bench_mlx(mo, c, live, meta)
        except Exception as ex:
            rec = None; live.line(f"!! {label}: {ex}")
        if rec:
            rec["wall_s"] = round(time.time() - t0, 1); append_run(rec); recs.append(rec)
            print(f"  {label:60s} {rec['value']:9.2f} {rec['unit']}" + (f"  rss {rec['rss_gb']} GB" if rec.get('rss_gb') else ""))
            live.done(rec)
        else:
            print(f"  {label:60s} SKIPPED (model/binary missing or parse failed)")
            live.done({"engine": eng, "model": mo, "metric": me, "value": None, "skipped": True})
    live.finish()
    if recs and not a.no_tpsmd:
        rows = tpsmd_rows(a.change, recs)
        if rows:
            with open(TPSMD, "a") as f: f.write("\n".join(rows) + "\n")
            print(f"tps: appended {len(rows)} row(s) to docs/perf/TPS.md")
    print(f"tps: {len(recs)} records -> tools/tps/runs.jsonl  (dashboard: make tps)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
