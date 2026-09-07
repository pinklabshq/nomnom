#!/usr/bin/env python3
"""tools/tps/run.py - the benchmark harness behind the live TPS dashboard.

Every measurement becomes one record in tools/tps/runs.jsonl (the data the
dashboard graphs), the job in flight is mirrored into live.json (the page shows
it with its streaming output), rows are appended to tools/tps/TPS.md and a
per-run report is written to tools/tps/last_report.md.

  python3 tools/tps/run.py --change "M2 decode" --gate --strict --models q15 --configs q4 --metrics decode
  python3 tools/tps/run.py --change "v2 final" --all --gate --strict
  python3 tools/tps/run.py --anchors --models q15 --metrics decode,prefill,d1800
  python3 tools/tps/run.py --report-only "substring of a change"

Methodology
  * preflight: load average, memory pressure, swap and foreign CPU hogs are
    recorded with every record (`machine`) and printed; --strict refuses to
    measure on a busy machine.
  * nomnom: one `nomnom bench <nnq> --json --reps N` process per model x config
    covers every metric (median of N after one warm-up inside the process; the
    JSON also carries per-rep samples, gpu_idle_us, dispatches/token, RSS).
  * anchors: llama.cpp via llama-bench -fa 1, MLX via `python3 -m mlx_lm
    benchmark`; the exact commands live in models.json and are printed.
  * --gate runs tests/perf/correctness.sh first and attaches its summary to
    every record - a fast wrong number is not a number.

Metrics
  decode       tg128: 128 greedy tokens after a 4-token prompt
  prefill      pp512: 512-token prefill
  prefill1800  pp1800: 1800-token prefill (chunked)
  d1800        decode at depth 1800: 32 tokens after an 1800-token prefill
  ttft         time to first token for a 512-token prompt (ms; lower is better)
"""
import argparse, datetime, json, os, re, shutil, signal, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RUNS = os.path.join(HERE, "runs.jsonl")
LIVE = os.path.join(HERE, "live.json")
REPORT = os.path.join(HERE, "last_report.md")
TPSMD = os.path.join(HERE, "TPS.md")
CFG = json.load(open(os.path.join(HERE, "models.json")))

METRIC_MAP = {"decode": "decode_tg128", "prefill": "prefill_pp512", "prefill1800": "prefill_pp1800",
              "d1800": "decode_d1800", "ttft": "ttft_ms"}
LOWER_IS_BETTER = {"ttft_ms"}
ALL_MODELS = "q15"
ALL_CONFIGS = "q4,q8"
ALL_METRICS = "decode,prefill,prefill1800,d1800,ttft"


def expand(p): return os.path.expanduser(p)
def now_iso(): return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_info():
    def g(*a):
        try: return subprocess.check_output(["git", *a], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception: return "?"
    dirty = g("status", "--porcelain") != ""
    return g("rev-parse", "--short", "HEAD") + ("+" if dirty else ""), g("rev-parse", "--abbrev-ref", "HEAD")


def write_live(state):
    tmp = LIVE + ".tmp"
    with open(tmp, "w") as f: json.dump(state, f)
    os.replace(tmp, LIVE)


def append_run(rec):
    with open(RUNS, "a") as f: f.write(json.dumps(rec, separators=(",", ":")) + "\n")


# ---------------------------------------------------------------- machine state
def machine_state():
    st = {"loadavg1": round(os.getloadavg()[0], 2)}
    try:
        out = subprocess.check_output(["memory_pressure", "-Q"], text=True, stderr=subprocess.DEVNULL)
        m = re.search(r"free percentage: (\d+)%", out)
        if m: st["mem_free_pct"] = int(m.group(1))
    except Exception: pass
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
        m = re.search(r"used = ([0-9.]+)M", out)
        if m: st["swap_used_gb"] = round(float(m.group(1)) / 1024.0, 2)
    except Exception: pass
    hogs = []
    try:
        for ln in subprocess.check_output(["ps", "-Aro", "pid,pcpu,comm"], text=True).splitlines()[1:8]:
            parts = ln.split(None, 2)
            if len(parts) < 3: continue
            pid, pcpu, comm = int(parts[0]), float(parts[1]), parts[2]
            base = os.path.basename(comm)
            if pid == os.getpid() or base in ("nomnom", "llama-bench", "run.py") or pcpu < 30.0: continue
            hogs.append(f"{base} {pcpu:.0f}%")
    except Exception: pass
    st["cpu_hogs"] = hogs
    return st


def preflight(strict):
    st = machine_state(); warn = []
    if st.get("loadavg1", 0) > 4.0: warn.append(f"load average {st['loadavg1']} (>4: another workload is running)")
    if st.get("cpu_hogs"): warn.append("foreign CPU load: " + ", ".join(st["cpu_hogs"]))
    if st.get("mem_free_pct", 100) < 15: warn.append(f"memory free {st['mem_free_pct']}% (<15%: swap pressure biases every number)")
    if st.get("swap_used_gb", 0) > 2.0: warn.append(f"swap in use {st['swap_used_gb']} GB")
    print("tps: machine " + json.dumps(st))
    for w in warn: print("tps: WARNING " + w)
    if warn and strict:
        sys.exit("tps: refusing to measure on a busy machine (--strict): " + "; ".join(warn))
    return st


# ---------------------------------------------------------------- live state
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
        self.state["results"].append(rec); self.state["results"] = self.state["results"][-24:]; write_live(self.state)
    def finish(self, why=None):
        self.state["running"] = False; self.state["job"] = None
        self.state["finished"] = why or now_iso(); write_live(self.state)


def run_cmd(cmd, live, timeout=3600, env=None):
    live.line("$ " + " ".join(cmd))
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, **(env or {})}, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    for ln in p.stdout:
        lines.append(ln.rstrip("\n")); live.line(ln)
    rc = p.wait(timeout=timeout)
    return rc, lines, time.time() - t0


def stats_of(samples):
    v = statistics.median(samples); lo, hi = min(samples), max(samples)
    return {"value": round(v, 2), "min": round(lo, 2), "max": round(hi, 2), "n": len(samples),
            "spread_pct": round(100.0 * (hi - lo) / v, 1) if v else None}


# ---------------------------------------------------------------- nomnom
def bench_nomnom(model, config, metrics, reps, live, meta):
    """One `nomnom bench --json` process covers every metric; returns a record per metric."""
    m = CFG["models"][model]
    art = expand(m.get("nnq", {}).get(CFG["configs"][config]["nnq"], ""))
    if not art or not os.path.exists(art):
        live.line(f"!! artifact missing: {art}")
        return []
    cmd = ["./build/nomnom", "bench", art, "--json", "--reps", str(reps), "--decode", "128",
           "--prefill", "512", "--depth", "1800"]
    rc, lines, wall = run_cmd(cmd, live)
    js = None
    for ln in reversed(lines):
        ln = ln.strip()
        if ln.startswith("{") and ln.endswith("}"):
            try: js = json.loads(ln); break
            except Exception: pass
    if js is None:
        live.line(f"!! nomnom bench produced no JSON (rc={rc})")
        return []
    field = {"decode_tg128": ("decode_tps", "decode_samples"), "prefill_pp512": ("prefill_tps", "prefill_samples"),
             "prefill_pp1800": ("prefill_depth_tps", None), "decode_d1800": ("decode_depth_tps", None),
             "ttft_ms": ("ttft_ms", None)}
    out = []
    for me in metrics:
        key, skey = field[me]
        if key not in js: continue
        samples = js.get(skey) or [js[key]]
        st = stats_of([float(s) for s in samples])
        st["value"] = round(float(js[key]), 2)
        out.append(dict(meta, engine="nomnom", model=model, config=config, metric=me,
                        unit="ms" if me in LOWER_IS_BETTER else "tok/s", samples=samples, **st,
                        rss_gb=js.get("rss_gb"), load_ms=js.get("load_ms"), gpu_idle_us=js.get("gpu_idle_us"),
                        gpu_ms_per_token=js.get("gpu_ms_per_token"), dispatches_per_token=js.get("dispatches_per_token"),
                        notes=f"nomnom bench --reps {reps} (median after one warm-up); "
                              f"dispatches/token {js.get('dispatches_per_token')}, gpu {js.get('gpu_ms_per_token')} ms/token, "
                              f"gpu_idle {js.get('gpu_idle_us')} us; spread {st['spread_pct']}%"))
    return out


# ---------------------------------------------------------------- anchors
def llama_bin():
    for p in (os.path.expanduser("~/llama.cpp/bin/llama-bench"), shutil.which("llama-bench") or ""):
        if p and os.path.exists(p): return p
    return None


def bench_llama(model, quant, metric, live, meta):
    m = CFG["models"][model]
    gguf = expand(m.get("gguf", {}).get(quant, ""))
    lb = llama_bin()
    if not gguf or not os.path.exists(gguf) or not lb: return None
    args = {"decode_tg128": ["-p", "0", "-n", "128"], "prefill_pp512": ["-p", "512", "-n", "0"],
            "prefill_pp1800": ["-p", "1800", "-n", "0"], "decode_d1800": ["-p", "0", "-n", "128", "-d", "1800"]}.get(metric)
    if not args: return None
    rc, lines, wall = run_cmd([lb, "-m", gguf, *args, "-ngl", "99", "-fa", "1", "-r", "3", "-o", "json"], live)
    txt = "\n".join(lines); i, j = txt.find("["), txt.rfind("]")
    try: arr = json.loads(txt[i:j + 1]) if i >= 0 else []
    except Exception: arr = []
    if not arr: return None
    e = arr[-1]; val = float(e.get("avg_ts", 0)); sd = float(e.get("stddev_ts", 0))
    ver = f"{e.get('build_commit', '')} ({e.get('build_number', '')})"
    return dict(meta, commit_engine=ver, engine="llama.cpp", model=model, config=f"metal_{quant}", metric=metric,
                unit="tok/s", samples=[round(val, 2)], value=round(val, 2), min=round(val - sd, 2), max=round(val + sd, 2),
                n=3, spread_pct=round(200.0 * sd / val, 1) if val else None, rss_gb=None,
                notes=f"llama-bench {ver} -fa 1 -ngl 99 r=3 mean, sd={sd:.2f}")


def bench_mlx(model, variant, metric, live, meta):
    m = CFG["models"][model]
    repo = m.get("mlx", {}).get(variant)
    if not repo: return None
    repo = expand(repo)
    if not os.path.isdir(repo): return None
    if metric in ("decode_tg128", "prefill_pp512"): p, g = "512", "128"
    elif metric in ("decode_d1800", "prefill_pp1800"): p, g = "1800", "32"
    else: return None
    rc, lines, wall = run_cmd([sys.executable, "-m", "mlx_lm", "benchmark", "--model", repo, "-p", p, "-g", g, "-n", "3"],
                              live, env={"KMP_DUPLICATE_LIB_OK": "TRUE"})
    prompt_tps, gen_tps, peak = [], [], None
    for ln in lines:
        mm = re.search(r"prompt_tps=([0-9.]+), generation_tps=([0-9.]+), peak_memory=([0-9.]+)", ln)
        if mm and ln.strip().startswith("Trial"):
            prompt_tps.append(float(mm.group(1))); gen_tps.append(float(mm.group(2))); peak = float(mm.group(3))
    if not gen_tps: return None
    samples = gen_tps if metric.startswith("decode") else prompt_tps
    st = stats_of(samples)
    return dict(meta, engine="mlx", model=model, config=variant, metric=metric, unit="tok/s", samples=samples, **st,
                rss_gb=peak, notes=f"mlx_lm benchmark -p {p} -g {g} -n 3 (median of trials); peak {peak} GB")


def check_anchors(model, metrics, live, meta, strict):
    """Re-measure the recorded anchors and warn on >5% drift."""
    rec = CFG["models"][model].get("anchors")
    if not rec: sys.exit(f"tps: no anchors recorded for {model}")
    print(f"tps: re-measuring anchors for {model} (recorded {rec.get('measured')})")
    out, drift = [], []
    for eng, cfgs in (("llama.cpp", rec.get("llama.cpp", {})), ("mlx", rec.get("mlx", {}))):
        for cfg, vals in cfgs.items():
            if not isinstance(vals, dict): continue
            for me in metrics:
                if me not in vals: continue
                live.job(engine=eng, model=model, config=cfg, metric=me)
                r = (bench_llama(model, cfg.replace("metal_", ""), me, live, meta) if eng == "llama.cpp"
                     else bench_mlx(model, cfg, me, live, meta))
                if not r: print(f"  {eng:9s} {cfg:12s} {me:16s} SKIPPED"); live.done({"engine": eng, "skipped": True}); continue
                was, got = float(vals[me]), r["value"]
                d = 100.0 * (got - was) / was
                flag = "ok" if abs(d) <= 5 else "DRIFT"
                if abs(d) > 5: drift.append(f"{eng} {cfg} {me}: recorded {was}, measured {got} ({d:+.1f}%)")
                print(f"  {eng:9s} {cfg:12s} {me:16s} recorded {was:9.1f}  measured {got:9.1f}  {d:+6.1f}%  {flag}")
                r["notes"] += f"; anchor re-measure vs recorded {was} ({d:+.1f}%)"
                append_run(r); out.append(r); live.done(r)
    for d in drift: print("tps: WARNING anchor drift " + d)
    if drift and strict: print("tps: anchors moved more than 5%; update models.json after investigating")
    return out


# ---------------------------------------------------------------- gate
def run_gate(live):
    rc, lines, wall = run_cmd(["sh", "tests/perf/correctness.sh", "check"], live)
    for ln in reversed(lines):
        if ln.startswith("perf correctness gate:"):
            mm = re.search(r"(\d+) ran, (\d+) skipped, (\d+) FAILED", ln)
            if mm:
                ran, skipped, failed = (int(mm.group(i)) for i in (1, 2, 3))
                return f"{ran - failed}/{ran}" + (f" ({skipped} skipped)" if skipped else ""), failed == 0
    return f"no summary (rc={rc})", False


# ---------------------------------------------------------------- report
def report(recs, change, meta, gate, machine):
    models = sorted({r["model"] for r in recs}, key=lambda x: list(CFG["models"]).index(x) if x in CFG["models"] else 99)
    metrics = [x for x in METRIC_MAP.values() if any(r["metric"] == x for r in recs)]
    out = [f"# TPS report — {change}", "",
           f"commit {meta['commit']} ({meta['branch']}) · {meta['ts']} · {CFG['host']}",
           f"gate: {gate or 'not run'} · machine at start: {json.dumps(machine)}", ""]
    for mo in models:
        name = CFG["models"].get(mo, {}).get("name", mo)
        rows = {}
        for r in recs:
            if r["model"] != mo: continue
            rows.setdefault((r["engine"], r["config"]), {})[r["metric"]] = r
        out.append(f"## {name} ({mo})"); out.append("")
        out.append("| engine · config | " + " | ".join(metrics) + " | RSS |")
        out.append("|---|" + "---|" * (len(metrics) + 1))
        for (eng, cfg), ms in sorted(rows.items(), key=lambda kv: (kv[0][0] != "nomnom", kv[0][0], kv[0][1])):
            cells = []
            for me in metrics:
                r = ms.get(me)
                cells.append((f"**{r['value']}**" + (f" ±{r['spread_pct']}%" if r.get("spread_pct") is not None else "")) if r else "—")
            rss = max([x.get("rss_gb") or 0 for x in ms.values()] or [0])
            out.append(f"| {eng} · {cfg} | " + " | ".join(cells) + (f" | {rss:.2f} GB |" if rss else " | — |"))
        gaps = []
        for me in metrics:
            nom = [r for r in recs if r["model"] == mo and r["metric"] == me and r["engine"] == "nomnom"]
            ext = [r for r in recs if r["model"] == mo and r["metric"] == me and r["engine"] != "nomnom"]
            better = min if me in LOWER_IS_BETTER else max
            if nom and ext:
                nb = better(nom, key=lambda r: r["value"]); eb = better(ext, key=lambda r: r["value"])
                ratio = eb["value"] / nb["value"] if me in LOWER_IS_BETTER else nb["value"] / eb["value"]
                gaps.append(f"{me}: nomnom {nb['value']} ({nb['config']}) vs {eb['engine']} {eb['value']} ({eb['config']}) → **{ratio:.2f}×**")
        if gaps: out.append(""); out.append("Lines to beat: " + " · ".join(gaps))
        det = [r for r in recs if r["model"] == mo and r["engine"] == "nomnom" and r.get("dispatches_per_token")]
        if det:
            out.append(""); out.append("nomnom internals (per token):")
            for r in det:
                out.append(f"- {r['config']} {r['metric']}: {r['dispatches_per_token']} dispatches, "
                           f"{r.get('gpu_ms_per_token')} ms GPU, {r.get('gpu_idle_us')} µs idle, load {r.get('load_ms')} ms")
        out.append("")
    txt = "\n".join(out)
    with open(REPORT, "w") as f: f.write(txt + "\n")
    return txt


def tpsmd_rows(change, recs):
    by = {}
    for r in recs:
        if r["engine"] != "nomnom": continue
        by.setdefault((r["model"], r["config"]), {})[r["metric"]] = r
    rows = []
    for (model, config), ms in sorted(by.items()):
        def v(k): return ms[k]["value"] if k in ms else "—"
        rss = max([x.get("rss_gb") or 0 for x in ms.values()] or [0])
        rows.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            recs[0]["ts"][:10], recs[0]["commit"], change, model, config, v("decode_tg128"),
            v("prefill_pp512"), v("decode_d1800"), v("ttft_ms"), ("%.2f GB" % rss) if rss else "—"))
    if rows and not os.path.exists(TPSMD):
        rows.insert(0, "| date | commit | change | model | config | decode tg128 | prefill pp512 | decode @1800 | ttft ms | RSS |\n|---|---|---|---|---|---|---|---|---|---|")
    return rows


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--change", help="what changed (one phrase; the x-axis label)")
    ap.add_argument("--models", default="q15")
    ap.add_argument("--configs", default="q4", help="nomnom configs (models.json 'configs'); 'none' for anchor-only runs")
    ap.add_argument("--metrics", default="decode,prefill", help=",".join(METRIC_MAP))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--llama", action="store_true", help="llama.cpp anchors (Metal, -fa 1)")
    ap.add_argument("--mlx", action="store_true", help="MLX anchors")
    ap.add_argument("--all", action="store_true", help=f"models {ALL_MODELS}, configs {ALL_CONFIGS}, metrics {ALL_METRICS}, --llama --mlx")
    ap.add_argument("--anchors", action="store_true", help="re-measure the recorded anchors and report drift")
    ap.add_argument("--gate", action="store_true", help="run the pinned-logits gate first and attach its summary")
    ap.add_argument("--strict", action="store_true", help="refuse to measure on a busy machine")
    ap.add_argument("--no-tpsmd", action="store_true"); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--report-only", metavar="CHANGE_SUBSTR")
    a = ap.parse_args()

    if a.report_only:
        recs = [json.loads(l) for l in open(RUNS) if l.strip()]
        recs = [r for r in recs if a.report_only in r.get("change", "")]
        if not recs: sys.exit("no records match")
        print(report(recs, recs[-1]["change"], recs[-1], recs[-1].get("gate"), recs[-1].get("machine", {})))
        return 0
    if a.all:
        a.models, a.configs, a.metrics, a.llama, a.mlx = ALL_MODELS, ALL_CONFIGS, ALL_METRICS, True, True
    if not a.change and not a.anchors: ap.error("--change is required")

    metrics = [METRIC_MAP[x] for x in a.metrics.split(",") if x]
    models = [x for x in a.models.split(",") if x]
    configs = [x for x in a.configs.split(",") if x and x != "none"]

    jobs = []
    for mo in models:
        for c in configs: jobs.append(("nomnom", mo, c, metrics))
        for me in metrics:
            if a.llama:
                for q in CFG["models"][mo].get("gguf", {}):
                    if q in ("q4_0", "q8_0"): jobs.append(("llama", mo, q, me))
            if a.mlx:
                for v in CFG["models"][mo].get("mlx", {}): jobs.append(("mlx", mo, v, me))
    if a.dry:
        for j in jobs: print(j)
        print(f"{len(jobs)} jobs"); return 0

    subprocess.check_call(["make", "build/nomnom"], cwd=ROOT, stdout=subprocess.DEVNULL)
    machine = preflight(a.strict)
    commit, branch = git_info()
    meta = {"ts": now_iso(), "commit": commit, "branch": branch, "change": a.change or "anchor re-measure",
            "host": CFG["host"], "machine": machine}
    live = Live(meta["change"], len(jobs) + (1 if a.gate else 0))
    recs, gate, gate_ok = [], None, True

    def _abort(signum, frame):
        live.finish(f"aborted (signal {signum})"); sys.exit(128 + signum)
    signal.signal(signal.SIGINT, _abort); signal.signal(signal.SIGTERM, _abort)

    if a.gate:
        live.job(engine="gate", model="all", config="-", metric="perfgate")
        gate, gate_ok = run_gate(live)
        meta["gate"] = gate
        print(f"tps: gate {gate}")
        live.done({"engine": "gate", "model": "all", "metric": "perfgate", "value": None, "gate": gate})
        if not gate_ok and a.strict:
            live.finish("gate failed")
            sys.exit("tps: refusing to record numbers with a failing correctness gate (--strict)")

    if a.anchors:
        for mo in models: recs += check_anchors(mo, metrics, live, meta, a.strict)
        live.finish()
        return 0

    print(f"tps: {len(jobs)} jobs, commit {commit} ({branch}): {meta['change']}")
    for job in jobs:
        eng, mo, c, me = job
        label = f"{eng} {mo} {c} {me if isinstance(me, str) else ','.join(me)}"
        live.job(engine=eng, model=mo, config=c, metric=me if isinstance(me, str) else ",".join(me))
        t0 = time.time()
        try:
            if eng == "nomnom": got = bench_nomnom(mo, c, me, a.reps, live, meta)
            elif eng == "llama": got = [bench_llama(mo, c, me, live, meta)]
            else: got = [bench_mlx(mo, c, me, live, meta)]
        except Exception as ex:
            got = []; live.line(f"!! {label}: {ex}")
        got = [g for g in got if g]
        if not got:
            print(f"  {label:52s} SKIPPED (artifact/binary missing or parse failed)")
            live.done({"engine": eng, "model": mo, "metric": str(me), "value": None, "skipped": True})
            continue
        for rec in got:
            rec["wall_s"] = round(time.time() - t0, 1); rec["machine"] = machine_state()
            append_run(rec); recs.append(rec)
            sp = f" ±{rec['spread_pct']}%" if rec.get("spread_pct") is not None else ""
            print(f"  {eng} {mo} {rec['config']} {rec['metric']:16s} {rec['value']:9.2f} {rec['unit']}{sp}"
                  + (f"  rss {rec['rss_gb']} GB" if rec.get("rss_gb") else ""))
            live.done(rec)
    live.finish()

    if recs:
        txt = report(recs, meta["change"], meta, gate, machine)
        print("\n" + txt)
        if not a.no_tpsmd:
            rows = tpsmd_rows(meta["change"], recs)
            if rows:
                with open(TPSMD, "a") as f: f.write("\n".join(rows) + "\n")
                print(f"tps: appended {len(rows)} row(s) to tools/tps/TPS.md")
        print(f"tps: {len(recs)} records -> tools/tps/runs.jsonl; report -> tools/tps/last_report.md (dashboard: make tps)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
