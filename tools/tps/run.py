#!/usr/bin/env python3
"""tools/tps/run.py - the benchmark harness behind the live TPS dashboard.

Every measurement becomes one record in tools/tps/runs.jsonl (the data the
dashboard graphs), the job in flight is mirrored into live.json (the page
shows it with its streaming output), rows are appended to docs/perf/TPS.md
and a per-run report is written to tools/tps/last_report.md.

  make tpsbench-all CHANGE="what changed"                 # the full matrix
  make tpsbench CHANGE="..." [MODELS=..] [CONFIGS=..] [METRICS=..] [REPS=3] [LLAMA=1]
  python3 tools/tps/run.py --change "..." --all --gate     # same as tpsbench-all
  python3 tools/tps/run.py --report-only "substring of a change"

Methodology (details: tools/tps/README.md)
  * preflight: load average, memory free %, swap, foreign CPU hogs are
    recorded with every record (`machine`) and printed; --strict refuses a
    busy machine. Numbers taken under pressure are still numbers - but they
    say so.
  * warm-up + reps: decode/e2e = NN_MB_PASSES=reps+1 in ONE process, pass 0
    discarded; prefill = reps separate processes (cold caches each time).
    Records carry value (median), min, max, spread % = (max-min)/median.
  * interleaving: for each model x metric the engines run back to back
    (nomnom configs, then llama.cpp, then MLX) so thermal state is shared.
  * in-depth: nomnom runs carry the NN_PROFILE phase split (ms/step per
    bucket) and the GPU/CPU wall of the heterogeneous GEMMs (`phases`,
    `hetero`), peak RSS for prefill, and the argmax fnv for decode.
  * --gate runs the perf-correctness gate first (default path, and the
    metal variant when a metal config is measured); the summary is attached
    to every record - a fast wrong number is not a number.

Metrics
  decode       tg128: 128 greedy tokens after a 4-token warm prompt
  prefill      pp512: 512-token GEMM prefill (one process per rep)
  prefill1800  pp1800: 1800-token chunked prefill (chunks of 512)
  d1800        decode at depth 1800: 32 tokens after an 1800-token prefill
  e2e          512-token prompt + 128 generated tokens, prefill+decode timed
               (nomnom NN_MB_E2E; llama-bench -pg 512,128; MLX prompt+gen)
"""
import argparse, datetime, json, os, re, shutil, signal, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RUNS = os.path.join(HERE, "runs.jsonl")
LIVE = os.path.join(HERE, "live.json")
REPORT = os.path.join(HERE, "last_report.md")
TPSMD = os.path.join(ROOT, "docs", "perf", "TPS.md")
CFG = json.load(open(os.path.join(HERE, "models.json")))
METRIC_MAP = {"decode": "decode_tg128", "prefill": "prefill_pp512", "prefill256": "prefill_pp256",
              "prefill1800": "prefill_pp1800", "d1800": "decode_d1800", "e2e": "e2e_512_128"}
ALL_MODELS = "q15,q05,smol"
ALL_CONFIGS = "cpu_tiled_q8,metal_tiled_q8"
ALL_METRICS = "decode,prefill,prefill1800,d1800,e2e"
LONG_PROMPT = ("The quick brown fox jumps over the lazy dog while the patient old owl watches from the oak. " * 48)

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
    print("tps: machine " + json.dumps(st))
    for w in warn: print("tps: WARNING " + w)
    if warn and strict: sys.exit("tps: refusing to measure on a busy machine (--strict)")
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

def run_cmd(cmd, env, live, timeout=3600):
    """Run cmd (list) with env additions; stream merged stdout/stderr into live; (rc, lines, wall)."""
    live.line("$ " + " ".join(f"{k}={v}" for k, v in sorted(env.items()) if k.startswith("NN_")) + " " + " ".join(cmd))
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, **env}, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    for ln in p.stdout:
        lines.append(ln.rstrip("\n")); live.line(ln)
    rc = p.wait(timeout=timeout)
    return rc, lines, time.time() - t0

# ---------------------------------------------------------------- parsing + stats
RE_PASS = re.compile(r"^\s*pass (\d+): .*-> ([0-9.]+) tok/s")
RE_E2E = re.compile(r"^\s*e2e pass (\d+): .*-> ([0-9.]+) tok/s \(prefill ([0-9.]+)s, decode ([0-9.]+)s\)")
RE_PREFILL = re.compile(r"prefill .*-> ([0-9.]+) tok/s")
RE_RSS = re.compile(r"\s*([0-9]+)\s+maximum resident set size")
RE_FNV = re.compile(r"fnv=([0-9a-f]+)")
RE_PROFILE = re.compile(r"\[NN_PROFILE\].*ms/step: qkv ([0-9.]+) scores ([0-9.]+) mix ([0-9.]+) moe ([0-9.]+) final ([0-9.]+)")
RE_HETERO = re.compile(r"\[NN_HETERO\] gemms=(\d+) \(gpu-only (\d+)\) gpu_wall=([0-9.]+)s gpu_busy=([0-9.]+)s cpu_wall=([0-9.]+)s")

def stats(samples):
    v = statistics.median(samples); lo, hi = min(samples), max(samples)
    return {"value": round(v, 2), "min": round(lo, 2), "max": round(hi, 2), "n": len(samples),
            "spread_pct": round(100.0 * (hi - lo) / v, 1) if v else None}

def parse_side(lines):
    """phases / hetero / fnv / rss from a nomnom run's output."""
    out = {}
    for ln in lines:
        m = RE_PROFILE.search(ln)
        if m: out["phases"] = {k: float(m.group(i + 1)) for i, k in enumerate(["qkv", "scores", "mix", "moe", "final"])}
        m = RE_HETERO.search(ln)
        if m: out["hetero"] = {"gemms": int(m.group(1)), "gpu_only": int(m.group(2)), "gpu_wall_s": float(m.group(3)),
                               "gpu_busy_s": float(m.group(4)), "cpu_wall_s": float(m.group(5))}
        m = RE_FNV.search(ln)
        if m: out["fnv"] = m.group(1)
        m = RE_RSS.search(ln)
        if m: out["rss_gb"] = max(out.get("rss_gb", 0.0), int(m.group(1)) / 1073741824.0)
    return out

# ---------------------------------------------------------------- engines
def bench_nomnom(model, config, metric, reps, live, meta):
    m = CFG["models"][model]; mdir = expand(m["dir"])
    if not os.path.isdir(mdir): return None
    env = dict(CFG["configs"][config]["env"]); env["NN_PROFILE"] = "1"
    samples, side, extra, notes = [], {}, {}, ""
    timecmd = ["/usr/bin/time", "-l"] if sys.platform == "darwin" and os.path.exists("/usr/bin/time") else []
    if metric in ("decode_tg128", "decode_d1800", "e2e_512_128"):
        env["NN_MB_PASSES"] = str(reps + 1); n = "128"
        if metric == "decode_d1800": env["NN_MB_DEPTH"] = "1800"; n = "32"
        if metric == "e2e_512_128": env["NN_MB_DEPTH"] = "512"; env["NN_MB_E2E"] = "1"
        rc, lines, wall = run_cmd(timecmd + ["./build/nomnom", "modelbench", mdir, n], env, live)
        pf, dec = [], []
        for ln in lines:
            if metric == "e2e_512_128":
                mm = RE_E2E.match(ln)
                if mm and int(mm.group(1)) > 0:
                    samples.append(float(mm.group(2))); pf.append(float(mm.group(3))); dec.append(float(mm.group(4)))
            else:
                mm = RE_PASS.match(ln)
                if mm and int(mm.group(1)) > 0: samples.append(float(mm.group(2)))
        side = parse_side(lines)
        if pf: extra["e2e_split_s"] = {"prefill": round(statistics.median(pf), 3), "decode": round(statistics.median(dec), 3)}
        notes = f"median of passes 1..{reps} (pass 0 = warm-up)"
    elif metric in ("prefill_pp512", "prefill_pp256", "prefill_pp1800"):
        T = {"prefill_pp512": "512", "prefill_pp256": "256", "prefill_pp1800": "1800"}[metric]
        for r in range(reps):
            rc, lines, wall = run_cmd(timecmd + ["./build/nomnom", "prefill", mdir, T], env, live)
            for ln in lines:
                mt = RE_PREFILL.search(ln)
                if mt: samples.append(float(mt.group(1)))
            s2 = parse_side(lines)
            if "rss_gb" in s2: side["rss_gb"] = max(side.get("rss_gb", 0.0), s2["rss_gb"])
            for k in ("phases", "hetero"):
                if k in s2: side[k] = s2[k]
        notes = f"median of {reps} process runs"
    else:
        return None
    if not samples: return None
    st = stats(samples)
    rec = dict(meta, engine="nomnom", model=model, config=config, metric=metric, unit="tok/s",
               samples=[round(s, 2) for s in samples], **st,
               rss_gb=round(side["rss_gb"], 2) if side.get("rss_gb") else None,
               phases=side.get("phases"), hetero=side.get("hetero"), fnv=side.get("fnv"), **extra,
               notes=notes + f"; spread {st['spread_pct']}%" + (f"; fnv={side['fnv']}" if side.get("fnv") else ""))
    return rec

def bench_llama(model, quant, backend, metric, live, meta):
    m = CFG["models"][model]; gguf = expand(m.get("gguf", {}).get(quant, ""))
    if not gguf or not os.path.exists(gguf) or not shutil.which("llama-bench"): return None
    ngl = ["-ngl", "99"] if backend == "metal" else ["-ngl", "0", "-t", "8"]
    args = {"decode_tg128": ["-p", "0", "-n", "128"], "prefill_pp512": ["-p", "512", "-n", "0"],
            "prefill_pp256": ["-p", "256", "-n", "0"], "prefill_pp1800": ["-p", "1800", "-n", "0"],
            "decode_d1800": ["-p", "0", "-n", "128", "-d", "1800"],
            "e2e_512_128": ["-p", "0", "-n", "0", "-pg", "512,128"]}.get(metric)
    if not args: return None
    rc, lines, wall = run_cmd(["llama-bench", "-m", gguf, *args, "-r", "3", *ngl, "-o", "json"], {}, live)
    txt = "\n".join(lines); i = txt.find("["); j = txt.rfind("]")
    try: arr = json.loads(txt[i:j + 1]) if i >= 0 else []
    except Exception: arr = []
    if not arr: return None
    e = arr[-1]; val = float(e.get("avg_ts", 0)); sd = float(e.get("stddev_ts", 0))
    ver = f"{e.get('build_commit', '')} ({e.get('build_number', '')})"
    return dict(meta, commit=ver, engine="llama.cpp", model=model,
                config=f"{backend}_{quant}" + ("" if backend == "metal" else "_t8"), metric=metric, unit="tok/s",
                samples=[round(val, 2)], value=round(val, 2), min=round(val - sd, 2), max=round(val + sd, 2), n=3,
                spread_pct=round(200.0 * sd / val, 1) if val else None, rss_gb=None,
                notes=f"llama-bench {ver} r=3 mean, sd={sd:.2f}" + ("; -d 1800 -n 128" if metric == "decode_d1800" else "") +
                      ("; -pg 512,128" if metric == "e2e_512_128" else ""))

def exact_prompt(model_path, n_tokens):
    """A prompt that the model's OWN tokenizer encodes to exactly n_tokens (same
    count every engine measures), built by truncating LONG_PROMPT's token ids."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(expand(model_path))
        ids = tok.encode(LONG_PROMPT, add_special_tokens=False)
        while len(ids) < n_tokens: ids = ids + ids
        text = tok.decode(ids[:n_tokens])
        # re-encode and trim until the round trip lands on exactly n_tokens
        for _ in range(8):
            k = len(tok.encode(text, add_special_tokens=False))
            if k == n_tokens: break
            ids = ids[: max(1, len(ids[:n_tokens]) - (k - n_tokens))]; text = tok.decode(ids)
        return text
    except Exception:
        return LONG_PROMPT

def bench_mlx(model, variant, metric, live, meta):
    m = CFG["models"][model]; repo = m.get("mlx", {}).get(variant)
    if not repo: return None
    if repo.startswith("~") and not os.path.isdir(expand(repo)): return None   # not converted yet
    repo = expand(repo) if repo.startswith("~") else repo
    if metric == "decode_tg128": prompt, ntok = "Write a long story about a dragon who learns to code in C.", "128"
    elif metric == "prefill_pp512": prompt, ntok = exact_prompt(repo, 512), "1"
    elif metric == "e2e_512_128": prompt, ntok = exact_prompt(repo, 512), "128"
    else: return None
    rc, lines, wall = run_cmd([sys.executable, "-m", "mlx_lm.generate", "--model", repo, "--max-tokens", ntok, "--prompt", prompt], {}, live)
    P = pp = G = tg = None; peak = None
    for ln in lines:
        mm = re.search(r"Prompt: (\d+) tokens, ([0-9.]+) tokens-per-sec", ln)
        if mm: P, pp = int(mm.group(1)), float(mm.group(2))
        mm = re.search(r"Generation: (\d+) tokens, ([0-9.]+) tokens-per-sec", ln)
        if mm: G, tg = int(mm.group(1)), float(mm.group(2))
        mm = re.search(r"Peak memory: ([0-9.]+) GB", ln)
        if mm: peak = float(mm.group(1))
    if metric == "decode_tg128": val, note = tg, f"generation {G} tokens"
    elif metric == "prefill_pp512": val, note = pp, f"prompt {P} tokens (target ~512)"
    else:
        if not (P and pp and G and tg): return None
        # normalized to the metric's 512-prompt + 128-gen using the MEASURED rates
        # (the probe prompt is ~P tokens; rates, not token counts, are what carry)
        val = 640.0 / (512.0 / pp + 128.0 / tg)
        note = f"640 / (512/{pp:.1f} + 128/{tg:.1f}) from a {P}-token prompt probe and {G} generated"
    if val is None: return None
    return dict(meta, commit=f"mlx-{__import__('importlib.metadata').metadata.version('mlx')}", engine="mlx", model=model, config=variant, metric=metric, unit="tok/s",
                samples=[round(val, 2)], value=round(val, 2), min=round(val, 2), max=round(val, 2), n=1, spread_pct=None,
                rss_gb=peak, notes=f"mlx_lm.generate ({os.path.basename(repo)}); {note}; single run; same base checkpoint (mlx_lm convert -q)")

# ---------------------------------------------------------------- gate
def run_gate(env, live):
    rc, lines, wall = run_cmd(["sh", "tests/perf/correctness.sh", "check"], env, live)
    for ln in reversed(lines):
        if ln.startswith("perf correctness gate:"):
            mm = re.search(r"(\d+) ran, (\d+) skipped, (\d+) FAILED", ln)
            if mm: return f"{int(mm.group(1)) - int(mm.group(3))}/{mm.group(1)}" + (f" ({mm.group(2)} skipped)" if int(mm.group(2)) else "")
    return "no summary (rc=%d)" % rc

# ---------------------------------------------------------------- report
def report(recs, change, meta, gate, machine):
    models = sorted({r["model"] for r in recs}, key=lambda x: list(CFG["models"]).index(x) if x in CFG["models"] else 99)
    metrics = [x for x in METRIC_MAP.values() if any(r["metric"] == x for r in recs)]
    out = [f"# TPS report — {change}", "", f"commit {meta['commit']} ({meta['branch']}) · {meta['ts']} · {CFG['host']}",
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
                cells.append(f"**{r['value']}**" + (f" ±{r['spread_pct']}%" if r.get("spread_pct") is not None else "") if r else "—")
            rss = max([x.get("rss_gb") or 0 for x in ms.values()] or [0])
            out.append(f"| {eng} · {cfg} | " + " | ".join(cells) + f" | {rss:.1f} GB |" if rss else f"| {eng} · {cfg} | " + " | ".join(cells) + " | — |")
        # gap lines: nomnom best vs best external per metric
        gaps = []
        for me in metrics:
            nom = [r for r in recs if r["model"] == mo and r["metric"] == me and r["engine"] == "nomnom"]
            ext = [r for r in recs if r["model"] == mo and r["metric"] == me and r["engine"] != "nomnom"]
            if nom and ext:
                nb = max(nom, key=lambda r: r["value"]); eb = max(ext, key=lambda r: r["value"])
                gaps.append(f"{me}: nomnom {nb['value']} ({nb['config']}) vs {eb['engine']} {eb['value']} ({eb['config']}) → **{nb['value'] / eb['value']:.2f}×**")
        if gaps: out.append(""); out.append("Lines to beat: " + " · ".join(gaps))
        # phases of the nomnom rows
        ph = [(r["config"], r["metric"], r["phases"], r.get("hetero")) for r in recs if r["model"] == mo and r["engine"] == "nomnom" and r.get("phases")]
        if ph:
            out.append(""); out.append("Phase split (ms/step: qkv · attn scores · attn mix · ffn/moe · final) and GPU/CPU wall of the split GEMMs:")
            for cfg, me, p, h in ph:
                out.append(f"- {cfg} {me}: {p['qkv']} · {p['scores']} · {p['mix']} · {p['moe']} · {p['final']}" +
                           (f" — GEMMs {h['gemms']} gpu_wall {h['gpu_wall_s']}s busy {h['gpu_busy_s']}s cpu_wall {h['cpu_wall_s']}s" if h else ""))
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
        d = ms.get("decode_tg128"); p = ms.get("prefill_pp512") or ms.get("prefill_pp256")
        rss = max([x["rss_gb"] for x in ms.values() if x.get("rss_gb")] or [0])
        extras = [f"{k} {ms[k]['value']}" for k in ("prefill_pp1800", "decode_d1800", "e2e_512_128") if k in ms]
        rows.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            recs[0]["ts"][:10], recs[0]["commit"], change, model, config,
            d["value"] if d else "—", (str(p["value"]) + (" (T=256)" if p["metric"].endswith("256") else "")) if p else "—",
            ("%.1f GB" % rss) if rss else "—", "harness: " + (" · ".join(extras) if extras else "decode/prefill")))
    return rows

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--change", help="what changed (one phrase; the x-axis label)")
    ap.add_argument("--models", default="q15"); ap.add_argument("--configs", default=ALL_CONFIGS, help="nomnom configs; 'none' for anchor-only runs")
    ap.add_argument("--metrics", default="decode,prefill", help=",".join(METRIC_MAP))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--llama", action="store_true", help="llama.cpp anchors (Metal per GGUF + CPU q8_0 -t 8)")
    ap.add_argument("--mlx", action="store_true", help="MLX anchors where models.json has mlx repos")
    ap.add_argument("--all", action="store_true", help=f"the full matrix: models {ALL_MODELS}, configs {ALL_CONFIGS}, metrics {ALL_METRICS}, --llama --mlx")
    ap.add_argument("--gate", action="store_true", help="run the perf-correctness gate first and attach its summary")
    ap.add_argument("--strict", action="store_true", help="refuse to measure on a busy machine")
    ap.add_argument("--no-tpsmd", action="store_true"); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--report-only", metavar="CHANGE_SUBSTR", help="regenerate the report from runs.jsonl for a past change")
    a = ap.parse_args()
    if a.report_only:
        recs = [json.loads(l) for l in open(RUNS) if l.strip()]
        recs = [r for r in recs if a.report_only in r.get("change", "")]
        if not recs: sys.exit("no records match")
        print(report(recs, recs[-1]["change"], recs[-1], recs[-1].get("gate"), recs[-1].get("machine", {}))); return 0
    if not a.change: ap.error("--change is required")
    if a.all:
        a.models, a.configs, a.metrics, a.llama, a.mlx = ALL_MODELS, ALL_CONFIGS, ALL_METRICS, True, True
    metrics = [METRIC_MAP[x] for x in a.metrics.split(",") if x]
    models = [x for x in a.models.split(",") if x]; configs = [x for x in a.configs.split(",") if x and x != "none"]
    # interleaved job list: per model, per metric -> nomnom configs, llama configs, mlx
    jobs = []
    for mo in models:
        gg = CFG["models"][mo].get("gguf", {})
        for me in metrics:
            for c in configs: jobs.append(("nomnom", mo, c, me))
            if a.llama:
                for q in gg: jobs.append(("llama", mo, ("metal", q), me))
                if "q8_0" in gg: jobs.append(("llama", mo, ("cpu", "q8_0"), me))
                # C0: class-matched CPU 4-bit anchor (q15 decision input:
                # llama CPU Q4_0 tg128 >= 150 -> the CPU q4 GEMV is a
                # contender; < 130 -> authority-only, effort goes to GPU)
                if "q4_0" in gg and mo == "q15":
                    jobs.append(("llama", mo, ("cpu", "q4_0"), me))
            if a.mlx and me in ("decode_tg128", "prefill_pp512", "e2e_512_128"):
                for v in CFG["models"][mo].get("mlx", {}): jobs.append(("mlx", mo, v, me))
    if a.dry:
        for j in jobs: print(j)
        print(f"{len(jobs)} jobs"); return 0
    subprocess.check_call(["make", "build/nomnom"], cwd=ROOT, stdout=subprocess.DEVNULL)
    machine = preflight(a.strict)
    commit, branch = git_info()
    meta = {"ts": now_iso(), "commit": commit, "branch": branch, "change": a.change, "host": CFG["host"], "machine": machine}
    live = Live(a.change, len(jobs) + (1 if a.gate else 0)); recs = []
    def _abort(signum, frame):
        live.finish(f"aborted (signal {signum})"); sys.exit(128 + signum)
    signal.signal(signal.SIGINT, _abort); signal.signal(signal.SIGTERM, _abort)
    gate = None
    if a.gate:
        live.job(engine="gate", model="all", config="default", metric="perfgate")
        gate = run_gate({}, live)
        if any("NN_BACKEND" in CFG["configs"][c]["env"] for c in configs):
            gate += "; metal " + run_gate({"NN_BACKEND": "metal"}, live)
        meta["gate"] = gate; print(f"tps: gate {gate}")
        live.done({"engine": "gate", "model": "all", "metric": "perfgate", "value": None, "gate": gate})
    print(f"tps: {len(jobs)} jobs, commit {commit} ({branch}): {a.change}")
    for eng, mo, c, me in jobs:
        label = f"{eng} {mo} {c if isinstance(c, str) else '/'.join(c)} {me}"
        live.job(engine=eng, model=mo, config=c if isinstance(c, str) else "_".join(c), metric=me)
        t0 = time.time()
        try:
            if eng == "nomnom": rec = bench_nomnom(mo, c, me, a.reps, live, meta)
            elif eng == "llama": rec = bench_llama(mo, c[1], c[0], me, live, meta)
            else: rec = bench_mlx(mo, c, me, live, meta)
        except Exception as ex:
            rec = None; live.line(f"!! {label}: {ex}")
        if rec:
            rec["wall_s"] = round(time.time() - t0, 1); rec["machine"] = machine_state()
            append_run(rec); recs.append(rec)
            sp = f" ±{rec['spread_pct']}%" if rec.get("spread_pct") is not None else ""
            print(f"  {label:58s} {rec['value']:9.2f} {rec['unit']}{sp}" + (f"  rss {rec['rss_gb']} GB" if rec.get('rss_gb') else ""))
            live.done(rec)
        else:
            print(f"  {label:58s} SKIPPED (model/binary missing or parse failed)")
            live.done({"engine": eng, "model": mo, "metric": me, "value": None, "skipped": True})
    live.finish()
    if recs:
        txt = report(recs, a.change, meta, gate, machine)
        print("\n" + txt)
        if not a.no_tpsmd:
            rows = tpsmd_rows(a.change, recs)
            if rows:
                with open(TPSMD, "a") as f: f.write("\n".join(rows) + "\n")
                print(f"tps: appended {len(rows)} row(s) to docs/perf/TPS.md")
        print(f"tps: {len(recs)} records -> tools/tps/runs.jsonl; report -> tools/tps/last_report.md (dashboard: make tps)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
