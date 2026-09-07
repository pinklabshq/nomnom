#!/bin/sh
# Pinned-logits gate.
#   sh tests/perf/correctness.sh capture   # (re)write tests/perf/ref/<cfg>.json from the current build (sign-off required)
#   sh tests/perf/correctness.sh check     # compare the current build against the pinned refs
# Artifacts: $NN_Q4 (default ~/models/nomnom/qwen15-q4.nnq), $NN_Q8 (default ~/models/nomnom/qwen15-q8.nnq).
# Each ref holds, for a 32-token teacher-forced prompt: rows {0,16,31} (fnv of the f32 logits,
# argmax, logsumexp, top-8 ids+logits) and the 32 greedy ids. check also requires --gpu-serial
# and --cpu-argmax runs to be bit-identical / id-identical to the concurrent GPU-argmax run.
cd "$(dirname "$0")/../.." || exit 2
mode=${1:-check}
Q4=${NN_Q4:-$HOME/models/nomnom/qwen15-q4.nnq}
Q8=${NN_Q8:-$HOME/models/nomnom/qwen15-q8.nnq}
[ -f "$Q4" ] || Q4=$HOME/models/nnq/qwen15-q4.nnq
[ -f "$Q8" ] || Q8=$HOME/models/nnq/qwen15-q8.nnq
PROMPT=tests/fixtures/prompt32.txt
REF=tests/perf/ref
mkdir -p "$REF" build/perf
make build/nomnom >/dev/null 2>&1 || { echo "perf correctness gate: build failed"; exit 1; }

probe() {  # artifact extra-flags -> stdout json
    ./build/nomnom probe "$1" --prompt-file $PROMPT --rows 0,16,31 -n 32 $2 2>build/perf/probe.err
}

ran=0; skipped=0; failed=0
for cfg in q4 q8; do
    art=$Q4; [ $cfg = q8 ] && art=$Q8
    if [ ! -f "$art" ]; then echo "skip $cfg: no artifact $art"; skipped=$((skipped+1)); continue; fi
    if [ "$mode" = capture ]; then
        if probe "$art" "" > "$REF/$cfg.json"; then echo "captured $REF/$cfg.json"; ran=$((ran+1)); else echo "FAIL capture $cfg: $(cat build/perf/probe.err)"; failed=$((failed+1)); fi
        continue
    fi
    if [ ! -f "$REF/$cfg.json" ]; then echo "skip $cfg: no reference $REF/$cfg.json (run capture)"; skipped=$((skipped+1)); continue; fi
    probe "$art" "" > build/perf/$cfg.cur.json || { echo "FAIL $cfg: probe failed: $(cat build/perf/probe.err)"; failed=$((failed+1)); continue; }
    probe "$art" "--gpu-serial" > build/perf/$cfg.serial.json || { echo "FAIL $cfg: serial probe failed"; failed=$((failed+1)); continue; }
    probe "$art" "--cpu-argmax" > build/perf/$cfg.cpu.json || { echo "FAIL $cfg: cpu-argmax probe failed"; failed=$((failed+1)); continue; }
    if python3 - "$REF/$cfg.json" build/perf/$cfg.cur.json build/perf/$cfg.serial.json build/perf/$cfg.cpu.json "$cfg" <<'EOF'
import json, sys
ref, cur, ser, cpu, cfg = [json.load(open(p)) if i < 4 else p for i, p in enumerate(sys.argv[1:6])]
bad = []
if ref["greedy"] != cur["greedy"]:
    n = sum(a == b for a, b in zip(ref["greedy"], cur["greedy"]))
    bad.append("greedy ids differ from the pinned reference (%d/%d match): ref %s cur %s" % (n, len(ref["greedy"]), ref["greedy"][:8], cur["greedy"][:8]))
for r, c in zip(ref["rows"], cur["rows"]):
    if r["argmax"] != c["argmax"]: bad.append("row %d argmax %d != %d" % (r["row"], c["argmax"], r["argmax"]))
    if [t[0] for t in r["top"]] != [t[0] for t in c["top"]]: bad.append("row %d top-8 ids differ: %s vs %s" % (r["row"], [t[0] for t in r["top"]], [t[0] for t in c["top"]]))
    d = max(abs(a[1] - b[1]) for a, b in zip(r["top"], c["top"]))
    if d > 2e-2: bad.append("row %d top-8 logits drift %.4f > 0.02" % (r["row"], d))
    if abs(r["logsumexp"] - c["logsumexp"]) > 1e-2: bad.append("row %d logsumexp %.4f vs %.4f" % (r["row"], c["logsumexp"], r["logsumexp"]))
for r, s in zip(cur["rows"], ser["rows"]):
    if r["fnv"] != s["fnv"]: bad.append("row %d: --gpu-serial logits are not bit-identical to the concurrent encoder" % r["row"])
if cur["greedy"] != ser["greedy"]: bad.append("--gpu-serial greedy ids differ")
if cur["greedy"] != cpu["greedy"]: bad.append("--cpu-argmax greedy ids differ from the argmax kernel: %s vs %s" % (cpu["greedy"][:8], cur["greedy"][:8]))
if bad:
    print("FAIL %s:" % cfg); [print("  " + b) for b in bad]; sys.exit(1)
print("ok   %s: %d rows pinned, %d greedy ids, serial bit-identical, cpu argmax identical" % (cfg, len(ref["rows"]), len(ref["greedy"])))
EOF
    then ran=$((ran+1)); else failed=$((failed+1)); ran=$((ran+1)); fi
done

# ---- long-context (depth 1800) gate: task 4.2 --------------------------------
if [ "$mode" = capture ]; then
    mkdir -p "$REF"
    if ./build/nomnom probe "$Q4" --prompt-file tests/fixtures/prompt1800.txt --rows 1799 -n 32 2>build/perf/probe.err > "$REF/q4.d1800.json"; then echo "captured $REF/q4.d1800.json"; else echo "FAIL capture q4.d1800"; fi
elif [ -f "$REF/q4.d1800.json" ] && [ -f "$Q4" ]; then
    ./build/nomnom probe "$Q4" --prompt-file tests/fixtures/prompt1800.txt --rows 1799 -n 32 2>build/perf/probe.err > build/perf/q4.d1800.cur.json
    if python3 -c "
import json, sys
ref = json.load(open('$REF/q4.d1800.json'))
cur = json.load(open('build/perf/q4.d1800.cur.json'))
if ref['greedy'] != cur['greedy']:
    n = sum(a == b for a, b in zip(ref['greedy'], cur['greedy']))
    print(f'FAIL d1800: greedy mismatch {n}/{len(ref[\"greedy\"])}'); sys.exit(1)
r, c = ref['rows'][0], cur['rows'][0]
if r['argmax'] != c['argmax']: print(f'FAIL d1800: argmax {c[\"argmax\"]} != {r[\"argmax\"]}'); sys.exit(1)
if abs(r['logsumexp'] - c['logsumexp']) > 1e-2: print(f'FAIL d1800: logsumexp drift'); sys.exit(1)
print('ok   d1800: {n} greedy ids match, argmax {a}, logsumexp {l:.4f}'.format(n=len(ref['greedy']), a=c['argmax'], l=c['logsumexp']))" 2>&1; then
        ran=$((ran+1))
    else
        failed=$((failed+1)); ran=$((ran+1))
    fi
fi

echo "perf correctness gate: $ran ran, $skipped skipped, $failed FAILED"
[ "$ran" -gt 0 ] || { echo "perf correctness gate: FAIL — zero comparisons ran (missing reference or artifact)"; exit 1; }
[ $failed -eq 0 ]
