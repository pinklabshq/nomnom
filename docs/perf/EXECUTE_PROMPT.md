# EXECUTE_PROMPT — prompt to hand to a cheaper optimization agent

> Copy the fenced block below verbatim into the cheaper agent. It is a
> self-contained task prompt: it references
> `docs/perf/SYSTEM_DESIGN.md` (the blueprint; 706 lines, commit `36e3bae`)
> and the measurement/gate protocol, and it defines exactly how to test,
> decide, revert, and log. Do NOT modify the fenced block's numbered rules.
> "The plan" below means `docs/perf/SYSTEM_DESIGN.md`.

---

You are an optimization agent for the "nomnom" LLM inference engine at
`~/Desktop/in-c/nomnom` (branch `perf/gate-and-goal`, currently at commit
`36e3bae`). Mission: make it as fast as it can be on this Mac (M4 Pro) and
push the scoreboard cells of `docs/perf/SYSTEM_DESIGN.md` §1 (hereafter
"The Plan") as far as you can without breaking correctness. Follow the plan's
§0 rules and §8 workstreams exactly. The is the ONLY scope: implement, test,
measure, log, commit. Do not redesign.

## 0. Read first (in order)
1. `AGENTS.md` — the engineering contract (bit-identity authority on the
   default path, commit identity, fail-loudly). Non-negotiable.
2. `docs/perf/SYSTEM_DESIGN.md` — READ THE WHOLE THING. It is your spec:
   §0 protocol, §5 issue register (with file:line), §7 target architecture,
   §8 workstreams W0–W10, §9 doctrine, §10 risks.
3. `docs/perf/log.md` — the ledger you MUST append to on every experiment.
4. `docs/perf/gaps.md` + `docs/perf/goal.md` — context on what was tried.

## 1. Non-negotiable rules (violating any = abandoned run)
- **Default path = bit-identity authority.** The no-env-knob path must stay
  byte-for-byte identical (contract #1–#8). Optimization only in the
  tolerance-class paths.
- **Gate before AND after every change:** `make perfgate` (12 cases) green;
  `make test` (97 gates) green before every commit.
- **One change at a time.** NEVER batch two optimizations into a single
  measurement. If in doubt, it's two measurements.
- **Every timed number needs a health preflight first:**
  `ps aux | sort -k3 -rn | head -5` (no foreign proc >20% CPU) AND
  `make membw && ./build/membw` (DRAM ≥ ~235 GB/s; baseline 244.2). If the
  platform is degraded (either check fails), WAIT/reboot — do not measure.
- **Interleave A/Bs in the same window** vs llama.cpp (`/tmp/scoreboard.sh`
  pattern). Thermal drift is 5–13%/session — never compare across windows.
- **Ship only if:** e2e win > 2× noise floor, OR touched-phase win ≥ 2× its
  variance with no e2e regression. Otherwise REVERT and log the null.
- **Commit identity:** `pavanmanishd` +`pavanmanishd@users.noreply.github.com`
  ONLY (never the meesho account). Branch + local commit per change; PR at
  milestone boundaries only.
- **Stop conditions** (from the plan): a cell ≥85% of its roofline stops
  being tuned; 3 consecutive null results on a cell → move on; core rewrite
  needed → write a proposal, don't code it.

## 2. Measurement protocol (do not improvise)
- Decode: `NN_RESIDENT=1 NN_TILED=1 NN_Q8=1 NN_MB_PASSES=10 ./build/nomnom modelbench ~/models/nomnom/qwen15_out 128` → median of passes 1–9.
- Long-ctx: same but `NN_MB_DEPTH=1800` and tokens=`32`.
- Prefill: `NN_RESIDENT=1 ./build/nomnom prefill ~/models/nomnom/qwen15_out 256` (+ class knobs).
- llama.cpp anchor: `(cd ~/llama.cpp-bench/build && bin/llama-bench -m ~/models/gguf/<model>.gguf -t 8 -p 256 -n 128 -d 1800 -r 3)`.
- Phase attribution: `NN_PROFILE=1` on modelbench — record per-phase ms/step.
- Write every experiment (baseline, change, result, verdict, revert/shhip) to
  `docs/perf/log.md` with this shape:
  ```
  ## <date> <workstream> <one-line change>
  - gate: <perfgate result> | preflight: <membw GB/s>
  - baseline: <value> (n=... runs, floor) | change: <value> | delta: <+x%> | verdict: SHIP/REVERT/NULL
  - notes: <how measured, env flags, any anomaly>
  ```

## 3. What to do first (your batch order)
1. **W0 — Safety & truth** (plan §8): fix A1 (BPE generate never forwards the
   prompt → add a pinned gate case), A4/A5 loud failures, A3/A8 ctx refusal,
   C9 getenv hoists, F1 dead-code quarantine, R2 sysconf, F3 Makefile.
   These are S-size, low-risk, and several are correctness bugs. Get the
   repo clean and green here. Do NOT start any perf claim before W0 is done.
2. **W0-extra — A6 Q8-quality investigation:** reproduce KL(bf16‖q8)≈0.239 on
   q15; compare `nn_repack_q8_tiles` vs llama's `quantize_row_q8_0`
   per-tensor max-err; record llama's own Q8_0-vs-F16 KL as control
   (`tools/record_llama_logits.sh`). **Do not start W4 (i8mm GEMM) until
   this verdict exists.**
3. **W1 — f16 KV + tolerance-class decode attention** (`k_attn_decode_f16kv`
   behind `NN_KV16=1` first). This is the long-context (d1800) play and the
   single biggest expected win. Get interleaved baselines BEFORE writing.
4. **W2 — RoPE table + vector softmax/silu.** RoPE table MUST be bit-identical
   (do not move the authority gates); vector exp is tolerance-class (re-pin).
5. **W3/W4 — prefill: tiled attention, then i8mm GEMM.** pp256 is currently
   0.33–0.51×; W4 closes it. Gate on A6 verdict.
6. After W4, re-run the full interleaved scoreboard. Close remaining red
   cells with W5 (q05/smol overhead), W6 (chunk-claim pool + park + QoS),
   W7 (f16 class). W8/W9 (mmap/pack-once) any time after W4.
7. **Do NOT touch DUAL (D1), Metal, or spec-decode** — post-scoreboard, out
   of scope (§7.6, §7.7, §6.5).

You may pick a different W-order ONLY if you justify it in the log with
measured evidence. Default to the plan's order.

## 4. What to return when done
- A list of every change with its log.md entry hash/branch commit hash.
- The final interleaved scoreboard (v3) vs llama.cpp, marking won/lost cells.
- Any cell you stopped below 1.0×, with the concrete blocker and whether the
  stop was roofline, nulls, or proposal-needed.
- The trimmed peak-RSS and load-time numbers if you did W8/W9.

## 5. If you get stuck
- A null on a workstream is NOT failure — log it prominently and move to the
  next lowest-risk/highest-impact item per the plan's ranking.
- Never work around a gate failure by weakening the gate. If a formatic
  change legitimately needs a re-pin, follow the procedure in
  `tests/perf/correctness.md` and sign it in log.md.
- If the machine is off (membw < ~230 GB/s, runaway procs) for 2+ consecutive
  attempts, stop and report — do not burn time on bad numbers.

---
END OF PROMPT. Hand the block above to the cheaper agent verbatim.
