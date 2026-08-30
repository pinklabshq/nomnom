#!/bin/sh
# tests/perf/correctness.sh - Phase 0 perf-correctness gate runner.
#
#   sh tests/perf/correctness.sh check            # the gate (default)
#   sh tests/perf/correctness.sh capture          # (re)pin references - ONLY
#                                                 #   with sign-off, see correctness.md
#   sh tests/perf/correctness.sh check q15        # filter cases by substring
#
# Each case = model x engine-path (env) x workload. References live in
# tests/perf/ref/<case>/ and are committed; a case whose model directory is
# missing on this machine is SKIPPED LOUDLY (the synthetic oracle case always
# runs - CI-safe). Exit 1 on any failure.
set -u
MODE="${1:-check}"
FILTER="${2:-}"
cd "$(dirname "$0")/../.."   # repo root
BIN=build/test_perf_correctness
REF=tests/perf/ref

make $BIN >/dev/null || exit 2
[ -d build/fixtures/m5 ] || make fixtures >/dev/null 2>&1

# model roots: durable by default (/tmp gets wiped on reboot - learned the
# hard way); override with NN_MODELS=<dir> if yours live elsewhere.
MODELS="${NN_MODELS:-$HOME/models/nomnom}"

fails=0; ran=0; skipped=0

run_case() {   # name mdir env kind a1 a2 a3 a4
    name=$1; mdir=$2; cenv=$3; kind=$4; a1=$5; a2=$6; a3=$7; a4=$8
    case "$name" in *"$FILTER"*) ;; *) return 0 ;; esac
    if [ ! -d "$mdir" ]; then
        echo "SKIP  $name (model dir $mdir missing on this machine)"
        skipped=$((skipped + 1))
        return 0
    fi
    echo "== $name ($kind, env: ${cenv:-none}) =="
    if [ "$kind" = decode ]; then
        # shellcheck disable=SC2086
        env $cenv $BIN "$MODE" "$mdir" "$REF/$name" decode "$a1" "$a2" "$a3" $a4 \
            || fails=$((fails + 1))
    elif [ "$kind" = xprefill ]; then
        # shellcheck disable=SC2086
        env $cenv $BIN "$MODE" "$mdir" "$REF/$name" xprefill "$a1" \
            || fails=$((fails + 1))
    else
        # shellcheck disable=SC2086
        env $cenv $BIN "$MODE" "$mdir" "$REF/$name" prefill "$a1" "$a2" \
            || fails=$((fails + 1))
    fi
    ran=$((ran + 1))
}

# case table: name model_dir env kind a1 a2 a3 a4
run_case oracle_default  build/fixtures/m5 ""                   decode 8    64 0,32,63 ""
run_case smol_default    "$MODELS"/smol_out     ""                   decode 8    64 0,32,63 ""
run_case smol_tiled      "$MODELS"/smol_out     "NN_TILED=1"         decode 8    64 0,32,63 ""
run_case smol_streamed   "$MODELS"/smol_out     ""                   decode 8    64 0,32,63 stream
run_case smol_tiled_long "$MODELS"/smol_out     "NN_TILED=1"         decode 1800 32 0,16,31 ""
run_case smol_prefill256 "$MODELS"/smol_out     ""                   prefill 256 0,127,255 "" ""
run_case q15_tiled       "$MODELS"/qwen15_out   "NN_TILED=1"         decode 8    32 0,16,31 ""
run_case q15_q8          "$MODELS"/qwen15_out   "NN_TILED=1 NN_Q8=1" decode 8    32 0,16,31 ""
run_case q15_prefill256  "$MODELS"/qwen15_out   ""                   prefill 256 0,127,255 "" ""
run_case oracle_xprefill build/fixtures/m5 ""                   xprefill 64 "" "" ""
run_case smol_xprefill   "$MODELS"/smol_out     ""                   xprefill 64 "" "" ""
run_case q15_xprefill    "$MODELS"/qwen15_out   ""                   xprefill 64 "" "" ""

echo "----------------------------------------"
echo "perf correctness gate: $ran ran, $skipped skipped, $fails FAILED ($MODE)"
[ "$fails" -eq 0 ] || exit 1
exit 0
