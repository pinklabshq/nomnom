#!/bin/sh
# kl.sh - save the evaluation corpus's reference distributions, or compare a model against them.
#
#   tools/eval/kl.sh save [<checkpoint-dir>] [decode] [prefill] [long]
#   tools/eval/kl.sh cmp  [<checkpoint-dir>] [decode] [prefill] [long]      (default: decode)
#
# The model defaults to ~/models/inkling-2-mini. decode: short.txt at --ctx 2048 --chunk 1 (one decode
# step per token); prefill: the same text in 512-token chunks; long: long-origin.txt at --ctx 16384 in
# 512-token chunks. NOMNOM_EXP_* variables pass through to nomnom. EVAL_DIR (~/models/evals) holds
# corpus/ and the reference directory REF (default $EVAL_DIR/ref-native-809382e). cmp prints one JSON
# line per path after the text report.
set -eu
mode=${1:?usage: kl.sh save|cmp [<checkpoint-dir>] [decode] [prefill] [long]}
shift
case ${1:-} in
'' | decode | prefill | long) model=$HOME/models/inkling-2-mini ;;
*)
    model=$1
    shift
    ;;
esac
[ $# -gt 0 ] || set -- decode
EVAL_DIR=${EVAL_DIR:-$HOME/models/evals}
REF=${REF:-$EVAL_DIR/ref-native-809382e}
NOMNOM=${NOMNOM:-build/nomnom}
for path in "$@"; do
    case $path in
    decode) text=short.txt ctx=2048 chunk=1 ;;
    prefill) text=short.txt ctx=2048 chunk=512 ;;
    long) text=long-origin.txt ctx=16384 chunk=512 ;;
    *) echo "kl.sh: unknown path $path" >&2; exit 2 ;;
    esac
    dir=$REF/$path
    case $mode in
    save) mkdir -p "$REF"; "$NOMNOM" ppl "$model" "$EVAL_DIR/corpus/$text" --ctx $ctx --chunk $chunk --topk 1024 --save-ref "$dir" ;;
    cmp)
        "$NOMNOM" ppl "$model" "$EVAL_DIR/corpus/$text" --ctx $ctx --chunk $chunk --kl "$dir" --json |
            sed "s/^{/{\"path\":\"$path\",/" | tee /dev/stderr | python3 -c '
import json, sys
d = json.load(sys.stdin); k = d["kl"]
print("%s: KL mean %.5f p99 %.4f max %.3f | same top-1 %.2f%% | dNLL %+.3f%% | tail %.4f | %.0f s" % (
    d["path"], k["mean"], k["p99"], k["max"], 100 * k["same_top1"], k["dnll_pct"], k["mean_p_tail"], d["seconds"]))'
        ;;
    *) echo "kl.sh: unknown mode $mode" >&2; exit 2 ;;
    esac
done
