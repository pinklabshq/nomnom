#!/bin/sh
# make_corpus.sh - populate the directory kl.sh reads from the tracked corpus files.
#
#   tools/eval/make_corpus.sh [DIR]     (default: ~/models/evals/corpus)
set -eu
root=$(git rev-parse --show-toplevel)
dir=${1:-$HOME/models/evals/corpus}
mkdir -p "$dir"
cp "$root/bench/data/short.txt" "$dir/short.txt"
cp "$root/bench/data/origin-of-species.txt" "$dir/long-origin.txt"
echo "corpus: $dir"
