#!/bin/bash
# Re-record the llama.cpp reference logits for test_m10 (NOT run in CI).
# Requires: llama.cpp at /tmp/llama.cpp built, converter deps installed.
set -euo pipefail
SRC=${1:-build/fixtures/real/src_mix_f32}
LL=${2:-/tmp/llama.cpp}
OUT=${3:-tests/fixtures/llama_src_mix_f32.bin}
if [ ! -f "$SRC/tokenizer.model" ]; then
  echo "copy any sentencepiece tokenizer.model into $SRC first"; exit 1
fi
KMP_DUPLICATE_LIB_OK=TRUE python3 "$LL/convert_hf_to_gguf.py" "$SRC" \
  --outfile /tmp/syn_mix.gguf --outtype f32 >/dev/null
cc -O2 -I"$LL/include" -I"$LL/ggml/include" -o /tmp/llama_recorder \
  /tmp/llama_recorder.c -L"$LL/build/bin" -lllama -Wl,-rpath,"$LL/build/bin"
/tmp/llama_recorder /tmp/syn_mix.gguf 4 1 5 2 9 "$OUT"
echo "wrote $OUT"