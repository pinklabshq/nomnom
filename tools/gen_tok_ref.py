#!/usr/bin/env python3
"""Generate build/fixtures/tok/qwen15.ids: HF-tokenizers reference ids for
each line of tests/fixtures/tok_corpus.txt (space-separated per line)."""
import os
import sys
from tokenizers import Tokenizer

TOK = sys.argv[1] if len(sys.argv) > 1 else "/Users/pavanmanish/models/nomnom/src/qwen15/tokenizer.json"
CORPUS = "tests/fixtures/tok_corpus.txt"
OUT = "build/fixtures/tok/qwen15.ids"

tok = Tokenizer.from_file(TOK)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
lines = open(CORPUS, encoding="utf-8").read().split("\n")
if lines and lines[-1] == "":
    lines = lines[:-1]
with open(OUT, "w", encoding="utf-8") as f:
    for line in lines:
        enc = tok.encode(line, add_special_tokens=False)
        f.write(" ".join(str(i) for i in enc.ids) + "\n")
print("wrote", len(lines), "reference lines to", OUT)
