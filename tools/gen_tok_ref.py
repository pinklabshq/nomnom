#!/usr/bin/env python3
"""Generate the HF-tokenizers reference for tests/fixtures/tok_corpus.txt:
  build/fixtures/tok/qwen15.ids   space-separated ids per line (add_special_tokens=False)
  build/fixtures/tok/qwen15.nfc   NFC form of each line (what decode(encode(line)) must give)
  build/fixtures/tok/qwen15.sha   sha256 of the corpus bytes (t_tok regenerates on mismatch)"""
import hashlib
import os
import sys
import unicodedata
from tokenizers import Tokenizer

TOK = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("NOMNUM_HF_DIR", "models/nomnom/src/qwen15") + "/tokenizer.json"
CORPUS = "tests/fixtures/tok_corpus.txt"
OUT = "build/fixtures/tok/qwen15"

tok = Tokenizer.from_file(TOK)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
raw = open(CORPUS, "rb").read()
lines = raw.decode("utf-8").split("\n")
if lines and lines[-1] == "":
    lines = lines[:-1]
with open(OUT + ".ids", "w", encoding="utf-8") as f:
    for line in lines:
        f.write(" ".join(str(i) for i in tok.encode(line, add_special_tokens=False).ids) + "\n")
with open(OUT + ".nfc", "wb") as f:
    for line in lines:
        f.write(unicodedata.normalize("NFC", line).encode("utf-8") + b"\n")
with open(OUT + ".sha", "w") as f:
    f.write(hashlib.sha256(raw).hexdigest() + "\n")
print("wrote", len(lines), "reference lines to", OUT + ".{ids,nfc,sha}")
