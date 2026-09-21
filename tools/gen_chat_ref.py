#!/usr/bin/env python3
"""Render tests/fixtures/chat/conv_<n>.json with the HF chat template into
conv_<n>.qwen15.txt (only when missing, or all of them with --force)."""
import glob
import json
import os
import sys
from transformers import AutoTokenizer

MODEL = os.environ.get("NOMNUM_HF_DIR", "models/nomnom/src/qwen15")
force = "--force" in sys.argv
tk = None
for path in sorted(glob.glob("tests/fixtures/chat/conv_*.json")):
    out = path[:-len(".json")] + ".qwen15.txt"
    if os.path.exists(out) and not force:
        continue
    if tk is None:
        tk = AutoTokenizer.from_pretrained(MODEL)
    messages = json.load(open(path, encoding="utf-8"))
    text = tk.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    with open(out, "wb") as f:
        f.write(text.encode("utf-8"))
    print("wrote", out)
