"""Write the token ids that build/spec_replay replays, from a spec_workloads.py result directory.

For each <label>_<workload>.json in the directory it writes <out>/<label>_<workload>.prompt.i32 (the
request's message texts joined with newlines, tokenized without special tokens) and .out.i32 (the
first sample's reasoning and content). The chat template's few special tokens are left out; the
drafter only matches ordinary text, so a replay reproduces the server's speculative step counts.

    .venv/bin/python tools/eval/spec_replay_ids.py RESULTS_DIR OUT_DIR [--tokenizer PATH]
    build/spec_replay OUT_DIR/run_copy OUT_DIR/run_chat ...
"""
import argparse
import json
import pathlib
import struct

from tokenizers import Tokenizer

import spec_workloads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("out")
    ap.add_argument("--tokenizer", default=str(pathlib.Path.home() / "models/inkling-2-mini/tokenizer.json"))
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    specs = spec_workloads.workloads()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(pathlib.Path(a.results).glob("*.json")):
        d = json.loads(f.read_text())
        spec = specs.get(d.get("workload"))
        samples = [s for s in d.get("samples", []) if s.get("valid")]
        if not spec or not samples:
            continue
        prompt = "\n".join(m["content"] for m in spec["messages"] if isinstance(m.get("content"), str))
        text = (samples[0].get("reasoning_content") or "") + (samples[0].get("content") or "")
        for suffix, s in (("prompt", prompt), ("out", text)):
            ids = tok.encode(s, add_special_tokens=False).ids
            (out / f"{f.stem}.{suffix}.i32").write_bytes(struct.pack(f"<{len(ids)}i", *ids))
        print(f.stem)


if __name__ == "__main__":
    main()
