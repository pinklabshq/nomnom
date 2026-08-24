#!/usr/bin/env python3
"""Generate config-reader fixtures for the M1 gates (stdlib only).

Outputs into <dir>:
  cfg_ok.json        nested-shape config, everything present
  required.txt       schema lines: <dotted-path> <type> [lo hi]
  missing_paths.txt  paths deliberately dropped from cfg_missing.json
  cfg_missing.json   cfg_ok minus 3 required keys -> error must list ALL
  cfg_range.json     n_layers = 0 (out of range)
  cfg_type.json      hidden_size as string (type mismatch)
  cfg_bad.json       malformed JSON
"""
import json
import os
import sys

REQUIRED = [
    ("model.dtype", "s", 0, 0),
    ("model.hidden_size", "i", 1, 1048576),
    ("model.n_layers", "i", 1, 512),
    ("model.vocab_size", "i", 1, 2000000),
    ("model.eps", "f", 0, 1),
    ("model.tie_word_embeddings", "b", 0, 0),
    ("model.moe.n_experts", "i", 1, 1024),
    ("model.moe.top_k", "i", 1, 32),
    ("model.moe.expert_hidden", "i", 1, 65536),
]

CFG_OK = {
    "model": {
        "dtype": "bf16",
        "hidden_size": 128,
        "n_layers": 13,
        "vocab_size": 256,
        "eps": 1e-5,
        "tie_word_embeddings": False,
        "moe": {
            "n_experts": 8,
            "top_k": 2,
            "expert_hidden": 256,
            # nested shape array: every dimension READ, never guessed
            "expert_shape": [8, 128, 256],
        },
    }
}


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "cfg_ok.json"), "w") as f:
        json.dump(CFG_OK, f, indent=2)
    with open(os.path.join(outdir, "required.txt"), "w") as f:
        for path, typ, lo, hi in REQUIRED:
            if typ in ("i", "f"):
                f.write(f"{path} {typ} {lo} {hi}\n")
            else:
                f.write(f"{path} {typ}\n")

    dropped = ["model.vocab_size", "model.moe.top_k", "model.eps"]
    miss = json.loads(json.dumps(CFG_OK))
    miss["model"].pop("vocab_size")
    miss["model"].pop("eps")
    miss["model"]["moe"].pop("top_k")
    with open(os.path.join(outdir, "cfg_missing.json"), "w") as f:
        json.dump(miss, f)
    with open(os.path.join(outdir, "missing_paths.txt"), "w") as f:
        for p in dropped:
            f.write(p + "\n")

    rng = json.loads(json.dumps(CFG_OK))
    rng["model"]["n_layers"] = 0
    with open(os.path.join(outdir, "cfg_range.json"), "w") as f:
        json.dump(rng, f)

    typ = json.loads(json.dumps(CFG_OK))
    typ["model"]["hidden_size"] = "big"
    with open(os.path.join(outdir, "cfg_type.json"), "w") as f:
        json.dump(typ, f)

    with open(os.path.join(outdir, "cfg_bad.json"), "w") as f:
        f.write('{"model": {"dtype": ')
    print("config fixtures generated")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    main(sys.argv[1])
