"""Write golden fixtures from inkling_ref.py for the C engine tests.

Usage:
  dump_fixtures.py CKPT OUT --ids 1,2,3            explicit token ids
  dump_fixtures.py CKPT OUT --tokens 24 --seed 0   ids drawn uniformly from [0, Vu) with torch's seeded generator
  CKPT may be an HF checkpoint dir or a converted .nnq file.
  options: --exact-dequant (engine dequantization), --dtype float32|float64 (default float32: HF bf16 numerics; float64: exact math, f32 amax/denominator
           unless --hf-bf16-scale-rounding is given), --no-visit-h, --attn, --threads N (default 1)

Files in OUT (raw little-endian, C row-major, no headers):
  ids.i32         int32   [T]               input token ids, position t = index
  logits.f32      float32 [T, Vu]           softcapped logits for each position (unpadded vocab only)
  router.i32      int32   [T, NV, k]        selected experts per position and visit, sorted ascending
  router_w.f32    float32 [T, NV, k]        routing weights (route_scale included) aligned with router.i32
  visit_h.f32     float32 [T, NV, D]        hidden state h after each visit (bf16-representable in float32 mode)
  visit_attn.f32  float32 [T, NV, D]        attention output a (wo_ud output, before attn_sconv), only with --attn
  meta.txt        text, one "key value" per line: T D Vu k n_visits dtype bf16_rounding hf_bf16_scale_rounding
                  visit_h visit_attn exact_dequant

Visits are numbered in execution order (docs/inkling2.md §1.2): 0-5 layers 0-5, 6-17 loop pass 1, 18-29 pass 2,
30-41 pass 3, 42-47 layers 18-23. NV = n_visits = 48 for the Inkling-2 layer pattern.
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inkling_ref import InklingRef  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("out")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ids", help="comma-separated token ids")
    src.add_argument("--tokens", type=int, help="number of random ids (with --seed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    ap.add_argument("--hf-bf16-scale-rounding", action=argparse.BooleanOptionalAction, default=None,
                    help="default: on for float32, off for float64")
    ap.add_argument("--visit-h", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--attn", action="store_true")
    ap.add_argument("--exact-dequant", action="store_true",
                    help="unrounded expert/dense dequantization, as the engine computes it (docs/inkling2.md §5.2)")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    f64 = a.dtype == "float64"
    scale_round = (not f64) if a.hf_bf16_scale_rounding is None else a.hf_bf16_scale_rounding
    ref = InklingRef(a.ckpt, dtype=getattr(torch, a.dtype), hf_bf16_scale_rounding=scale_round,
                     exact_dequant=a.exact_dequant)
    c = ref.cfg
    if a.ids:
        ids = [int(x) for x in a.ids.split(",") if x.strip()]
    else:
        ids = torch.randint(0, c.Vu, (a.tokens,), generator=torch.Generator().manual_seed(a.seed)).tolist()
    logits, tr = ref.run(ids, record=True)

    os.makedirs(a.out, exist_ok=True)
    files = {
        "ids.i32": np.asarray(ids, dtype="<i4"),
        "logits.f32": logits.astype("<f4"),
        "router.i32": tr["router_ids"].astype("<i4"),
        "router_w.f32": tr["router_w"].astype("<f4"),
    }
    if a.visit_h:
        files["visit_h.f32"] = tr["h"].astype("<f4")
    if a.attn:
        files["visit_attn.f32"] = tr["attn"].astype("<f4")
    for name, arr in files.items():
        np.ascontiguousarray(arr).tofile(os.path.join(a.out, name))
    meta = {
        "T": len(ids), "D": c.D, "Vu": c.Vu, "k": c.k, "n_visits": c.n_visits, "dtype": a.dtype,
        "bf16_rounding": int(ref.bf), "hf_bf16_scale_rounding": int(scale_round),
        "visit_h": int(a.visit_h), "visit_attn": int(a.attn), "exact_dequant": int(a.exact_dequant),
    }
    with open(os.path.join(a.out, "meta.txt"), "w") as f:
        f.writelines(f"{k} {v}\n" for k, v in meta.items())
    for name in sorted(os.listdir(a.out)):
        print(f"{os.path.getsize(os.path.join(a.out, name)):>10}  {name}")


if __name__ == "__main__":
    main()
