"""Check inkling_ref.py against the HF transformers Inkling2Loop implementation on a (tiny) checkpoint.

HF loads the original-layout checkpoint through its own conversion (renames, w13 de-interleave, message-query
merge, expert dequantization), so this also checks the checkpoint layout assumptions. The sequence is
teacher-forced through HF twice: token-by-token decode with a cache (the same per-token shapes the reference
uses) and one full prefill. Two numeric modes:

  bf16: HF dtype=bfloat16 vs ref float32 with HF's bf16 rounding points and bf16 amax/denominator (ambiguity 3)
  fp32: HF dtype=float32 vs ref float64, no rounding, f32 amax/denominator

Against decode it compares logits, the hidden state after each of the 48 visits and the router selections per
visit. Against prefill it compares logits with HF's own prefill-vs-decode difference as the noise floor. Exit
status is nonzero when a limit is exceeded. It also prints, for information, how far the reference's
--exact-dequant mode (the engine's weight numerics, docs §5.2) moves the bf16-mode logits.

Usage: selfcheck.py CKPT [--tokens 24] [--seed 0] [--threads 1]
"""

import argparse
import json
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inkling_ref import InklingRef  # noqa: E402

# max |logit diff| and max |h diff| against HF decode. bf16: the reference runs HF's bf16 GEMMs with HF's decode
# shapes, so it is bit-exact on CPU; 1e-2 (a few bf16 ulps at |x| ~ 4) only absorbs a BLAS/kernel change.
# fp32: the spec author measured 5.8e-5 for an fp64 reference vs HF fp32 (docs §0); fp32 rounding amplified
# through 48 visits stays below 1e-4, while the mutations in docs §0 move logits by 4-5.
# Against prefill the allowance is HF's own prefill-vs-decode difference plus the same limit.
DECODE_LIMIT = {"bf16": 1e-2, "fp32": 1e-4}
ROUTER_MISMATCH_LIMIT = 0


def load_hf(ckpt, dtype, tmp):
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

    with open(os.path.join(ckpt, "config.json")) as f:
        raw = json.load(f)
    tc = dict(raw.get("text_config", raw))
    fields = set(Inkling2LoopTextConfig.__dataclass_fields__) | set(Inkling2LoopTextConfig.attribute_map)
    tc = {k: v for k, v in tc.items() if k in fields or k == "loop_config"}
    tc["eos_token_id"] = None
    cfg = Inkling2LoopTextConfig(**tc)
    d = os.path.join(tmp, str(dtype).split(".")[-1])
    os.makedirs(d, exist_ok=True)
    cfg.save_pretrained(d)
    for n in os.listdir(ckpt):
        if n.endswith(".safetensors") or n == "model.safetensors.index.json":
            os.symlink(os.path.abspath(os.path.join(ckpt, n)), os.path.join(d, n))
    m = Inkling2LoopForCausalLM.from_pretrained(d, dtype=dtype).eval()
    m.config._attn_implementation = "eager"
    m.config._experts_implementation = "eager"
    return m


def hf_run(m, ids):
    """Returns prefill logits [T,Vu] and decode logits [T,Vu], visit outputs [T,48,D], router ids [T,48,k]."""
    from transformers.models.inkling2_loop import modeling_inkling2_loop as mm

    layer_types = (mm.Inkling2LoopSlidingDecoderLayer, mm.Inkling2LoopFullDecoderLayer,
                   mm.Inkling2LoopSlidingLoopDecoderLayer, mm.Inkling2LoopFullLoopDecoderLayer)
    h_calls, r_calls = [], []
    hooks = [mod.register_forward_hook(lambda _m, _i, o: h_calls.append(o[0, -1].float()))
             for mod in m.modules() if isinstance(mod, layer_types)]
    hooks += [mod.register_forward_hook(lambda _m, _i, o: r_calls.append(o[2][-1].sort().values))
              for mod in m.modules() if isinstance(mod, mm.Inkling2LoopTopKRouter)]
    x = torch.tensor([ids])
    hs, rs, dec = [], [], []
    with torch.no_grad():
        cache = None
        for t in range(len(ids)):
            o = m(x[:, t:t + 1], cache=cache, use_cache=True)
            cache = o.cache
            dec.append(o.logits[0, -1].float())
            hs.append(torch.stack(h_calls))
            rs.append(torch.stack(r_calls))
            h_calls.clear()
            r_calls.clear()
        for h in hooks:
            h.remove()
        full = m(x).logits[0].float()
    return full.numpy(), torch.stack(dec).numpy(), torch.stack(hs).numpy(), torch.stack(rs).numpy()


def compare(name, ckpt, ids, hf_dtype, ref_kwargs, tmp):
    m = load_hf(ckpt, hf_dtype, tmp)
    full, dec, h, router = hf_run(m, ids)
    del m
    logits, tr = InklingRef(ckpt, **ref_kwargs).run(ids, record=True)
    lim = DECODE_LIMIT[name]
    d_dec = np.abs(logits - dec).max()
    d_h = np.abs(tr["h"] - h).max()
    mism = (tr["router_ids"] != router).any(-1)
    floor = np.abs(full - dec).max()
    d_full = np.abs(logits - full).max()
    exact = (logits == dec).mean()
    ok = d_dec <= lim and d_h <= lim and mism.sum() <= ROUTER_MISMATCH_LIMIT and d_full <= floor + lim
    print(f"[{name}] vs HF decode : max|dlogit| {d_dec:.3e}  max|dh| {d_h:.3e}  (limit {lim:.0e}); "
          f"bit-exact logits {exact:.3f}")
    print(f"[{name}] vs HF decode : router selections differing {int(mism.sum())}/{mism.size}")
    print(f"[{name}] vs HF prefill: max|dlogit| {d_full:.3e}  (HF prefill-vs-decode floor {floor:.3e}; "
          f"|logit| max {np.abs(full).max():.2f})")
    if mism.any():
        t, v = np.argwhere(mism)[0]
        print(f"[{name}]   first router mismatch at token {t} visit {v}: ref {tr['router_ids'][t, v]} hf {router[t, v]}")
    if name == "bf16":
        exact, _ = InklingRef(ckpt, **ref_kwargs, exact_dequant=True).run(ids)
        print(f"[{name}] exact-dequant vs default reference: max|dlogit| {np.abs(exact - logits).max():.3e} "
              f"(information only)")
    print(f"[{name}] {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    vu = InklingRef(a.ckpt).cfg.Vu
    ids = torch.randint(0, vu, (a.tokens,), generator=torch.Generator().manual_seed(a.seed)).tolist()
    print(f"{a.tokens} tokens, seed {a.seed}")
    with tempfile.TemporaryDirectory() as tmp:
        ok = compare("bf16", a.ckpt, ids, torch.bfloat16, dict(dtype=torch.float32), tmp)
        ok &= compare("fp32", a.ckpt, ids, torch.float32,
                      dict(dtype=torch.float64, bf16_rounding=False, hf_bf16_scale_rounding=False), tmp)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
