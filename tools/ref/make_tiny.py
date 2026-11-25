"""Deterministic tiny Inkling-2-Mini-shaped checkpoint in the original layout.

Writes OUT/config.json (same structure as the real config, text_config only) and OUT/model.safetensors with the
original `model.llm.*` names, dtypes and shapes of docs/inkling2.md §2: bf16 dense tensors, f32 AttnRes and
message queries and router bias, NVFP4 experts on layers 0..19 (U8 codes with the even element in the low
nibble, F8_E4M3 1x16 scales, F32 amax[E], F32 outer_scale_denominator[1]) and MXFP8 experts on layers 20..23
(F8_E4M3 values, U8 ue8m0 1x32 scales). w13 rows interleave gate and up (row 2i gate_i, 2i+1 up_i).

The layer pattern and loop schedule match the real model (24 layers, global when (l+1)%6==0, core 6..17 x 3
passes). Window 8 and rel_extent 8 make the window and the relative-bias cutoff trigger within a couple dozen
tokens. log_scaling_n_floor 1 and log_scaling_alpha 1 make the log scale large from position 1 on (τ = 1.69 at
position 1, 4.47 at 31) so an engine that drops or misplaces it lands far from the fixtures; the clipped q norms
keep the global attention logits below 15 at that scale. The w13 denominator is the standard 6*448 that every layer
of the real checkpoint stores; the w2 denominator is deliberately non-standard and not bf16-representable, so an
engine that hard-codes 2688 or ignores ambiguity 3 shows up in the fixtures.

Usage: make_tiny.py --out DIR [--seed 0] [--no-check]
The check runs the reference over 32 tokens and fails unless every visit selects at least half of the experts.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inkling_ref import InklingRef  # noqa: E402

TEXT_CONFIG = {
    "model_type": "inkling2_loop_text",
    "model_max_length": 1048576,
    "torch_dtype": "bfloat16",
    "hidden_size": 256,
    "num_hidden_layers": 24,
    "vocab_size": 512,
    "num_attention_heads": 6,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "d_rel": 16,
    "rel_extent": 8,
    "q_bias": False,
    "o_bias": False,
    "log_scaling_n_floor": 1,
    "log_scaling_alpha": 1.0,
    "rms_norm_eps": 1e-06,
    "use_value_norm_no_gamma": True,
    "qk_l2_clip_threshold": 5.0,
    "rel_l2_clip_threshold": 3.0,
    "local_layer_ids": [l for l in range(24) if (l + 1) % 6],
    "sconv_kernel_size": 4,
    "unpadded_vocab_size": 500,
    "final_logit_softcapping": 30.0,
    "swa_head_dim": 32,
    "swa_num_attention_heads": 6,
    "swa_num_key_value_heads": 2,
    "sliding_window_size": 8,
    "n_layers_per_attn_res_block": 6,
    "attn_res_normalize_values": True,
    "n_routed_experts": 16,
    "num_experts_per_tok": 4,
    "n_shared_experts": 0,
    "intermediate_size": 64,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "route_scale": 8.0,
    "use_gate_bias": True,
    "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 16, "is_varloop": False},
}

E2M1_MAG = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
NVFP4_LAYERS = range(0, 20)
W13_DENOM = 6.0 * 448.0
W2_DENOM = 2700.5

# Init standard deviations, mostly relative to 1/sqrt(fan_in). The small AttnRes-query, gate and output scales and
# the shared expert base (experts differ by expert_var) keep the 48-visit stack from amplifying bf16 rounding noise
# and near-tie routing flips into large logit changes, so bf16 fixtures stay comparable across implementations.
INIT = {"query": 0.2, "wk": 2.0, "rel_proj": 0.2, "conv": 0.2, "dyn": 0.3, "router": 1.5, "router_bias": 0.1,
        "gate_ctrl": 0.2, "expert_var": 0.1, "w13": 0.6, "w2": 0.5, "wo": 0.3, "unembed": 2.0, "norm": 0.2}


def quant_nvfp4(w, denom):
    E, rows, K = w.shape
    amax = w.abs().amax(dim=(1, 2))
    f = amax / denom
    blocks = w.view(E, rows, K // 16, 16)
    bs = (blocks.abs().amax(-1) / 6.0 / f[:, None, None]).clamp(2.0 ** -9, 448.0).to(torch.float8_e4m3fn)
    scaled = blocks / (bs.float()[..., None] * f[:, None, None, None])
    mag = (scaled.abs().clamp(max=6.0)[..., None] - E2M1_MAG).abs().argmin(-1)
    codes = (mag | ((scaled < 0) & (mag > 0)).long() << 3).view(E, rows, K)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)
    return packed, bs, amax.float(), torch.tensor([denom], dtype=torch.float32)


def quant_mxfp8(w):
    E, rows, K = w.shape
    blocks = w.view(E, rows, K // 32, 32)
    ex = (torch.floor(torch.log2(blocks.abs().amax(-1).clamp(min=2.0 ** -126))) - 8).clamp(-127, 127)
    vals = (blocks / torch.exp2(ex)[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return vals.view(E, rows, K), (ex + 127).to(torch.uint8)


def build(seed, cfg):
    c = cfg
    g = torch.Generator().manual_seed(seed)
    D, V, Vu = c["hidden_size"], c["vocab_size"], c["unpadded_vocab_size"]
    H, G, d, R = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], c["d_rel"]
    E, I, X = c["n_routed_experts"], c["intermediate_size"], c["rel_extent"]
    rank = c["loop_config"]["gate_rank"]
    LS, LE = c["loop_config"]["core_start"], c["loop_config"]["core_end"]
    Dq, Dkv = H * d, G * d

    def rn(*shape, std=1.0):
        return torch.randn(*shape, generator=g) * std

    def bf(x):
        return x.to(torch.bfloat16).contiguous()

    def norm_w(n):
        return bf(1.0 + rn(n, std=s["norm"]))

    s = INIT
    sd = {}
    p = "model.llm."
    emb = rn(V, D)
    emb[Vu:] = 0
    sd[p + "embed.weight"] = bf(emb)
    sd[p + "embed_norm.weight"] = norm_w(D)
    sd[p + "norm.weight"] = norm_w(D)
    un = rn(V, D, std=s["unembed"] * D ** -0.5)
    un[Vu:] = 0
    sd[p + "unembed.weight"] = bf(un)
    for n in range(23):
        sd[p + f"attn_res.attn_queries.{n}"] = rn(3, D, std=s["query"]) if (n + 2) % 6 == 0 else rn(D, std=s["query"])
    for n in range(24):
        sd[p + f"attn_res.mlp_queries.{n}"] = rn(D, std=s["query"])
    sd[p + "attn_res.output_query"] = rn(D, std=s["query"])
    sd[p + "middle_cycle_cross_pass_queries"] = rn(2 * (LE - LS), D, std=s["query"])
    sd[p + "middle_cycle_cross_pass_kv_queries"] = rn(2 * (LE - LS), D, std=s["query"])

    for l in range(c["num_hidden_layers"]):
        q = f"{p}layers.{l}."
        glob = (l + 1) % 6 == 0
        sd[q + "attn.wq_du.weight"] = bf(rn(Dq, D, std=D ** -0.5))
        sd[q + "attn.wk_dv.weight"] = bf(rn(Dkv, D, std=s["wk"] * D ** -0.5))
        sd[q + "attn.wv_dv.weight"] = bf(rn(Dkv, D, std=D ** -0.5))
        sd[q + "attn.wo_ud.weight"] = bf(rn(D, Dq, std=s["wo"] * Dq ** -0.5))
        sd[q + "attn.gate_attn.weight"] = bf(rn(Dq, D, std=D ** -0.5))
        sd[q + "attn.wr_du.weight"] = bf(rn(H * R, D, std=D ** -0.5))
        sd[q + "attn.rel_logits_proj.proj"] = bf(rn(R, X, std=s["rel_proj"]))
        sd[q + "attn.rel_l2_clip.scale"] = bf(1.0 + rn(H, R, std=0.3))
        sd[q + "attn.q_l2_clip.scale"] = bf(1.0 + rn(H, d, std=0.3))
        sd[q + "attn.attn_sink_proj.weight"] = bf(rn(H, D, std=D ** -0.5))
        if glob:
            for kv in "kv":
                sd[q + f"attn.{kv}_sconv.static_w"] = bf(rn(4, Dkv, std=s["conv"]))
                sd[q + f"attn.{kv}_sconv.weight_proj"] = bf(rn(G * 4, D, std=s["dyn"] * D ** -0.5))
            for n in "qkv":
                sd[q + f"{n}_input_norm.weight"] = norm_w(D)
        else:
            sd[q + "attn.k_sconv.weight"] = bf(rn(Dkv, 1, 4, std=s["conv"]))
            sd[q + "attn.v_sconv.weight"] = bf(rn(Dkv, 1, 4, std=s["conv"]))
            sd[q + "attn_norm.weight"] = norm_w(D)
        sd[q + "attn_sconv.weight"] = bf(rn(D, 1, 4, std=s["conv"]))
        sd[q + "mlp_norm.weight"] = norm_w(D)
        sd[q + "mlp_sconv.weight"] = bf(rn(D, 1, 4, std=s["conv"]))
        sd[q + "mlp.gate.weight"] = bf(rn(E, D, std=s["router"] * D ** -0.5))
        sd[q + "mlp.gate.bias"] = rn(E, std=s["router_bias"])
        if LS <= l < LE:
            for cname in ("attn", "k", "v", "mlp"):
                sd[q + f"controllers.{cname}.down_weight"] = bf(rn(rank, 2 * D, std=(2 * D) ** -0.5))
                sd[q + f"controllers.{cname}.forget_weight"] = bf(rn(D, rank, std=s["gate_ctrl"] * rank ** -0.5))
                sd[q + f"controllers.{cname}.gain_weight"] = bf(rn(D, rank, std=s["gate_ctrl"] * rank ** -0.5))
        spread = 0.9 + 0.2 * torch.rand(E, 1, 1, generator=g)
        kv = s["expert_var"]
        w13 = (rn(1, 2 * I, D) + kv * rn(E, 2 * I, D)) * (s["w13"] * D ** -0.5 / (1 + kv * kv) ** 0.5) * spread
        w2 = (rn(1, D, I) + kv * rn(E, D, I)) * (s["w2"] * I ** -0.5 / (1 + kv * kv) ** 0.5) * spread
        ex = q + "mlp.experts."
        if l in NVFP4_LAYERS:
            for name, w, den in (("w13", w13, W13_DENOM), ("w2", w2, W2_DENOM)):
                codes, scale, amax, denom = quant_nvfp4(w, den)
                sd[ex + f"{name}_weight"] = codes
                sd[ex + f"{name}_weight_scale"] = scale
                sd[ex + f"{name}_weight_amax"] = amax
                sd[ex + f"{name}_weight_outer_scale_denominator"] = denom
        else:
            for name, w in (("w13", w13), ("w2", w2)):
                vals, scale = quant_mxfp8(w)
                sd[ex + f"{name}_weight"] = vals
                sd[ex + f"{name}_weight_scale"] = scale
    return {k: v.contiguous() for k, v in sd.items()}


def check_routing(out_dir, seed):
    ref = InklingRef(out_dir)
    ids = torch.randint(0, ref.cfg.Vu, (32,), generator=torch.Generator().manual_seed(seed + 1)).tolist()
    logits, tr = ref.run(ids, record=True)
    used = [len(np.unique(tr["router_ids"][:, v])) for v in range(ref.cfg.n_visits)]
    print(f"experts used per visit over 32 tokens: min {min(used)} max {max(used)} of {ref.cfg.E}")
    print(f"|h| max {np.abs(tr['h']).max():.2f} rms {np.sqrt((tr['h'] ** 2).mean()):.2f}; "
          f"logits std {logits.std():.2f} max {np.abs(logits).max():.2f}")
    return min(used) >= ref.cfg.E // 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=TEXT_CONFIG["sliding_window_size"])
    ap.add_argument("--zero-unembed", action="store_true")
    ap.add_argument("--check", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(a.out, exist_ok=True)
    text = dict(TEXT_CONFIG)
    text["sliding_window_size"] = a.window
    text["rel_extent"] = a.window
    cfg = {
        "dtype": "bfloat16",
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "eos_token_id": 200006,
        "text_config": text,
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
    }
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    sd = build(a.seed, text)
    if a.zero_unembed:
        sd["model.llm.unembed.weight"] = torch.zeros_like(sd["model.llm.unembed.weight"])
    save_file(sd, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
    print(f"wrote {len(sd)} tensors to {a.out}")
    if a.check and not check_routing(a.out, a.seed):
        print("routing check failed: some visit selects fewer than half of the experts", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
