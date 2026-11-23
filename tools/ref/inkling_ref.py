"""Token-by-token reference of the Inkling-2-Mini text forward pass, written from docs/inkling2.md.

Reads a checkpoint directory (config.json plus *.safetensors with the original `model.llm.*` names and the
native NVFP4 / MXFP8 expert tensors) lazily: dense per-layer tensors are loaded on first use, embedding and
unembedding rows are sliced, and only the experts a visit selects are read and dequantized. Given a .nnq file
instead (`nomnom convert` output, read by nnq.py), it computes on exactly the weights the engine loads; a
native .nnq reproduces the checkpoint's results bit for bit in float32 mode.

Numerics:
  float32 (default)  the HF bf16 numerics (docs §6): bf16 values wherever HF holds bf16, projections run as bf16
                     GEMMs with the decode shapes HF uses, everything else in fp32, experts dequantized to bf16
                     as HF does at load (docs §5.1). Bit-exact with HF bf16 decode on CPU in practice.
  float64            pure math, no intermediate rounding. Matches HF fp32 within fp32 noise.
  --hf-bf16-scale-rounding (default on) rounds NVFP4 amax and outer_scale_denominator to bf16 before dividing,
                     as HF's bf16 load does (docs §9 ambiguity 3). Turn it off to compare with an fp32 HF load.
  --exact-dequant    float32 mode with NVFP4 / MXFP8 weights kept as their exact f32 dequantization instead of
                     HF's bf16 rounding at load: those projections take bf16-rounded activations against f32
                     weights. Every other rounding stays. This is what the engine's kernels compute (docs §5.2).

Library use:
  ref = InklingRef(ckpt_dir_or_nnq)          # or dtype=torch.float64, bf16_rounding=False, exact_dequant=True, ...
  logits, trace = ref.run(ids, record=True)  # logits [T, Vu] float32; trace arrays are [T, 48, ...]

CLI:
  inkling_ref.py (CKPT_DIR | --nnq FILE) --ids 200002,200004,34182 [--dtype float64] [--exact-dequant] [--top 5]
                 [--all-positions]
"""

import argparse
import json
import math
import os
import resource
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
P = "model.llm."


class Config:
    def __init__(self, path_or_dict):
        raw = path_or_dict
        if not isinstance(raw, dict):
            with open(path_or_dict) as f:
                raw = json.load(f)
        c = raw.get("text_config", raw)

        def get(*keys, default=None):
            for k in keys:
                if k in c:
                    return c[k]
            if default is None:
                raise KeyError(keys[0])
            return default

        loop = c.get("loop_config", {})
        self.D = get("hidden_size")
        self.L = get("num_hidden_layers")
        self.V = get("vocab_size")
        self.Vu = get("unpadded_vocab_size")
        self.H = get("num_attention_heads")
        self.G = get("num_key_value_heads")
        self.d = get("head_dim")
        self.H_swa = get("swa_num_attention_heads", default=self.H)
        self.G_swa = get("swa_num_key_value_heads", default=self.G)
        self.d_swa = get("swa_head_dim", default=self.d)
        self.R = get("d_rel")
        self.X = get("rel_extent")
        self.W = get("sliding_window_size")
        self.n0 = get("log_scaling_n_floor")
        self.alpha = get("log_scaling_alpha")
        self.eps = get("rms_norm_eps")
        self.th_qk = get("qk_l2_clip_threshold")
        self.th_rel = get("rel_l2_clip_threshold")
        self.Kc = get("sconv_kernel_size", "conv_kernel_size")
        self.Bsz = get("n_layers_per_attn_res_block")
        self.E = get("n_routed_experts")
        self.k = get("num_experts_per_tok")
        self.I = get("intermediate_size", "moe_intermediate_size")
        self.cg = get("mlp_gate_softcap")
        self.cu = get("mlp_up_softcap")
        self.rs = get("route_scale")
        self.cf = get("final_logit_softcapping")
        self.LS = loop.get("core_start", c.get("loop_layer_index_start"))
        self.LE = loop.get("core_end", c.get("loop_layer_index_end"))
        self.NP = loop.get("num_passes", c.get("loop_num_passes"))
        self.NL = self.LE - self.LS
        self.n_visits = self.L + (self.NP - 1) * self.NL
        assert self.Kc == 4

    def is_global(self, l):
        # docs §1.1: layer types come from (l+1) % 6, local_layer_ids is ignored (ambiguity 1)
        return (l + 1) % 6 == 0

    def schedule(self):
        """(visit, layer, pass) in execution order; pass 0 marks non-loop layers (docs §1.2)."""
        out = [(l, l, 0) for l in range(self.LS)]
        out += [(l, l, 1) for l in range(self.LS, self.LE)]
        for p in range(2, self.NP + 1):
            base = self.LE + (p - 2) * self.NL
            out += [(base + j, self.LS + j, p) for j in range(self.NL)]
        base = self.LE + (self.NP - 1) * self.NL
        out += [(base + l - self.LE, l, 0) for l in range(self.LE, self.L)]
        return out


class Checkpoint:
    """Lazy tensor access over one or more safetensors files."""

    def __init__(self, ckpt_dir):
        idx = os.path.join(ckpt_dir, "model.safetensors.index.json")
        if os.path.exists(idx):
            with open(idx) as f:
                files = sorted(set(json.load(f)["weight_map"].values()))
        else:
            files = sorted(n for n in os.listdir(ckpt_dir) if n.endswith(".safetensors"))
        self.handles = [safe_open(os.path.join(ckpt_dir, n), framework="pt") for n in files]
        self.where = {}
        for h in self.handles:
            for k in h.keys():
                self.where[k] = h
        self.cache = {}

    def __contains__(self, name):
        return name in self.where

    def get(self, name):
        t = self.cache.get(name)
        if t is None:
            t = self.where[name].get_tensor(name)
            self.cache[name] = t
        return t

    def slice(self, name, idx):
        return self.where[name].get_slice(name)[idx]


class Visit:
    def __init__(self):
        self.K = []
        self.V = []
        self.hist = {}


class InklingRef:
    def __init__(self, ckpt_dir, dtype=torch.float32, bf16_rounding=None, hf_bf16_scale_rounding=True,
                 exact_dequant=False):
        self.dt = dtype
        self.bf = (dtype == torch.float32) if bf16_rounding is None else bf16_rounding
        self.exact = exact_dequant
        if os.path.isfile(ckpt_dir):
            from nnq import NnqCheckpoint

            self.ck = NnqCheckpoint(ckpt_dir, round_bf16=self.bf and not self.exact)
            self.cfg = Config(self.ck.config())
        else:
            self.cfg = Config(os.path.join(ckpt_dir, "config.json"))
            self.ck = Checkpoint(ckpt_dir)
        self.scale_round = hf_bf16_scale_rounding
        self.lut = torch.tensor(E2M1, dtype=torch.float32)
        c = self.cfg
        mq = self.w(P + "middle_cycle_cross_pass_queries").view(c.NL, 2, c.D)
        mkv = self.w(P + "middle_cycle_cross_pass_kv_queries").view(c.NL, 2, c.D)
        # docs §2.1 / ambiguity 11: stored as [q, mlp] and [k, v] pairs, used in q, k, v, mlp order
        self.msgq = torch.stack([mq[:, 0], mkv[:, 0], mkv[:, 1], mq[:, 1]], 1)
        self.reset()

    def reset(self):
        self.pos = 0
        self.visits = [Visit() for _ in range(self.cfg.n_visits)]

    def R(self, x):
        return x.to(torch.bfloat16).to(self.dt) if self.bf else x

    def raw(self, name):
        return self.ck.get(name)

    def w(self, name):
        return self.ck.get(name).to(self.dt)

    def lw(self, l, s):
        return self.w(f"{P}layers.{l}.{s}")

    def lin(self, W, x):
        """Projection whose HF output is bf16. In bf16 mode it runs as a bf16 GEMM with the decode shape, so the
        fp32 accumulation order (and hence every bf16 rounding) is the one HF uses."""
        if self.bf and self.exact and W.dtype == torch.float32:
            # exact dequantized weights: bf16 activations, f32 weights, the caller rounds the output
            return F.linear(x.to(torch.bfloat16).float()[None], W)[0].to(self.dt)
        if self.bf:
            return F.linear(x.to(torch.bfloat16)[None], W.to(torch.bfloat16))[0].to(self.dt)
        return F.linear(x[None], W.to(self.dt))[0]

    def lin32(self, W, x):
        return F.linear(x[None], W.to(self.dt))[0]

    def rms(self, x, eps=1e-6):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)

    def rmsw(self, x, g):
        return g * self.rms(x, self.cfg.eps)

    def clip(self, x, th):
        n = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        return x * (th / (n + 1e-6)).clamp(max=1.0)

    def tau(self):
        p = torch.tensor(float(self.pos + 1), dtype=self.dt) / self.cfg.n0
        return 1.0 + self.cfg.alpha * torch.log(p.clamp(min=1.0))

    def attnres(self, sources, q):
        # docs §3.0 P6; AttnRes uses the class-default eps 1e-6 (ambiguity 25)
        S = self.rms(torch.stack(sources))[None, None]
        a = torch.softmax(torch.matmul(q[None, None], S.transpose(2, 3)) * self.cfg.D ** -0.5, dim=-1)
        return torch.matmul(a, S)[0, 0]

    def mg(self, l, which, x, m):
        base = f"{P}layers.{l}.controllers.{which}."
        z = self.R(self.lin(self.raw(base + "down_weight"), torch.cat([self.rms(x, self.cfg.eps), self.rms(m, self.cfg.eps)])))
        f = torch.tanh(self.lin32(self.raw(base + "forget_weight"), z))
        g = torch.tanh(self.lin32(self.raw(base + "gain_weight"), z))
        return (1 - f) * x + g * m

    def sconv(self, st, slot, x, w):
        # docs §3.0 P7: tap 3 multiplies the current token
        hist = st.hist.get(slot) or [torch.zeros_like(x)] * 3
        win = hist + [x]
        y = F.conv1d(torch.stack(win, -1)[None], w.to(self.dt), groups=x.shape[0])[0, :, 0]
        st.hist[slot] = win[1:]
        return self.R((y + x) / math.sqrt(5))

    def dconv(self, st, slot, x, u, static_w, weight_proj, G, d):
        # docs §3.0 P8: lag 0 is the current token, taps shared per kv head, output scale 1/sqrt(9)
        hist = st.hist.get(slot) or [torch.zeros_like(x)] * 3
        lagged = torch.stack([x, hist[2], hist[1], hist[0]], -1).view(G, d, 4)
        dyn = self.R(self.lin(weight_proj, u)).view(G, 1, 4)
        taps = static_w.to(self.dt).T.reshape(G, d, 4) + dyn
        y = (lagged * taps).sum(-1).reshape(-1)
        st.hist[slot] = hist[1:] + [x]
        return self.R((y + x) / 3.0)

    def attention(self, l, st, uq, uk, uv):
        c, R = self.cfg, self.R
        a = f"{P}layers.{l}.attn."
        g = c.is_global(l)
        H, G, d = (c.H, c.G, c.d) if g else (c.H_swa, c.G_swa, c.d_swa)
        q = R(self.lin(self.raw(a + "wq_du.weight"), uq)).view(H, d)
        q = R(self.clip(q * self.w(a + "q_l2_clip.scale"), c.th_qk))
        if g:
            q = R(q * self.tau())
        k0 = R(self.lin(self.raw(a + "wk_dv.weight"), uk))
        v0 = R(self.lin(self.raw(a + "wv_dv.weight"), uv))
        if g:
            k1 = self.dconv(st, "k", k0, uk, self.raw(a + "k_sconv.static_w"), self.raw(a + "k_sconv.weight_proj"), G, d)
            v1 = self.dconv(st, "v", v0, uv, self.raw(a + "v_sconv.static_w"), self.raw(a + "v_sconv.weight_proj"), G, d)
        else:
            k1 = self.sconv(st, "k", k0, self.raw(a + "k_sconv.weight"))
            v1 = self.sconv(st, "v", v0, self.raw(a + "v_sconv.weight"))
        st.K.append(R(self.clip(k1.view(G, d), c.th_qk)))
        st.V.append(R(self.rms(v1.view(G, d), c.eps)))
        if not g:
            # docs §3.3: the window covers W keys including the current one
            st.K, st.V = st.K[-c.W:], st.V[-c.W:]
        n = len(st.K)
        ext = c.X if g else c.W
        rep = H // G
        K = torch.stack(st.K, 1)[None, :, None].expand(1, G, rep, n, d).reshape(1, H, n, d)
        V = torch.stack(st.V, 1)[None, :, None].expand(1, G, rep, n, d).reshape(1, H, n, d)

        r = R(self.lin(self.raw(a + "wr_du.weight"), uq)).view(H, c.R)
        r = R(self.clip(r * self.w(a + "rel_l2_clip.scale"), c.th_rel))
        if g:
            r = R(r * self.tau())
        proj = self.raw(a + "rel_logits_proj.proj")
        lrel = (r.to(torch.bfloat16)[None, None] @ proj.to(torch.bfloat16))[0, 0].to(self.dt) if self.bf else r @ proj.to(self.dt)
        dist = torch.arange(n - 1, -1, -1)
        bias = torch.where(dist < ext, lrel[:, dist.clamp(max=ext - 1)], torch.zeros((), dtype=self.dt))
        sink = R(self.lin(self.raw(a + "attn_sink_proj.weight"), uq))

        cd = torch.bfloat16 if self.bf else self.dt
        s = torch.matmul(q.to(cd)[None, :, None], K.to(cd).transpose(2, 3)) * d ** -0.5
        s = s + bias.to(cd)[None, :, None]
        p = torch.softmax(torch.cat([s, sink.to(cd)[None, :, None, None]], -1).to(self.dt), -1)[..., :-1]
        o = torch.matmul(p.to(cd), V.to(cd))[0, :, 0].reshape(-1).to(self.dt)
        gate = torch.sigmoid(R(self.lin(self.raw(a + "gate_attn.weight"), uq)))
        return R(self.lin(self.raw(a + "wo_ud.weight"), R(o * gate)))

    def experts(self, l, which, ids):
        ft = torch.float32 if self.dt == torch.float32 else torch.float64
        if hasattr(self.ck, "experts"):
            # a .nnq carries its own factors (already bf16-rounded for native NVFP4 layers)
            vals = self.ck.experts(l, which, ids, ft)
            return vals.to(torch.bfloat16) if self.bf and not self.exact else vals.to(self.dt)
        base = f"{P}layers.{l}.mlp.experts.{which}_weight"
        W = torch.stack([self.ck.slice(base, e) for e in ids])
        S = torch.stack([self.ck.slice(base + "_scale", e) for e in ids])
        if base + "_amax" in self.ck:
            amax = self.raw(base + "_amax")[ids]
            den = self.raw(base + "_outer_scale_denominator")
            if self.scale_round:
                # docs §9 ambiguity 3: HF's bf16 load rounds both to bf16 before dividing
                amax, den = amax.to(torch.bfloat16), den.to(torch.bfloat16)
            f = amax.to(ft) / den.to(ft)
            codes = W.to(torch.int64)
            # docs §5.2: even element in the low nibble
            vals = self.lut[torch.stack([codes & 15, codes >> 4], -1)].reshape(*W.shape[:2], -1).to(ft)
            vals = vals.view(*S.shape, 16) * S.to(ft)[..., None]
            vals = vals * f[:, None, None, None]
        else:
            vals = W.to(ft).view(*S.shape, 32) * torch.exp2(S.to(ft) - 127)[..., None]
        vals = vals.reshape(W.shape[0], W.shape[1], -1)
        return vals.to(torch.bfloat16) if self.bf and not self.exact else vals.to(self.dt)

    def moe(self, l, y):
        c = self.cfg
        s = torch.sigmoid(self.lin32(self.raw(f"{P}layers.{l}.mlp.gate.weight"), y))
        sel = torch.topk(s + self.lw(l, "mlp.gate.bias"), c.k, sorted=False).indices
        wsel = s[sel]
        wts = wsel / (wsel.sum() + 1e-20) * c.rs
        order = torch.argsort(sel)
        ids, wts = sel[order].tolist(), wts[order]
        W13 = self.experts(l, "w13", ids)
        W2 = self.experts(l, "w2", ids)
        out = torch.zeros(c.D, dtype=self.dt)
        # ascending expert order mirrors HF's accumulation order
        for i in range(len(ids)):
            gu = self.R(self.lin(W13[i], y))
            gt, up = gu[0::2], gu[1::2]
            act = self.R(torch.tanh(gt / c.cg) * c.cg * torch.sigmoid(gt) * (torch.tanh(up / c.cu) * c.cu))
            out = out + self.R(self.lin(W2[i], act)) * wts[i]
        return self.R(out), ids, wts

    def layer(self, l, st, h, B, msgs, rec):
        c, R = self.cfg, self.R
        g = c.is_global(l)
        if l == 0:
            xs = [h, h, h]
        elif g:
            xs = list(self.attnres(B + [h], self.w(f"{P}attn_res.attn_queries.{l - 1}")))
        else:
            xs = [self.attnres(B + [h], self.w(f"{P}attn_res.attn_queries.{l - 1}")[None])[0]] * 3
        if msgs is not None:
            xs = [self.mg(l, n, x, m) for n, x, m in zip(("attn", "k", "v"), xs, msgs[:3])]
        if g:
            u = [R(self.rmsw(x, self.lw(l, f"{n}_input_norm.weight"))) for x, n in zip(xs, "qkv")]
        else:
            u = [R(self.rmsw(x, self.lw(l, "attn_norm.weight"))) for x in xs]
        a = self.attention(l, st, *u)
        a2 = self.sconv(st, "attn", a, self.raw(f"{P}layers.{l}.attn_sconv.weight"))
        if l % c.Bsz == 0:
            B = B + [h]
            r = a2
        else:
            r = h + a2
        x2 = self.attnres(B + [r], self.w(f"{P}attn_res.mlp_queries.{l}")[None])[0]
        if msgs is not None:
            x2 = self.mg(l, "mlp", x2, msgs[3])
        m, ids, wts = self.moe(l, R(self.rmsw(x2, self.lw(l, "mlp_norm.weight"))))
        m2 = self.sconv(st, "mlp", m, self.raw(f"{P}layers.{l}.mlp_sconv.weight"))
        h = R(r + m2)
        if rec is not None:
            rec["h"].append(h)
            rec["attn"].append(a)
            rec["router_ids"].append(torch.tensor(ids))
            rec["router_w"].append(wts)
        return h, B

    def unembed(self, y, chunk=32768):
        name = P + "unembed.weight"
        out = []
        for s in range(0, self.cfg.Vu, chunk):
            out.append(self.R(self.lin(self.ck.slice(name, slice(s, min(s + chunk, self.cfg.Vu))), y)))
        z = torch.cat(out)
        return torch.tanh(z / self.cfg.cf) * self.cfg.cf

    def step(self, tok, record=False):
        """Advance one token; returns (logits [Vu] float32, trace dict of [48, ...] tensors or None)."""
        c = self.cfg
        rec = {"h": [], "attn": [], "router_ids": [], "router_w": []} if record else None
        e = self.ck.slice(P + "embed.weight", slice(tok, tok + 1))[0].to(self.dt)
        h = self.R(self.rmsw(e, self.w(P + "embed_norm.weight")))
        B = []
        V = self.visits
        for l in range(c.LS):
            h, B = self.layer(l, V[l], h, B, None, rec)
        h_pre, B_pre = h, B
        for l in range(c.LS, c.LE):
            h, B = self.layer(l, V[l], h, B, None, rec)
        for p in range(2, c.NP + 1):
            # docs §3.1 T5: messages see only the blocks the previous pass produced (ambiguity 13)
            prev = B[len(B_pre) + 1:] + [h]
            h, B = h_pre, B_pre
            base = c.LE + (p - 2) * c.NL
            for j in range(c.NL):
                msgs = self.attnres(prev, self.msgq[j])
                h, B = self.layer(c.LS + j, V[base + j], h, B, msgs, rec)
        base = c.LE + (c.NP - 1) * c.NL
        for l in range(c.LE, c.L):
            h, B = self.layer(l, V[base + l - c.LE], h, B, None, rec)
        x = self.attnres(B + [h], self.w(P + "attn_res.output_query")[None])[0]
        y = self.R(self.rmsw(x, self.w(P + "norm.weight")))
        logits = self.unembed(y).to(torch.float32)
        self.pos += 1
        trace = None
        if record:
            trace = {k: torch.stack(v) for k, v in rec.items()}
        return logits, trace

    def run(self, ids, record=False):
        """Fresh sequence over ids; returns (logits [T, Vu] float32, trace dict of numpy [T, 48, ...] or None)."""
        self.reset()
        logits, traces = [], []
        for t in ids:
            lg, tr = self.step(int(t), record)
            logits.append(lg)
            traces.append(tr)
        L = torch.stack(logits).numpy()
        if not record:
            return L, None
        tr = {k: torch.stack([x[k] for x in traces]).numpy() for k in traces[0]}
        for k in ("h", "attn", "router_w"):
            tr[k] = tr[k].astype(np.float32)
        tr["router_ids"] = tr["router_ids"].astype(np.int32)
        return L, tr


def peak_rss_bytes():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", nargs="?", help="checkpoint directory")
    ap.add_argument("--nnq", help="read the weights from this nomnom convert output instead")
    ap.add_argument("--ids", required=True, help="comma-separated token ids")
    ap.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    ap.add_argument("--bf16-rounding", action=argparse.BooleanOptionalAction, default=None,
                    help="emulate HF bf16 rounding points (default: on for float32, off for float64)")
    ap.add_argument("--hf-bf16-scale-rounding", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--exact-dequant", action="store_true",
                    help="keep NVFP4/MXFP8 weights as exact f32 dequantizations (the engine's numerics)")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--all-positions", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if (a.ckpt is None) == (a.nnq is None):
        ap.error("give a checkpoint directory or --nnq, not both")
    if a.threads:
        torch.set_num_threads(a.threads)
    ids = [int(x) for x in a.ids.split(",") if x.strip()]
    t0 = time.time()
    ref = InklingRef(a.nnq or a.ckpt, dtype=getattr(torch, a.dtype), bf16_rounding=a.bf16_rounding,
                     hf_bf16_scale_rounding=a.hf_bf16_scale_rounding, exact_dequant=a.exact_dequant)
    ref.reset()
    for t, tok in enumerate(ids):
        lg, _ = ref.step(tok)
        if a.all_positions or t == len(ids) - 1:
            v, i = torch.topk(lg, a.top)
            print(f"pos {t} tok {tok}: " + " ".join(f"{int(j)}:{float(x):.4f}" for j, x in zip(i, v)))
    print(f"wall {time.time() - t0:.1f}s  peak_rss {peak_rss_bytes() / 2**30:.2f} GiB", file=sys.stderr)


if __name__ == "__main__":
    main()
