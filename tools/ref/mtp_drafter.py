"""Inkling-2-Mini DSpark drafter (mtp.safetensors), written from sglang models/inkling2_mtp.py + dflash.py + dspark.py.
Usage: mtp_drafter.py PREFIX [PREFIX ...]. Simulates greedy speculative decoding on trajectories recorded by
mtp_capture.py or bench/mtp (PREFIX_meta.json with prompt_len and seq, PREFIX_feats.npy [N, 4, 2304]) and prints,
per trajectory and pooled, the accepted-length histogram, the per-position conditional acceptance and the tokens
per verify step for each verify window w. The checkpoint directory comes from INKLING_DIR (default ~/models/inkling-2-mini)."""
import os, sys, json, math
import numpy as np, torch, torch.nn.functional as F
from safetensors import safe_open

CK = os.environ.get("INKLING_DIR", os.path.expanduser("~/models/inkling-2-mini"))
D, H, G, HD, W, VU, CF, EPS = 2304, 24, 8, 128, 1024, 200058, 30.0, 1e-6
LOCAL = {0, 2}

def bf(x):
    return x.to(torch.bfloat16).float()

class Drafter:
    def __init__(self, fold=True):
        m = safe_open(f"{CK}/mtp.safetensors", framework="pt")
        self.w = {k: m.get_tensor(k).float() for k in m.keys()}
        main = safe_open(f"{CK}/model-00001-of-00001.safetensors", framework="pt")
        self.main = main
        self.embed_norm = main.get_tensor("model.llm.embed_norm.weight").float()
        self.U = main.get_slice("model.llm.unembed.weight")[0:VU].float()              # [VU, D], bf16 values
        self.alpha = bf(torch.softmax(self.w["fuse_weight"], -1))                      # [4 consumers, 4 taps]
        Who, bho = self.w["markov_head.hidden_out.weight"].double(), self.w["markov_head.hidden_out.bias"].double()
        # sglang folds hidden_out into the LM head: bias = (U @ Who) latent + U @ bho (Inkling2MTPHead.refresh_fold)
        self.foldW = torch.empty(VU, Who.shape[1]); self.foldb = torch.empty(VU)
        for r in range(0, VU, 16384):
            Ud = self.U[r:r + 16384].double()
            self.foldW[r:r + 16384] = bf((Ud @ Who).float()); self.foldb[r:r + 16384] = bf((Ud @ bho).float())
        inv = 1.0 / (1e6 ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
        self.inv_freq = inv

    def rope(self, x, pos):  # x [n, heads, 128], neox halves
        ang = pos[:, None].double() * self.inv_freq[None]
        cos, sin = ang.cos().float()[:, None], ang.sin().float()[:, None]
        x1, x2 = x[..., :HD // 2], x[..., HD // 2:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)

    @staticmethod
    def rms(x, g):
        return g * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS))

    def lin(self, name, x):
        return bf(x) @ self.w[name].T

    def mix(self, feats, row, gname):  # feats [n, 4, D]
        mixed = (feats * self.alpha[row][None, :, None]).sum(1)
        return bf(self.rms(mixed, self.w[gname]))

    def ctx_kv(self, feats, pos):
        """Per draft layer: K/V of committed positions from the target features (write_target_hidden_kv)."""
        out = []
        for i in range(3):
            c = self.mix(feats, i, f"layers.{i}.dflare_norm.weight")
            k = bf(self.lin(f"layers.{i}.self_attn.k_proj_ctx.weight", c)).view(-1, G, HD)
            v = bf(self.lin(f"layers.{i}.self_attn.v_proj_ctx.weight", c)).view(-1, G, HD)
            k = bf(self.rope(bf(self.rms(k, self.w[f"layers.{i}.self_attn.k_norm_ctx.weight"])), pos))
            out.append((k, v))
        return out

    def embed(self, tok):
        e = self.main.get_slice("model.llm.embed.weight")[tok:tok + 1].float()[0]
        return bf(self.rms(e, self.embed_norm))

    def draft(self, anchor, p, ctx, f_last, gamma=7):
        """anchor at position p; ctx = list per layer of (K, V) for positions 0..p-1; f_last = features of p-1."""
        n = gamma + 1
        x = self.w["mask_embed"][None].repeat(n, 1)
        x[0] = self.embed(anchor)
        x = bf(x)
        pos = torch.arange(p, p + n)
        res = None
        for i in range(3):
            pre = f"layers.{i}."
            if res is None:
                res = x; hcur = bf(self.rms(x, self.w[pre + "input_layernorm.weight"]))
            else:
                res = bf(res + x); hcur = bf(self.rms(res, self.w[pre + "input_layernorm.weight"]))
            q = bf(self.lin(pre + "self_attn.q_proj.weight", hcur)).view(n, H, HD)
            k = bf(self.lin(pre + "self_attn.k_proj.weight", hcur)).view(n, G, HD)
            v = bf(self.lin(pre + "self_attn.v_proj.weight", hcur)).view(n, G, HD)
            q = bf(self.rope(bf(self.rms(q, self.w[pre + "self_attn.q_norm.weight"])), pos))
            k = bf(self.rope(bf(self.rms(k, self.w[pre + "self_attn.k_norm.weight"])), pos))
            Kc, Vc = ctx[i]
            if i in LOCAL:  # block-anchored window: last W context positions + the whole block
                Kc, Vc = Kc[max(0, p - W):p], Vc[max(0, p - W):p]
            else:
                Kc, Vc = Kc[:p], Vc[:p]
            K = torch.cat([Kc, k]); V = torch.cat([Vc, v])          # [m, G, HD]
            Kr = K.repeat_interleave(H // G, 1); Vr = V.repeat_interleave(H // G, 1)
            s = torch.einsum("qhd,khd->hqk", q, Kr) / math.sqrt(HD)  # non-causal
            a = torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), Vr).reshape(n, H * HD)
            o = bf(self.lin(pre + "self_attn.o_proj.weight", bf(a)))
            res = bf(res + o)
            h2 = bf(self.rms(res, self.w[pre + "post_attention_layernorm.weight"]))
            g = self.lin(pre + "mlp.gate_proj.weight", h2); u = self.lin(pre + "mlp.up_proj.weight", h2)
            x = bf(self.lin(pre + "mlp.down_proj.weight", bf(F.silu(bf(g)) * bf(u))))
        Hn = bf(self.rms(bf(res + x), self.w["norm.weight"]))         # [n, D]
        base = bf(Hn[1:] @ self.U.T)                                   # [gamma, VU]
        f_rnn = self.mix(f_last[None], 3, "markov_head.dflare_norm.weight")[0]
        state = torch.zeros(256); prev = anchor; toks = []
        for st in range(gamma):
            inp = torch.cat([state, bf(self.w["markov_head.markov_w1.weight"][prev]), Hn[st + 1], f_rnn])
            z = bf(self.lin("markov_head.rnn_proj.weight", inp) + self.w["markov_head.rnn_proj.bias"])
            gate = bf(torch.sigmoid(z[:256])); cand = bf(torch.tanh(z[256:512])); lat = torch.tanh(z[512:])
            state = bf(gate * state) + bf(bf(1 - gate) * cand)
            bias = bf(self.foldW @ bf(lat) + self.foldb)
            logit = bf(torch.tanh(bf(base[st] + bias) / CF) * CF)
            prev = int(torch.argmax(logit)); toks.append(prev)
        return toks, int(torch.argmax(base[0]))

def simulate(d, tag):
    """Teacher-forced drafts at every anchor of the generated part: accepted count per anchor with 7 drafts checkable."""
    meta = json.load(open(tag + "_meta.json")); feats = torch.from_numpy(np.load(tag + "_feats.npy")).float()
    seq, P0 = meta["seq"], meta["prompt_len"]
    N = min(len(seq), feats.shape[0])
    ctx = d.ctx_kv(feats[:N], torch.arange(N))
    acc = {}
    for p in range(P0, N - 7):
        toks, _ = d.draft(seq[p], p, ctx, feats[p - 1])
        a = 0
        while a < 7 and toks[a] == seq[p + 1 + a]:
            a += 1
        acc[p] = a
    return P0, acc

def stats(runs):
    """runs: list of (P0, acc). Histogram, conditional acceptance and trajectory tokens per step for w = 1..8."""
    full = [a for _, acc in runs for a in acc.values()]
    hist = np.bincount(full, minlength=8)
    cond = [float(np.sum(hist[j + 1:]) / max(np.sum(hist[j:]), 1)) for j in range(7)]
    tps = {}
    for w in range(1, 9):
        steps = emitted = 0
        for P0, acc in runs:
            p = P0
            while p in acc:
                a = min(acc[p], w - 1); steps += 1; emitted += a + 1; p += a + 1
        tps[w] = emitted / max(steps, 1)
    return {"anchors": len(full), "mean_accepted": float(np.mean(full)), "hist_accepted_0_7": hist.tolist(),
            "cond_acc": [round(c, 3) for c in cond], "tokens_per_step_w1_8": [round(tps[w], 3) for w in range(1, 9)]}

def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "10")))
    d = Drafter()
    runs = []
    for tag in sys.argv[1:]:
        runs.append(simulate(d, tag))
        print(json.dumps({"tag": os.path.basename(tag), **stats(runs[-1:])}), flush=True)
    if len(runs) > 1:
        print(json.dumps({"tag": "all", **stats(runs)}), flush=True)

if __name__ == "__main__":
    main()
