"""Usage: mtp_capture.py IDS(comma-separated) N_GEN OUT_PREFIX [THREADS]. Greedy-generate with inkling_ref.py and record, per position, the drafter's target features:
inputs to visits 5, 23, 41 (= outputs of visits 4, 22, 40) and the final normed state y (index 48)."""
import os, sys, time, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inkling_ref import InklingRef, P

CK = os.environ.get("INKLING_DIR", os.path.expanduser("~/models/inkling-2-mini"))

class Ref(InklingRef):
    def step(self, tok, record=False):
        c = self.cfg
        rec = {"h": [], "attn": [], "router_ids": [], "router_w": []}
        e = self.ck.slice(P + "embed.weight", slice(tok, tok + 1))[0].to(self.dt)
        h = self.R(self.rmsw(e, self.w(P + "embed_norm.weight")))
        B = []; V = self.visits
        for l in range(c.LS):
            h, B = self.layer(l, V[l], h, B, None, rec)
        h_pre, B_pre = h, B
        for l in range(c.LS, c.LE):
            h, B = self.layer(l, V[l], h, B, None, rec)
        for p in range(2, c.NP + 1):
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
        hs = rec["h"]
        feats = torch.stack([hs[4], hs[22], hs[40], y]).float()
        rids = torch.stack(rec["router_ids"]).int()
        return logits, feats, rids

def main():
    ids = [int(x) for x in sys.argv[1].split(",")]
    n_gen = int(sys.argv[2]); out = sys.argv[3]
    torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 8)
    ref = Ref(CK)
    ref.reset()
    feats, rids, toks, argmax = [], [], [], []
    seq = list(ids); t0 = time.time()
    i = 0
    while i < len(seq):
        lg, f, r = ref.step(seq[i])
        feats.append(f.numpy()); rids.append(r.numpy()); a = int(torch.argmax(lg)); argmax.append(a)
        if i == len(seq) - 1 and len(seq) < len(ids) + n_gen:
            seq.append(a)
        i += 1
        if i % 4 == 0 or i == len(seq):
            np.save(out + "_feats.npy", np.stack(feats)); np.save(out + "_rids.npy", np.stack(rids))
            json.dump({"prompt_len": len(ids), "seq": seq[:i], "argmax": argmax}, open(out + "_meta.json", "w"))
            print(f"{i}/{len(ids)+n_gen} {time.time()-t0:.1f}s tok={seq[i-1]}", flush=True)
        if a == 200006 and i == len(seq):
            break

main()
