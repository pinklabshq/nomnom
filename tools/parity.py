#!/usr/bin/env python3
"""tools/parity.py - external parity of a .nnq artifact against HF bf16 and MLX.

  python3 tools/parity.py --nnq ~/models/nomnom/qwen15-q4.nnq --mlx ~/models/mlx/qwen15-4bit --hf ~/models/nomnom/src/qwen15

For each prompt in tests/fixtures/parity_prompts.txt:
  * greedy continuation (--gen tokens) from nomnom (`nomnom probe`) and from mlx_lm; positions that agree are counted
  * teacher-forced logits over prompt + nomnom's continuation from nomnom, HF bf16 (transformers) and MLX;
    mean KL(HF || nomnom) and KL(HF || MLX) over the first --positions rows across prompts
Pass: agree >= --min-agree on every prompt and KL_nomnom <= --kl-ratio * KL_mlx. Prints one line per prompt and a summary."""
import argparse, json, os, subprocess, sys, tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOMNOM = os.path.join(ROOT, "build", "nomnom")


def log_softmax(x):
    x = x.astype(np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def kl(p_logits, q_logits):
    lp, lq = log_softmax(p_logits), log_softmax(q_logits)
    return (np.exp(lp) * (lp - lq)).sum(axis=-1)


def nomnom_probe(nnq, ids, gen, extra=()):
    with tempfile.NamedTemporaryFile("w", suffix=".ids", delete=False) as f:
        f.write(" ".join(str(i) for i in ids)); idsf = f.name
    lg = idsf + ".f32"
    cmd = [NOMNOM, "probe", nnq, "--ids-file", idsf, "--rows", "all", "--logits-out", lg, "-n", str(gen), *extra]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if out.returncode != 0:
        sys.exit("nomnom probe failed: " + out.stderr)
    j = json.loads(out.stdout)
    logits = np.fromfile(lg, dtype=np.float32).reshape(len(ids), -1)
    os.unlink(idsf); os.unlink(lg)
    return j["greedy"], logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nnq", required=True); ap.add_argument("--mlx", required=True); ap.add_argument("--hf", required=True)
    ap.add_argument("--prompts", default=os.path.join(ROOT, "tests/fixtures/parity_prompts.txt"))
    ap.add_argument("--gen", type=int, default=64); ap.add_argument("--positions", type=int, default=256)
    ap.add_argument("--min-agree", type=int, default=60); ap.add_argument("--kl-ratio", type=float, default=1.05)
    ap.add_argument("--device", default=None, help="torch device for HF (default: mps if available)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    prompts = [ln.rstrip("\n").replace("\\n", "\n") for ln in open(a.prompts, encoding="utf-8") if ln.strip()]
    dev = a.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(os.path.expanduser(a.hf))
    hf = AutoModelForCausalLM.from_pretrained(os.path.expanduser(a.hf), torch_dtype=torch.bfloat16, attn_implementation="eager").to(dev).eval()
    mmodel, mtok = mlx_lm.load(os.path.expanduser(a.mlx))
    sampler = make_sampler(0.0)

    rows_nom, rows_mlx, n_rows, results, all_ok = [], [], 0, [], True
    for text in prompts:
        ids = tok.encode(text, add_special_tokens=False)
        greedy_nom, _ = nomnom_probe(os.path.expanduser(a.nnq), ids, a.gen)
        greedy_mlx = []
        for r in stream_generate(mmodel, mtok, mx.array(ids), max_tokens=a.gen, sampler=sampler):
            greedy_mlx.append(int(r.token))
        agree = sum(x == y for x, y in zip(greedy_nom, greedy_mlx))
        full = ids + [int(t) for t in greedy_nom]
        _, nom_logits = nomnom_probe(os.path.expanduser(a.nnq), full, 1)
        with torch.no_grad():
            hf_logits = hf(torch.tensor([full], device=dev)).logits[0].float().cpu().numpy()
        mlx_logits = np.array(mmodel(mx.array(full)[None])[0].astype(mx.float32))
        V = min(nom_logits.shape[1], hf_logits.shape[1], mlx_logits.shape[1])
        k_nom = kl(hf_logits[:, :V], nom_logits[:, :V]); k_mlx = kl(hf_logits[:, :V], mlx_logits[:, :V])
        take = max(0, min(len(full), a.positions - n_rows))
        rows_nom.extend(k_nom[:take].tolist()); rows_mlx.extend(k_mlx[:take].tolist()); n_rows += take
        ok = agree >= a.min_agree
        all_ok &= ok
        first_diff = next((i for i, (x, y) in enumerate(zip(greedy_nom, greedy_mlx)) if x != y), None)
        results.append(dict(prompt=text, agree=agree, gen=a.gen, kl_nomnom=float(k_nom.mean()), kl_mlx=float(k_mlx.mean()),
                            first_diff=first_diff, nomnom_text=tok.decode(greedy_nom), mlx_text=tok.decode(greedy_mlx)))
        if not a.json:
            print("%s agree %2d/%d  KL(HF||nomnom) %.5f  KL(HF||mlx) %.5f  %s" % ("ok  " if ok else "FAIL", agree, a.gen, k_nom.mean(), k_mlx.mean(), json.dumps(text)[:60]))
            if first_diff is not None:
                print("      first divergence at %d: nomnom %r | mlx %r" % (first_diff, tok.decode(greedy_nom[first_diff:first_diff + 4]), tok.decode(greedy_mlx[first_diff:first_diff + 4])))
    kn, km = float(np.mean(rows_nom)), float(np.mean(rows_mlx))
    kl_ok = kn <= a.kl_ratio * km
    all_ok &= kl_ok
    summary = dict(positions=n_rows, kl_nomnom=kn, kl_mlx=km, kl_ratio=kn / km if km else None, pass_=bool(all_ok), prompts=results)
    if a.json:
        print(json.dumps(summary, indent=1))
    else:
        print("KL over %d positions: nomnom %.5f  mlx %.5f  ratio %.3f (limit %.2f) -> %s" % (n_rows, kn, km, kn / km if km else float("nan"), a.kl_ratio, "ok" if kl_ok else "FAIL"))
        print("parity: %s" % ("PASS" if all_ok else "FAIL"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
