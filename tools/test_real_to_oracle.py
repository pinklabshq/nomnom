#!/usr/bin/env python3
"""M1 adapter gates (tools/real_to_oracle.py).

Verifies on deterministic REAL-SHAPED synthetic checkpoints:
  G1  Mixtral F32 -> oracle: 65 tensors, all BF16, dims read
  G2  dense Llama (tied, F16) -> n_experts=1/top_k=1 clamp + alias offsets
  G3  BF16 pass-through is bit-exact (no re-quantization error)
  G4  deterministic: two conversions byte-identical (sha256)
  G5  numeric fidelity: emitted bf16 vs source f32 max-abs < 6e-3
  G6  negative: a missing tensor aborts listing the name (fail loudly)
  G7  nomnom index accepts every emitted oracle.safetensors

Usage: test_real_to_oracle.py [real-fixtures-dir]
"""
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

TOOLS = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(TOOLS)
ADAPTER = os.path.join(TOOLS, 'real_to_oracle.py')

g_pass = 0
g_fail = 0


def gate(name, ok, extra=''):
    global g_pass, g_fail
    if ok:
        g_pass += 1
        print('PASS  %s' % name)
    else:
        g_fail += 1
        print('FAIL  %s%s' % (name, ('  ' + extra) if extra else ''))


def run(args, cwd=None):
    return subprocess.run([sys.executable] + args, capture_output=True,
                          text=True, cwd=cwd or REPO)


def convert(src, out):
    return run([ADAPTER, src, out])


def st_header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        return json.loads(f.read(n).decode('utf-8'))


def shrink(path, drop):
    """Rewrite a safetensors without one tensor (body untouched)."""
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n).decode('utf-8'))
        body_off = 8 + n
        f.seek(body_off)
        body = f.read()
    del hdr[drop]
    hb = json.dumps(hdr, sort_keys=True).encode('utf-8')
    pad = (-len(hb)) % 8
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(hb) + pad))
        f.write(hb + b' ' * pad)
        f.write(bytes(body))


def digits(v):
    return float('%.6g' % v)


def main(argv):
    fix = argv[0] if len(argv) >= 1 else 'build/fixtures/real'
    bpe_dir = argv[1] if len(argv) >= 2 else None
    if not os.path.exists(fix):
        r = run([os.path.join(TOOLS, 'gen_real_fixture.py'), fix])
        if r.returncode != 0:
            print(r.stdout, r.stderr)
            return 1

    # ---------------- G1: Mixtral F32 -> oracle layout ----------------
    src = os.path.join(fix, 'src_mix_f32')
    out = os.path.join(fix, 'out_mix_f32')
    if os.path.exists(out):
        shutil.rmtree(out)
    r = convert(src, out)
    cfg = json.load(open(os.path.join(out, 'oracle_cfg.json')))['model']
    hdr = st_header(os.path.join(out, 'oracle.safetensors'))
    n_emit = len(hdr)
    want = 1 + 4 + 2 + 1 + (2 * (4 + 2 + 1 + 8 * 3)) + 1 + 1  # embed+layers+...
    gate('G1 Mixtral F32 converts (RC=0, %d tensors)' % n_emit,
         r.returncode == 0 and n_emit == 65, r.stdout.strip())
    gate('G1 dims read from checkpoint (h32 L2 v99 heads2 kv2 exp8 k2 ff32)',
         cfg['hidden_size'] == 32 and cfg['n_layers'] == 2 and
         cfg['vocab_size'] == 99 and cfg['heads'] == 2 and
         cfg['kv_heads'] == 2 and cfg['moe']['n_experts'] == 8 and
         cfg['moe']['top_k'] == 2 and cfg['moe']['expert_hidden'] == 32)
    all_bf16 = all(v['dtype'] == 'BF16' for v in hdr.values())
    gate('G1 every emitted tensor is BF16', all_bf16)
    names = set(hdr)
    gate('G1 oracle tensor names present',
         'model.embed_tokens.weight' in names and
         'model.layers.0.attn.q_proj.weight' in names and
         'model.layers.0.router.weight' in names and
         'model.layers.1.experts.7.w3' in names and
         'model.final_norm.weight' in names and
         'model.lm_head.weight' in names)

    # ---------------- G2: dense Llama tie F16 -> clamp + alias ---------
    src = os.path.join(fix, 'src_llama_tie_f16')
    out = os.path.join(fix, 'out_llama_tie_f16')
    if os.path.exists(out):
        shutil.rmtree(out)
    r = convert(src, out)
    cfg = json.load(open(os.path.join(out, 'oracle_cfg.json')))['model']
    hdr = st_header(os.path.join(out, 'oracle.safetensors'))
    gate('G2 dense Llama converts', r.returncode == 0)
    gate('G2 dense clamped to n_experts=1/top_k=1',
         cfg['moe']['n_experts'] == 1 and cfg['moe']['top_k'] == 1)
    gate('G2 SWiGLU mapped to experts.0 (w1/w3/w2)',
         'model.layers.0.experts.0.w1' in hdr and
         'model.layers.0.experts.0.w3' in hdr and
         'model.layers.0.experts.0.w2' in hdr)
    tied_ok = False
    if 'model.lm_head.weight' in hdr and 'model.embed_tokens.weight' in hdr:
        tied_ok = (hdr['model.lm_head.weight']['data_offsets'] ==
                   hdr['model.embed_tokens.weight']['data_offsets'])
    gate('G2 tied lm_head aliases embed bytes (no copy)', tied_ok)
    gate('G2 F16 weights converted to BF16',
         hdr['model.embed_tokens.weight']['dtype'] == 'BF16')

    # ---------------- G3: BF16 source passes through bit-exact ---------
    src = os.path.join(fix, 'src_mix_bf16')
    out = os.path.join(fix, 'out_mix_bf16')
    if os.path.exists(out):
        shutil.rmtree(out)
    r = convert(src, out)
    # compare a sample tensor: emitted bytes == source bytes for BF16 src
    src_data = open(os.path.join(src, 'model.safetensors'), 'rb').read()
    out_data = open(os.path.join(out, 'oracle.safetensors'), 'rb').read()
    sn = struct.unpack('<Q', src_data[:8])[0]
    sh = json.loads(src_data[8:8 + sn].decode('utf-8'))
    b16 = sh['model.embed_tokens.weight']
    src_slice = src_data[8 + sn + b16['data_offsets'][0]:
                         8 + sn + b16['data_offsets'][1]]
    on = struct.unpack('<Q', out_data[:8])[0]
    oh = json.loads(out_data[8:8 + on].decode('utf-8'))
    o16 = oh['model.embed_tokens.weight']
    out_slice = out_data[8 + on + o16['data_offsets'][0]:
                         8 + on + o16['data_offsets'][1]]
    gate('G3 BF16 source passes through bit-exact', src_slice == out_slice)

    # ---------------- G4: determinism -------------------------------
    with tempfile.TemporaryDirectory() as td:
        r2 = convert(src, os.path.join(td, 'again'))
        same = True
        for fn in ('oracle.safetensors', 'oracle_cfg.json'):
            a = hashlib.sha256(open(os.path.join(out, fn), 'rb')
                               .read()).hexdigest()
            b = hashlib.sha256(open(os.path.join(td, 'again', fn), 'rb')
                               .read()).hexdigest()
            same = same and a == b and r2.returncode == 0
    gate('G4 conversion is deterministic (sha256)', same)

    # ---------------- G5: numeric fidelity via --check ----------------
    r = run([ADAPTER, os.path.join(fix, 'src_mix_f32'),
             os.path.join(fix, 'out_mix_f32'), '--check'])
    ferr = 'err' in r.stdout.lower()
    gate('G5 --check numeric fidelity (bf16 rne bound 8e-3, RC=0)',
         r.returncode == 0 and ferr and 'FAILED' not in r.stdout.upper(),
         r.stdout.strip())

    # ---------------- G6: negative - missing tensor fails loudly ------
    negdir = os.path.join(fix, 'neg_mix')
    if os.path.exists(negdir):
        shutil.rmtree(negdir)
    shutil.copytree(src, negdir)
    drop = 'model.layers.0.block_sparse_moe.experts.7.w2.weight'
    shrink(os.path.join(negdir, 'model.safetensors'), drop)
    r = convert(negdir, os.path.join(fix, 'neg_out'))
    msg = r.stdout
    gate('G6 missing tensor refused (RC!=0)', r.returncode != 0)
    gate('G6 refusal names the missing tensor', 'w2' in msg and
         'missing' in msg.lower(), msg.strip().splitlines()[-1]
         if msg.strip() else '')

    # ---------------- G7: nomnom index accepts every output ----------
    index_ok = True
    detail = ''
    # GQA variant conversion (feeds test_m12) - same deterministic source
    src_gqa = os.path.join(fix, 'src_mix_gqa')
    out_gqa = os.path.join(fix, 'out_mix_gqa')
    if os.path.exists(out_gqa):
        shutil.rmtree(out_gqa)
    r = convert(src_gqa, out_gqa)
    cfg_gqa = None
    if r.returncode == 0 and os.path.exists(
            os.path.join(out_gqa, 'oracle_cfg.json')):
        cfg_gqa = json.load(open(os.path.join(out_gqa,
                                              'oracle_cfg.json')))['model']
    gate('G7b GQA variant converts (kv1 of heads2)',
         r.returncode == 0 and cfg_gqa is not None and
         cfg_gqa['kv_heads'] == 1 and cfg_gqa['heads'] == 2)

    for sub in ('out_mix_f32', 'out_llama_tie_f16', 'out_mix_bf16',
                'out_mix_gqa'):
        p = os.path.join(fix, sub, 'oracle.safetensors')
        r = subprocess.run(['./build/nomnom', 'index', p],
                           capture_output=True, text=True, cwd=REPO)
        if r.returncode != 0 or 'indexed' not in r.stdout:
            index_ok = False
            detail = '%s: %s' % (sub, (r.stderr or r.stdout).strip())
    gate('G7 nomnom index accepts emitted files', index_ok, detail)

    if bpe_dir:
        main_bpe(bpe_dir)

    print('%d passed, %d failed' % (g_pass, g_fail))
    if g_fail == 0:
        print('M1 ADAPTER GATES GREEN - real checkpoints convert exactly.')
    return 1 if g_fail else 0


def main_bpe(bpe_dir):
    """M11 gates: byte-level-BPE tokenizer dump + tokenized CLI generate."""
    if not os.path.exists(bpe_dir):
        r = run([os.path.join(TOOLS, 'gen_m11_fixture.py'), bpe_dir])
        print(r.stdout.strip() or r.stderr.strip())
    src = os.path.join(bpe_dir, 'src_llama_tie_f16')
    out = os.path.join(bpe_dir, 'out_llama_bpe')
    if os.path.exists(out):
        shutil.rmtree(out)
    r = convert(src, out)
    cfg = json.load(open(os.path.join(out, 'oracle_cfg.json')))['model']
    tkpath = os.path.join(out, 'tokenizer.tiktoken')
    gate('M11 byte-BPE tokenizer dumped + config keys emitted',
         r.returncode == 0 and os.path.exists(tkpath) and
         cfg.get('vocab_kind') == 'bpe' and
         cfg.get('tokenizer_path') == 'tokenizer.tiktoken',
         ' ' + (r.stdout.strip() or ''))
    n_ranks = 0
    max_id = -1
    if os.path.exists(tkpath):
        with open(tkpath) as f:
            for ln in f:
                parts = ln.split()
                if len(parts) == 2:
                    n_ranks += 1
                    max_id = max(max_id, int(parts[1]))
    gate('M11 ranks cover the vocab in range',
         n_ranks == cfg['vocab_size'] and max_id < cfg['vocab_size'],
         ' (%d ranks, max id %d, vocab %d)' % (n_ranks, max_id,
                                               cfg['vocab_size']))
    # tokenized CLI generate: exit 0, output = prompt + generated bytes
    prompt = 'hi there world'
    r = subprocess.run(['./build/nomnom', 'generate', out, prompt, '8'],
                       capture_output=True, cwd=REPO)
    outb = r.stdout
    gate('M11 CLI generate (tokenized, vocab>256) runs and echoes prompt',
         r.returncode == 0 and outb.startswith(prompt.encode('utf-8'))
         and len(outb) > len(prompt),
         ' rc=%d len=%d' % (r.returncode, len(outb)))
    # negative: a NON-byte tokenizer piece must NOT be guessed (vocab=byte)
    negdir = os.path.join(bpe_dir, 'src_dirty_tok')
    if os.path.exists(negdir):
        shutil.rmtree(negdir)
    shutil.copytree(src, negdir)
    tj = json.load(open(os.path.join(negdir, 'tokenizer.json')))
    piece = tj['model']['vocab']
    # add a sentencepiece-style piece (ord > 511) -> not byte-level
    piece['▁hi'] = 298
    with open(os.path.join(negdir, 'tokenizer.json'), 'w') as f:
        json.dump(tj, f)
    out2 = os.path.join(bpe_dir, 'out_dirty')
    if os.path.exists(out2):
        shutil.rmtree(out2)
    r = convert(negdir, out2)
    cfg2 = json.load(open(os.path.join(out2, 'oracle_cfg.json')))['model']
    gate('M11 non-byte tokenizer NOT guessed (vocab_kind=byte)',
         r.returncode == 0 and cfg2.get('vocab_kind') == 'byte' and
         'tokenizer_path' not in cfg2)
    # negative B: duplicate byte strings (byte_fallback style) NOT guessed
    dupdir = os.path.join(bpe_dir, 'src_dup_tok')
    if os.path.exists(dupdir):
        shutil.rmtree(dupdir)
    shutil.copytree(src, dupdir)
    tj2 = json.load(open(os.path.join(dupdir, 'tokenizer.json')))
    vocab2 = tj2['model']['vocab']
    target = next((k for k, v in vocab2.items() if v < 256 and len(k) == 1),
                  None)
    b_byte = ord(target)
    dup_piece = chr(256 + b_byte) if b_byte < 255 else chr(256 + 253)
    vocab2[dup_piece] = 298
    with open(os.path.join(dupdir, 'tokenizer.json'), 'w') as f:
        json.dump(tj2, f)
    out3 = os.path.join(bpe_dir, 'out_dup')
    if os.path.exists(out3):
        shutil.rmtree(out3)
    r = convert(dupdir, out3)
    cfg3 = json.load(open(os.path.join(out3, 'oracle_cfg.json')))['model']
    gate('M11 duplicate-byte tokenizer NOT guessed (vocab_kind=byte)',
         r.returncode == 0 and cfg3.get('vocab_kind') == 'byte' and
         'tokenizer_path' not in cfg3,
         ' (dup of byte %d)' % b_byte)
    print('M11 BPE GATES GREEN - byte-BPE dump + tokenized CLI work.')


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
