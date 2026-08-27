#!/usr/bin/env python3
"""M11 fixture: deterministic byte-level-BPE tokenizer (gpt2-style) attached
to the dense-llama source so the adapter's tokenizer dump path runs.

Writes <outdir>/tokenizer.json (byte pieces: single bytes 0..255 = ids
0..255, plus 42 merged pieces ids 256..297) then copies it into the
src_llama_tie_f16 source dir produced by gen_real_fixture (vocab 298).
Stdlib-only; deterministic (piece bytes are exact, no randomness).

Usage: gen_m11_fixture.py <real-fixtures-dir>
"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_real_fixture as grf

MERGED = 42


def piece_str(bs):
    """Deterministic inverse of the adapter's piece_to_bytes (chr(byte))."""
    return ''.join(chr(b) for b in bs)


def build_vocab():
    vocab = {}
    for b in range(256):
        vocab[piece_str(bytes([b]))] = b
    # 42 merged byte pieces, ids 256..297 - NO single-byte collisions
    # (a piece that is exactly one byte would collide with the byte vocab)
    pieces = [b'he', b'll', b'hello', b' wo', b'world', b'!!!', b'\n\n',
              b' th', b'the', b'e ', b'ing', b'ly', b"n't", b'ed', b'and',
              b'or', b'of', b'to', b'in', b'it', b'is', b'\r\n', b'\n ',
              b'xy', b'qu', b'ck', b'io', b'ou', b'ea', b'ai', b'oo',
              b'ee', b'tt', b'ss', b'nn', b'mm', b'lll', b'zz', b' A',
              b' B', b' C', b'123']
    assert len(pieces) == MERGED
    for i, p in enumerate(pieces):
        vocab[piece_str(p)] = 256 + i
    return vocab, pieces


def main(outdir):
    grf.main(outdir, 300)              # llama sources at vocab 298 (>= ids 297)
    vocab, pieces = build_vocab()
    tj = {
        'version': '1.0',
        'model': {'type': 'BPE', 'vocab': vocab, 'merges': []},
        'added_tokens': [],
    }
    top = os.path.join(outdir, 'tokenizer.json')
    with open(top, 'w') as f:
        json.dump(tj, f)
    shutil.copy(top, os.path.join(outdir, 'src_llama_tie_f16',
                                  'tokenizer.json'))
    print('m11: byte-BPE tokenizer vocab=%d written (ids 0..%d)'
          % (len(vocab), max(vocab.values())))
    return 0


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
