#!/usr/bin/env python3
"""Tokenizer fixtures for the M1 gates - parity THROUGH FILES.

  --synthetic <dir>   deterministic stdlib-only ranks + cases + expected ids.
                      The reference encoder is validated by HAND-COMPUTED
                      cases before use (order-sensitive cascade).
  --real <dir>        dumps REAL tiktoken encodings (default cl100k_base):
                      mergeable ranks -> ranks.tiktoken, added tokens ->
                      added.txt, expected ids for the shared case list with
                      allowed_special="all". Requires tiktoken; skipped
                      gracefully when unavailable.

Files consumed by tests/test_tok.c (never argv - argv re-encodes text):
  ranks.tiktoken   lines: base64(token-bytes) SP/TAB rank
  added.txt        optional lines: base64(bytes) TAB id  (ids AFTER all ranks)
  added.nonsequential  marker: special ids are NOT contiguous-after-ranks
  cases.hex.txt    one case per line: <hexlen>:<hexbytes>
  expected.ids.txt space-separated ids per line, matching cases order
"""
import base64
import os
import sys

# ---------------------------------------------------------------- cases ---
CASES = [
    "",                                   # empty
    "a",
    "hello world",
    "Hello, World!",
    "  leading and trailing   ",
    "tabs\tand\tnewlines\nmixed\r\n",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",    # repeat compression
    "abababababababababababababababab",
    "the quick brown fox jumps over the lazy dog",
    "0123456789" * 5,
    "!!!???...,,,;;;:::",
    "ASCII only text with punctuation #1!",
    "CJK: 中文测试字符串，包含标点。",
    "日本語のテキストです。カタカナも含む。",
    "한국어 텍스트 테스트입니다.",
    "Mixed 中英 mixed 文字 text 混合。",
    "Emoji: 😀 🚀 🎉 ☃️ ❤️",
    "Family ZWJ: 👨‍👩‍👧‍👦 and 👩‍💻🧑‍🚀",
    "Skin tones: 👍🏽 🤝🏿 ✋🏼",
    "Flags: 🇮🇳 🇺🇸 🇯🇵 combined pairs",
    "Combining: e\u0301 a\u0308 o\u030c",          # e + U+0301 etc
    "Devanagari: नमस्ते दुनिया",
    "Thai: สวัสดีครับ",
    "Arabic RTL: مرحبا بالعالم",
    "Hebrew: שלום עולם",
    "Greek: Γειά σου Κόσμε",
    "Cyrillic: Привет мир",
    "Math: ∀ε>0 ∃δ>0 |x−x₀|<δ ⇒ |f(x)−L|<ε",
    "Currency: $100.50 €75 £40 ¥10000 ₹500",
    "Box drawing: ┌─┬─┐ │ │ ├─┼─┤",
    "Zero width: a​b​c and ZWNJ: ن‌ج",
    "surrogate-safe high planes: 𝕳𝖊𝖑𝖑𝖔 𝔅𝔬𝔯𝔫",
    "𠮷野屋 (rare CJK ext-B)",
    "🂡🂱🃁 playing cards",
    "double emoji 👍👍👍👍👍👍👍👍",
    "interleaved 中a文b混c排d",
    "trailing emoji no newline 🚀",
    "multiple   internal    spaces   kept",
    "line1\nline2\nline3\nline4",
    "def f(x):\n    return x * 2  # comment",
    '{"json": [1, 2, 3], "key": "value"}',
]

SPECIALS_SYNTH = [b"<|syn0|>", b"<|syn1|>"]     # ids auto-appended after ranks

SYN_EXTRA_CASES = [
    "before<|syn0|>after",
    "<|syn1|><|syn0|>double",
    "text <|syn1|> more text 中文",
]


def write_case_set(outdir, encode_fn):
    """encode_fn(bytes)->list[int]; writes cases + expected through files."""
    cpath = os.path.join(outdir, "cases.hex.txt")
    epath = os.path.join(outdir, "expected.ids.txt")
    n = 0
    with open(cpath, "w") as cf, open(epath, "w") as ef:
        for text in CASES:
            data = text.encode("utf-8")
            ids = encode_fn(data)
            cf.write(f"{len(data):x}:{data.hex()}\n")
            ef.write(" ".join(str(i) for i in ids) + "\n")
            n += 1
    return n


def write_piece_set(outdir, pat_str):
    """Writes pieces.hex.txt: per case, the pre-tokenization piece lengths
    implied by the encoding's own regex (via the regex module tiktoken
    already depends on). Line format: <lens csv>|<whole-case hex>.

    This lets the C gate validate the BPE MERGE CORE bit-exactly against
    real tiktoken while scoping OUT the per-model regex pre-tokenizer
    (documented limitation - see README)."""
    import regex as _re
    cpath = os.path.join(outdir, "cases.hex.txt")
    ppath = os.path.join(outdir, "pieces.hex.txt")
    rx = _re.compile(pat_str)
    lines = []
    with open(cpath) as cf:
        for line in cf:
            line = line.rstrip("\n")
            hexpart = line.split(":", 1)[1]
            data = bytes.fromhex(hexpart)
            text = data.decode("utf-8")
            pieces = [m.group(0).encode("utf-8") for m in rx.finditer(text)]
            # sanity: pieces must reconstruct the case exactly
            assert b"".join(pieces) == data, "piece split lost bytes"
            lens = ",".join(str(len(p)) for p in pieces) if pieces else "0"
            lines.append(f"{lens}|{hexpart}")
    with open(ppath, "w") as pf:
        pf.write("\n".join(lines) + "\n")
    return len(lines)


def dump_ranks(path, ranks):
    with open(path, "w") as f:
        for tok, r in sorted(ranks.items(), key=lambda kv: kv[1]):
            f.write(f"{base64.b64encode(tok).decode()} {r}\n")


# ------------------------------------------------------- reference impl ---
def ref_encode(ranks, data):
    """Reference BPE: repeatedly merge the adjacent pair whose concatenation
    has the LOWEST rank; ties break leftmost; stop when none is ranked.
    This is tiktoken's documented rule."""
    parts = [bytes([b]) for b in data]
    if not parts:
        return []
    while len(parts) > 1:
        best_rank, best_i = None, -1
        for i in range(len(parts) - 1):
            r = ranks.get(parts[i] + parts[i + 1])
            if r is not None and (best_rank is None or r < best_rank):
                best_rank, best_i = r, i
        if best_i < 0:
            break
        parts[best_i:best_i + 2] = [parts[best_i] + parts[best_i + 1]]
    return [ranks[p] for p in parts]


HAND_VOCAB = {bytes([b]): b for b in range(256)}
# merges chosen so a rank-order cascade forces correct ORDERING:
#   he=256 llo=257 hello=258 lo=259. Encoding "hello" must go
#   h e l l o -> he l l o -> he l lo -> he llo -> hello  == [258].
HAND_VOCAB.update({b"he": 256, b"llo": 257, b"hello": 258, b"lo": 259})

ORDER_VOCAB = {bytes([b]): b for b in range(256)}
ORDER_VOCAB.update({b"aa": 305, b"ab": 304})

NOLEAP_VOCAB = {bytes([b]): b for b in range(256)}
NOLEAP_VOCAB.update({b"abcd": 10, b"bc": 12})


def hand_checks():
    """Expectations derived BY HAND on paper. Each one kills a specific
    plausible wrong implementation."""
    checks = [
        # full rank-order cascade ends at the whole word
        (HAND_VOCAB, b"hello", [258]),
        (HAND_VOCAB, b"xhello", [120, 258]),
        (HAND_VOCAB, b"xhellox", [120, 258, 120]),
        # greedy leftmost-pair bug would emit [305, 98]; the SPEC takes the
        # lower-ranked 'ab' even though 'aa' sits further left -> [97, 304]
        (ORDER_VOCAB, b"aab", [97, 304]),
        # naive longest-token-first bug would emit [10] ('abcd'); BPE must
        # never skip across unmergeable boundaries -> [97, 12, 100]
        (NOLEAP_VOCAB, b"abcd", [97, 12, 100]),
    ]
    for ranks, data, expected in checks:
        got = ref_encode(ranks, data)
        if got != expected:
            raise SystemExit(
                f"reference failed hand check on {data!r}: got {got}, want {expected}")
    print("reference passed hand checks")


# ------------------------------------------------------------ synthetic ---
def build_synthetic_ranks():
    """256 single-byte ranks + merges mined deterministically from CASES."""
    ranks = {}
    for b in range(256):
        ranks[bytes([b])] = len(ranks)
    corpus = [text.encode("utf-8") for text in CASES]

    class LCG:
        def __init__(self, seed=0x4E4F4D4E):
            self.s = seed

        def next(self):
            self.s = (self.s * 6364136223846793005 + 1442695040888963407) % (1 << 64)
            return (self.s >> 33) & 0xFFFFFFFF

    rng = LCG()
    pair_counts = {}
    for data in corpus:
        for i in range(len(data) - 1):
            p = data[i:i + 2]
            pair_counts[p] = pair_counts.get(p, 0) + 1
    cands = sorted(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    chosen = []
    idx = 0
    while len(chosen) < 512 and idx < len(cands) * 20:
        k = rng.next() % max(1, len(cands))
        pair, _cnt = cands[k]
        if pair in ranks:
            idx += 1
            continue
        if chosen and rng.next() % 4 == 0:
            base_tok = chosen[rng.next() % len(chosen)]
            ext = base_tok + pair[-1:]
            if ext not in ranks and 1 < len(ext) <= 12:
                chosen.append(ext)
                ranks[ext] = len(ranks)
                idx += 1
                continue
        chosen.append(pair)
        ranks[pair] = len(ranks)
        idx += 1
    return ranks


def synth_encode_with_specials(ranks, specials, data):
    """Specials split FIRST (greedy longest at each position); spans between
    go through plain BPE - mirrors the C engine's pipeline."""
    ids = []
    pos = 0
    while pos < len(data):
        hit = None
        for s in specials:
            if data.startswith(s, pos) and (hit is None or len(s) > len(hit)):
                hit = s
        if hit is not None:
            ids.append(len(ranks) + specials.index(hit))
            pos += len(hit)
            continue
        nxt = len(data)
        for scan in range(pos + 1, len(data)):
            if any(data.startswith(s, scan) for s in specials):
                nxt = scan
                break
        ids.extend(ref_encode(ranks, data[pos:nxt]))
        pos = nxt
    return ids


def main_synthetic(outdir):
    os.makedirs(outdir, exist_ok=True)
    hand_checks()
    ranks = build_synthetic_ranks()
    dump_ranks(os.path.join(outdir, "ranks.tiktoken"), ranks)
    with open(os.path.join(outdir, "added.txt"), "w") as f:
        for k, tok in enumerate(SPECIALS_SYNTH):
            f.write(f"{base64.b64encode(tok).decode()}\t{len(ranks) + k}\n")

    all_cases = CASES + SYN_EXTRA_CASES
    with open(os.path.join(outdir, "cases.hex.txt"), "w") as cf, \
         open(os.path.join(outdir, "expected.ids.txt"), "w") as ef:
        for text in all_cases:
            data = text.encode("utf-8")
            ids = synth_encode_with_specials(ranks, SPECIALS_SYNTH, data)
            cf.write(f"{len(data):x}:{data.hex()}\n")
            ef.write(" ".join(str(i) for i in ids) + "\n")
    print(f"synthetic fixtures: {len(ranks)} ranks, {len(SPECIALS_SYNTH)} "
          f"specials, {len(all_cases)} cases")
    return 0


# ------------------------------------------------------------------ real --
def main_real(outdir, encodings=("cl100k_base",)):
    try:
        import tiktoken
    except ImportError:
        print("tiktoken unavailable - skipping real-parity fixtures")
        return 1
    ok_any = False
    for enc_name in encodings:
        enc = tiktoken.get_encoding(enc_name)
        d = os.path.join(outdir, enc_name)
        os.makedirs(d, exist_ok=True)
        ranks = enc._mergeable_ranks
        dump_ranks(os.path.join(d, "ranks.tiktoken"), ranks)
        sp_items = sorted(enc._special_tokens.items(), key=lambda kv: kv[1])
        base = len(ranks)
        consistent = all(sid == base + k for k, (_t, sid) in enumerate(sp_items))
        with open(os.path.join(d, "added.txt"), "w") as f:
            for k, (tok, sid) in enumerate(sp_items):
                use_id = base + k if consistent else sid
                f.write(f"{base64.b64encode(tok.encode()).decode()}\t{use_id}\n")
        if not consistent:
            with open(os.path.join(d, "added.nonsequential"), "w") as f:
                f.write("special ids are NOT contiguous-after-ranks\n")

        def encode_fn(data, _enc=enc):
            return _enc.encode(data.decode("utf-8"), allowed_special="all")

        n = write_case_set(d, encode_fn)
        try:
            pat = enc._pat_str if callable(getattr(enc, "_pat_str", None)) else enc._pat_str
            np_ = write_piece_set(d, pat)
            print(f"  piece map written for {np_} cases "
                  "(pre-tokenization scoped to fixtures)")
        except ImportError:
            print("  regex module unavailable - no piece map")
        print(f"real tiktoken {enc_name}: {len(ranks)} ranks, "
              f"{len(sp_items)} specials (sequential={consistent}), {n} cases")
        ok_any = True
    return 0 if ok_any else 1


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--synthetic":
        sys.exit(main_synthetic(sys.argv[2]))
    elif len(sys.argv) >= 3 and sys.argv[1] == "--real":
        sys.exit(main_real(sys.argv[2]))
    else:
        print(__doc__)
        sys.exit(2)
