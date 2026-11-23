#!/usr/bin/env python3
"""Tokenizer parity corpus for tests/unit/t_tok_model.c.

usage: gen_tok_ref.py <model_dir> <out_dir>

Writes <out_dir>/corpus.bin from HF tokenizers on <model_dir>/tokenizer.json and
prints its path. The file is rebuilt only when this script, the tokenizer.json
or the tokenizers version changes. Records, integers u32 little-endian:
  "NNTC" count, then per string: text_len text, n_ids ids, n_pieces piece_lens
where piece_lens are the byte lengths of the pre-tokenizer pieces of the whole
text (special tokens not split out).

The strings are deterministic: hand-written edge cases, random mixes of
fragments from many scripts, random code points, a few long strings, and a
sweep that puts every code point of planes 0-3 and 14 (minus surrogates) and
every 97th elsewhere in contexts whose split depends on its character class."""
import hashlib
import os
import random
import struct
import sys

model_dir, out_dir = sys.argv[1], sys.argv[2]
tok_json = os.path.join(model_dir, "tokenizer.json")
out = os.path.join(out_dir, "corpus.bin")
stamp_path = os.path.join(out_dir, "corpus.stamp")
st = os.stat(tok_json)
import importlib.metadata as md  # noqa: E402

stamp = "%s %d %d %s\n" % (hashlib.sha256(open(__file__, "rb").read()).hexdigest(), st.st_size, int(st.st_mtime),
                           md.version("tokenizers"))
if os.path.exists(out) and os.path.exists(stamp_path) and open(stamp_path).read() == stamp:
    print(out)
    sys.exit(0)

from tokenizers import Tokenizer  # noqa: E402

tk = Tokenizer.from_file(tok_json)
specials = [t.content for t in tk.get_added_tokens_decoder().values()]

EDGE = [
    "", " ", "  ", "a", "Hello, world!", "Hello world", "hello  world", "hello   world", " leading", "trailing ",
    "trailing  ", "\n", "\n\n", "\r\n", "a\r\nb", "a\n\nb", "a \n b", "a  \n\n  b", "x\t\ty", "x \t y", "\t\n \t",
    "it's", "it'S", "IT'S", "they're", "THEY'RE", "we've", "I'm", "you'll", "YOU'LL", "he'd", "it'ſ", "x'ſt",
    "don't stop", "'s", "'S", " 's", "o'clock", "rock'n'roll", "abc'xyz", "Ma'am", "'''", "it’s",
    "12", "123", "1234", "1234567", "3.14159", "1,000,000", "-42", "+7", "0x1F", "1e10", "٣٤٥٦", "१२३४", "½¾", "²³",
    "Ⅻ", "1st 2nd 3rd", "v1.2.3", "2026-11-23", "10:30pm",
    "...", "!!!", "?!", "a/b/c", "path/to/file.txt", "://", "--\n", "==\n\n", "//\n", "*/\r\n", " //", " ->", "=>\n",
    "(x)", "[1, 2]", "{\"k\": \"v\"}", "<html>", "a@b.com", "#tag", "$$$", "%d", "^_^", "~/", "`code`", "\\n", "|||",
    "CamelCase", "camelCase", "HTTPServer", "XMLHttpRequest", "iPhone", "ABC", "ABCdef", "ǅungla", "ǈ", "ʰello", "Ⅳx",
    "naïve", "naïve", "é", "́", "́́a", "áb", "Ä̈", " ́", "⃝",
    "日本語", "日本語テキスト", "中文字符", "한국어", "ภาษาไทย", "हिन्दी", "العربية", "עברית", "Ελληνικά", "Русский",
    "ქართული", "Հայերեն", "தமிழ்", "ಕನ್ನಡ", "አማርኛ", "ᏣᎳᎩ", "𐌰𐌱𐌲", "𝔘𝔫𝔦𝔠𝔬𝔡𝔢", "ＡＢＣ", "ｱｲｳ",
    "😀", "👍🏽", "👨‍👩‍👧‍👦", "🇮🇳🇺🇸", "a😀b", " 😀", "😀😀😀", "❤️", "©®™", "∑∫√",
    " ", "a b", "　x", "x y", "x ", "\x0b\x0c", "a\x1cb", "a\x1fb", "​", "a​b",
    "᠎", "﻿x", "\x00", "a\x00b", "\x7f", "\u0085x",
    "<|end_message|>", "a<|end_message|>b", "<|message_user|><|content_text|>hi<|end_message|>",
    "<|<|end_message|>", "<|end_message|", "|>", "<|", "<|unused_200030|>", "<|endoftext|><|endoftext|>",
    " <|content_text|> ", "<|unknown|>", "<<|end_message|>>",
    "def f(x):\n    return x * 2\n", "for (int i = 0; i < n; i++) {\n\tsum += a[i];\n}\n",
    "SELECT * FROM t WHERE id = 42;", "#include <stdio.h>\nint main(void) { return 0; }",
    "    indented\n        more\n", "\n\n\n\nx", "x\n\n\n\n", "    ", "     x", "x     ", " \n", "\n ", " \r\n ",
]

WORDS = ("the quick brown fox jumps over the lazy dog while seventeen programmers debate tokenizer edge cases "
         "Mixture-of-Experts models route every token through eight experts and attention looks back across the "
         "context window of thirty-two thousand positions").split()
SCRIPTS = ["日本語の文章です", "我们今天去公园", "안녕하세요 여러분", "สวัสดีครับ", "नमस्ते दुनिया", "مرحبا بالعالم",
           "שלום עולם", "Γειά σου κόσμε", "Привет мир", "Здравствуйте", "გამარჯობა", "Բարեւ", "வணக்கம்", "ನಮಸ್ಕಾರ",
           "ሰላም", "Xin chào thế giới", "Zażółć gęślą jaźń", "Ærøskøbing", "Straße", "façade", "İstanbul", "ǅemal",
           "ﬁne ﬂow", "Ꭰ", "ꯃꯤꯇꯩ", "ᠮᠣᠩᠭᠣᠯ", "ⵜⴰⵎⴰⵣⵉⵖⵜ", "ᓀᐦᐃᔭᐍᐏᐣ", "𓀀𓀁", "𒀀𒀁"]
PUNCT = ["!", "?", ".", ",", ";", ":", "...", "--", "---", "/", "//", "\\", "(", ")", "[", "]", "{", "}", "<", ">",
         "\"", "'", "`", "~", "@", "#", "$", "%", "^", "&", "*", "_", "+", "=", "|", "«", "»", "“", "”", "—", "–", "…",
         "•", "€", "£", "¥", "°", "±", "×", "÷", "§", "¶"]
SPACES = [" ", " ", " ", "  ", "   ", "\t", "\n", "\n", "\r\n", "\n\n", " \n", "\n ", " \n ", " ", "　",
          " ", "\x0b", "\x0c", "\x1c", "​", " ", " "]
EMOJI = ["😀", "🎉", "👍", "👍🏻", "👩‍💻", "🏳️‍🌈", "🇯🇵", "❤️", "✨", "🔥", "1️⃣", "🤖"]
MARKS = ["̀", "́", "̈", "̧", "ً", "ि", "ั", "⃝", "️"]
CONTRACTIONS = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'T", "'RE", "'Ve", "'M", "'LL", "'D", "'x", "'"]


def number(r):
    k = r.choice([1, 2, 3, 4, 5, 7, 10])
    return "".join(r.choice("0123456789") for _ in range(k))


def fragment(r):
    kind = r.randrange(11)
    if kind == 0:
        w = r.choice(WORDS)
        return r.choice([w, w.capitalize(), w.upper()])
    if kind == 1:
        return r.choice(WORDS) + r.choice(CONTRACTIONS)
    if kind == 2:
        return number(r)
    if kind == 3:
        return "".join(r.choice(PUNCT) for _ in range(r.randint(1, 4)))
    if kind == 4:
        return r.choice(SPACES)
    if kind == 5:
        return r.choice(SCRIPTS)
    if kind == 6:
        return r.choice(EMOJI)
    if kind == 7:
        return r.choice(WORDS)[:3] + r.choice(MARKS)
    if kind == 8:
        return r.choice(specials) if r.random() < 0.7 else r.choice(["<|", "|>", "<|end", "message|>", "<|>"])
    if kind == 9:
        return chr(r.choice([r.randint(0x20, 0x7E), r.randint(0xA0, 0x2FF), r.randint(0x370, 0x3000),
                             r.randint(0x1F300, 0x1FAFF)]))
    return r.choice(["\n", "/", "\r\n", "/\n"]) + r.choice(SPACES)


def random_cp(r):
    while True:
        cp = r.randint(0, 0x10FFFF) if r.random() < 0.3 else r.randint(0, 0x2FFFF)
        if not 0xD800 <= cp <= 0xDFFF:
            return chr(cp)


r = random.Random(20261123)
texts = list(EDGE)
for _ in range(2500):
    texts.append("".join(fragment(r) for _ in range(r.randint(1, 14))))
for _ in range(500):
    texts.append("".join(random_cp(r) if r.random() < 0.6 else fragment(r) for _ in range(r.randint(1, 20))))
texts += [
    " ".join(r.choice(WORDS) for _ in range(3000)),
    "".join(r.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(5000)),
    "".join(r.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/") for _ in range(4000)),
    " " * 5000 + "x", "\n" * 3000, "-" * 3000 + "\n", "9" * 10000, "日本" * 2000, "😀" * 1000, "á" * 2000,
]
n_edge_random = len(texts)
cps = [cp for cp in range(0x110000)
       if not 0xD800 <= cp <= 0xDFFF and (cp < 0x40000 or 0xE0000 <= cp < 0xF0000 or cp % 97 == 0)]
for i in range(0, len(cps), 64):
    texts.append("".join("a%sA%s%sa %s1'%s\n" % ((chr(cp),) * 5) for cp in cps[i:i + 64]))

pt = tk.pre_tokenizer
encs = tk.encode_batch(texts, add_special_tokens=False)
os.makedirs(out_dir, exist_ok=True)
tmp = out + ".tmp"
with open(tmp, "wb") as f:
    f.write(b"NNTC" + struct.pack("<I", len(texts)))
    for text, enc in zip(texts, encs):
        b = text.encode("utf-8")
        pieces = [len(p) for p, _ in pt.pre_tokenize_str(text)]
        assert sum(pieces) == len(b)
        f.write(struct.pack("<I", len(b)) + b)
        f.write(struct.pack("<I%dI" % len(enc.ids), len(enc.ids), *enc.ids))
        f.write(struct.pack("<I%dI" % len(pieces), len(pieces), *pieces))
os.replace(tmp, out)
open(stamp_path, "w").write(stamp)
print("%d strings (%d edge/random/long, %d code point sweep)" % (len(texts), n_edge_random, len(texts) - n_edge_random),
      file=sys.stderr)
print(out)
