"""Writes the small Hugging Face tokenizer directory under tests/fixtures/tok.

The file only needs the three inputs nn_tok_build reads. Its 256 byte tokens
satisfy nn_tok_open's rule that every single byte is a regular token, and the
extra tokens and plain special tokens give the builder something to match and
sort. Deterministic; the output is committed.

Usage: python3 tests/ref/gen_tok_fixture.py OUT_DIR
"""

import base64
import json
import os
import sys

EXTRAS = ["hello", " world", "hello world"]
SPECIALS = ["<|end_message|>", "<|content_text|>", "<|message_model|>"]


def main():
    out = sys.argv[1]
    tokens = [bytes([b]) for b in range(256)] + [s.encode() for s in EXTRAS + SPECIALS]
    os.makedirs(os.path.join(out, "tiktoken"), exist_ok=True)
    with open(os.path.join(out, "tiktoken", "tokenizer.model"), "w") as f:
        for rank, tok in enumerate(tokens):
            f.write(f"{base64.b64encode(tok).decode()} {rank}\n")
    first_special = 256 + len(EXTRAS)
    added = {
        str(first_special + i): {"content": tok, "special": True, "lstrip": False, "rstrip": False,
                                 "single_word": False, "normalized": False}
        for i, tok in enumerate(SPECIALS)
    }
    with open(os.path.join(out, "tokenizer_config.json"), "w") as f:
        json.dump({"added_tokens_decoder": added, "eos_token": SPECIALS[0],
                   "model_max_length": 1048576}, f, indent=2)
        f.write("\n")
    with open(os.path.join(out, "generation_config.json"), "w") as f:
        json.dump({"eos_token_id": [first_special]}, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
