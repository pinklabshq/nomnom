#!/usr/bin/env python3
"""Render the chat fixtures for tests/unit/t_tok.c with transformers'
apply_chat_template and Inkling-2-Mini's chat_template.jinja.

usage: gen_chat_ref.py [model_dir]   (default ~/models/inkling-2-mini)

Writes tests/fixtures/chat/<name>.json (the input: messages and an optional
reasoning_effort) and <name>.txt (the rendered text). The outputs are committed
so the C test needs no Python."""
import json
import os
import sys

from transformers import AutoTokenizer

U = {"role": "user", "content": "Hello, world!"}
CASES = {
    "single_user": {"messages": [U]},
    "system_first": {"messages": [{"role": "system", "content": "You are terse."}, U]},
    "two_systems": {"messages": [{"role": "system", "content": "A"}, {"role": "system", "content": "B"}, U]},
    "system_only": {"messages": [{"role": "system", "content": "Only a system prompt."}]},
    "system_after_user": {"messages": [U, {"role": "system", "content": "late"}, {"role": "user", "content": "again"}]},
    "multi_turn": {"messages": [
        U,
        {"role": "assistant", "content": "Hi there.", "reasoning_content": "Greet back."},
        {"role": "user", "content": "Line one\nline two\n\n  indented"},
        {"role": "assistant", "content": "Done."},
    ]},
    "assistant_reasoning_only": {"messages": [
        U, {"role": "assistant", "content": "", "reasoning_content": "thinking"},
        {"role": "assistant", "content": None, "reasoning_content": "more"},
    ]},
    "assistant_empty": {"messages": [U, {"role": "assistant", "content": ""}, {"role": "assistant", "content": None}]},
    "names": {"messages": [
        U, {"role": "assistant", "name": "planner", "content": "ok"},
        {"role": "tool", "name": "get_weather", "content": "{\"temp\": 21}"},
        {"role": "tool", "content": "anonymous tool output"},
        {"role": "user", "name": "ignored", "content": "names on users are ignored"},
    ]},
    "user_empty_and_null": {"messages": [{"role": "user", "content": ""}, {"role": "user", "content": None}]},
    "unicode_and_specials": {"messages": [
        {"role": "user", "content": "日本語 😀 naïve <|end_message|> \t tab"}]},
    "effort_none": {"reasoning_effort": "none", "messages": [U]},
    "effort_minimal": {"reasoning_effort": "minimal", "messages": [U]},
    "effort_low": {"reasoning_effort": "low", "messages": [U]},
    "effort_medium_spaced": {"reasoning_effort": "  medium ", "messages": [U]},
    "effort_high": {"reasoning_effort": "high", "messages": [U]},
    "effort_xhigh": {"reasoning_effort": "xhigh", "messages": [U]},
    "effort_max": {"reasoning_effort": "max", "messages": [U]},
    "effort_zero_int": {"reasoning_effort": 0, "messages": [U]},
    "effort_half": {"reasoning_effort": 0.5, "messages": [U]},
    "effort_third": {"reasoning_effort": 1 / 3, "messages": [U]},
    "effort_099": {"reasoning_effort": 0.99, "messages": [U]},
    "effort_tiny": {"reasoning_effort": 1e-05, "messages": [U]},
    "effort_1e4": {"reasoning_effort": 0.0001, "messages": [U]},
}

model = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/models/inkling-2-mini")
tk = AutoTokenizer.from_pretrained(model)
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "chat")
os.makedirs(out_dir, exist_ok=True)
for name, case in CASES.items():
    kw = {"reasoning_effort": case["reasoning_effort"]} if "reasoning_effort" in case else {}
    text = tk.apply_chat_template(case["messages"], tokenize=False, add_generation_prompt=True, **kw)
    with open(os.path.join(out_dir, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(case, f, ensure_ascii=False, indent=1)
        f.write("\n")
    with open(os.path.join(out_dir, name + ".txt"), "wb") as f:
        f.write(text.encode("utf-8"))
print("wrote %d fixtures to %s" % (len(CASES), os.path.normpath(out_dir)))
