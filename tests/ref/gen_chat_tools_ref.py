#!/usr/bin/env python3
"""Render tool-calling chat fixtures for tests/unit/t_chat_tools.c with
transformers' apply_chat_template and Inkling-2-Mini's chat_template.jinja.

usage: gen_chat_tools_ref.py [model_dir]   (default ~/models/inkling-2-mini)

Writes tests/fixtures/chat_tools/<name>.json (a request body: messages with
tool_calls arguments as JSON strings, tools and an optional reasoning_effort)
and <name>.txt (the rendered text). The outputs are committed so the C test
needs no Python."""
import json
import os
import sys

from transformers import AutoTokenizer

U = {"role": "user", "content": "Hello, world!"}

READ_FILE = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a UTF-8 text file and return its contents.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to the repository root."},
            },
            "required": ["path"],
        },
    },
}

SEARCH = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search file contents for a literal string or pattern.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Text or pattern to find."},
                "path": {"type": "string", "description": "Optional directory or file to search."},
            },
            "required": ["query"],
        },
    },
}

NESTED = {
    "type": "function",
    "function": {
        "name": "configure",
        "description": "Apply <settings> & keep 'quotes' — caf\u00e9\nline two.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "na\u00efve <&> path"},
                "limits": {
                    "type": "object",
                    "properties": {
                        "timeout_ms": {"type": "integer", "minimum": 0, "maximum": 60000},
                        "steps": {"type": "array", "items": {"type": "string"}, "default": []},
                        "strict": {"type": "boolean", "default": False},
                    },
                    "required": ["timeout_ms"],
                },
            },
            "required": ["path", "limits"],
            "additionalProperties": False,
        },
    },
}

BARE = {"name": "ping", "description": "Ping the service.", "parameters": {"type": "object"}}

NUL_DESCRIPTION = {
    "type": "function",
    "function": {
        "name": "nul_tool",
        "description": "before\u0000after",
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "a\u0000b"}},
        },
    },
}


def assistant(content, calls, reasoning=None):
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    if calls is not None:
        message["tool_calls"] = calls
    return message


def call(index, name, arguments):
    return {
        "id": "call_%d" % index,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


CASES = {
    "tools_only": {
        "messages": [U],
        "tools": [READ_FILE],
    },
    "tools_multiple": {
        "messages": [{"role": "user", "content": "Find every occurrence of NVFP4 under src/."}],
        "tools": [SEARCH, READ_FILE, NESTED, BARE],
        "reasoning_effort": "none",
    },
    "tools_defaults": {
        "messages": [U],
        "tools": [{"type": "function", "function": {"name": "noop"}}, {"name": "bare"}],
    },
    "tool_result_by_id": {
        "messages": [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "Show me what's in src/main.c."},
            assistant("", [call(1, "read_file", {"path": "src/main.c"})]),
            {"role": "tool", "tool_call_id": "call_1", "content": "int main(void) { return 0; }"},
            {"role": "user", "content": "Thanks."},
        ],
        "tools": [READ_FILE, SEARCH],
    },
    "tool_result_by_name": {
        "messages": [
            U,
            assistant(None, [call(1, "search", {"query": "NVFP4", "path": "src"})], "Look under src."),
            {"role": "tool", "name": "search", "content": [{"type": "text", "text": "3 matches"}]},
        ],
        "tools": [SEARCH],
        "reasoning_effort": "low",
    },
    "two_calls": {
        "messages": [
            U,
            assistant(
                "Let me check both.",
                [call(1, "read_file", {"path": "README.md"}), call(2, "read_file", {"path": "Makefile"})],
            ),
            {"role": "tool", "tool_call_id": "call_1", "content": "# nomnom"},
            {"role": "tool", "tool_call_id": "call_2", "content": "all: build/nomnom"},
        ],
        "tools": [READ_FILE],
    },
    "content_and_call": {
        "messages": [
            U,
            assistant("Looking that up.", [call(1, "search", {"query": "prefill", "path": "docs"})]),
            {"role": "tool", "tool_call_id": "call_1", "content": "docs/architecture.md: prefill"},
        ],
        "tools": [SEARCH, READ_FILE],
    },
    "anonymous_tool": {
        "messages": [
            U,
            assistant(None, [call(1, "ping", {})]),
            {"role": "tool", "content": "pong"},
        ],
        "tools": [BARE],
    },
    "nested_arguments": {
        "messages": [
            U,
            assistant(
                "",
                [
                    call(
                        1,
                        "configure",
                        {
                            "path": "build/caf\u00e9.json",
                            "limits": {"timeout_ms": 30000, "steps": ["a", "b"], "strict": True},
                        },
                    )
                ],
            ),
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
        ],
        "tools": [NESTED],
    },
    "null_content": {
        "messages": [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": None},
            assistant(None, None),
            {"role": "tool", "name": "search", "content": None},
            {"role": "user", "content": ""},
        ],
        "tools": [SEARCH],
    },
    "falsey_arguments": {
        "messages": [
            U,
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "noop"}},
                    {"id": "call_2", "type": "function", "function": {"name": "noop", "arguments": None}},
                    {"id": "call_3", "type": "function", "function": {"name": "noop", "arguments": ""}},
                    {"id": "call_4", "type": "function", "function": {"name": "noop", "arguments": []}},
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
        ],
        "tools": [{"name": "noop"}],
    },
    "content_parts": {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "first part"},
                    {"type": "text", "text": "second part"},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "one"},
                    {"type": "text", "text": "two"},
                ],
                "tool_calls": [call(1, "search", {"query": "x"})],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [
                    {"type": "text", "text": "result a"},
                    {"type": "text"},
                    {"type": "text", "text": "result b"},
                ],
            },
        ],
        "tools": [SEARCH],
    },
    "nul_strings": {
        "messages": [U],
        "tools": [NUL_DESCRIPTION],
    },
}


def http_messages(messages):
    """The messages as an OpenAI request: tool call arguments are JSON strings,
    except the falsey ones the template reads as {}."""
    out = []
    for message in messages:
        copied = dict(message)
        if message.get("tool_calls"):
            calls = []
            for tool_call in message["tool_calls"]:
                function = dict(tool_call["function"])
                arguments = function.get("arguments")
                if arguments and not isinstance(arguments, str):
                    function["arguments"] = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
                calls.append({**tool_call, "function": function})
            copied["tool_calls"] = calls
        out.append(copied)
    return out


model = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/models/inkling-2-mini")
tk = AutoTokenizer.from_pretrained(model)
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "chat_tools")
os.makedirs(out_dir, exist_ok=True)
for name, case in CASES.items():
    kw = {"tools": case["tools"]}
    if "reasoning_effort" in case:
        kw["reasoning_effort"] = case["reasoning_effort"]
    text = tk.apply_chat_template(case["messages"], tokenize=False, add_generation_prompt=True, **kw)
    request = {"messages": http_messages(case["messages"]), "tools": case["tools"]}
    if "reasoning_effort" in case:
        request["reasoning_effort"] = case["reasoning_effort"]
    with open(os.path.join(out_dir, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(request, f, ensure_ascii=False, indent=1)
        f.write("\n")
    with open(os.path.join(out_dir, name + ".txt"), "wb") as f:
        f.write(text.encode("utf-8"))
print("wrote %d fixtures to %s" % (len(CASES), os.path.normpath(out_dir)))
