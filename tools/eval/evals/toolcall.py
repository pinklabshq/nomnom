"""Thirty tool-calling requests in the style of an opencode session.

Every item offers three to six function tools and a user message that names
exactly one operation, and records the expected tool.  An answer is correct
when the first tool call uses a defined tool, its arguments parse as a JSON
object containing that tool's required parameters, and it picks the expected
tool.  The tasks and tool schemas are written for nomnom.
"""
import json

NAME = "toolcall"
MAX_TOKENS = 512
REASONING = "none"
LICENSE = "written for nomnom"


def _function(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


TOOLS = {
    "read_file": _function(
        "read_file", "Read a UTF-8 text file and return its contents.",
        {"path": {"type": "string", "description": "File path relative to the repository root."}},
        ["path"],
    ),
    "write_file": _function(
        "write_file", "Create or overwrite a text file with the given contents.",
        {
            "path": {"type": "string", "description": "Destination path."},
            "content": {"type": "string", "description": "Full file contents."},
        },
        ["path", "content"],
    ),
    "list_dir": _function(
        "list_dir", "List the entries of a directory.",
        {"path": {"type": "string", "description": "Directory path."}},
        ["path"],
    ),
    "run_command": _function(
        "run_command", "Run a shell command and return its output.",
        {
            "command": {"type": "string", "description": "Command line to execute."},
            "timeout_ms": {"type": "integer", "description": "Optional timeout in milliseconds."},
        },
        ["command"],
    ),
    "search": _function(
        "search", "Search file contents for a literal string or pattern.",
        {
            "query": {"type": "string", "description": "Text or pattern to find."},
            "path": {"type": "string", "description": "Optional directory or file to search."},
        },
        ["query"],
    ),
    "edit_file": _function(
        "edit_file", "Replace every occurrence of an exact string in a file.",
        {
            "path": {"type": "string", "description": "File to edit."},
            "old": {"type": "string", "description": "Exact text to replace."},
            "new": {"type": "string", "description": "Replacement text."},
        },
        ["path", "old", "new"],
    ),
    "web_fetch": _function(
        "web_fetch", "Fetch an http or https URL and return the body as text.",
        {"url": {"type": "string", "description": "Absolute URL to fetch."}},
        ["url"],
    ),
}

REQUESTS = [
    ("read_file", "Show me what's in src/main.c.",
     ("read_file", "write_file", "list_dir", "run_command", "search")),
    ("write_file", "Create notes.txt containing exactly one line: hello world",
     ("read_file", "write_file", "list_dir", "edit_file")),
    ("list_dir", "List the files in the bench directory.",
     ("list_dir", "read_file", "run_command", "search")),
    ("run_command", "Run the test suite with `python3 -m pytest -q` and report the result.",
     ("run_command", "read_file", "list_dir", "search")),
    ("search", "Find every occurrence of NVFP4 anywhere under src/.",
     ("search", "read_file", "list_dir", "run_command")),
    ("edit_file", "In src/kernels.metal replace every `float4` with `half4`.",
     ("edit_file", "read_file", "write_file", "search")),
    ("web_fetch", "Fetch https://example.com/spec.html and summarise it.",
     ("web_fetch", "search", "read_file", "run_command")),
    ("read_file", "What is the first line of README.md?",
     ("list_dir", "read_file", "search", "write_file")),
    ("run_command", "Build the project with `make -j8`.",
     ("list_dir", "run_command", "read_file", "edit_file")),
    ("search", "Which files under docs/ mention working set?",
     ("read_file", "search", "list_dir", "run_command", "web_fetch")),
    ("list_dir", "What is in tools/eval?", ("read_file", "list_dir", "write_file")),
    ("write_file", "Save the text v1 into VERSION.txt.",
     ("read_file", "edit_file", "write_file", "list_dir")),
    ("edit_file", "Rename the function forward to forward_pass in src/model.c.",
     ("read_file", "edit_file", "run_command", "search")),
    ("web_fetch",
     "Download https://api.github.com/repos/openai/human-eval and tell me its default branch.",
     ("web_fetch", "read_file", "run_command")),
    ("read_file", "Open Makefile and tell me what the test target runs.",
     ("run_command", "read_file", "list_dir", "edit_file")),
    ("run_command", "Run `git status --short` and show me the output.",
     ("read_file", "run_command", "list_dir", "search")),
    ("list_dir", "Show the directory listing for tests/fixtures.",
     ("search", "list_dir", "read_file")),
    ("search", "Find where `reasoning_content` is emitted under src/.",
     ("search", "read_file", "list_dir", "run_command")),
    ("write_file", "Create build/ignore.txt containing the line `*.o`.",
     ("list_dir", "write_file", "read_file", "edit_file", "run_command")),
    ("edit_file", "Change the timeout value 30 to 60 in config/server.json.",
     ("read_file", "edit_file", "write_file", "run_command", "search")),
    ("web_fetch",
     "Fetch https://raw.githubusercontent.com/openai/grade-school-math/master/README.md "
     "and quote its first heading.",
     ("web_fetch", "search", "read_file")),
    ("read_file", "Show me the contents of src/main.c.",
     ("write_file", "list_dir", "read_file", "run_command")),
    ("run_command", "Run `python3 tools/eval/make_chat_corpus.py --help`.",
     ("run_command", "read_file", "list_dir")),
    ("search", "Which files under bench/ mention prefill?",
     ("search", "list_dir", "read_file", "run_command", "web_fetch")),
    ("list_dir", "List every file in the apps folder.",
     ("list_dir", "read_file", "search", "run_command")),
    ("write_file", "Create bench/notes.md with the heading `# Notes`.",
     ("write_file", "read_file", "edit_file")),
    ("edit_file", "In README.md replace `24 GB Mac` with `32 GB Mac`.",
     ("edit_file", "read_file", "search", "write_file")),
    ("read_file", "Read tools/eval/kl.sh and tell me which paths it accepts.",
     ("read_file", "run_command", "list_dir", "search")),
    ("web_fetch", "Get https://example.org/status.json and tell me the status field.",
     ("search", "web_fetch", "read_file", "run_command")),
    ("run_command", "Run `build/nomnom --help`.", ("run_command", "read_file", "list_dir")),
]


def download(data_dir):
    return None


def items(data_dir):
    result = []
    for index, (expected, content, names) in enumerate(REQUESTS):
        result.append({
            "id": f"{NAME}-{index}",
            "messages": [{"role": "user", "content": content}],
            "tools": [TOOLS[name] for name in names],
            "expected_tool": expected,
        })
    return result


def score(item, message):
    calls = message.get("tool_calls") or []
    named = None
    parsed = False
    correct = False
    if calls:
        function = calls[0].get("function") or {}
        name = function.get("name")
        named = name if isinstance(name, str) else None
        definitions = {tool["function"]["name"]: tool["function"] for tool in item["tools"]}
        if named in definitions:
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    arguments = None
            if isinstance(arguments, dict):
                parsed = True
                required = definitions[named]["parameters"].get("required", [])
                correct = (
                    all(key in arguments for key in required)
                    and named == item["expected_tool"]
                )
    return {"correct": correct, "parsed": parsed, "named_tool": named}
