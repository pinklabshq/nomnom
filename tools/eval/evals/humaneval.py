"""HumanEval Python completions, run as pass@1 in a subprocess sandbox.

WARNING: this suite executes code written by the model.  The only containment
is a subprocess with a fresh temporary working directory, a stripped
environment, a 10 s CPU and wall-clock limit, a 1 GB address-space limit where
the platform allows it, and no core dumps.  That is not a security boundary:
run it only against models you trust, and never on a machine whose files or
network you would mind losing.

Data: https://github.com/openai/human-eval (MIT), all 164 problems.
"""
import gzip
import json
import os
import pathlib
import re
import resource
import subprocess
import sys
import tempfile
import urllib.request

NAME = "humaneval"
MAX_TOKENS = 2048
REASONING = "none"
LICENSE = "MIT, https://github.com/openai/human-eval"
URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"

INSTRUCTION = (
    "Complete the following Python function. Reply with the complete function "
    "in a single ```python code block.\n\n"
)


def download(data_dir):
    target = pathlib.Path(data_dir) / NAME / "HumanEval.jsonl.gz"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"{NAME}: downloading {URL}")
        temporary = target.with_suffix(".gz.tmp")
        with urllib.request.urlopen(URL, timeout=120) as response:
            temporary.write_bytes(response.read())
        temporary.replace(target)
    rows = _load(target)
    if len(rows) != 164:
        raise ValueError(f"{target}: expected 164 problems, found {len(rows)}")


def _load(path):
    with gzip.open(path, "rt") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def items(data_dir):
    rows = _load(pathlib.Path(data_dir) / NAME / "HumanEval.jsonl.gz")
    return [{
        "id": row["task_id"],
        "messages": [{"role": "user", "content": INSTRUCTION + row["prompt"]}],
        "prompt": row["prompt"],
        "test": row["test"],
        "entry_point": row["entry_point"],
    } for row in rows]


def _limits():
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    except (ValueError, OSError):
        pass


def _run(code, item):
    source = code + "\n" + item["test"] + f"\ncheck({item['entry_point']})\n"
    with tempfile.TemporaryDirectory() as directory:
        environment = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": directory,
            "PYTHONNOUSERSITE": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", source],
                cwd=directory,
                env=environment,
                timeout=10,
                capture_output=True,
                text=True,
                preexec_fn=_limits,
            )
        except subprocess.TimeoutExpired:
            return {"correct": False, "returncode": None, "error": "timeout", "stderr": ""}
    return {
        "correct": proc.returncode == 0,
        "returncode": proc.returncode,
        "stderr": (proc.stderr or "")[-800:],
    }


def score(item, message):
    text = message.get("content") or ""
    match = re.search(r"```python[ \t]*\n(.*?)```", text, re.S)
    code = match.group(1) if match else text
    if not re.search(rf"def\s+{re.escape(item['entry_point'])}\s*\(", code):
        code = item["prompt"] + code
    return _run(code, item)
