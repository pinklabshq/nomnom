"""GSM8K grade-school math word problems, scored on the final #### answer.

Test split from https://github.com/openai/grade-school-math (MIT); the first
200 problems are used, with the question plus an instruction to end with a
`#### <number>` line.  Answers are normalized (commas, dollar signs and a
trailing .0 stripped) before comparison.
"""
import json
import pathlib
import re
import urllib.request

NAME = "gsm8k"
MAX_TOKENS = 1536
REASONING = "none"
LICENSE = "MIT, https://github.com/openai/grade-school-math"
URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/"
    "grade_school_math/data/test.jsonl"
)

INSTRUCTION = (
    "\n\nSolve the problem. End your answer with a final line of the form "
    "`#### <number>`."
)


def download(data_dir):
    target = pathlib.Path(data_dir) / NAME / "test.jsonl"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"{NAME}: downloading {URL}")
        temporary = target.with_suffix(".jsonl.tmp")
        with urllib.request.urlopen(URL, timeout=120) as response:
            temporary.write_bytes(response.read())
        temporary.replace(target)
    rows = _load(target)
    if len(rows) < 200:
        raise ValueError(f"{target}: only {len(rows)} rows")


def _load(path):
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _reference(answer):
    matches = re.findall(r"####\s*(-?[\d,]+(?:\.\d+)?)", answer)
    return _normalize(matches[-1]) if matches else None


def _normalize(value):
    text = value.replace(",", "").replace("$", "").strip()
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number == int(number) else repr(number)


def items(data_dir):
    rows = _load(pathlib.Path(data_dir) / NAME / "test.jsonl")[:200]
    result = []
    for index, row in enumerate(rows):
        answer = _reference(row["answer"])
        if answer is None:
            continue
        result.append({
            "id": f"{NAME}-{index}",
            "messages": [{"role": "user", "content": row["question"].strip() + INSTRUCTION}],
            "answer": answer,
        })
    return result


def score(item, message):
    text = message.get("content") or ""
    matches = re.findall(r"####\s*\$?(-?[\d,]+(?:\.\d+)?)", text)
    if matches:
        predicted = matches[-1]
    else:
        numbers = re.findall(r"-?\$?[\d,]+(?:\.\d+)?", text)
        predicted = numbers[-1] if numbers else None
    predicted = _normalize(predicted) if predicted is not None else None
    return {"correct": predicted == item["answer"], "predicted": predicted,
            "expected": item["answer"]}
