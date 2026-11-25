"""MMLU multiple-choice questions from the original Hendrycks test archive.

The archive's data/test/*.csv files carry the answer letter as the sixth
column.  All (subject, row) pairs are sorted and shuffled with Random(1234);
the first 500 are asked with the subject name in the prompt and scored on the
first standalone A-D letter in the reply.  Source: https://github.com/hendrycks/test (MIT).
"""
import csv
import pathlib
import random
import re
import tarfile
import urllib.request

NAME = "mmlu"
MAX_TOKENS = 512
REASONING = "none"
LICENSE = "MIT, https://github.com/hendrycks/test"
URL = "https://people.eecs.berkeley.edu/~hendrycks/data.tar"
SAMPLE_SIZE = 500
SEED = 1234
SUBJECTS = 57


def download(data_dir):
    root = pathlib.Path(data_dir) / NAME
    test_dir = root / "test"
    if len({subject for subject, _ in _load(test_dir)}) == SUBJECTS:
        return
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "data.tar"
    if not archive.exists():
        print(f"{NAME}: downloading {URL} (166 MB)")
        temporary = archive.with_suffix(".tar.tmp")
        try:
            with urllib.request.urlopen(URL, timeout=1800) as response:
                temporary.write_bytes(response.read())
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(
                f"{NAME}: cannot download {URL}: {exc}. The Hugging Face parquet "
                "fallback needs a parquet reader; install one or fix the URL."
            ) from None
        temporary.replace(archive)
    test_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            if not (member.name.startswith("data/test/") and member.name.endswith(".csv")):
                continue
            source = tar.extractfile(member)
            if source is None:
                continue
            (test_dir / pathlib.Path(member.name).name).write_bytes(source.read())
    rows = _load(test_dir)
    if len({subject for subject, _ in rows}) != SUBJECTS:
        raise ValueError(f"{test_dir}: expected {SUBJECTS} subjects")
    archive.unlink()


def _load(test_dir):
    if not test_dir.is_dir():
        return {}
    rows = {}
    for path in sorted(test_dir.glob("*.csv")):
        subject = path.name[: -len("_test.csv")]
        with path.open(newline="", encoding="utf-8") as handle:
            for index, line in enumerate(csv.reader(handle)):
                if len(line) < 6:
                    continue
                if line[5].strip().upper() == "ANSWER":
                    continue
                rows[(subject, index)] = {
                    "question": line[0],
                    "options": [field.strip() for field in line[1:5]],
                    "answer": line[5].strip().upper(),
                }
    return rows


def items(data_dir):
    rows = _load(pathlib.Path(data_dir) / NAME / "test")
    keys = sorted(rows)
    random.Random(SEED).shuffle(keys)
    result = []
    for subject, index in keys[:SAMPLE_SIZE]:
        row = rows[(subject, index)]
        options = "\n".join(f"{letter}. {text}" for letter, text in zip("ABCD", row["options"]))
        prompt = (
            f"The following is a multiple choice question about {subject.replace('_', ' ')}.\n\n"
            f"{row['question']}\n{options}\n\nAnswer with the letter of the correct option only."
        )
        result.append({
            "id": f"{subject}-{index}",
            "messages": [{"role": "user", "content": prompt}],
            "answer": row["answer"],
        })
    return result


def score(item, message):
    text = message.get("content") or ""
    match = re.search(r"\b([ABCD])\b", text)
    predicted = match.group(1) if match else None
    return {"correct": predicted == item["answer"], "predicted": predicted,
            "expected": item["answer"]}
