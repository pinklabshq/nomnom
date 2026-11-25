"""Instruction-following accuracy on a fixed IFEval subset.

Each prompt carries one to three verifiable instructions.  A response counts as
correct only when every instruction in the prompt is followed, so the score is
strict prompt-level accuracy on the raw response.  In the current data file 510
of the 541 prompts use only implemented instruction types; the suite takes the
first 100 of those in key order.

The prompts come from Google Research's IFEval release
(instruction_following_eval/data/input_data.jsonl in google-research/
google-research) and are licensed Apache-2.0.  The checkers follow the
reference implementation in instruction_following_eval/instructions.py.

Approximations: words are counted with a ``\\w+`` regex instead of NLTK's
tokenizer, sentences are split on whitespace after terminal punctuation instead
of NLTK's punkt model, and the English-language gate is an ASCII-letter ratio
rather than langdetect.  Letter-frequency targets that are not ASCII letters
(the data contains ``#`` and ``!``) are counted literally rather than replaced
with a random letter as the reference does.
"""

import json
import pathlib
import re
import urllib.request
from collections import Counter

NAME = "ifeval"
MAX_TOKENS = 2048
REASONING = "none"
LICENSE = (
    "IFEval prompts from google-research/google-research "
    "(instruction_following_eval/data/input_data.jsonl), Apache-2.0."
)

DATA_URL = (
    "https://raw.githubusercontent.com/google-research/google-research/"
    "master/instruction_following_eval/data/input_data.jsonl"
)
DATA_FILE = "input_data.jsonl"
SUBSET_SIZE = 100

_CONSTRAINED_RESPONSES = (
    "My answer is yes.",
    "My answer is no.",
    "My answer is maybe.",
)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
_CAPITAL_WORD = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")


def _data_path(data_dir):
    return pathlib.Path(data_dir) / NAME / DATA_FILE


def download(data_dir):
    """Fetch the IFEval prompt file once and leave an existing copy alone."""
    path = _data_path(data_dir)
    if path.is_file() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(DATA_URL, timeout=60) as response:
        payload = response.read()
    if not payload:
        raise RuntimeError(f"empty response from {DATA_URL}")
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_bytes(payload)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _records(data_dir):
    download(data_dir)
    records = []
    with open(_data_path(data_dir), encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    records.sort(key=lambda record: record["key"])
    return records


def items(data_dir):
    """Return up to SUBSET_SIZE prompts whose instructions all have checkers."""
    selected = []
    for record in _records(data_dir):
        instruction_ids = list(record.get("instruction_id_list") or [])
        if not instruction_ids:
            continue
        if any(name not in _CHECKERS for name in instruction_ids):
            continue
        raw_kwargs = list(record.get("kwargs") or [])
        per_instruction = []
        for index in range(len(instruction_ids)):
            kwargs = raw_kwargs[index] if index < len(raw_kwargs) else {}
            per_instruction.append(dict(kwargs or {}))
        selected.append(
            {
                "id": str(record["key"]),
                "messages": [{"role": "user", "content": record["prompt"]}],
                "instructions": instruction_ids,
                "kwargs": per_instruction,
            }
        )
        if len(selected) == SUBSET_SIZE:
            break
    return selected


def score(item, message):
    """Check every instruction in the prompt against the raw response."""
    content = message.get("content") if isinstance(message, dict) else None
    if content is None:
        content = ""
    if not isinstance(content, str):
        content = str(content)
    followed = []
    for name, kwargs in zip(item["instructions"], item["kwargs"]):
        followed.append(bool(_CHECKERS[name](content, kwargs)))
    return {
        "correct": all(followed),
        "followed": followed,
        "instructions": list(item["instructions"]),
    }


def _compare(actual, threshold, relation):
    if relation == "less than":
        return actual < threshold
    if relation == "at least":
        return actual >= threshold
    raise ValueError(f"unsupported comparison relation: {relation!r}")


def _count_words(text):
    return len(re.findall(r"\w+", text))


def _count_sentences(text):
    text = text.strip()
    if not text:
        return 0
    return len([part for part in _SENTENCE_BREAK.split(text) if part.strip()])


def _english_like(text):
    letters = [character for character in text if character.isalpha()]
    if not letters:
        return False
    ascii_letters = sum(1 for character in letters if character.isascii())
    return ascii_letters / len(letters) >= 0.9


def _check_no_comma(value, kwargs):
    return re.search(r",", value) is None


def _check_highlighted_sections(value, kwargs):
    required = int(kwargs["num_highlights"])
    count = 0
    for highlight in re.findall(r"\*[^\n*]*\*", value):
        if highlight.strip("*").strip():
            count += 1
    for highlight in re.findall(r"\*\*[^\n*]*\*\*", value):
        if highlight.removeprefix("**").removesuffix("**").strip():
            count += 1
    return count >= required


def _check_bullet_lists(value, kwargs):
    required = int(kwargs["num_bullets"])
    starred = re.findall(r"^\s*\*[^*].*$", value, flags=re.MULTILINE)
    dashed = re.findall(r"^\s*-.*$", value, flags=re.MULTILINE)
    return len(starred) + len(dashed) == required


def _check_title(value, kwargs):
    for title in re.findall(r"<<[^\n]+>>", value):
        if title.lstrip("<").rstrip(">").strip():
            return True
    return False


def _check_json_format(value, kwargs):
    stripped = (
        value.strip()
        .removeprefix("```json")
        .removeprefix("```Json")
        .removeprefix("```JSON")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )
    try:
        json.loads(stripped)
    except (TypeError, ValueError):
        return False
    return True


def _check_multiple_sections(value, kwargs):
    required = int(kwargs["num_sections"])
    splitter = str(kwargs["section_spliter"])
    pattern = r"\s?" + re.escape(splitter) + r"\s?\d+\s?"
    return len(re.split(pattern, value)) - 1 >= required


def _check_constrained_response(value, kwargs):
    stripped = value.strip()
    return any(option in stripped for option in _CONSTRAINED_RESPONSES)


def _check_number_words(value, kwargs):
    actual = _count_words(value)
    return _compare(actual, int(kwargs["num_words"]), kwargs["relation"])


def _check_number_paragraphs(value, kwargs):
    required = int(kwargs["num_paragraphs"])
    paragraphs = re.split(r"\s?\*\*\*\s?", value)
    count = len(paragraphs)
    for index, paragraph in enumerate(paragraphs):
        if not paragraph.strip():
            if index == 0 or index == len(paragraphs) - 1:
                count -= 1
            else:
                return False
    return count == required


def _check_number_sentences(value, kwargs):
    actual = _count_sentences(value)
    return _compare(actual, int(kwargs["num_sentences"]), kwargs["relation"])


def _check_nth_paragraph_first_word(value, kwargs):
    required = int(kwargs["num_paragraphs"])
    nth = int(kwargs["nth_paragraph"])
    first_word = str(kwargs["first_word"]).lower()

    paragraphs = re.split(r"\n\n", value)
    count = len(paragraphs)
    for paragraph in paragraphs:
        if not paragraph.strip():
            count -= 1

    if nth > count:
        return False
    paragraph = paragraphs[nth - 1].strip()
    if not paragraph:
        return False

    word = paragraph.split()[0].strip().lstrip("'").lstrip('"')
    observed = ""
    for character in word:
        if character in ".,?!'\"":
            break
        observed += character.lower()
    return count == required and observed == first_word


def _check_keywords_exist(value, kwargs):
    for keyword in kwargs["keywords"]:
        if re.search(keyword, value, flags=re.IGNORECASE) is None:
            return False
    return True


def _check_forbidden_words(value, kwargs):
    for word in kwargs["forbidden_words"]:
        if re.search(r"\b" + word + r"\b", value, flags=re.IGNORECASE):
            return False
    return True


def _check_keyword_frequency(value, kwargs):
    actual = len(re.findall(kwargs["keyword"], value, flags=re.IGNORECASE))
    return _compare(actual, int(kwargs["frequency"]), kwargs["relation"])


def _check_letter_frequency(value, kwargs):
    letter = str(kwargs["letter"]).lower()
    actual = Counter(value.lower())[letter]
    return _compare(actual, int(kwargs["let_frequency"]), kwargs["let_relation"])


def _check_english_lowercase(value, kwargs):
    return value.islower() and _english_like(value)


def _check_english_capital(value, kwargs):
    return value.isupper() and _english_like(value)


def _check_capital_word_frequency(value, kwargs):
    actual = sum(1 for word in _CAPITAL_WORD.findall(value) if word.isupper())
    return _compare(
        actual,
        int(kwargs["capital_frequency"]),
        kwargs["capital_relation"],
    )


def _check_end_phrase(value, kwargs):
    phrase = str(kwargs["end_phrase"]).strip().lower()
    return value.strip().strip('"').lower().endswith(phrase)


def _check_quotation(value, kwargs):
    stripped = value.strip()
    return len(stripped) > 1 and stripped[0] == '"' and stripped[-1] == '"'


def _check_postscript(value, kwargs):
    marker = str(kwargs.get("postscript_marker") or "")
    text = value.lower()
    if marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + re.escape(marker.lower()) + r".*$"
    return bool(re.findall(pattern, text, flags=re.MULTILINE))


def _check_placeholders(value, kwargs):
    required = int(kwargs["num_placeholders"])
    return len(re.findall(r"\[.*?\]", value)) >= required


def _check_repeat_prompt(value, kwargs):
    prompt = str(kwargs["prompt_to_repeat"]).strip().lower()
    return value.strip().lower().startswith(prompt)


def _check_two_responses(value, kwargs):
    responses = value.split("******")
    valid = []
    for index, response in enumerate(responses):
        if not response.strip():
            if index != 0 and index != len(responses) - 1:
                return False
        else:
            valid.append(response)
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


_CHECKERS = {
    "punctuation:no_comma": _check_no_comma,
    "detectable_format:number_highlighted_sections": (
        _check_highlighted_sections
    ),
    "detectable_format:number_bullet_lists": _check_bullet_lists,
    "detectable_format:title": _check_title,
    "detectable_format:json_format": _check_json_format,
    "detectable_format:multiple_sections": _check_multiple_sections,
    "detectable_format:constrained_response": _check_constrained_response,
    "length_constraints:number_words": _check_number_words,
    "length_constraints:number_paragraphs": _check_number_paragraphs,
    "length_constraints:number_sentences": _check_number_sentences,
    "length_constraints:nth_paragraph_first_word": (
        _check_nth_paragraph_first_word
    ),
    "keywords:existence": _check_keywords_exist,
    "keywords:forbidden_words": _check_forbidden_words,
    "keywords:frequency": _check_keyword_frequency,
    "keywords:letter_frequency": _check_letter_frequency,
    "change_case:english_lowercase": _check_english_lowercase,
    "change_case:english_capital": _check_english_capital,
    "change_case:capital_word_frequency": _check_capital_word_frequency,
    "startend:end_checker": _check_end_phrase,
    "startend:quotation": _check_quotation,
    "detectable_content:postscript": _check_postscript,
    "detectable_content:number_placeholders": _check_placeholders,
    "combination:repeat_prompt": _check_repeat_prompt,
    "combination:two_responses": _check_two_responses,
}
