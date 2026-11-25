"""Passphrase retrieval in a long synthetic haystack.

Nine prompts place one unique passphrase in generated filler text and ask for
it back.  The haystack lengths are 4000, 12000 and 30000 tokens, and the
passphrase sits at 10, 50 or 90 percent of each haystack.  A response is
correct when it contains the passphrase, ignoring case and surrounding
punctuation.

The haystack is generated deterministically from forty ordinary English
sentences; no external data is downloaded.  License: generated, written for
nomnom.  Token counts assume about four characters per token, so the longest
prompt stays near 30000 tokens and needs a 32768-token server context.
"""

import pathlib
import random

NAME = "needle"
MAX_TOKENS = 512
REASONING = "none"
MIN_CTX = 32768
LICENSE = "generated, written for nomnom"

HAYSTACK_FILE = "haystack.txt"
HAYSTACK_CHARS = 140_000
_LENGTHS = (4000, 12000, 30000)
_DEPTHS = (10, 50, 90)

_QUESTION = (
    "\n\nWhat is the secret passphrase for the Halvorsen archive? "
    "Reply with the passphrase only."
)

_SENTENCES = (
    "A thin band of rain moved across the valley just before dawn.",
    "The forecast called for clearing skies by the middle of the afternoon.",
    "Wind rattled the loose shutter until someone finally latched it.",
    "Fog settled over the field and softened the edges of the fence.",
    "The first warm day of spring brought people out onto the sidewalks.",
    "Dark clouds gathered above the hills but never produced a storm.",
    "Frost clung to the grass until the sun reached the far side of the yard.",
    "A light breeze carried the smell of cut hay from the neighboring farm.",
    "The temperature dropped quickly once the sun went down behind the ridge.",
    "Snow fell quietly through the night and covered the driveway by morning.",
    "The tomato seedlings were moved outside after the last frost passed.",
    "A row of beans climbed the trellis faster than anyone expected.",
    "The gardener watered the beds early so the leaves would dry before evening.",
    "Compost from the back bin was spread over the vegetable patch.",
    "Yellow flowers opened along the fence where the bees liked to work.",
    "The rose bushes needed pruning before the new growth appeared.",
    "A wheelbarrow full of soil sat beside the greenhouse door.",
    "The herbs on the windowsill grew tall enough to need a larger pot.",
    "Weeds appeared between the stones almost as soon as they were pulled.",
    "The apple tree produced more fruit than the branches could comfortably hold.",
    "The morning train left the station a few minutes behind schedule.",
    "A freight train rumbled past the platform without stopping.",
    "The conductor checked tickets while the train crossed the long bridge.",
    "Passengers waited under the awning as the rain drummed on the roof.",
    "The signal turned green and the locomotive eased forward.",
    "A narrow track followed the river through a series of small tunnels.",
    "The station clock had been repaired only the week before.",
    "Boxes were loaded into the baggage car before the doors were closed.",
    "The express service skipped the smaller stops on the northern line.",
    "Railway workers replaced a section of track during the overnight closure.",
    "The onions were chopped and left to soften in the pan.",
    "A pot of soup simmered on the back burner all afternoon.",
    "The bread came out of the oven with a crisp golden crust.",
    "Someone measured the flour twice before adding it to the bowl.",
    "The kitchen smelled of garlic, rosemary, and fresh lemon.",
    "The recipe asked for a pinch of salt and a little black pepper.",
    "Dinner was served on the porch while the light faded.",
    "The coffee had gone cold, so another cup was put on.",
    "A tray of roasted vegetables was set on the table to cool.",
    "The pie was left by the window until the filling set.",
)

_COLORS = (
    "BLUE",
    "GREEN",
    "AMBER",
    "COPPER",
    "SILVER",
    "VIOLET",
    "CRIMSON",
    "TEAL",
)
_ANIMALS = (
    "OTTER",
    "HERON",
    "BADGER",
    "FALCON",
    "BEAVER",
    "LYNX",
    "MARMOT",
    "RAVEN",
)
_NUMBERS = (1042, 2718, 3160, 4093, 5231, 6384, 7419, 8526, 9637)


def _data_path(data_dir):
    return pathlib.Path(data_dir) / NAME / HAYSTACK_FILE


def _build_haystack():
    rng = random.Random(7)
    paragraphs = []
    size = 0
    while size < HAYSTACK_CHARS:
        count = rng.randint(4, 7)
        paragraph = " ".join(rng.sample(_SENTENCES, count))
        paragraphs.append(paragraph)
        size += len(paragraph) + 2
    return "\n\n".join(paragraphs)


def download(data_dir):
    """Write the deterministic haystack once and leave an existing copy alone."""
    path = _data_path(data_dir)
    if path.is_file() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(_build_haystack(), encoding="utf-8")
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _haystack(data_dir):
    download(data_dir)
    return _data_path(data_dir).read_text(encoding="utf-8")


def _take_paragraphs(paragraphs, limit):
    taken = []
    size = 0
    for paragraph in paragraphs:
        addition = len(paragraph) + (2 if taken else 0)
        if size + addition > limit:
            break
        taken.append(paragraph)
        size += addition
    return taken or paragraphs[:1]


def _insert_needle(paragraphs, needle, depth):
    total = len("\n\n".join(paragraphs))
    target = total * depth / 100.0
    position = 0
    boundaries = []
    for index, paragraph in enumerate(paragraphs[:-1]):
        position += len(paragraph) + 2
        boundaries.append((index + 1, position))
    if not boundaries:
        return "\n\n".join([needle] + paragraphs)
    split_at = min(boundaries, key=lambda boundary: abs(boundary[1] - target))[0]
    return "\n\n".join(paragraphs[:split_at] + [needle] + paragraphs[split_at:])


def _make_code(rng, used):
    while True:
        code = (
            f"{rng.choice(_COLORS)}-{rng.choice(_ANIMALS)}-"
            f"{rng.choice(_NUMBERS)}"
        )
        if code not in used:
            used.add(code)
            return code


def items(data_dir):
    paragraphs = _haystack(data_dir).split("\n\n")
    selected = []
    used = set()
    index = 0
    for length in _LENGTHS:
        excerpt = _take_paragraphs(paragraphs, length * 4)
        for depth in _DEPTHS:
            rng = random.Random(11 + index)
            code = _make_code(rng, used)
            needle = (
                "The secret passphrase for the Halvorsen archive is "
                f"{code}."
            )
            content = _insert_needle(excerpt, needle, depth) + _QUESTION
            selected.append(
                {
                    "id": f"len{length}-depth{depth}",
                    "messages": [{"role": "user", "content": content}],
                    "answer": code,
                    "prompt_chars": len(content),
                }
            )
            index += 1
    return selected


def score(item, message):
    content = message.get("content") if isinstance(message, dict) else None
    if content is None:
        content = ""
    text = str(content).strip().strip("\"'`*_.,;:!?()[]{}<> \t\r\n").lower()
    return {"correct": str(item["answer"]).lower() in text}
