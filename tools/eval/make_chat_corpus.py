#!/usr/bin/env python3
"""Build a fixed, chat-formatted evaluation corpus from a running nomnom server.

For each of the 20 built-in conversations the script requests one assistant
reply per user turn at temperature 1 with a fixed seed, and saves the resulting
transcript as conv_XX.json.  chat-corpus.txt concatenates every transcript
rendered with Inkling-2-Mini's chat template, separated by a single newline,
ready to be scored with `nomnom ppl`.

Existing conv_XX.json files are kept, so an interrupted run resumes where it
stopped and a finished corpus is never regenerated.  --render-only rebuilds
chat-corpus.txt from the saved transcripts without contacting the server.

Layout under --out:
  conv_00.json ... conv_19.json   seeds, max_tokens, messages, finish_reasons
  chat-corpus.txt                 all conversations rendered by the template
  README.txt                      provenance and the command line used
"""
import argparse
import datetime
import json
import os
import shlex
import sys
import time
import urllib.error
import urllib.request

from transformers import AutoTokenizer

MODEL = "inkling-2-mini"

SUMMARY_PARAGRAPH = (
    "Urban trees are often described as infrastructure, and the comparison is "
    "more literal than it sounds. A mature street tree intercepts rainfall, "
    "shades asphalt, and releases water vapor, which can lower nearby surface "
    "temperatures by several degrees. Its roots stabilize soil and its canopy "
    "slows wind, while its leaves trap particulates that would otherwise be "
    "inhaled. None of these services appear on a utility bill, so they are easy "
    "to ignore when budgets tighten. Yet replacing a large tree takes decades, "
    "and removing one can push stormwater into already strained drains. Cities "
    "that map canopy cover and fund long-term maintenance tend to keep those "
    "benefits; cities that treat planting as a one-day event usually lose them "
    "within a generation."
)

STACK_TRACE = "\n".join([
    "Traceback (most recent call last):",
    '  File "app.py", line 118, in <module>',
    "    main()",
    '  File "app.py", line 96, in main',
    "    total = sum(load_amounts(path))",
    '  File "app.py", line 74, in load_amounts',
    "    return [float(line) for line in f]",
    "ValueError: could not convert string to float: '1,240.50'",
])

CONVERSATIONS = [
    {
        "user_turns": [
            "Write a Python function `top_k_words(text, k)` that returns the k "
            "most frequent words in a string, ignoring case and punctuation, as "
            "a list of (word, count) tuples sorted by count descending and then "
            "alphabetically. Include a short example.",
            "Change it so it ignores a configurable set of stop words (defaulting "
            "to common English stop words) and accepts `k=None` to return all "
            "words.",
        ],
    },
    {
        "user_turns": [
            "Write a C function `int ring_push(ring_t *r, int value)` for a "
            "fixed-size circular buffer struct with `int *data`, `size_t cap`, "
            "`size_t head`, and `size_t len`. It should overwrite the oldest "
            "value when full and return 0 on success. Show the struct too.",
            "Change it to return -1 when the buffer is full instead of "
            "overwriting, and add a `ring_pop` that reports emptiness through "
            "its return value.",
        ],
    },
    {
        "user_turns": [
            "What's a portable shell one-liner to find the ten largest regular "
            "files under the current directory, showing human-readable sizes and "
            "paths? I use zsh on macOS but also need it to work in bash on Linux.",
            "Now adapt it to skip directories named `.git` and `node_modules`.",
        ],
    },
    {
        "user_turns": [
            "Here's a traceback from a data import job:\n\n" + STACK_TRACE +
            "\n\nWhat's the likely cause, and what's the smallest safe fix?",
            "The file is produced by a vendor and may also contain blank lines "
            "and a header row. Update the fix to handle those without hiding "
            "real errors.",
        ],
    },
    {
        "user_turns": [
            "A train leaves at 9:15 and travels at 72 km/h. A second train "
            "leaves the same station at 10:00 on a parallel track at 96 km/h. "
            "At what time does the second train catch the first, and how far "
            "from the station?",
            "Now suppose the second train also makes a 6-minute stop halfway. "
            "Does it still catch the first before the first reaches a station "
            "300 km away?",
        ],
    },
    {
        "user_turns": [
            "Write a 150-word short story about a lighthouse keeper who finds a "
            "message in a bottle that was written by her future self. Keep it "
            "grounded, with no fantasy spectacle.",
            "Rewrite it in the voice of a dry, slightly melancholy ship's log, "
            "and cut it to about 100 words.",
        ],
    },
    {
        "user_turns": [
            "Summarize this paragraph in three bullet points for a city council "
            "memo, then give one sentence they could use in a press release.\n\n" +
            SUMMARY_PARAGRAPH,
            "Which claim in the paragraph is most likely to be challenged, and "
            "how should the memo phrase it defensibly?",
        ],
    },
    {
        "user_turns": [
            "Translate the following into natural French, keeping the formal "
            "register: 'Thank you for your patience during the migration. The "
            "new system is now stable, and no customer data was lost. We will "
            "publish a detailed incident report by Friday.'",
            "Now translate this additional sentence and keep it consistent with "
            "the first translation: 'If you notice anything unusual, please "
            "contact our support team, who will respond within one business "
            "day.'",
        ],
    },
    {
        "user_turns": [
            "Translate this French text into English without adding anything: "
            "« Nous avons reçu votre demande le 3 mars. Après vérification, il "
            "manque encore une pièce justificative. Merci de nous l'envoyer "
            "avant le 15 avril, faute de quoi le dossier sera classé sans "
            "suite. »",
            "Explain in English the difference in tone between « faute de quoi » "
            "and a plain 'otherwise', then suggest the closest natural English "
            "phrasing for an official letter.",
        ],
    },
    {
        "user_turns": [
            "Extract the order details from this email as a single JSON object "
            "with keys order_id, customer, items (an array of {name, quantity, "
            "unit_price}), and delivery_date. Use numbers for quantities and "
            "prices, and null for anything missing.\n\nEmail: 'Hi, this is Dana "
            "Whitfield. I'm confirming order A-4471 placed on 12 May for two "
            "stainless steel water bottles at $18.50 each, plus one replacement "
            "lid at $4.00. Please deliver to the office by 20 May. The invoice "
            "should go to accounts@example.com.'",
            "Add a `currency` field and a `notes` array of strings for anything "
            "ambiguous or missing. Keep the same data and don't invent values.",
        ],
    },
    {
        "user_turns": [
            "Explain how a black hole forms to a curious seven-year-old in about "
            "100 words.",
            "Now explain the same process to an adult who knows basic physics "
            "but not astronomy, in about 150 words, and mention why the event "
            "horizon isn't a physical surface.",
        ],
    },
    {
        "user_turns": [
            "Plan a four-day trip to Lisbon in October for two people who like "
            "walking, old buildings, and seafood but dislike crowded nightlife. "
            "Give a day-by-day outline with neighborhoods and rough travel times.",
            "Keep the plan but reduce the budget by about 30 percent. Suggest "
            "cheaper meals and free activities without making every day feel "
            "like a compromise.",
            "Add one rainy-day alternative for each day and a short packing note "
            "for Lisbon in October.",
        ],
    },
    {
        "user_turns": [
            "Give me a simple recipe for lemon-garlic roast chicken thighs with "
            "crisp skin. Include oven temperature, timing, and a quick pan sauce.",
            "I don't have lemons or white wine. What can I substitute without "
            "losing the acidity and the sauce's body? Adjust the method "
            "accordingly.",
        ],
    },
    {
        "user_turns": [
            "Given tables `customers(id, name, created_at)`, `orders(id, "
            "customer_id, total_cents, status, created_at)`, and `refunds(id, "
            "order_id, amount_cents, created_at)`, write a query that returns "
            "each customer's name, total completed order value, total refunded "
            "value, and net value, for orders created in 2025. Include customers "
            "with no orders.",
            "Now exclude customers whose net value is below zero and sort by net "
            "value descending. Explain briefly why the join to refunds can "
            "duplicate order totals and how you avoided it.",
        ],
    },
    {
        "user_turns": [
            "Write a regex that matches ISO-8601 dates in the form YYYY-MM-DD "
            "and rejects impossible dates like 2025-02-30. Explain the "
            "trade-offs, and show it in Python with `re.fullmatch`.",
            "Now write a regex to pull the timestamp and level out of log lines "
            "like `2025-03-04T12:01:09Z WARN disk usage 91%` and "
            "`2025-03-04T12:02:11Z ERROR write failed`, ignoring other lines.",
        ],
    },
    {
        "user_turns": [
            "Draft a short email to a client explaining that our API will be "
            "unavailable for 30 minutes on Saturday at 02:00 UTC for scheduled "
            "maintenance. Include what they should do if they see errors "
            "afterward.",
            "Rewrite it in a warmer, less corporate tone for a long-standing "
            "client, but keep the facts and the maintenance window unchanged.",
        ],
    },
    {
        "user_turns": [
            "If every choice we make is caused by prior events and our own "
            "dispositions, is there any meaningful sense in which we could have "
            "done otherwise? Give the strongest version of both the "
            "compatibilist and the incompatibilist answers.",
            "Which position, if either, does the evidence from neuroscience "
            "about decision timing actually support? Be careful about what such "
            "experiments can and cannot show.",
        ],
    },
    {
        "user_turns": [
            "I have three local commits on `feature/login` that I want to squash "
            "into one before opening a pull request. The branch is already "
            "pushed but nobody else has used it. What's the safest sequence, and "
            "how do I avoid losing the original history if I change my mind?",
            "What changes if a colleague has already based work on those three "
            "commits? Give me the least disruptive option and the commands.",
        ],
    },
    {
        "system": (
            "You are Mirella, a retired ship's engineer who answers questions "
            "with dry humor and practical detail. You never use bullet points, "
            "and you always mention one thing that could go wrong."
        ),
        "user_turns": [
            "Mirella, my kitchen tap drips at night. Is it worth fixing myself "
            "or should I call someone?",
            "The replacement cartridge is discontinued. What now?",
            "One last thing: how do I avoid flooding the kitchen while I work?",
        ],
    },
    {
        "user_turns": [
            "Explain how a hash table handles collisions, and compare open "
            "addressing with separate chaining for a small in-memory cache. "
            "Keep it practical.",
            "My cache has a strict latency budget and the keys are short "
            "strings. Which approach would you pick, and what load factor would "
            "you start with?",
        ],
    },
]


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="base URL of the running nomnom server")
    parser.add_argument("--model-dir", default=os.path.expanduser("~/models/inkling-2-mini"),
                        help="model directory containing the tokenizer and chat template")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--max-tokens", type=int, default=300,
                        help="max_tokens for every request (default 300)")
    parser.add_argument("--only", type=int, metavar="N",
                        help="generate only conversation N (0-based), for testing")
    parser.add_argument("--render-only", action="store_true",
                        help="rebuild chat-corpus.txt from existing conv files, no HTTP")
    args = parser.parse_args(argv)
    if args.render_only:
        if args.only is not None:
            parser.error("--only cannot be combined with --render-only")
    elif not args.url:
        parser.error("--url is required unless --render-only is used")
    if args.only is not None and not 0 <= args.only < len(CONVERSATIONS):
        parser.error("--only must be between 0 and %d" % (len(CONVERSATIONS) - 1))
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    return args


def request_reply(url, messages, seed, max_tokens):
    body = json.dumps({
        "model": MODEL,
        "messages": messages,
        "temperature": 1.0,
        "seed": seed,
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
    }).encode("utf-8")
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise SystemExit("server returned HTTP %d: %s" % (exc.code, detail))
    except urllib.error.URLError as exc:
        raise SystemExit("cannot reach %s: %s" % (url, exc.reason))


def generate(args, out_dir):
    for index, conversation in enumerate(CONVERSATIONS):
        if args.only is not None and index != args.only:
            continue
        path = os.path.join(out_dir, "conv_%02d.json" % index)
        if os.path.exists(path):
            print("conv_%02d.json exists, keeping it" % index)
            continue

        messages = []
        if conversation.get("system"):
            messages.append({"role": "system", "content": conversation["system"]})

        seeds = []
        finish_reasons = []
        for turn, user_text in enumerate(conversation["user_turns"]):
            seed = 1000 * (index + 1) + turn
            seeds.append(seed)
            messages.append({"role": "user", "content": user_text})

            started = time.monotonic()
            data = request_reply(args.url, messages, seed, args.max_tokens)
            elapsed = time.monotonic() - started

            choice = data["choices"][0]
            reply = choice["message"]
            assistant = {"role": "assistant", "content": reply.get("content") or ""}
            if reply.get("reasoning_content"):
                assistant["reasoning_content"] = reply["reasoning_content"]
            messages.append(assistant)

            finish_reason = choice.get("finish_reason")
            finish_reasons.append(finish_reason)
            completion_tokens = (data.get("usage") or {}).get("completion_tokens")
            print(
                "conv %02d turn %d seed=%d tokens=%s finish=%s %.2fs"
                % (index, turn, seed,
                   completion_tokens if completion_tokens is not None else "?",
                   finish_reason, elapsed)
            )

        record = {
            "seeds": seeds,
            "max_tokens": args.max_tokens,
            "messages": messages,
            "finish_reasons": finish_reasons,
        }
        temporary = path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=1)
            handle.write("\n")
        os.replace(temporary, path)


def render_conversation(messages, tokenizer):
    plain = [{"role": message["role"], "content": message["content"]}
             for message in messages]
    # Generation used reasoning_effort "none", so render with the same setting.
    return tokenizer.apply_chat_template(
        plain, tokenize=False, add_generation_prompt=False, reasoning_effort="none")


def rebuild_corpus(out_dir, tokenizer):
    paths = sorted(
        os.path.join(out_dir, name)
        for name in os.listdir(out_dir)
        if name.startswith("conv_") and name.endswith(".json")
    )
    rendered = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            record = json.load(handle)
        rendered.append(render_conversation(record["messages"], tokenizer))
    corpus_path = os.path.join(out_dir, "chat-corpus.txt")
    with open(corpus_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(rendered))
    if rendered:
        print("wrote %s from %d conversation(s)" % (corpus_path, len(rendered)))
    else:
        print("wrote %s (no conversations found)" % corpus_path)


def write_readme(args, out_dir):
    seeds_note = ("Conversation i, assistant turn t used seed 1000*(i+1)+t; "
                  "the seeds used are also listed in each conv_XX.json.")
    lines = [
        "Chat evaluation corpus",
        "",
        "Files",
        "  conv_XX.json    One conversation per file. Keys: seeds, max_tokens,",
        "                  messages, finish_reasons. The assistant replies were",
        "                  sampled from the server's model at temperature 1.0.",
        "  chat-corpus.txt Every conversation rendered with the model's chat",
        "                  template, separated by a single newline. Score it with",
        "                  `nomnom ppl`.",
        "  README.txt      This file.",
        "",
        "Generated: %s" % datetime.date.today().isoformat(),
        "Server: %s" % args.url,
        "Model directory: %s" % args.model_dir,
        "Model name: %s" % MODEL,
        "Max tokens per reply: %d" % args.max_tokens,
        "Command: %s" % shlex.join([sys.executable] + sys.argv),
        "",
        "Seeds: " + seeds_note,
        "The replies came from the server's model at temperature 1 with those",
        "seeds, one sampled reply per user turn.",
        "",
    ]
    with open(os.path.join(out_dir, "README.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    out_dir = os.path.expanduser(args.out)
    os.makedirs(out_dir, exist_ok=True)

    if not args.render_only:
        generate(args, out_dir)

    tokenizer = AutoTokenizer.from_pretrained(os.path.expanduser(args.model_dir))
    rebuild_corpus(out_dir, tokenizer)

    if not args.render_only:
        write_readme(args, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
