#!/usr/bin/env python3
"""Generate tests/fixtures/tok_corpus.txt: exactly 2000 deterministic lines
(fixed seed) covering scripts, whitespace, numbers, code, emoji, NFC edge
cases and special-token strings. Lines never contain a newline."""
import random
import unicodedata

R = random.Random(20260906)
OUT = "tests/fixtures/tok_corpus.txt"

ENGLISH_WORDS = """the quick brown fox jumps over lazy dog and packs a surprisingly long tail of
tokens for benchmark harness while model weights stream from memory into registers with
careful attention to bandwidth latency throughput cache lines alignment vectors matrices
kernel scheduler thread pool queue event barrier fence buffer texture pipeline shader
compute graphics unified architecture silicon apple metal vulkan driver firmware kernel
tokenizer vocabulary merge rank byte unicode normalize regex split encode decode stream
prompt completion assistant user system message conversation template inference sampling
temperature probability distribution softmax logits argmax greedy beam search nucleus
capital France Paris river Seine museum painting artist century history culture language
ocean mountain forest desert island valley glacier volcano canyon meadow harbor lighthouse
""".split()

CONTRACTIONS = ["don't", "DON'T", "Don't", "I'Ve", "i've", "I'VE", "y'all", "Y'ALL", "can't",
                "CAN'T", "won't", "she'll", "SHE'LL", "they're", "THEY'RE", "we've", "it's",
                "IT'S", "It's", "I'd", "i'd", "I'D", "he's", "HE'S", "you'll", "YOU'LL",
                "'tis", "'TIS", "o'clock", "rock'n'roll", "ain't", "AIN'T", "isn't", "wouldn't",
                "WOULDN'T", "I'm", "I'M", "i'm", "let's", "LET'S", "that's", "there's", "'s", "'S",
                "'re", "'RE", "'ve", "'LL", "'d", "'D", "'m", "'M", "it'ſ", "x'sy", "a'ta", "q'rem"]

CHINESE = ["法国的首都是巴黎。", "机器学习模型处理标记。", "写一首关于海的俳句。", "你好，世界！",
           "今天天气很好，我们去公园散步吧。", "人工智能正在改变世界的每一个角落。",
           "长城是中国古代的伟大工程之一。", "请把这段文字翻译成英文。", "上海是一个繁忙的国际大都市。",
           "这个问题的答案并不简单，需要仔细分析。", "我喜欢喝茶，尤其是绿茶和乌龙茶。",
           "量子计算机可能在未来十年内取得突破。", "北京烤鸭是一道著名的中国菜。", "一二三四五六七八九十"]
JAPANESE = ["フランスの首都はパリです。", "機械学習モデルはトークンを処理します。", "こんにちは、世界！",
            "今日はいい天気ですね。散歩に行きましょう。", "東京は日本の首都であり、世界最大の都市圏の一つです。",
            "ひらがなとカタカナと漢字が混ざった文章です。", "寿司と天ぷらとラーメンが好きです。",
            "この問題は難しいですが、一緒に解決しましょう。", "桜の花が咲く季節になりました。",
            "新幹線は非常に速くて正確です。", "ありがとうございました。またお会いしましょう。", "ゐゑヴヵヶ"]
KOREAN = ["프랑스의 수도는 파리입니다.", "기계 학습 모델은 토큰을 처리합니다.", "안녕하세요, 세계!",
          "오늘 날씨가 정말 좋네요.", "서울은 대한민국의 수도입니다.", "김치와 불고기를 좋아합니다.",
          "이 문제를 함께 해결해 봅시다.", "한글은 세종대왕이 창제했습니다.", "감사합니다. 다음에 또 만나요.",
          "컴퓨터 과학은 흥미로운 분야입니다."]
ARABIC = ["عاصمة فرنسا هي باريس.", "نماذج التعلم الآلي تعالج الرموز.", "مرحبا بالعالم!",
          "الطقس جميل اليوم، هل نذهب إلى الحديقة؟", "اللغة العربية من أقدم اللغات في العالم.",
          "القاهرة مدينة كبيرة ومزدحمة.", "شكرا جزيلا على مساعدتك.", "الذكاء الاصطناعي يغير العالم."]
HEBREW = ["בירת צרפת היא פריז.", "שלום עולם!", "מודלים של למידת מכונה מעבדים אסימונים.",
          "מזג האוויר יפה היום.", "ירושלים היא עיר עתיקה.", "תודה רבה על העזרה."]
DEVANAGARI = ["फ़्रांस की राजधानी पेरिस है।", "नमस्ते दुनिया!", "मशीन लर्निंग मॉडल टोकन संसाधित करते हैं।",
              "आज मौसम बहुत अच्छा है।", "भारत एक विशाल देश है।", "धन्यवाद, फिर मिलेंगे।", "क़ख़ग़ज़ड़ढ़फ़य़"]
CYRILLIC = ["Столица Франции - Париж.", "Модели машинного обучения обрабатывают токены.",
            "Привет, мир!", "Сегодня хорошая погода.", "Москва — столица России.",
            "Спасибо за помощь.", "Колgioпедія", "Київ — столиця України.", "Ёжик и йогурт"]
GREEK = ["Η πρωτεύουσα της Γαλλίας είναι το Παρίσι.", "Γεια σου κόσμε!", "Ωμέγα όνομα",
         "Τα μοντέλα μηχανικής μάθησης επεξεργάζονται σύμβολα.", "Ευχαριστώ πολύ.", "ΑΒΓΔΕΖΗΘ αβγδεζηθ"]
THAI = ["เมืองหลวงของฝรั่งเศสคือปารีส", "สวัสดีชาวโลก", "โมเดลการเรียนรู้ของเครื่องประมวลผลโทเค็น",
        "วันนี้อากาศดีมาก", "กรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย", "ขอบคุณมากครับ"]
GERMAN_FRENCH = ["Die Hauptstadt von Frankreich ist Paris.", "Maschinelles Lernen verarbeitet Tokens.",
                 "Ünïcödé: naïve café résumé", "Straße, Größe, Übermut, Ärger, Öl", "La capitale de la France est Paris.",
                 "Les modèles d'apprentissage automatique traitent les jetons.", "¿Dónde está la biblioteca? ¡Hola!",
                 "Grüße aus Zürich – bis später!"]
NON_LATIN = CHINESE + JAPANESE + KOREAN + ARABIC + HEBREW + DEVANAGARI + CYRILLIC + GREEK + THAI

EMOJI = ["🎉", "🌍", "🐫", "😀", "🚀", "❤️", "👍", "🔥", "✨", "🙏", "🤖", "🧠", "🍎", "🍕", "⚡", "☕", "🎵", "📚", "🏔️", "🌊"]
ZWJ = ["👨‍👩‍👧", "👩‍💻", "🏳️‍🌈", "👨🏽‍🚀", "👩‍👩‍👦‍👦", "🧑‍🤝‍🧑", "🐻‍❄️", "👨‍🍳", "🏴‍☠️", "👁️‍🗨️"]
FLAGS = ["🇯🇵", "🇺🇸", "🇮🇳", "🇧🇷", "🇫🇷", "🇩🇪", "🇰🇷", "🇨🇳", "🇬🇧", "🇪🇸"]
SKIN = [b + m for b in ["👍", "👋", "🙏", "✌️", "👶", "🧑"] for m in ["🏻", "🏼", "🏽", "🏾", "🏿"]]
ALL_EMOJI = EMOJI + ZWJ + FLAGS + SKIN + ["1️⃣", "#️⃣", "©", "™", "→", "✓", "★", "☃"]

CODE = [
    "def fibonacci(n): return n if n < 2 else fibonacci(n-1)+fibonacci(n-2)",
    "const x = await fetch('/api/data?limit=10&page=2');",
    "SELECT * FROM users WHERE id = 42 AND name LIKE '%smith%' ORDER BY created_at DESC;",
    "HTML: <div class=\"x\">content</div><br/><a href=\"https://example.com/path?q=1#frag\">link</a>",
    "for (int i = 0; i < n; i++) { sum += arr[i] * 2.5f; }",
    "static inline uint32_t rotl(uint32_t x, int k) { return (x << k) | (x >> (32 - k)); }",
    "{\"name\": \"nomnom\", \"version\": \"0.1.0\", \"tags\": [\"metal\", \"gpu\"], \"ok\": true, \"n\": null}",
    "import numpy as np; x = np.zeros((3, 4), dtype=np.float32); print(x.shape)",
    "if __name__ == \"__main__\":\tmain(sys.argv[1:])",
    "#include <stdio.h>\n".replace("\n", "") + " int main(void) { printf(\"%d\\n\", 42); return 0; }",
    "Email: someone@example.com wrote at 2024-01-01T12:34:56Z.",
    "path/to/file.txt ../relative/dir/ /usr/local/bin/python3 C:\\Users\\name\\file.exe ~/models/x.nnq",
    "https://www.example.com:8443/a/b/c?x=1&y=two&z=%20#section-3",
    "git commit -m \"fix(tok): NFC before pre-tokenization\" && git push origin feat/tokenizer",
    "x = [i**2 for i in range(10) if i % 2 == 0]  # squares of even numbers",
    "let mut v: Vec<u32> = (0..10).map(|i| i * i).collect::<Vec<_>>();",
    "printf(\"%s: %08.3f %-5d %x\\n\", name, value, count, flags);",
    "CREATE TABLE t (id INT PRIMARY KEY, v VARCHAR(255) NOT NULL DEFAULT '');",
    "<?xml version=\"1.0\" encoding=\"UTF-8\"?><root attr='v'>&amp;&lt;&gt;</root>",
    "ERROR 404: resource not found!!! ??? ... ---(---)---[label] {{ }} || && ~= != <= >= ->",
    "upload_file() → 200 OK ✓", " CamelCase123 under_score dash-case path/to/file.txt",
    "λx.λy.x (y z) ∀ε>0 ∃δ>0 : |x−a|<δ ⇒ |f(x)−f(a)|<ε",
    "a = b + c * d / e - f % g ** h << i >> j & k | l ^ ~m",
]
IDENTS = ["foo", "bar", "baz", "qux", "count", "index", "buffer", "ptr", "len", "tok", "ids", "out", "err", "tmp", "val"]

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>",
            "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>",
            "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", "<tool_call>",
            "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
            "<|repo_name|>", "<|file_sep|>"]

FIXED = [
    "Hi!<|im_end|>", "hello <|im_end|>", "<|im_start|>user", "<|endoftext|>x", "<|im_",
    "<|im_start|>system You are a helpful assistant.<|im_end|>", "<|im_end|>", "<|endoftext|>",
    "x<|endoftext|><|endoftext|>y", "<|im_start|>assistant\r", "<|im_end|>\r", " <|im_end|> ",
    "<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>",
    "<|fim_prefix|>def f():<|fim_suffix|>    return x<|fim_middle|>    x = 1",
    "<|vision_start|><|image_pad|><|vision_end|>Describe this image.",
    "<|im_start|><|im_start|><|im_end|>", "<|im_star", "im_end|>", "<|", "|>", "<|x|>", "<|im_end|",
    "a\xa0b", "x\xa0\xa0y", "\xa0\xa0", "\xa0", "a\u2003", "\u3000\u3000x", "\u3000", "a\u3000b\u3000",
    " ", "a", "1", "中", "🎉", ".", "\t", "\r", "-", "'", "\"", "é", "ß", "Ω", "ア", "각",
    "  ", "   ", "\t\t", " \t ", "\r\r", "a\rb", "x \r y", "x  \r  y", "a\r", "\rb",
    "  leading and trailing spaces   ", "Tabs\tand    spaces   mixed.",
    "Emoji test: 🎉🌍 hello world 🐫🐫 camel.", "Mixed text with 中文 and English and émojis 🎉.",
    "Numbers: 1234567890 and 0x1A2B and 3.14159.", "Punctuation!!! ??? ... ---(---)---[label]",
    "e\u0301", "d\u0323\u0307", "d\u0307\u0323", "a\u0316\u0315", "\u212b\u2126\u1e9b\u0323",
    "\u1112\u1161\u11ab\u1100\u1173\u11af", "\u0958\u0959", "\ufb1d\ufb2a", "\u0041\u030a\u0301",
]


def sentence(words, n):
    return " ".join(R.choice(words) for _ in range(n))


def english_line():
    n = R.randint(4, 16)
    s = sentence(ENGLISH_WORDS, n)
    style = R.random()
    if style < 0.2:
        s = s.capitalize()
    elif style < 0.3:
        s = s.upper()
    elif style < 0.4:
        s = s.title()
    s += R.choice(["", ".", "!", "?", "...", ",", ";", " -", ")"])
    if R.random() < 0.3:
        s = R.choice(["", " ", "  ", "\t"]) + s
    return s


def contraction_line():
    words = [R.choice(ENGLISH_WORDS) for _ in range(R.randint(2, 8))]
    for _ in range(R.randint(1, 3)):
        words.insert(R.randint(0, len(words)), R.choice(CONTRACTIONS))
    return " ".join(words)


def slice_line(pool):
    parts = [R.choice(pool) for _ in range(R.randint(1, 3))]
    s = "".join(parts) if R.random() < 0.5 else " ".join(parts)
    if R.random() < 0.4 and len(s) > 4:
        a = R.randint(0, len(s) // 2)
        b = R.randint(a + 1, len(s))
        s = s[a:b]
    return s


def emoji_line():
    k = R.randint(1, 6)
    items = [R.choice(ALL_EMOJI) for _ in range(k)]
    if R.random() < 0.5:
        items = [R.choice(ENGLISH_WORDS) if R.random() < 0.5 else e for e in items]
    return R.choice(["", " "]).join(items) if R.random() < 0.5 else " ".join(items)


def code_line():
    s = R.choice(CODE)
    if R.random() < 0.6:
        s = s.replace(R.choice(IDENTS), R.choice(IDENTS)).replace("42", str(R.randint(0, 99999)))
    if R.random() < 0.3:
        s = "    " * R.randint(1, 4) + s
    if R.random() < 0.2:
        s = s + "\t" + R.choice(IDENTS) + "_" + str(R.randint(0, 999))
    return s


def whitespace_line():
    k = R.randint(1, 64)
    ws = " " * k
    a, b = R.choice(ENGLISH_WORDS), R.choice(ENGLISH_WORDS)
    kind = R.choice(["start", "middle", "end", "tabs", "cr", "mix"])
    if kind == "start":
        return ws + a
    if kind == "middle":
        return a + ws + b
    if kind == "end":
        return a + ws
    if kind == "tabs":
        return "\t" * R.randint(1, 8) + a + "\t" * R.randint(0, 3) + b
    if kind == "cr":
        return R.choice(["", a]) + "\r" * R.randint(1, 3) + R.choice(["", " ", "  "]) + b
    return a + R.choice([" \t", "\t ", "\r ", " \r", "\t\r\t"]) * R.randint(1, 4) + b


def number_line():
    kind = R.choice(["int", "dec", "hex", "neg", "comma", "sci", "mixed", "date"])
    d = R.randint(1, 12)
    n = "".join(R.choice("0123456789") for _ in range(d))
    if kind == "int":
        return n
    if kind == "dec":
        return n + "." + "".join(R.choice("0123456789") for _ in range(R.randint(1, 6)))
    if kind == "hex":
        return "0x" + "".join(R.choice("0123456789ABCDEFabcdef") for _ in range(R.randint(1, 8)))
    if kind == "neg":
        return "-" + n + R.choice(["", ".5", "e-3"])
    if kind == "comma":
        return "{:,}".format(int(n))
    if kind == "sci":
        return n[:1] + "." + n[1:] + "e" + R.choice(["+", "-", ""]) + str(R.randint(0, 30))
    if kind == "date":
        return "%04d-%02d-%02d %02d:%02d:%02d" % (R.randint(1900, 2100), R.randint(1, 12), R.randint(1, 28), R.randint(0, 23), R.randint(0, 59), R.randint(0, 59))
    return " ".join([n, str(R.randint(0, 100)) + "%", "$" + str(R.randint(0, 9999)) + ".99", "v" + str(R.randint(0, 9)) + "." + str(R.randint(0, 99))])


UWS = ["\xa0", "\u2003", "\u3000", "\u2009", "\u202f", "\u205f", "\u1680", "\u2028", "\u2029", "\x85", "\u2000", "\u200a"]


def uws_line():
    a, b = R.choice(ENGLISH_WORDS + CHINESE), R.choice(ENGLISH_WORDS + CHINESE)
    w = R.choice(UWS) * R.randint(1, 4)
    kind = R.choice(["start", "middle", "end", "mixed"])
    if kind == "start":
        return w + a
    if kind == "middle":
        return a + w + b
    if kind == "end":
        return a + w
    return a + w + " " + R.choice(UWS) + b + R.choice(UWS)


NFC_BASE = ["e\u0301", "a\u0308", "o\u0302", "n\u0303", "c\u0327", "u\u030a", "A\u030a", "i\u0308", "y\u0301",
            "d\u0323\u0307", "d\u0307\u0323", "e\u0323\u0302", "e\u0302\u0323", "a\u0316\u0315", "\u212b", "\u2126",
            "\u1e9b\u0323", "\u0958", "\u09dc", "\ufb1d", "\u0041\u030a\u0301", "\u03b1\u0301", "\u03c5\u0308\u0301",
            "\u1100\u1161", "\u1112\u1161\u11ab", "\uac00\u11a8", "\u1102\u1161\u11ab\u1112\u1161\u11ab", "\u0344", "\u0f73",
            "q\u0307\u0323", "\u2126\u0301", "\u1e0b\u0323", "\ufb2a", "\u212b\u0301"]


def nfc_line():
    parts = []
    for _ in range(R.randint(1, 4)):
        c = R.random()
        if c < 0.5:
            parts.append(R.choice(NFC_BASE))
        elif c < 0.8:
            parts.append(unicodedata.normalize("NFD", R.choice(GERMAN_FRENCH + GREEK + KOREAN + ["Việt Nam", "Tiếng Việt", "Ḹṝ Ǭ ǖ", "Sørén Kärlsén"])))
        else:
            parts.append(R.choice(ENGLISH_WORDS))
    return R.choice(["", " "]).join(parts)


def special_line():
    parts = []
    for _ in range(R.randint(1, 4)):
        c = R.random()
        if c < 0.4:
            parts.append(R.choice(SPECIALS))
        elif c < 0.6:
            parts.append(R.choice(ENGLISH_WORDS + NON_LATIN))
        elif c < 0.75:
            s = R.choice(SPECIALS)
            parts.append(s[:R.randint(1, len(s) - 1)])
        elif c < 0.85:
            parts.append(R.choice([" ", "  ", "\t", "\r", ""]))
        else:
            parts.append(R.choice(ALL_EMOJI + CONTRACTIONS))
    return R.choice(["", " "]).join(parts)


def long_line():
    target = R.randint(2048, 3900)
    parts = []
    size = 0
    while size < target:
        c = R.random()
        if c < 0.5:
            p = english_line()
        elif c < 0.7:
            p = R.choice(NON_LATIN)
        elif c < 0.85:
            p = code_line()
        else:
            p = R.choice([emoji_line(), number_line(), contraction_line()])
        parts.append(p)
        size += len(p.encode("utf-8")) + 1
    return " ".join(parts)


plan = [(contraction_line, 100), (lambda: slice_line(CHINESE), 120),
        (lambda: slice_line(JAPANESE), 100), (lambda: slice_line(KOREAN), 100), (lambda: slice_line(ARABIC), 60),
        (lambda: slice_line(HEBREW), 40), (lambda: slice_line(DEVANAGARI), 50), (lambda: slice_line(CYRILLIC), 80),
        (lambda: slice_line(GREEK), 40), (lambda: slice_line(THAI), 50), (lambda: slice_line(GERMAN_FRENCH), 40),
        (emoji_line, 120), (code_line, 200), (whitespace_line, 120), (number_line, 120), (uws_line, 60),
        (nfc_line, 80), (special_line, 60), (long_line, 40)]

lines = list(FIXED)
plan.insert(0, (english_line, 2000 - len(FIXED) - sum(c for _, c in plan)))
seen = set(lines)
for fn, count in plan:
    for _ in range(count):
        line = fn()
        for _retry in range(20):
            if line not in seen:
                break
            line = fn()
        seen.add(line)
        lines.append(line)
assert len(lines) == 2000, len(lines)
R.shuffle(lines)
for ln in lines:
    assert "\n" not in ln
    assert 1 <= len(ln.encode("utf-8")) <= 4096
with open(OUT, "wb") as f:
    f.write(("\n".join(lines) + "\n").encode("utf-8"))
print("corpus lines:", len(lines), "distinct:", len(set(lines)))
