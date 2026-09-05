#!/usr/bin/env python3
"""Generate tests/fixtures/tok_corpus.txt: 2000 deterministic multilingual lines."""
pools = [
    ["The capital of France is Paris.", "Machine learning models process tokens.",
     "Write a haiku about the sea.",
     "def fibonacci(n): return n if n < 2 else fibonacci(n-1)+fibonacci(n-2)",
     "const x = await fetch('/api/data?limit=10&page=2');",
     "ERROR 404: resource not found!!!", "Tabs\tand    spaces   mixed.",
     "Emoji test: 🎉🌍 hello world 🐫🐫 camel.", "HTML: <div class=\"x\">content</div>",
     "Email: someone@example.com wrote at 2024-01-01."],
    ["法国的首都是巴黎。", "机器学习模型处理标记。", "写一首关于海的俳句。", "你好，世界！"],
    ["フランスの首都はパリです。", "機械学習モデルはトークンを処理します。"],
    ["프랑스의 수도는 파리입니다.", "기계 학습 모델은 토큰을 처리합니다."],
    ["Столица Франции - Париж.", "Модели машинного обучения обрабатывают токены."],
    ["Die Hauptstadt von Frankreich ist Paris.", "Maschinelles Lernen verarbeitet Tokens."],
    ["عاصمة فرنسا هي باريس."],
    ["Mixed text with 中文 and English and émojis 🎉.", "  leading and trailing spaces   ",
     "multiple\nlines\nin one", "Numbers: 1234567890 and 0x1A2B and 3.14159.",
     "Punctuation!!! ??? ... ---(---)---[label]", "a", "1", " ", "   ",
     " CamelCase123 under_score dash-case path/to/file.txt", "upload_file() → 200 OK ✓",
     "SELECT * FROM users WHERE id = 42;",
     "<|im_start|>special tokens appear in text<|im_end|>",
     "Ünïcödé: naïve café résumé", "Ωμέγα όνομα", "Колgioпедія"],
]
out = []
idx = [0] * len(pools)
for i in range(2000):
    k = (i * 7 + i // len(pools)) % len(pools)
    pool = pools[k]
    line = pool[idx[k] % len(pool)]
    idx[k] += 1
    out.append(line if line else " ")
open("tests/fixtures/tok_corpus.txt", "w").write("\n".join(out) + "\n")
print("corpus lines:", len(out))
