# Evaluation text

Corpora for `nomnom ppl` (`docs/benchmarking.md` §7). Each file is plain UTF-8 and is never edited once a baseline cites it; a new version gets a new name.

| File | Contents | Source and status |
|---|---|---|
| `origin-of-species.txt` | Charles Darwin, *On the Origin of Species* (1859, first edition): the Introduction and chapters I-III, 33,258 tokens | Project Gutenberg eBook #1228, with the Project Gutenberg header, footer and license removed. Public domain (published 1859; the author died in 1882). |
| `tour-du-monde-fr.txt` | Jules Verne, *Le tour du monde en quatre-vingts jours* (1873): chapters I and II, French, 5,178 tokens | Project Gutenberg eBook #800, converted from ISO-8859-1 to UTF-8, with the Project Gutenberg header, table of contents, footer and license removed. Public domain (published 1873; the author died in 1905). |
| `sampler-c.txt` | A snapshot of this repository's `src/sample/sampler.c`, as a C code sample, 7,913 tokens | This repository's code; see [LICENSE](../../LICENSE). A frozen copy: it does not track the source file. |
| `short.txt` | The fixed corpus for KL comparisons and the serving benchmark: `origin-of-species.txt` (first 18 KB), `tour-du-monde-fr.txt`, `sampler-c.txt`, the first 8 KB of `src/model/graph.m` and of `apps/nomnom/serve.c` at commit `99b0ca2`, and 20 chat conversations sampled from q4, joined with blank lines. 88,838 bytes. | Public-domain text, this repository's code, and model output sampled by `tools/eval/make_chat_corpus.py`. Fixed; do not edit. |
