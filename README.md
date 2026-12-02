# nomnom

[![License: Elastic-2.0](https://img.shields.io/badge/License-Elastic--2.0-blue.svg)](LICENSE)
[![ci](https://github.com/pinklabshq/nomnom/actions/workflows/ci.yml/badge.svg)](https://github.com/pinklabshq/nomnom/actions/workflows/ci.yml)

nomnom is an inference engine for Apple Silicon, written in C11, Objective-C and Metal. It runs transformer models directly on the GPU instead of through a general graph framework: one process, no Python at runtime.

Today the engine supports one model family, [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini): a 26.4B-parameter mixture-of-experts model with a looped core. By default it runs the official checkpoint at its own precision: bf16 dense tensors and the unembedding, and the checkpoint's NVFP4 and MXFP8 experts. `--precision compact` quantizes the rest to NVFP4 while the model opens. The model layer and kernels are built around its forward pass; support for more families is the next step.

Two commands give you an OpenAI-compatible endpoint for local agents:

```bash
nomnom pull inkling-2-mini
nomnom serve --model inkling-2-mini
```

`pull` downloads the 19.5 GB checkpoint into the Hugging Face hub cache; `serve` opens it. Later runs skip the download. To run a checkpoint you already have, pass its directory: `nomnom serve --model /path/to/checkpoint`.

## Install

Homebrew:

```bash
brew trust pinklabshq/nomnom
brew install pinklabshq/nomnom/nomnom
```

Homebrew installs a prebuilt macOS arm64 binary; no compiler is needed. To install without a package manager, download [`nomnom-darwin-arm64.tar.gz`](https://github.com/pinklabshq/nomnom/releases/latest/download/nomnom-darwin-arm64.tar.gz) from the latest release, unpack it, and put `nomnom` on your `PATH`.

Upgrade with `brew upgrade nomnom`.

Requirements: Apple Silicon, macOS 15 or later, and 16 GB of memory or more. By default `auto` opens the model with every expert resident when that fits memory, and otherwise with as large an expert cache as memory leaves; the other experts stream from the checkpoint on the SSD. No setting needs `sudo`: raising the GPU wired limit only matters for running every expert resident at official precision.

`run`, `chat`, `serve`, `ppl` and `bench` accept `--memory` (`bench` measures once per setting; `docs/benchmarking.md` §1.4):

- `auto` (the default): Full when it fits, otherwise the largest expert cache memory leaves
- `full`: every expert resident; when it does not fit, the error names the `sudo sysctl iogpu.wired_limit_mb=<N>` value that would make room until the next reboot, or how much app memory to free when the apps running leave too little RAM
- `balanced`: about 65% of the expert bytes in the cache
- `lite`: about 45%
- a number: cache size in GB, 4 or more, such as `--memory 7.5`

```bash
nomnom serve --model inkling-2-mini --memory balanced
```

`run`, `chat`, `serve`, `ppl` and `bench` also accept `--precision official|compact`. `official` (the default) runs the checkpoint's own encodings. `compact` quantizes the dense GEMV weights, the embedding, the unembedding and the MXFP8 expert layers to NVFP4 on the CPU while the model opens, which takes about 4 s on an M4 Pro and nothing is written to disk. The weights it keeps are about 4.2 GB smaller, so a Mac holds more experts in the same memory, and the four requantized expert layers stay resident. Compact computes exactly what the earlier q4 build did. Against official precision, on a 27,904-token mix of English, French, C code and chat:

| | official | compact |
|---|---:|---:|
| mean NLL (nats) | 1.3807 | 1.3914 (+0.78%) |
| perplexity | 3.978 | 4.021 |
| top-1 accuracy | 71.69% | 71.40% |
| top-1 agreement with official | | 94.4% |
| mean KL from official | | 0.037 |

```bash
nomnom run --model inkling-2-mini --memory lite --precision compact --prompt "Hello"
```

### Memory tiers

Decode speed by setting, measured on an M4 Pro with 24 GB, AC power and other apps open, at the default GPU wired limit (`nomnom bench --memory <setting>`, tg128 in tokens per second, speculative decoding off so the numbers show the per-token cost; the checkpoint's pages are dropped from the page cache before each setting, so expert misses read the SSD):

| `--memory` | official | compact |
|---|---:|---:|
| 4 | 8.2 | 12.9 |
| 6 | 11.3 | 28.1 |
| 8 | 14.5 | 38.4 |
| 10 | 19.3 | 50.7 |
| `lite` | 12.8 | 19.7 |
| `balanced` | 13.5 | 28.1 |
| `auto` | 22.4 (4.2 GB cache) | 64.7 (every expert resident) |

`auto` depends on the memory the running apps leave; on a quieter Mac official `auto` reached 29-37 tok/s with speculation on, and official Full, which needs the wired limit raised on a 24 GB Mac, decodes at about 40 with speculation on. Prompt-lookup speculation adds to all of these when the output repeats the prompt: copying text at `lite` runs at 18.6 tok/s against 10.6 without it. In cache mode a prompt runs in chunks of 2048 tokens, so a 4096-token prompt at `lite` prefills at about 330 tok/s.

Estimates for other Macs, not measured: a 16 GB Mac leaves room for about a 6 GB cache, which the table puts near 11 tok/s at official precision and 25-28 with `--precision compact`; a 32 GB Mac or larger runs official Full without changing the wired limit. A slower SSD lowers the cache rows and a GPU with less memory bandwidth lowers every row. If you run `nomnom bench --memory auto,lite,6` (add `--precision compact` for a second set) on another Mac, please post the output in an issue with the chip and memory size.

## Run

```bash
nomnom pull inkling-2-mini
nomnom serve --model inkling-2-mini
```

`pull` downloads the 19.5 GB checkpoint into the Hugging Face hub cache and prints its snapshot path; the download needs about 20 GB free. `nomnom list` shows what is cached.

`--model` accepts:

- `inkling-2-mini`
- an `org/repo` Hugging Face id
- a local checkpoint directory

The cache is the Hugging Face hub cache: `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else `~/.cache/huggingface/hub`. `HF_TOKEN` is used for gated repos.

Command options are listed when a command runs without arguments.

## Point an agent at it

The server speaks the OpenAI API on `http://127.0.0.1:8080/v1`.

| Setting | Value |
|---|---|
| Base URL | `http://127.0.0.1:8080/v1` |
| API key | any non-empty string; the server does not check it |
| Model | `inkling-2-mini` |

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Explain mixture-of-experts in two sentences."}],"max_tokens":256,"reasoning_effort":"low"}'
```

The answer is in `choices[0].message.content`; the model's reasoning is returned separately in `reasoning_content`, and function tools are returned as OpenAI `tool_calls`. `/v1/completions`, `/v1/models` and `/health` are also available.

The default bind is localhost. `--host 0.0.0.0` exposes the server to your network; it has no authentication, so only do that on a trusted network.

## Commands

| Command | What it does |
|---|---|
| `nomnom serve --model <model>` | OpenAI-compatible server on `127.0.0.1:8080` |
| `nomnom run --model <model> --prompt <text>` | Generate for one prompt |
| `nomnom chat --model <model>` | Interactive chat, one turn per line |
| `nomnom pull <model>` | Download now; prints the snapshot path |
| `nomnom list` | Cached models, sizes and snapshot paths |
| `nomnom bench --model <model>` | Prefill, time to first token and decode throughput |
| `nomnom ppl --model <model> <text>` | Perplexity over a text file |

## Why it is fast

- **The checkpoint's own precision.** Dense tensors and the unembedding stay bf16, and the experts keep their NVFP4 and MXFP8 encodings. When every expert does not fit, a bounded resident pool holds recently used experts and the rest stream straight from the checkpoint.
- **Batched prefill.** Prompt chunks of up to 512 tokens (2048 when experts stream from the cache) run as one command buffer with batched GEMM and attention kernels.
- **Speculative decode.** Prompt-lookup drafting is always on: one multi-row step verifies the drafts and the target's own next token.
- **Continuous batching.** Up to 16 requests decode in one pass over the weights; new requests join between steps.
- **Reference-checked.** A Python reference is bit-exact with HF transformers; the engine is compared at every one of the 48 layer visits, and every Metal kernel against a scalar C reference.

## Benchmarks

Inkling-2-Mini, Apple M4 Pro 24 GB, macOS 27.2, AC power, 2K context, 256 greedy output tokens, real prose prompts, each engine's speculative path enabled. nomnom runs the official checkpoint at its own precision in Full mode (18.9 GB resident, measured 2026-12-01); the other engines are the 4-bit builds of the 2026-11-28 comparison, so the rows differ in precision as well as engine. Higher is better.

| Engine | Weights | Single stream (tok/s) | Four streams (tok/s) |
|---|---|---:|---:|
| **nomnom** | official BF16 + NVFP4/MXFP8 experts, 18.9 GB | 47.7 (42.4-65.5) | 33.3 (26.6-44.4) |
| MLX-Serve 26.11.4 | oQ4e, 16.21 GB | 48.4 | 37.0 |
| oMLX 0.8.4 | oQ4e, 16.21 GB | 46.2 | 45.2 |
| llama.cpp `1f8baae` | IQ4_NL, 17.63 GB | 25.5 | 46.6 |
| MLX-LM 0.32.3 | affine 4-bit, 17.33 GB | 24.4 | 19.5 |

The four-stream figure is wall-clock throughput including prefill, measured in Full mode. With 18.9 GB of weights resident, a 24 GB Mac has about 5 GB left for everything else, and four 700-900-token prompts queued at once took up to 26 s to first token. Measured without the prefill, the decode steps of four streams run at 78.4 tok/s in total (`nomnom bench --streams 4`).

On the synthetic protocol, `nomnom bench` measures `pp512` 579.2 and 558.0 tok/s and `tg128` 41.0 and 39.6 tok/s in two runs. Decoding always speculates, and on random token ids it accepts 17 of 40 drafts. On a prompt that asks for a passage to be copied, the drafter's acceptance rises to 90% and decoding reaches 58.8 tok/s. Logits match the former container build of the same official weights exactly: KL 0 and identical NLL over 27,904 positions.

Protocol, per-run spread, memory flags, failed loads and raw records: [bench/results/](bench/results/) and [docs/benchmarking.md](docs/benchmarking.md).

## How it works

1. `nn_model_open` maps the checkpoint's shards and wraps the tensors the graph reads in no-copy Metal buffers; a residency set keeps them on the GPU.
2. A token makes 48 layer visits. Local-attention visits keep a 1024-row ring; global visits keep every position.
3. A prompt runs in chunks of up to 512 tokens (2048 in cache mode), one command buffer per chunk. A decode step is one command buffer with one serial compute encoder, and routing stays on the GPU.
4. Prompt-lookup speculative decoding verifies up to 16 rows, the drafts plus the target's own pick, in one multi-row step; a rejected tail is rolled back.

[docs/architecture.md](docs/architecture.md) covers the request path, memory and limits; [docs/kernels.md](docs/kernels.md) covers the kernels.

## Limits

- Text only. The engine never makes the vision tower resident, and the server rejects image and audio inputs.
- Contexts up to 32,768 tokens.
- Up to 16 sequences per decode step; the server decodes 16 requests together and queues the rest.
- Apple Silicon and macOS 15 or later only.
- Two precisions: the checkpoint's own (bf16 dense tensors and the unembedding, NVFP4 and MXFP8 experts) and `compact`, NVFP4 quantized at open. There is no other quantization.
- No speculative decoding with the model's bundled MTP drafter yet; prompt lookup is the implemented path.
- The C API is pre-1.0 and may change.

## C API

The CLI is built on `build/libnomnom.a`, whose API is declared in [`include/nomnom/nomnom.h`](include/nomnom/nomnom.h). `nn_model_open` opens a checkpoint directory, `nn_ctx_new` creates a sequence, and `nn_generate` streams tokens through a callback. Link with `-framework Metal -framework Foundation -framework IOKit`.

## Development

From a checkout, for contributors:

```bash
make          # build/nomnom and build/libnomnom.a
make install  # optional; PREFIX=$HOME/.local keeps it local
make test     # kernel coverage gate, then every test program
make check    # test, mutation pass, then the suite under ASan and UBSan
make fmt      # clang-format (brew install clang-format)
```

The build needs Xcode Command Line Tools; they are only needed for building from source, not for the Homebrew install.

The Python reference tooling is only for tests and fixture generation:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Tests skip when the tooling or the real model is missing. See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Opening a model, context state, prefill and decode, memory, limits |
| [docs/inkling2.md](docs/inkling2.md) | The Inkling-2-Mini text forward pass, checked against HF transformers |
| [docs/kernels.md](docs/kernels.md) | The Metal kernels, their numerics and ABI conventions |
| [docs/multirow.md](docs/multirow.md) | Multi-row decode: several sequences or consecutive tokens in one pass |
| [docs/testing.md](docs/testing.md) | Test tiers, tolerances, mutation testing, fixtures |
| [docs/benchmarking.md](docs/benchmarking.md) | Benchmark protocol and the comparison with other engines |

## Security

Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE).
