# Security Policy

## Scope

nomnom reads model files and serves HTTP requests on the local machine. These inputs are untrusted and in scope:

- **`.nnq` files**: the header, region table and tensor metadata parsed in `src/format/` and `src/util/`, and the tokenizer blob that `src/tok/` reads from the file.
- **Hugging Face checkpoints given to `nomnom convert`**: `config.json`, `model.safetensors.index.json`, the safetensors headers and data, and the tokenizer files (`tiktoken/tokenizer.model`, `tokenizer_config.json`, `generation_config.json`), parsed by `apps/nomnom/convert.c`, `src/format/hf.c`, `src/format/safetensors.c` and `src/tok/tok_build.c`.
- **The HTTP server** (`apps/nomnom/serve.c`, `apps/nomnom/http.c`): request framing and JSON parsing, input validation, and resource exhaustion.

## Reporting a vulnerability

Report vulnerabilities privately through GitHub's private vulnerability reporting: open the repository's **Security** tab and choose **Report a vulnerability** ([direct link](https://github.com/pinklabshq/nomnom/security/advisories/new)). Do not open a public issue for a security problem.

Include a description, a reproducer (ideally a crafted input file or a `curl` command) and the affected commit. Expect a first response within a week.

## Supported versions

Only the latest commit on the default branch is supported.
