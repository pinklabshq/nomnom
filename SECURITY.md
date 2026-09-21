# Security Policy

## Scope

nomnom runs LLM inference locally from `.nnq` artifact files. Attack surface of interest:

- Maliciously crafted `.nnq` / safetensors inputs (parser memory safety in `src/nnq/`, `src/util/`)
- The HTTP server (`src/server/`) — input validation, resource exhaustion

## Reporting a vulnerability

Please report vulnerabilities privately via [GitHub security advisories](https://github.com/pinklabshq/nomnom/security/advisories/new) for this repository. Do **not** open a public issue for security problems.

Include a description, a reproducer (ideally a crafted input file or curl command), and affected commit. You can expect an initial response within a week.

## Supported versions

Only the latest commit on the default branch is supported.
