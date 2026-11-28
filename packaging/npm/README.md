# @pinklabshq/nomnom

Inference engine for Apple Silicon. Runs Inkling-2-Mini on a 24 GB Mac.

```bash
npm install -g @pinklabshq/nomnom
nomnom serve --model inkling-2-mini
```

This package downloads the `nomnom-darwin-arm64.tar.gz` release asset on first run and verifies its SHA-256. See the [main README](https://github.com/pinklabshq/nomnom#readme) for the server, model cache and commands.

Requires macOS 15 or later on Apple Silicon with at least 24 GB of memory. Licensed under the Elastic License 2.0.
