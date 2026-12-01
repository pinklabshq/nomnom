# @pinklabshq/nomnom

Inference engine for Apple Silicon. Runs Inkling-2-Mini on a 24 GB Mac.

```bash
npm install -g @pinklabshq/nomnom
nomnom serve --model inkling-2-mini
```

This package downloads the `nomnom-darwin-arm64.tar.gz` release asset on install and verifies its SHA-256. See the [main README](https://github.com/pinklabshq/nomnom#readme) for the server, model cache and commands.

Requires macOS 15 or later on Apple Silicon with at least 24 GB of memory. The checkpoint holds 18.9 GB on the GPU; on a 24 GB Mac the first open prints the `sudo sysctl iogpu.wired_limit_mb=<N>` command that makes room, to run once per boot. MIT licensed.
