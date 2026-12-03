# @pinklabshq/nomnom

Inference engine for Apple Silicon. Runs Inkling-2-Mini on a 24 GB Mac.

```bash
npm install -g @pinklabshq/nomnom
nomnom serve --model inkling-2-mini
```

This package downloads the `nomnom-darwin-arm64.tar.gz` release asset on first run and verifies its SHA-256. See the [main README](https://github.com/pinklabshq/nomnom#readme) for the server, model cache and commands.

Requires macOS 15 or later on Apple Silicon with at least 24 GB of memory. The checkpoint holds 18.9 GB on the GPU. On a 24 GB Mac the model opens with an expert cache; when the apps running leave room for every expert, the first open also prints the `sudo sysctl iogpu.wired_limit_mb=<N>` command that runs them all resident, to run once per boot. MIT licensed.
