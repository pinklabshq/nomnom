# nomnom 🍪

> om nom nom — your laptop eating a model too big for its RAM.

**nomnom** is a disk-first LLM inference engine: weights live on NVMe, and each
token streams only what it needs. Built at **PinkLabs HQ**, inspired by Fareed
Khan's *"Building Kimi K3 in C"* engineering writeup.

## Status: M0 — foundations

- [x] Bit-exact kernel core (rmsnorm, dot4, bf16 matmul): scalar + NEON paths
- [x] Weightless gate suite (runs in milliseconds, no model required)
- [x] CI on Linux x86_64 + macOS arm64
- [ ] M1 safetensors index + refuse-to-guess config reader
- [ ] M2 packed-trunk layout + streaming ring (macOS `F_NOCACHE` backend)
- [ ] M3 expert LRU cache + trace-replay simulator
- [ ] M4 mixed-precision packer ("compression with receipts")
- [ ] M5 end-to-end decode of a real open MoE model
- [ ] M6 speculative decoding + batching (amortize the trunk sweep)

## The contract

Every compute path (scalar, NEON, later AVX2/Metal) produces **byte-identical**
outputs for identical inputs. `-ffp-contract=off`, fixed i%4 accumulator
partitioning, explicit `(a0+a1)+(a2+a3)` reductions, and a cross-backend
bit-identity gate enforce this in CI. A performance change may never become an
accuracy change.

## Quickstart

```bash
make          # builds build/nomnom and build/gates
make test     # weightless gates + selftest
make bench    # bf16 matmul bandwidth + deterministic checksum
./scripts/doctor.sh
```

## License

MIT — see [LICENSE](LICENSE).
