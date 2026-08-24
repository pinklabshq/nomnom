# nomnom 🍪

> om nom nom — your laptop eating a model too big for its RAM.

**nomnom** is a disk-first LLM inference engine: weights live on NVMe, and each
token streams only what it needs. Built at **PinkLabs HQ**, inspired by Fareed
Khan's *"Building Kimi K3 in C"* engineering writeup.

## Status: M1 — checkpoint ingestion

- [x] Bit-exact kernel core (rmsnorm, dot4, bf16 matmul): scalar + NEON paths
- [x] Weightless gate suite (runs in milliseconds, no model required)
- [x] CI on Linux x86_64 + macOS arm64
- [x] M1 safetensors index + refuse-to-guess config reader
  - Header-only safetensors indexer: hand-rolled JSON scan, FNV-1a lookup,
    500k tensors indexed in ~90 ms having read **zero** weight bytes
    (proved by a byte-count gate, not claimed).
  - Aligned window reads: page size from `sysconf` (16 KiB on Apple Silicon),
    last-window-past-EOF tolerated, guard paths exercised by fixtures.
  - Refuse-to-guess config reader: missing keys list **all** offenders in one
    pass; ranges validated; negative fixtures shipped.
  - Byte-level BPE tokenizer (merge keys are BYTES): BPE merge core verified
    **bit-exact vs real tiktoken cl100k_base** on 41 cases through files,
    incl. CJK / emoji ZWJ / combining marks; plus a deterministic synthetic
    vocab suite (44 cases) that runs anywhere. The per-model regex
    pre-tokenizer is fixture-supplied data for now — not yet implemented in C.
  - Caveat: green gates prove the ingestion code sound, nothing about any
    real checkpoint until one is indexed.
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
