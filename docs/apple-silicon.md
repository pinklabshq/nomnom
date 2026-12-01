# Apple silicon notes

This file collects what is publicly known, and what this machine reports, about the M4 Pro memory system, GPU core, Metal 4 and OS behaviour that matter for a batch-1, memory-bandwidth-bound decoder. Everything here is either **published or claimed** (with a numbered source, full URL and access date in [Sources](#sources)) or **read from this machine** (with the exact command); nothing in it is our own benchmark, and section 10 is left empty for the probes.

## 0. What this machine reports

All commands below were run on 2026-11-25. Quoted lines are verbatim except for whitespace.

`sw_vers`:

```
ProductName:            macOS
ProductVersion:         27.2
BuildVersion:           26B123
```

`system_profiler SPDisplaysDataType SPHardwareDataType`:

```
Chipset Model: Apple M4 Pro
Type: GPU
Total Number of Cores: 20
Metal Support: Metal 4
Resolution: 3456 x 2234 Retina

Model Name: MacBook Pro
Model Identifier: Mac16,7
Chip: Apple M4 Pro
Total Number of Cores: 14 (10 Performance and 4 Efficiency)
Memory: 24 GB
```

`sysctl -a 2>/dev/null | grep -i -E '^hw\.|iogpu|machdep.cpu'` (selected lines):

```
machdep.cpu.brand_string: Apple M4 Pro
hw.memsize: 25769803776
hw.memsize_usable: 25066602496
hw.ncpu: 14
hw.physicalcpu: 14
hw.perflevel0.physicalcpu: 10
hw.perflevel1.physicalcpu: 4
hw.pagesize: 16384
hw.pagesize32: 16384
hw.cachelinesize: 128
hw.tbfrequency: 24000000
hw.perflevel0.l1icachesize: 196608
hw.perflevel0.l1dcachesize: 131072
hw.perflevel0.l2cachesize: 16777216
hw.perflevel0.cpusperl2: 5
hw.perflevel1.l1icachesize: 131072
hw.perflevel1.l1dcachesize: 65536
hw.perflevel1.l2cachesize: 4194304
hw.perflevel1.cpusperl2: 4
iogpu.wired_limit_mb: 0
iogpu.dynamic_lwm: 1
debug.iogpu.metal4_disable_async_mapping: 0
```

`ioreg -l | grep -i -E 'gpu-core-count|"agx|num_cores|gpu_core' | head -40` and `ioreg -rc IOAccelerator`:

```
"gpu-core-count" = 20
"IOClass" = "AGXAcceleratorG16X"
GPUConfigurationVariable = {"num_gps"=8,"kickid_qid_shift"=40,"is_sksm"=1,
  "usc_gen"=3,"kickid_qid_mask"=127,"num_cores"=20,"num_mgpus"=2,
  "gpu_gen"=16,"core_mask_list"=(1023,1023),"gpu_var"="S","num_frags"=20}
```

The same registry contains 16 GPU P-state entries, `agx-p0-min-{dcs,soc,afr}-state` through `agx-p15-min-{dcs,soc,afr}-state`.

| Fact | Value | Where it comes from |
|---|---|---|
| SoC | Apple M4 Pro, `J616s` | `sysctl` (`hw.targettype`, `machdep.cpu.brand_string`) |
| Model | MacBook Pro `Mac16,7`, built-in 3456 x 2234 display | `system_profiler SPHardwareDataType SPDisplaysDataType` |
| CPU | 14 cores: 10 performance in clusters of 5, 4 efficiency in one cluster; no SMT | `sysctl` (`hw.ncpu`, `hw.perflevel*`) |
| CPU caches | P-core L1I 192 KiB, L1D 128 KiB, L2 16 MiB per 5-core cluster; E-core L1I 128 KiB, L1D 64 KiB, L2 4 MiB | `sysctl` (`hw.perflevel*`) |
| GPU | 20 cores in 2 partitions of 10 (`num_mgpus` 2, `core_mask_list` 1023,1023) | `ioreg` `IOAccelerator` |
| GPU family | `AGXAcceleratorG16X`, `gpu_gen` 16; Apple9 per Apple's table | `ioreg`; [S3] |
| Metal | Metal 4 reported by the OS | `system_profiler SPDisplaysDataType` |
| Memory | 25,769,803,776 bytes = 24 GiB total; 25,066,602,496 bytes usable | `sysctl` (`hw.memsize`, `hw.memsize_usable`) |
| Page and line | 16,384-byte VM page; 128-byte cache line | `sysctl` (`hw.pagesize`, `hw.cachelinesize`) |
| GPU wired limit | `iogpu.wired_limit_mb = 0` (automatic), `iogpu.dynamic_lwm = 1` | `sysctl` |
| Timebase | 24 MHz | `sysctl` (`hw.tbfrequency`) |

`num_mgpus = 2` with `core_mask_list = (1023,1023)` means two 10-core masks, i.e. the 20-core GPU is two 10-core partitions. This matters for probe H1: an SLC or L2 that is per-partition would produce a knee at half the chip's working set.

## 1. DRAM

| Property | Value | Confidence and source |
|---|---|---|
| Spec bandwidth | 273 GB/s | Apple states 273 GB/s for M4 Pro [S1] |
| Capacity options | 24, 48 or 64 GB unified | Apple [S1] |
| Type | LPDDR5X-8533 (8533 MT/s) | Third-party spec page, not Apple [S29] |
| Bus width | 256-bit | Third-party spec page, not Apple [S29] |
| Arithmetic check | 8533 MT/s x 32 B = 273.1 GB/s | Computed; matches Apple's 273 GB/s |

Apple publishes only the bandwidth and capacity. It does not publish DRAM type, bus width, channel count, rank or the memory vendor for M4 Pro. The 256-bit figure is consistent with the arithmetic (8,533,000,000 transfers/s x 32 bytes = 273.1 GB/s) but should be treated as third-party.

On this machine the OS sees 24 GiB total and 23.35 GiB usable (`25,066,602,496 / 2^30`). The 703,201,280-byte difference is reserved before the OS can use it as ordinary memory; how much of that is firmware versus GPU reserve is not public.

## 2. System level cache (SLC)

Apple's CPU Optimization Guide (v4.0) has a table for the chip-wide last-level cache it calls the Memory Cache, which is the structure everyone else calls the SLC [S16][S17]. The relevant entries, as transcribed from that guide's cache tables:

| Chip | SLC | Associativity | Line |
|---|---|---|---|
| M4 | 8 MiB | 16-way | 128 B |
| M3 Pro | 12 MiB | 16-way | 128 B |
| M1 Pro, M2 Pro, **M4 Pro** | **24 MiB** | **12-way** | **128 B** |
| M1 Max, M2 Max, M3 Max, M4 Max | 48 MiB | 12-way | 128 B |
| M1 Ultra, M2 Ultra, M3 Ultra | 96 MiB | 12-way | 128 B |

The 8 MiB figure for the plain M4 is independently confirmed by a peer-reviewed M4 cache study, which also gives 128-byte lines [S20]. The 24 MiB entry for M4 Pro comes from Apple's guide but is second-hand here because the guide needs a developer login [S17].

What the sources say about the SLC's role:

- Apple describes the GPU as sitting behind "a hierarchy of caches, including the GPU last level cache that services all GPU memory traffic" [S4]. On Apple silicon that last-level cache is the SLC.
- The M4 study describes the SLC as "a global coherence point for CPU clusters, the GPU, and other co-processors", non-inclusive for CPU caches and inclusive for GPU caches [S20]. Whether lines a CPU core has just read are then served to the GPU from the SLC is not stated; probe H4 measures it.
- Measured SLC latency on M2 Pro was 234 ns from the GPU, versus more than 342 ns to DRAM at a 128 MB working set [S28]. This is M2 Pro, not M4 Pro.

Not published: SLC bandwidth from the GPU, the fraction of the 24 MiB usable by the GPU at once, whether the SLC is partitioned per 10-core GPU partition, and replacement policy details. The M4 study found that random access reached only 4.17 MiB of the nominal 8 MiB, about 52% effective capacity [S20], so nominal size is not usable size.

## 3. GPU core

### 3.1 Configuration and clock

| Property | Value | Source and generation |
|---|---|---|
| Cores | 20, in two partitions of 10 | machine `ioreg`; Apple confirms "up to 20 cores" [S1] |
| Max clock | 1,578 MHz, software state P10 | Measured with `powermetrics` on an M4 Pro 20-core GPU under Blender load [S18] |
| Low Power clock cap | 1,056 MHz, states P4-P5 | Same measurement [S18] |
| DVFS states | `p0` through `p15` in the IOAccelerator registry | machine `ioreg`; the P-state to clock mapping is not documented |
| ALUs per core | 128 | Turner attributes this to Apple's description [S13]; 20 x 128 = 2,560 matches third-party counts [S29] |
| FP32 peak, computed | 2,560 lanes x 2 FLOP x 1.578 GHz = 8.08 TFLOP/s | Computed from the two rows above; assumes one FMA per lane per cycle |

1,578 MHz is the only clock figure with a measurement behind it. Spec aggregators repeat the same number [S29], but Apple does not publish a GPU clock. A sustained decode clock below 1,578 MHz is possible and is what probe H6 measures.

### 3.2 ALU pipelines

Apple's description of the family 9 shader core (M3, A17 Pro, and by family number M4) is qualitative but specific [S4]:

- The core has separate execution pipelines for FP32, FP16 and integer instructions, plus memory pipelines.
- Instructions from all three data types can execute in parallel "to a greater degree than ever before", for "up to 2x ALU performance compared to prior Apple GPUs".
- Reaching that extra parallelism requires instructions from multiple SIMD groups, so it depends on occupancy.

The per-cycle numbers below are Turner's measurements on Apple7/Apple8 (M1, M2), not on Apple9. They are the best public per-pipeline figures and should be treated as a starting point, not as M4 numbers.

| Pipeline | Throughput per core-cycle | Source |
|---|---|---|
| FP32 FMA | 256 FLOP (128 FMA lanes) | [S13] |
| FP16 FMA | 256 FLOP (128 FMA lanes) | [S13] |
| FP32 add | 64 ops | [S13] |
| FP16 add | 128 ops | [S13] |
| I32 add | 128 ops | [S13] |
| I32 multiply | 32 ops | [S13] |
| I32 bitwise | 128 ops | [S13] |
| I32 shift | 32 ops | [S13] |

Turner's model of issue is four schedulers per core, each dispatching one instruction from one SIMD group per cycle, with single-, dual- and quad-dispatch modes depending on ILP and data width [S13]. On Apple7/8, FP16 and FP32 pipelines could not simply co-issue at will; the family 9 change is that FP32, FP16 and integer work from different SIMD groups overlaps more [S4]. Whether a particular mixed FP32/FP16/int decode kernel actually co-issues on M4 is probe H3.

`simdgroup_matrix` is the in-shader matrix path: 8x8 tiles of `half`, `bfloat` or `float`, executed cooperatively by a SIMD group, available since Metal 2.3 [S2]. Turner measured roughly 102 matrix FFMAs per core-cycle for 16-bit on A15/M1-class hardware [S13]. On M4 this runs on the ordinary ALU pipelines; the dedicated matrix hardware ("neural accelerators") is M5-only, and Metal Performance Primitives fall back to shader implementations on older GPUs [S32].

There is no public ISA document for Apple GPUs. The most complete public work is Dougall Johnson's `applegpu`, which documents the G13 (M1) instruction set and provides a disassembler, assembler and emulator [S15]; the repository's `metal-tt` path is how it disassembles code compiled by Apple's toolchain. Asahi's AGX notes cover the kernel interface, not the ISA [S14]. H12 therefore has to disassemble our own kernels rather than read a vendor manual.

### 3.3 Threads, registers, threadgroup memory

| Limit | Value | Source |
|---|---|---|
| SIMD width | 32 threads in Turner's disassembly and benchmarks; Apple does not publish a number | [S13]; query `threadExecutionWidth` at runtime |
| Max threads per threadgroup | 1,024 for Apple7 through Apple11 | [S3] |
| Max threadgroup memory per threadgroup | 32 KB for Apple2 through Apple11 | [S3] |
| Threadgroup memory alignment | 16 B | [S3] |
| Register file | about 208 KB per core on Apple7/8 | [S13] |
| L1 data cache | 8 KB per core on M1 and M2 Pro | [S13][S28] |
| L1 instruction cache | 12 KB per core on Apple7/8 | [S13] |
| L2 | 1 MB on M1, 3 MB on M2 Pro (Chips and Cheese); 768 KB on M1 and about 1.5 MB on M2 (Turner) | [S28][S13] |

The two L2 figures disagree because the methods differ, and neither source covers Apple9. Apple publishes none of these for M4 or M4 Pro. The register-file figure in particular is pre-Dynamic-Caching: since family 9 the register file is a cache, not a fixed allocation [S4], so 208 KB is not a hard occupancy bound on M4.

The 32 KB threadgroup limit is an API limit, not the size of the physical pool. Under Dynamic Caching the physical storage behind threadgroup, tile, stack, buffer and register data is shared [S4].

## 4. Dynamic Caching (family 9 and later)

Apple introduced the feature with M3 and A17 Pro, both family 9; M4 is also family 9 [S3][S4].

Before family 9, a SIMD group had to allocate registers for its maximum register usage at any point in the shader, and held that allocation for its whole lifetime. That maximum, not the average, set how many SIMD groups could run [S4].

On family 9 [S4][S5]:

- Registers are allocated and deallocated dynamically over the SIMD group's lifetime, according to what each part of the program actually uses.
- The register file becomes a cache rather than permanent storage, so more registers can be live than fit on chip at once.
- Threadgroup memory, tile memory, stack and buffer data are also treated as cache, and all of them share fewer, larger on-chip caches instead of separate fixed partitions.
- If the working set still exceeds on-chip storage, an occupancy manager lowers occupancy to keep data on chip rather than spill.

Consequences for a decoder:

- Occupancy is not predictable from static register count alone. A kernel with a large but brief register peak can run at higher occupancy than the pre-M3 rule would allow.
- Threadgroup memory competes with registers, stack and buffer cache for the same physical storage. A kernel that uses 32 KB of threadgroup memory per group may reduce buffer-cache residency for the weights it streams.
- The hardware can silently lower occupancy to protect the cache. Xcode exposes this as the Occupancy Manager Target counter [S5], which is probe H7.
- Apple calls the M5 version "second generation dynamic caching" [S32], which makes the M3/M4 feature the first generation. No public document gives the size of the on-chip pool on M4.

## 5. GPU MMU

The public description comes from Asahi Linux's reverse engineering of M1/M2, not from Apple and not from M4 [S14]:

- The GPU MMU is the UAT (Unified Address Translator). It is "essentially the ARM64 MMU" and uses identical page tables; the GPU firmware coprocessor uses the same tables as its TTBR0/TTBR1.
- GPU virtual addresses are 40 bits, sign-extended to 64.
- "Pages are always 16K."
- There are up to 16 contexts, each with kernel and user page-table bases; macOS reserves context 0 for the kernel.
- All memory is coherent as far as the Asahi work can tell; they had not used a cache-management instruction.

Those facts are for G13/G14-class GPUs. The machine here is `G16X` (`gpu_gen` 16); no public document confirms that G16 keeps 16 KB pages, 40-bit VAs or 16 contexts.

What Metal adds on top [S2]:

- Device-address-space memory has **threadgroup** coherence by default. A store is guaranteed visible only to threads in the same threadgroup unless it is declared `coherent(device)` (Metal 3.2 and later) or synchronized through a device-scope fence.
- `atomic_thread_fence(mem_flags, memory_order, thread_scope)` exists on Apple silicon from Metal 3.2, with scopes `thread`, `simdgroup`, `threadgroup` and `device`.
- `threadgroup_barrier` and `simdgroup_barrier` are execution and memory barriers; the Metal 4.1 variants take an explicit memory order and scope.

For probe H4 this is the important part: a GPU write to a buffer that the CPU will read needs a device-scope fence or a `coherent(device)` declaration to be ordered; "unified memory" alone does not make it visible.

TLB geometry for the GPU is unpublished. On the CPU side, Apple's guide gives a 3,072-entry L2 TLB for P-cores from M1 through M4, and jia.je measured 3,072 entries on an M4 P-core; the E-core guide value is 2,048 but the measurement was 1,024 [S16]. Those are CPU numbers and do not transfer to the GPU. Xcode reports MMU utilization and an MMU limiter for GPU work, and warns that a limiter much above utilization means TLB misses and thrashing [S5]; that is the observable probe H2 and H7 use.

## 6. Metal 4

Availability:

- Metal 4 runs on M1 and later and A14 and later [S6].
- Apple's feature table lists the M4 series as "Metal 3 & 4", Apple family 9 [S3].
- This machine reports "Metal Support: Metal 4" from `system_profiler`.

Command model [S6][S8]:

- `MTL4CommandQueue`, `MTL4CommandBuffer` and `MTL4CommandAllocator` replace the Metal 3 queue/buffer pair. Command buffers are independent of the queue, so they can be encoded in parallel; the allocator owns their backing memory.
- `MTL4ComputeCommandEncoder` is one unified encoder for compute dispatches, blits and acceleration-structure commands. It replaces the separate compute, blit and acceleration-structure encoders [S7].
- Resources are bound through `MTL4ArgumentTable` rather than per-draw bind points.
- `MTLResidencySet` names the allocations that must be resident; a set is attached to a queue and applies to command buffers committed to it [S6][S10].
- Placement sparse buffers and textures let an app map pages from a placement heap at runtime [S6].

Synchronization:

- Metal 4 assumes concurrency. Apple's description is "concurrency by default" and Metal 4 barriers provide "low overhead, stage-to-stage synchronization" [S6].
- Metal 4 resources are untracked: the framework does not insert hazards for you, and stages that can touch the same resource concurrently must be ordered explicitly [S8].
- Three barrier forms exist on `MTL4CommandEncoder` [S9]:
  - `barrier(afterEncoderStages:beforeEncoderStages:visibilityOptions:)` orders commands inside one encoder.
  - `barrier(afterQueueStages:beforeStages:visibilityOptions:)` is a consumer barrier: later work in this encoder and future encoders on the queue wait for earlier queue work.
  - `barrier(afterStages:beforeQueueStages:visibilityOptions:)` is a producer barrier: later encoders wait for work already encoded here.
- All three methods take a `visibilityOptions` argument [S9]; this note does not assert its exact cache-flush semantics beyond what Apple documents for each method.
- The barrier methods order work, not other barriers: Apple states that two barriers do not combine through a shared stage unless work in that stage runs between them [S9].
- Fences (`updateFence` / `waitForFence`) remain available for narrower dependencies between specific encoders [S9].

Cost: Apple calls the barrier API low overhead but publishes no cycle, microsecond or throughput number for a barrier, for a queue barrier versus a fence, or for concurrent dispatch on M4 [S6][S9]. Probe H5 has to measure it.

Machine learning:

- `MTLTensor` is a multi-dimensional resource for ML workloads [S11].
- `MTL4MachineLearningCommandEncoder` encodes model inference in the same command buffers as compute and render, and supports the same barriers [S6].
- Metal Performance Primitives (`mpp::tensor_ops`) provide `matmul2d` and `convolution2d` inside Metal shaders, available from Metal 4 [S2][S12].
- On M4 those tensor ops run as shader code: the dedicated matrix hardware is in M5, and Apple states that on older GPUs without neural accelerators TensorOps "falls back to optimized shader implementations" [S32]. This is relevant to H3: MPP is not a way around the ALU pipelines on this machine.

The API limits do not change: 1,024 threads per threadgroup and 32 KB of threadgroup memory for Apple9 [S3].

## 7. DVFS and thermals

Measured behaviour on an M4 Pro 20-core GPU (Mac mini, macOS 15.2, Blender 4.3 Metal renders, `powermetrics` at 0.1 s) [S18]:

| Mode | GPU clock | Software state | GPU power | Render performance |
|---|---|---|---|---|
| Automatic | 1,578 MHz | P10 requested and delivered | about 20 W | baseline |
| High Power | 1,578 MHz | P10 | about 20 W, overlapping Automatic | "almost identical" |
| Low Power | 1,056 MHz (67%) | P4-P5 | about 6 W (32% of Automatic) | 65-71% of baseline |

Also from that run: maximum GPU power in any 0.1 s sample was 25.3 W, and active residency was 100% in all three modes [S18]. The 1,578 MHz figure is the maximum observed, not a guaranteed sustained clock.

High Power Mode does not raise the clock by itself. Apple describes it as allowing the fans to run at higher speed so that "additional cooling capacity may allow the system to deliver higher performance in very intensive workloads" [S19]. On the M4 Pro Mac mini it produced no measurable GPU frequency or power change in short renders, only more fan noise [S18]. This machine is a MacBook Pro with an M4 Pro, which is on Apple's supported list [S19].

No public source gives a sustained-load clock curve for this machine, a junction-temperature throttle point, or memory-clock DVFS states. The `agx-p0` through `agx-p15` entries on this machine show that the driver models 16 GPU states, but not which clock each maps to. Probes H6 and H11 measure the decode-time clock and the long-run steady state.

## 8. Published LLM decode efficiency

Decode reads every active weight once per token, so tokens/s is bounded by achieved bandwidth divided by bytes read per token. The published numbers below are achieved fractions of a stated peak or of a measured copy ceiling.

| Hardware | Runtime and model | Reported efficiency | Source |
|---|---|---|---|
| M2 Ultra, 76-core GPU, 800 GB/s | MLX, Qwen3-8B 4-bit | 85% of 800 GB/s during decode | [S22] |
| M3 Ultra, 819 GB/s | MLX 0.31.1, Mistral-7B 4-bit | 62-81% after counting KV reads; 81% at 4K context; raw array copy 82% | [S23] |
| M3 Max, 400 GB/s | MLX, six dense Qwen2.5 4-bit models, 0.5B-32B | 75-91% for 3B-7B; 77-78% for 14B and 32B; 36% at 0.5B | [S24] |
| M1, 8-core GPU, 68.25 GB/s spec | llama.cpp and mlx_lm, Gemma-4 12B at about 4.9 bpw | 93-97% of a measured 61.4 GB/s ceiling, which is 90% of spec | [S25] |
| Apple Silicon, llama.cpp profiling (M2 Ultra context) | Llama 70B, several quantizations | about 85% of theoretical peak bandwidth, citing Hübner et al.; LM head read reached 471 GB/s | [S21] |
| M4 Max, 546 GB/s | PyTorch MPS device-copy calibration | 396.7 GB/s, 73% of spec (the 380.1 GB/s next to it in the same paper is a CUDA GPU) | [S1][S26] |
| M4 Pro, 273 GB/s | CPU STREAM triad, 10 threads | 225.5 GB/s, i.e. 82.6% of spec; CPU-side, not GPU decode | [S27] |

What the pattern says:

- Large dense models land at 75-91% of spec on M-series GPUs; small models do not, because fixed per-token work (norms, attention, launch overhead) is not amortised. The 0.5B row at 36% is the clear example [S24].
- The measured copy ceiling is below spec: 82% on M3 Ultra [S23], 90% of spec on M1 [S25], 70-73% on M4 Max [S26]. A decode kernel cannot exceed the copy ceiling for long, so "fraction of spec" and "fraction of achievable" are different denominators.
- M4 Pro has no published GPU decode fraction that this search found. The 82.6% CPU STREAM number [S27] is an upper reference for the memory system, not a decode result.
- KV cache reads add to bytes per token as context grows. The M3 Ultra numbers improve from 62% at 256 tokens to 81% at 4K once KV reads are counted in the denominator [S23]; the same accounting issue applies to any short-context claim.

## 9. Open questions to probes

Each row is an unknown from sections 1-8 and the probe that resolves it. Probe names are fixed.

| # | Unknown | Probe |
|---|---|---|
| 1 | Where the L1, L2 and SLC knees are for this GPU, and what bandwidth and latency each level delivers to a compute kernel | **H1 cache hierarchy sweep** (bandwidth and latency versus working set: L1/L2/SLC knees) |
| 2 | Whether the 24 MiB SLC is usable by the GPU in full, and whether it is split across the two 10-core partitions | **H1 cache hierarchy sweep** |
| 3 | Whether scattered 1.5-4.5 MB reads pay a page-walk or TLB cost, and whether 16 KB alignment matters | **H2 access pattern and MMU cost** (scattered 1.5-4.5 MB chunks versus sequential, dispatch-size ramp, 16 KB alignment) |
| 4 | Whether a better access order (larger contiguous runs, aligned chunks) recovers bandwidth on real weight layouts | **H2 access pattern and MMU cost** |
| 5 | Whether FP32, FP16 and integer instructions co-issue on M4, and what dequantisation costs per weight byte | **H3 ALU pipes and weight-decode cost** (FP32/FP16/int co-issue, decoder throughput) |
| 6 | Whether the texture path's `simdgroup_matrix` or MPP fallback beats scalar ALU decode | **H3 ALU pipes and weight-decode cost** |
| 7 | Whether CPU-touched lines are found in SLC by the GPU, and how long a GPU write takes to become visible to the CPU | **H4 CPU-SLC-GPU interaction** (CPU-warmed lines read by GPU, GPU-to-CPU progress visibility, CPU traffic interference) |
| 8 | How much CPU background traffic (tokeniser, HTTP, sampling) steals from decode bandwidth | **H4 CPU-SLC-GPU interaction** |
| 9 | The cost of a Metal 4 encoder barrier, a queue barrier, a fence and a dispatch, at the command-buffer sizes a decoder uses | **H5 Metal 4 dispatch and barrier costs** |
| 10 | Whether concurrent dispatch inside one `MTL4ComputeCommandEncoder` can overlap weight streaming with attention or sampling work | **H5 Metal 4 dispatch and barrier costs** |
| 11 | The GPU clock and P-state actually delivered during a decode loop, and whether it stays at 1,578 MHz | **H6 DVFS during decode** (`powermetrics`) |
| 12 | Which hardware limiter dominates decode: ALU, FP16, buffer read, SLC, MMU, shader launch or occupancy manager | **H7 hardware counters and limiters** (`xctrace`) |
| 13 | Whether the limiter profile changes between prefill and decode, and between quantisation formats | **H7 hardware counters and limiters** |
| 14 | Whether weights placed in textures get lossless compression, and how much bandwidth that saves versus buffers. Apple applies lossless compression to qualifying textures on Apple5 and later and disables it when usage includes `unknown`, `shaderWrite` or `pixelFormatView` [S30]; buffers are not covered by it | **H8 texture lossless compression** |
| 15 | How much of the 24 GiB can actually be wired for the GPU, and whether raising `iogpu.wired_limit_mb` changes residency or bandwidth. Apple exposes a `recommendedMaxWorkingSetSize` threshold for keeping full performance [S31] | **H9 wired memory limit** (`iogpu.wired_limit_mb`) |
| 16 | How compressible the weight stream is (entropy per block, repeated exponents, zero runs), and whether compression could cut bytes per token | **H10 weight entropy** |
| 17 | Whether the clock falls over minutes of decode, and what the steady-state tokens/s is | **H11 sustained thermals** |
| 18 | The exact instruction mix and scheduling of a decode kernel: loads, waits, ALU issue slots, register pressure | **H12 ISA visibility** |

Two of these are prerequisites rather than optimisations: H1 fixes the denominator for every later bandwidth claim, and H7 explains any gap that H1 and H2 do not.

## 10. Measurements on this machine

Each result names its probe, command and date. All were taken on AC power with `powermode 2` and no thermal warning, under the GPU lock, on 2026-11-25.

### 10.1 Cache hierarchy (H1)

`build/cacheprobe` (`bench/probes/cacheprobe.m`): read bandwidth of 160 threadgroups of 256 threads rereading a working set of the given size, and the latency of one dependent load chain (one thread) and of 32 chains (one simdgroup) over 128-byte-spaced slots.

| Working set | GB/s | ns, 1 chain | ns, 32 chains |
|---|---:|---:|---:|
| 128 KB | 1,037 | 58.4 | 68.5 |
| 180 KB | 1,333 | 59.0 | 68.2 |
| 256 KB | 1,752 | 87.8 | 132.3 |
| 512 KB | 2,645 | 111.8 | 142.0 |
| 1 MB | 1,388 | 118.8 | 144.2 |
| 4 MB | 1,729 | 160.6 | 145.4 |
| 5.66 MB | 2,152 | 178.9 | 152.7 |
| 8 MB | 731 | 297.1 | 242.0 |
| 11.3 MB | 518 | 336.8 | 318.6 |
| 16 MB | 351 | 337.8 | 354.5 |
| 22.6 MB | 284 | 338.1 | 363.3 |
| 32 MB | 266 | 340.2 | 365.9 |
| 128 MB | 259 | 363.3 | 390.4 |
| 512 MB | 254 | 453.1 | 464.5 |

- A first level with 58 ns load-to-use latency holds working sets up to about 180 KB per core, far more than the 8 KB L1 published for M1/M2 (section 3). That fits Dynamic Caching, where L1 takes the part of the core's on-chip memory that registers and threadgroup memory do not use (section 4); a kernel with many live registers will see less.
- A second level of about 6-8 MB (the GPU L2) serves 110-180 ns loads and 1.4-2.2 TB/s; the knee falls between 5.66 and 8 MB.
- Between 8 and about 24 MB, bandwidth steps down 731, 518, 351, 284 GB/s at 8, 11.3, 16, 22.6 MB: the SLC, 24 MiB nominal (section 2), with part of it effective for the GPU.
- DRAM: 254-266 GB/s sustained, 337-363 ns latency up to 128 MB, rising to 453 ns at 512 MB (consistent with GPU TLB reach of the order of 128 MB at 16 KB pages; not confirmed).
- Below about 128 KB the bandwidth column is bound by loop overhead, not the cache, and is not meaningful.

### 10.2 Access pattern, dispatch size and alignment (H2)

`build/gatherprobe` (`bench/probes/gatherprobe.m`), 12 x 1.07 GB shared buffers, each threadgroup reading 16 KB with 16-byte loads.

- One 1 GiB contiguous dispatch: **266.9 GB/s**.
- Scattered expert-sized chunks at random 16 KB-aligned offsets across 12.9 GB, read in one dispatch, against the same bytes back to back: 16 x 4.48 MB 0.97x the sequential time, 16 x 2.99 MB 1.00x, 8 x 2.99 MB 0.99x. Scattering costs nothing measurable once the total is past the SLC; smaller totals (8 x 1.49 MB, 12 MB) partly hit the SLC across repetitions and read above DRAM speed in both layouts.
- Chunk start alignment (8 x 2.99 MB chunks at 16 KB, +4 KB, +256 B): 266.8, 268.2, 267.3 GB/s. No effect.
- Dispatch ramp, ten dispatches back to back in one command buffer on distinct regions (the one-dispatch column of the probe is inflated by cache hits across repetitions and is not used):

| MB per dispatch | us per dispatch | GB/s |
|---:|---:|---:|
| 0.26 | 2.86 | 92 |
| 0.52 | 3.50 | 150 |
| 1.05 | 4.74 | 221 |
| 2.10 | 9.80 | 214 |
| 4.19 | 19.48 | 215 |
| 8.39 | 35.92 | 234 |
| 16.8 | 67.95 | 247 |
| 33.6 | 128.9 | 260 |
| 67.1 | 254.3 | 264 |

A dispatch reaches about 215 GB/s at 2-4 MB and 260 GB/s only past 32 MB; at 4 MB the ramp costs about 3.4 us, the gap between the 19.5 us measured and the 16.1 us the bytes take at 260 GB/s. The decode's `wo` is 14 MB per visit at the checkpoint's precision, just past that range.

### 10.3 GPU clock during decode (H6, first sample)

`sudo -n /usr/bin/powermetrics --samplers gpu_power -i 100 -n 120` during `nomnom bench` on the former 4-bit model with `--prompt-tokens 64 --decode 512 --reps 3`: 109 of 120 samples at 1,578 MHz (the top state), the rest at 338 MHz between runs. During `nomnom ppl`, whose GPU work alternates with CPU scoring, the GPU sat at 1,312 MHz with 98% residency.

### 10.4 Weight decoders in a GEMV shape (H3)

`build/aluprobe` (`bench/probes/aluprobe.m`): y = W x with K = 2304, 256-thread threadgroups, 2 rows per simdgroup, each lane decoding 32-weight chunks and accumulating f32 dot products against an f32 x. DRAM: at least 512 MB of codes and scales per format in one dispatch; cached: 64 dispatches' worth of rows reading one 2.3k x 2.3k matrix from the L2. `aluprobe --check` compares every format against a double-precision CPU decoder (all within 2e-8 of sum |w x|).

| Format | bits/weight | DRAM GB/s | DRAM Gweights/s | cached Gweights/s |
|---|---:|---:|---:|---:|
| `nvfp4` (the engine's `q_rows_dot` decode) | 4.5 | 269.6 | 479 | 506 |
| `lut4tg` (16-entry table, threadgroup memory) | 4.5 | 235.1 | 418 | 405 |
| `lut4c` (16-entry table, constant memory) | 4.5 | 228.1 | 405 | 406 |
| `u3` (3-bit uniform) | 3.5 | 172.7 | 395 | 394 |
| `lut3tg` (8-entry table) | 3.5 | 192.3 | 440 | 436 |
| `u2` (2-bit uniform) | 2.5 | 122.9 | 393 | 392 |
| `vq4` (4-d codebook, 256 entries, threadgroup memory) | 2.5 | 146.7 | 469 | 470 |
| `trellis2` (QTIP-style bitshift trellis, 1MAD code) | 2.5 | 60.8 | 194 | 194 |

- NVFP4 decode is free at batch 1: it streams at DRAM speed. But this kernel shape reaches only about 500 Gweights/s even from the L2, so at 4.5 bits it sits at both limits at once. The engine's `moe_w13_act` agrees: 92% of the byte floor, about 427 Gweights/s.
- Every lower-bit decoder here is bound by its own instructions, at or below NVFP4's weights per second: `u2` at 2.5 bits would be no faster than NVFP4. To stay bandwidth-bound a format must decode at 260 GB/s x 8 / bits: 594 Gweights/s at 3.5 bits, 832 at 2.5. Fewer bits pay only with a cheaper decode-and-dot inner loop (products in half, which e2m1 or small-code weights times bf16 activations allow exactly; several weights per instruction).
- Best starting points for a low-bit format: the 4-d vector codebook (one table lookup yields four weights; 470 Gweights/s with f32 arithmetic) and the 3-bit table. The trellis code (about 10 integer operations per weight) is out.
- The ALU-pipe part of the probe (FMA chains and co-issue mixes) is not valid: it reported 25.8 T FP32 FMA/s, six times the 4.04 T lane-operations/s of 20 cores x 128 lanes x 1.578 GHz, so the compiler folded the loop-invariant chains. Its numbers are not used.

### 10.5 CPU, SLC and GPU interaction (H4)

`build/slcprobe` (`bench/probes/slcprobe.m`), AC power, `powermode 2`, 2026-11-25.

GPU read of a buffer (one dispatch, 320 x 256 threads), GB/s, right after the buffer was:

| Size | read by a P-core (one word per 128-byte line) | evicted (512 MB of other reads) | read by the GPU |
|---:|---:|---:|---:|
| 2 MB | 155.3 | 182.4 | 322.6 |
| 4 MB | 167.8 | 200.5 | 368.7 |
| 8 MB | 186.2 | 233.8 | 376.3 |
| 16 MB | 278.7 | 249.0 | 318.3 |
| 32 MB | 305.2 | 250.7 | 255.4 |

- Lines a CPU core just read make the GPU's read slower for buffers up to 8 MB and faster at 16-32 MB. A GPU re-read of a GPU-read buffer of up to 16 MB runs at SLC speed (318-376 GB/s).
- Progress visibility: 64 dependent dispatches (about 18 us each), each ending with a relaxed device-scope atomic store to a shared, untracked buffer. A CPU thread spinning on the word saw 1-2 distinct values out of 64: the stores do not reach the CPU until the command buffer completes. `MTLSharedEvent` wakes a CPU waiting in `waitUntilSignaledValue:` 47 us (median; max 70) after the GPU's end time.
- Interference: a 1 GiB GPU stream reads at 239 GB/s alone, 224 / 198 / 180 / 168 / 161 / 162 GB/s while 1 / 2 / 4 / 6 / 8 / 10 P-cores stream their own memory (32-101 GB/s in total). CPU traffic takes bandwidth from the GPU.

### 10.6 Dispatch and barrier costs, Metal 3 and Metal 4 (H5)

`build/dispatchprobe` (`bench/probes/dispatchprobe.m`), AC power, `powermode 2`, 2026-11-25.

| Chain of 500 dependent dispatches | us per tiny dispatch (1 x 32 threads) | us per latency-bound dispatch (8 x 256 threads, about 28 us of work) |
|---|---:|---:|
| Metal 3, serial encoder | 1.22 | 27.59 |
| Metal 3, concurrent encoder + `memoryBarrierWithScope:` | 1.39 | 28.75 |
| Metal 4, `MTL4ComputeCommandEncoder` + intra-pass barrier | 1.22 | 27.59 |
| Metal 4, no barrier (not a valid chain; the floor) | 0.16 | 5.52 |

- A Metal 4 intra-pass barrier costs exactly what the serial encoder's implicit ordering costs.
- Overlap: 200 pairs of an 8 MB stream and a latency-bound kernel, independent within a pair, barrier between pairs: 76.7 us per pair in Metal 3's concurrent encoder and 80.1 us in Metal 4, against 66.0 and 64.7 us for the two run separately. Run side by side they are slower than one after the other.

## 11. Not found

These were looked for and not found, or could not be fetched. They are not cited above.

- **Apple's M4 Pro tech-spec page.** `https://www.apple.com/macbook-pro/specs/` now lists M6, M5 Pro and M5 Max configurations only (opened 2026-11-25); the M4 Pro row is gone. The 273 GB/s figure is cited from the October 2024 press release [S1] instead.
- **The full Apple Silicon CPU Optimization Guide.** It requires a registered developer account and an additional agreement [S17]. The SLC, L2 and TLB tables are cited second-hand from [S16], which reproduces them.
- **Apple documentation of GPU microarchitecture.** No public Apple page gives the M4/M4 Pro GPU clock, ALU count, register-file size, L1/L2 size, SIMD width or TLB geometry. Apple's GPU material is behavioural, not a microarchitecture reference.
- **Metal 4 barrier or concurrent-dispatch cost numbers.** Apple says "low overhead" but publishes no cycle or throughput figures [S6][S9].
- **GPU TLB geometry for any Apple GPU.** No public source gives entry count, associativity or page-walk latency; the Asahi notes mark TLB invalidation as a TODO [S14].
- **A Chips and Cheese article on M3 or M4 GPU caches.** Their Apple GPU pieces found cover M1 and M2 Pro [S28]; no M3/M4 SLC piece was found.
- **An AnandTech M3/M4 SLC analysis.** No such article was found.
- **A WWDC session titled "Optimize GPU compute for Apple silicon".** No session with that title was found; the M3/A17 Pro tech talks [S4][S5] and the Metal 4 sessions [S6] were used instead.
- **A public Xcode/Instruments reference listing every GPU limiter and counter.** The counter names used here come from Apple's profiling tech talk [S5]; no exhaustive public table was found.
- **An M4 Pro-specific published LLM decode bandwidth fraction.** Published fractions exist for M1, M2 Ultra, M3 Max, M3 Ultra and M4 Max, not M4 Pro.
- **An Apple GPU ISA reference for G16 (M4).** Dougall Johnson's `applegpu` documents G13 (M1) [S15]; no G16 ISA document was found.
- **arXiv 2606.27098, "Residual GPU Cache State on Apple M4 Pro".** The PDF and HTML both failed to load; only a search snippet was available, so it is not cited for any number.

## Sources

All accessed 2026-11-25.

| ID | Title | URL |
|---|---|---|
| S1 | Apple, "Apple introduces M4 Pro and M4 Max", press release, 2024-10-30 | https://www.apple.com/newsroom/2024/10/apple-introduces-m4-pro-and-m4-max/ |
| S2 | Apple, *Metal Shading Language Specification*, version 4.1, 2026-06-04 (PDF) | https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf |
| S3 | Apple, *Metal Feature Set Tables*, 2026-10-23 (PDF) | https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf |
| S4 | Apple Developer Tech Talk, "Explore GPU advancements in M3 and A17 Pro" | https://developer.apple.com/videos/play/tech-talks/111375/ |
| S5 | Apple Developer Tech Talk, "Discover new Metal profiling tools for M3 and A17 Pro" | https://developer.apple.com/videos/play/tech-talks/111374/ |
| S6 | Apple WWDC25, "Discover Metal 4" | https://developer.apple.com/videos/play/wwdc2025/205/ |
| S7 | Apple Developer Documentation, "MTL4ComputeCommandEncoder" | https://developer.apple.com/documentation/metal/mtl4computecommandencoder |
| S8 | Apple Developer Documentation, "Understanding the Metal 4 core API" | https://developer.apple.com/documentation/metal/understanding-the-metal-4-core-api |
| S9 | Apple Developer Documentation, `MTL4CommandEncoder` barrier methods (`afterEncoderStages:beforeEncoderStages:visibilityOptions:`, `afterQueueStages:beforeStages:visibilityOptions:`, `afterStages:beforeQueueStages:visibilityOptions:`) | https://developer.apple.com/documentation/metal/mtl4commandencoder |
| S10 | Apple Developer Documentation, "MTLResidencySet" | https://developer.apple.com/documentation/metal/mtlresidencyset |
| S11 | Apple Developer Documentation, "MTLTensor" | https://developer.apple.com/documentation/metal/mtltensor |
| S12 | Apple, *Metal Performance Primitives Programming Guide* (PDF) | https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf |
| S13 | Philip Turner, "Metal Benchmarks: Apple GPU microarchitecture", GitHub README | https://github.com/philipturner/metal-benchmarks |
| S14 | Asahi Linux Documentation, "Apple GPU (AGX)" | https://asahilinux.org/docs/hw/soc/agx/ |
| S15 | Dougall Johnson, "applegpu: Apple G13 GPU architecture docs and tools" | https://github.com/dougallj/applegpu |
| S16 | jia.je, "Apple M4 微架构评测", 2025-05-21 (reproduces Apple Silicon CPU Optimization Guide v4.0 cache and TLB tables) | https://jia.je/hardware/2025/05/21/apple-m4/ |
| S17 | Apple Developer Documentation, "Apple Silicon CPU Optimization Guide" (login required) | https://developer.apple.com/documentation/apple-silicon/cpu-optimization-guide |
| S18 | The Eclectic Light Company, "Power Modes and Apple Silicon GPUs", 2025-01-06 | https://eclecticlight.co/2025/01/06/power-modes-and-apple-silicon-gpus/ |
| S19 | Apple Support, "About Power Modes on your Mac", published 2026-11-05 | https://support.apple.com/en-us/101613 |
| S20 | H. Wang, Y. Wu, Y. Feng, Y. Zhang, "Charting the Cache Side-Channel Frontier: A Systematic Study of Eviction Set Construction on Apple Silicon", USENIX Security 2026 (PDF) | https://www.usenix.org/system/files/usenixsecurity26-wang-han.pdf |
| S21 | A. Benazir, F. X. Lin, "Profiling Large Language Model Inference on Apple Silicon: A Quantization Perspective", arXiv:2508.08531, 2025-08-12 | https://arxiv.org/abs/2508.08531 |
| S22 | atomgradient, "Demystifying LLM Inference Optimization on Apple Silicon" | https://atomgradient.github.io/mlx-inference-bench/ |
| S23 | pokgak, "MLX Inference Throughput Gap: Where Do the Missing Tokens/sec Go?", 2026-04-06 | https://pokgak.xyz/experiments/mlx-inference-throughput-gap/ |
| S24 | Daniel John Morris, "Decode throughput is bandwidth divided by model size", 2026-05-14 | https://danieljohnmorris.com/writing/decode-throughput-is-bandwidth-divided-by-model-size/ |
| S25 | Ziraph blog, "Apples to Apples: MLX vs llama.cpp for Gemma 4 12B", 2026-06-05 | https://ziraph.com/blog/apples-to-apples-mlx-vs-llama-cpp-gemma-4 |
| S26 | X. Qiu et al., "GGUF-Metadata Prediction of Single-Sequence llama.cpp Throughput Across Three Systems", arXiv:2609.14864, 2026-09-14 | https://arxiv.org/html/2609.14864 |
| S27 | cpuperf.com, "Memory bandwidth by thread count and working set" (M4 Pro STREAM triad) | https://cpuperf.com/benchmarks/15-stream-bandwidth/ |
| S28 | Chester Lam, "A Brief Look at Apple's M2 Pro iGPU", Chips and Cheese, 2023-10-31 | https://chipsandcheese.com/p/a-brief-look-at-apples-m2-pro-igpu |
| S29 | Low End Mac, "Apple Silicon - M4 Pro chip specs" (third-party aggregation) | https://lowendmac.com/1234/apple-silicon-m4-pro-chip-specs/ |
| S30 | Apple Developer Documentation, "Optimizing texture data" | https://developer.apple.com/documentation/metal/optimizing-texture-data |
| S31 | Apple Developer Documentation, "MTLDevice.recommendedMaxWorkingSetSize" | https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize |
| S32 | Apple Developer Tech Talk, "Accelerate your machine learning workloads with the M5 and A19 GPUs" | https://developer.apple.com/videos/play/tech-talks/111432/ |
