# PocketNPU v0.95 — Engineering Specification & Roadmap

**Category:** ARM Hardware Optimization, Compute Runtime & Independent AI Inference  
**Philosophy:** Rust-first (stable toolchain), modular, zero-mandatory-root, measurement-driven  
**Reference Target:** POCO X4 Pro 5G (`2201116PI` / `peux`, Qualcomm `SM6375` Snapdragon 695 5G)  
**Long-Term Targets:** Android ARM64 devices, ARM Linux SBCs, embedded & desktop ARM64

---

## 1. Architectural Decisions Locked (v0.9 → v0.95)

The v0.9 blueprint was refined against real hardware constraints on the SM6375 reference device into the following binding engineering decisions:

1. **Compute Core North Star:** Phase 1 hardware intelligence first, followed by an **LLM-specialized compute core** (packed quantized matrix operations, static-rank hot operators, pre-allocated KV arenas) for v1.0 rather than a generic N-D autograd/tensor runtime. Generalization comes after CPU LLM inference hits baseline parity.
2. **Privilege & Execution Model (Dual-Tier Probing):** PocketNPU must run with **zero root requirement**. When running in elevated environments (such as a rooted or Permissive custom-ROM testbed), privileged sysfs/devfreq/driver paths auto-enable as optional diagnostics and degrade gracefully to Android NDK / standard POSIX APIs when restricted.
3. **Lean Workspace Topology:** Reject premature crate sprawl. Begin v1.0 with **4 active Rust crates** (`pocketnpu-hw`, `pocketnpu-core`, `pocketnpu-cli`, `pocketnpu-jni`) plus the native `android/` APK wrapper (`com.pocketnpu.app`). Split `pocketnpu-vulkan`, `pocketnpu-npu`, C ABI, and Python crates only when those subsystems enter active implementation.
4. **Stable Rust Kernel Policy:** Use **stable Rust only** (`std::arch::aarch64` NEON + `dotprod` intrinsics) plus small, isolated `core::arch::asm!` blocks where register pressure or FP16 throughput requires them. Avoid nightly-only `stdarch_neon_f16` dependencies and avoid C/C++ build chains in the core runtime.
5. **Memory Layout & Weight Caching:** Support **zero-copy `mmap` over raw GGUF files** as the memory-safe baseline on 6 GB RAM devices, paired with an optional **disk-cached SIMD-repacked sidecar layout** (`.pnpu-pack`, generated per model/CPU profile and `mmap`-backed) for peak GEMV/GEMM throughput.
6. **v1.0 Quantization Coverage:** Dedicated fast `NEON` / `dotprod` SIMD microkernels for **`Q4_0`, `Q8_0`, and `Q4_K`** (with `Q8_0`/`Q8_K` activation quantization), paired with **universal `F32` dequantization fallback** for `Q5_K`, `Q6_K`, `F16`, and `BF16` so real-world mixed-tensor `Q4_K_M` GGUF files execute accurately out of the box.
7. **big.LITTLE Threading Model:** Replace general-purpose Rayon work-stealing on hot inference loops with a **custom persistent spin/futex thread pool** driven by detected CPU topology: core-affinity pinning to performance cores (`Cortex-A78`) for memory-bound decode (`M = 1`), and asymmetric work splitting across big + little clusters for compute-bound prefill (`M > 1`).
8. **v1.0 Transformer & Tokenizer Scope:** Unified **Llama + Qwen2/2.5** decoder graph supporting GQA, optional QKV bias, configurable RoPE base/scaling (`NeoX` split-half & interleaved), tied embeddings, **`F16`/`Q8_0` pre-allocated KV cache**, and **tiled online-softmax attention**. Tokenization is a **pure-Rust GGUF-native engine** (SentencePiece BPE + GPT-2/Qwen2 byte-level BPE) parity-tested against `llama.cpp`.
9. **Phase 1 Accelerator Boundary:** Phase 1 probes genuine runtime accessibility (`dlopen` for Vulkan/OpenCL/FastRPC, device-node permissions, `/vendor/etc/public.libraries.txt`) without executing GPU/DSP compute kernels until Phases 7–8.
10. **v1.0 Public Surface & Exit Criteria:** Ship Rust library + CLI (`hw-report`, `plan`, `run`, `bench`) gated on:
    - **CI fast fixture:** `SmolLM2-135M` GGUF.
    - **Mobile reference models:** `Qwen2.5-1.5B-Instruct` (`Q4_K_M`) and `Llama-3.2-1B-Instruct` (`Q4_K_M`).
    - **Correctness bar:** Layer/logit cosine similarity `> 0.999` vs `llama.cpp`.
    - **Throughput bar:** `>= 80%` of `llama.cpp` ARM64 CPU `tok/s` on the reference device, plus sustained thermal measurements.
11. **Build Host Workflow:** Windows native Rust (`aarch64-linux-android` target) linked via existing Android NDK `27.0.12077973` (`aarch64-linux-android29-clang`) with direct `adb push` execution.

---

## 2. Reference Device Validation Baseline (Captured Live)

Section 15 validation was executed on the attached reference hardware (`2201116PI` / `peux`):

| Property | Measured Value | Engineering Implication |
| :--- | :--- | :--- |
| **SoC / Platform** | `SM6375` (`holi`) — Snapdragon 695 5G | LPDDR4X ~17 GB/s shared bus caps decode `tok/s`; avoid multi-engine decode contention |
| **OS / Kernel** | Android 13 (API 33), Linux `5.4.274-qgki`, SELinux `Permissive` (custom testbed) | Must still guard privileged paths for production `Enforcing` / `untrusted_app` builds |
| **CPU Cluster 0 (Little)** | `cpu0..5`, ARM `0xd05` (Cortex-A55), `cpu_capacity=439`, max `1.80 GHz` | ~43% per-core capacity vs A78; exclude from `M=1` decode barriers unless beneficial |
| **CPU Cluster 1 (Big)** | `cpu6..7`, ARM `0xd41` (Cortex-A78), `cpu_capacity=1024`, max `2.21 GHz` | Primary decode execution cores; pin 2 worker threads |
| **ARM64 ISA Extensions** | `fp asimd aes pmull sha1 sha2 crc32 atomics fphp asimdhp asimdrdm lrcpc dcpop asimddp` | Hardware `FP16` and `DotProd` (`vdotq_s32`) present on all 8 cores; no `i8mm` or `bf16` |
| **Physical RAM & zRAM** | `5.31 GiB` usable (`MemAvailable` ~`3.13 GiB`); `6.00 GiB` zRAM (`1.17 GiB` active swap) | zRAM is not compute RAM; safe resident model + KV budget is ~`1.8–2.4 GiB` |
| **Storage** | `102 GiB` `/data` (`51 GiB` free) | Sufficient for GGUF + optional repacked sidecars |
| **GPU Interfaces** | Vulkan 1.1 (`vulkan.level=1`, compute feature), `/vendor/lib64/libOpenCL.so` in `public.libraries.txt`, `/dev/kgsl-3d0` `rw-rw-rw-` | Vulkan Compute is portable P0 GPU path; OpenCL is also accessible on this ROM |
| **DSP Interfaces** | `/dev/adsprpc-smd` (`crw-rw-r-- system system`), `/vendor/lib64/libcdsprpc.so`, no `/dev/cdsprpc-smd` | Hexagon 686 v66 DSP lacks `QnnHtp` tensor cores and blocks non-system writes to `adsprpc-smd` |
| **Thermal Sysfs** | `/sys/class/thermal/thermal_zone*` readable in `Permissive` / shell; `AThermalManager` available in `libandroid.so` | Dual-tier thermal reader required so `untrusted_app` never crashes on sysfs `EACCES` |

---

## 3. Lean v1.0 Workspace Architecture

```text
PocketNPU/
├── Cargo.toml                  # 5-crate workspace
├── include/pocketnpu.h         # Stable C ABI header
├── .cargo/config.toml          # Windows -> aarch64-linux-android NDK 27 linker
├── docs/SPEC_v0.95.md          # This engineering specification
├── scripts/build_android_apk.ps1 # Offline APK packaging/signing/ADB installer
├── android/                    # Native SDK Android app (`com.pocketnpu.app`)
└── crates/
    ├── pocketnpu-hw/           # Subsystem 1: Hardware Intelligence (`libc` + `serde`/`serde_json`)
    │   └── src/
    │       ├── cpu.rs          # /proc/cpuinfo, ISA flags, ARM part lookup, big.LITTLE clusters, freq/governor
    │       ├── memory.rs       # /proc/meminfo, zRAM /proc/swaps, LMKD-safe headroom
    │       ├── storage.rs      # statfs(2) capacity, /proc/mounts & USB/OTG probe
    │       ├── thermal.rs      # Dual-tier: sysfs thermal_zone + Android AThermalManager probe
    │       ├── accel.rs        # Device node access, public.libraries.txt, Vulkan/OpenCL/DSP/QNN probes
    │       └── report.rs       # Human-readable & serde_json capability report
    ├── pocketnpu-core/         # Subsystems 2–6 (quant, loader, kernels, pack, transformer, runner)
    │   └── src/
    │       ├── quant.rs        # GGUF block formats, byte geometry, kernel-vs-fallback routing (`Q4_0/Q8_0/Q4_K/Q5_K/Q6_K`)
    │       ├── gguf.rs         # Sequential GGUF v1/v2/v3 metadata, tokenizer KV, tensor offsets & bounds validator
    │       ├── loader.rs       # Zero-copy mmap(2) GGUF loader, OOM gate, madvise/mincore, fixed TensorArena
    │       ├── kernels.rs      # Stable ARM64 NEON/dotprod (`Q4_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`) & universal F32 dequant fallback
    │       ├── pack.rs         # Optional mmap-backed .pnpu-pack SIMD-aligned sidecar builder & kernels
    │       ├── pool.rs         # Persistent sched_setaffinity-pinned spin/condvar big.LITTLE pool
    │       ├── bench.rs        # Phase 2 LPDDR4X memcpy, NEON F32 GEMV/GEMM & Int8 dotprod + Phase 4 quant suite
    │       ├── memory.rs       # zRAM-safe model + F16/Q8_0 KV cache + tiled scratch budget estimator
    │       └── scheduler.rs    # Dynamic `ThermalThrottleController` & benchmark-calibrated big.LITTLE planner
    ├── pocketnpu-vulkan/       # Post-v1.0 Vulkan 1.1 compute runtime (`gemm_f32`, `gemm_q8_0`, `rmsnorm` SPIR-V shaders)
    ├── pocketnpu-cli/          # Subsystem 7 (CLI): hw-report, plan, bench (--vulkan), inspect, run, serve (OpenAI HTTP)
    └── pocketnpu-jni/          # Subsystem 7 (Android + C): cdylib bridge (`libpocketnpu_jni.so` + `pocketnpu_*` C ABI)
```

---

## 4. Phased Implementation Roadmap (v1.0 Track)

| Phase | Deliverable | Gate / Verification |
| :--- | :--- | :--- |
| **Phase 1 (Done)** | `pocketnpu-hw` + `pocketnpu-cli` + planning core | Cross-compiled & verified `hw-report --json` / `plan --model` on POCO X4 Pro 5G |
| **Phase 2 (Done)** | Custom pinned cluster thread pool + `F32` / `dotprod` microbenchmarks + App Bench tab | Measured DRAM `memcpy` ceiling & 2×A78 vs 6×A55 vs 2+6 GEMV/GEMM scaling + scheduler calibration |
| **Phase 3 (Done)** | Zero-copy `mmap` loader (`MappedGgufFile`), fixed 64B `TensorArena`, `madvise`/`mincore`/`smaps_rollup`, CLI `inspect`, APK `Verify Loader` | 5-cycle sequential load checksum parity, 90%/LMKD OOM gate enforcement, non-reallocating arena & live SM6375 verification |
| **Phase 4 (Done)** | `Q4_0`, `Q8_0`, `Q4_K` NEON/`dotprod` kernels, universal `F32` dequant fallback (`Q5_K`/`Q6_K`/etc.), & mmap `.pnpu-pack` sidecar | Numerical error bounds (`cos > 0.99`–`0.9999`), GFLOPS/GB/s benchmarks & live SM6375 verification |
| **Phase 5 (Done)** | Unified Llama + Qwen2/2.5 Transformer ops (`ops.rs`), `F16`/`Q8_0` KV cache & tiled attention (`kv_cache.rs`), & decoder (`transformer.rs`) | Layer-by-layer + end-to-end parity tests (`> 0.999` cosine vs FP32 reference) + SM6375 live `medimind-v2-q5_k_m.gguf` `blk.0` verification |
| **Phase 6 (Done — Inference + UI)** | GGUF tokenizer extraction (`gguf.rs`), pure-Rust SentencePiece/byte-BPE (`tokenizer.rs`), greedy/top-k/top-p sampler (`sampler.rs`), cluster-routed streaming runner (`runner.rs`), CLI `run`, JNI & APK `Run` tab | Host/ARM64 dual-target tests + live SM6375 Qwen2 1.54B streaming verified (`Q4_K` `>=80%` `llama.cpp` tok/s comparative benchmark pending external `llama.cpp` reference binary) |
| **Phase 7 (`Post-v1.0` + `Q5_K`/`Q6_K` SIMD — Done)** | Native `Q5_K`/`Q6_K` ARM64 DotProd/NEON kernels, `ThermalThrottleController` decode pacing, `pocketnpu-vulkan` SPIR-V 1.1 backend + CPU/GPU crossover calibration, C ABI (`include/pocketnpu.h`), `pocketnpu serve` OpenAI HTTP server, JNI `vulkanBenchBundle` + UI button | NDK `spirv-val` validation, live Vulkan compute parity (`cos = 1.000000`) + RTX 3050 crossover sweep, C ABI + localhost OpenAI HTTP integration tests, dual-target `clippy -D warnings`, ARM64 CLI + APK build |
