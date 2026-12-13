# PocketNPU Engine Development Roadmap (`POCKETNPU_DEVELOPMENT_ROADMAP.md`)

**Updated Date:** 2026-12-13 | **Workspace Version:** `0.1.0-alpha.5`  
**Status Summary:** Phases 1–13 foundational cross-platform architecture, ARM64 DotProd + `x86_64` AVX2+FMA kernels, multi-component GGUF & out-of-core `.pnpu-exp` streaming, `qwen4exp` hybrid MoE + phased `mmproj` + adaptive MTP, C ABI / Python SDK, `/v1/embeddings`, and UI-free Android Engine separation are **implemented and verified**. Remaining items capture next-stage optimization and hardware-expansion engineering.

---

## 1. Completed & Verified Phases (`Phases 1–13 Core`)

| Milestone | Delivered & Verified Scope | Key Evidence |
|---|---|---|
| **M1: Security & Parser Hardening** | Capped GGUF array pre-alloc (`gguf.rs`), checked tensor bytes (`quant.rs`), fail-fast `mmproj`/`gemma3`/`mistral3` rejection, streaming `.pnpu-pack` (`6.27 MiB` build RSS). | `cargo test --workspace` (`101` tests), Python `inspect_model` rejections |
| **M2: Cross-Platform HW & Backends** | `pocketnpu-hw` ARM64/x86-64/RISC-V CPUID/cpuinfo, Win32/Unix/macOS RAM & FS, OS runtime probes (`vulkan`, `opencl`, `cuda`, `rocm`, `metal`, `openvino`, `qnn`), `ComputeBackend` + `BackendRegistry` (`backend.rs`), `ComputeGraph` (`graph.rs`). | Live `hw-report` & `backends --json` on Windows `i5-13450HX` & POCO X4 Pro `SM6375` |
| **M3: Multi-Component GGUF & Out-of-Core Streaming** | `ModelBundle`, `StorageProvider` (local `pread`/`seek_read`, SAF FD, HTTP/S Range, `PNPBCAC1` block cache), `.pnpu-exp` (`PNPUEXP1`), `ExpertCachePool` + `ExpertTransitionPredictor`. | `8.01 GiB` >RAM `qwen4exp` executed at `241.4–421.0 MiB` `VmHWM` (`0 KiB` swap) on `DEVICE_SERIAL` |
| **M4: Multi-Target SIMD (`ARM64` & `x86_64`)** | ARM64 DotProd (`Q4_0`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`–`Q6_K`, `IQ4_NL`, `IQ4_XS`) + `x86_64` AVX2+FMA (`2.45×–4.00×` speedup) + `big_cluster` pinning (`3.30×` prefill gain vs `mixed_weighted`). | Host & phone `bench --quant` (`15/15 parity PASS`) + `Qwen2.5-0.5B` & `Medimind-1.5B` runs |
| **M5: Multimodal (`mmproj`), MTP & Embeddings** | Sequential phased `1.664 GiB mmproj-F32.gguf` ViT (`16` tokens, full unload), empirical `MtpPolicy::Auto` gate, L2-normalized `embed_text` + `POST /v1/embeddings`. | Verified live on phone (`mmproj`), CLI `embed`, HTTP `/v1/embeddings`, & Python SDK |
| **M6: Public APIs, C/Python SDK & Android Isolation** | `include/pocketnpu.h` (`PocketNpuSession*`, streaming callback cancellation, embeddings), `python/pocketnpu.py`, `pocketnpu-engine.jar`, `distributed.rs` scaffold, signed APK unchanged in UI layout. | `PocketNpuAndroidTests` (`host` & `art`), `build_android_apk.ps1`, Python live session cancellation (`len: 2, stop: cancelled`) |

---

## 2. Prioritized Next Engineering Milestones

1. **P1 — Full `32.77 GiB` HF `Qwen4-35B-A3B` Logit Differential Check (WAN-Pending):** Pull all `UD-Q4_K_M` shards onto desktop NVMe and POCO X4 Pro `/data` UFS to run greedy logit comparisons against reference `llama.cpp` across multi-turn prompts and measure long-horizon thermal pacing at full 40-layer depth.
2. **P2 — Shared-Memory / Cooperative Matrix Vulkan Compute Shaders (`pocketnpu-vulkan`):** Upgrade `gemm_f32.spv` / `gemm_q8_0.spv` using subgroup/shared-memory tiling (`BM×BN×BK`) and packed UBOs/SSBOs to push discrete GPUs (`RTX 3050`, `12.5 -> 500+ GFLOP/s` target) well past the `AVX2` prefill crossover point (`M >= 16–32`).
3. **P3 — `x86_64` AVX2 Packed Sidecar & `Q2_K`/`Q3_K` + `AVX-512` Kernels (`kernels_x86.rs`):** Vectorize `.pnpu-pack` transpose kernels on AVX2 (fixing current `0.08×–0.33×` K-quant packed penalty relative to raw AVX2), add AVX2 `Q2_K`/`Q3_K`/`Q5_0`/`Q5_1` dot products, and add `avx512vnni` dispatch (`_mm512_dpbusd_epi32`) plus `RISC-V` RVV (`rvv=true`) kernels.
4. **P4 — Direct SafeTensors & ONNX Graph Execution (`model_format.rs`, `graph.rs`):** Lower `ComputeGraph` nodes and `SafeTensors` F16/BF16 tensors into `StorageProvider`-backed slices so SafeTensors checkpoints execute natively alongside GGUF without offline conversion.
5. **P5 — Optional Hardware Acceleration Crates (CUDA / Metal / QNN):** Wire optional feature-gated backend adapters (`cuda`, `metal`, `qualcomm_qnn`) implementing `ComputeBackend` only when genuine vendor SDKs exist, and add TCP/HTTP worker RPC transport under `distributed.rs` for multi-device pipeline parallelism.
6. **P6 — Automated Google Drive OAuth & Sub-3-Bit IQ Kernels:** Add optional Drive token/range integration over `RemoteRangeTransport` and ARM64/AVX2 `IQ1_*` / `IQ2_*` / `IQ3_*` kernels if sub-3-bit quants become primary targets.
