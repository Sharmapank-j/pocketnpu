# PocketNPU Universal Engine Architecture (`POCKETNPU_ENGINE_ARCHITECTURE.md`)

**Version:** `0.1.0-alpha.5` (`Apache-2.0 OR MIT`)  
**Design Principle:** Platform-independent core runtime (`pocketnpu-core` + `pocketnpu-hw`) decoupled from OS specifics, accelerator vendors, storage backings, and the Android UI (`com.pocketnpu.app`).

---

## 1. Layered Workspace Architecture

```text
  Public Consumers (Independent of Core Engine)
  ├── CLI & OpenAI HTTP Server   (crates/pocketnpu-cli: hw-report, backends, plan, bench, inspect, run, embed, image, serve)
  ├── C / C++ & Python FFI       (include/pocketnpu.h -> crates/pocketnpu-jni/src/c_api.rs -> python/pocketnpu.py)
  └── Android Engine SDK         (android/engine -> pocketnpu-engine.jar -> Java_com_pocketnpu_engine_PocketNpuNative_*)
          │
          ▼
  Unified Session & Scheduling Layer (crates/pocketnpu-core)
  ├── runtime.rs         : BundleInferenceSession (Classic dense | Hybrid out-of-core), embed_text, trim_low_memory
  ├── scheduler.rs       : AdaptiveResourceScheduler (9 OperatingProfiles + big-cluster core pinning + thermal pacing)
  ├── backend.rs         : ComputeBackend trait & BackendRegistry (VerifiedExecution / HardwarePresentProbeOnly / Unsupported)
  ├── graph.rs           : ComputeGraph & GraphNode topology planner (plan_dense, plan_hybrid_moe)
  └── distributed.rs     : PartitionStrategy & schedule_distributed_execution (CPU+GPU / Pipeline / Expert / Layer / Standalone fallback)
          │
          ├──► Model Formats & Bundle Discovery
          │      ├── model_format.rs (ModelFormat: GGUF, SafeTensors, ONNX, .pnpu-pack, .pnpu-exp)
          │      ├── gguf.rs         (bounded parser, GgufComponentKind, split & metadata extraction)
          │      └── bundle.rs       (ModelBundle component pairing, cross-shard tensor BTreeMap)
          │
          ├──► Storage & Memory Hierarchy
          │      ├── storage_provider.rs (InternalFlash, AndroidSafFd, ExternalRemovable, HttpRange, CloudObject, InMemory + PNPBCAC1 cache)
          │      ├── memory.rs           (ModelFitAssessment, KvCacheDtype::F16 | Q8_0, 384 MiB LMK reserve)
          │      ├── expert_store.rs     (PNPUEXP1 4 KiB-aligned [gate|up|down] store)
          │      └── tensor_store.rs     (ExpertCachePool LRU/LFU slab, ExpertTransitionPredictor, LayerStagingArena)
          │
          ├──► Execution Kernels & Model Operators
          │      ├── kernels.rs / kernels_iq.rs (ARM64 NEON + DotProd vdotq_s32 + scalar reference)
          │      ├── kernels_x86.rs             (x86_64 AVX2 + FMA runtime-detected SIMD kernels)
          │      ├── ops.rs / pool.rs           (RMSNorm, RoPE/MRoPE, SiLU, atomic-epoch ClusterPool)
          │      ├── transformer.rs / kv_cache.rs (Dense Llama/Qwen2/Qwen3, online-softmax KV_TILE=64)
          │      ├── hybrid_moe.rs / moe.rs / linear_attn.rs / hyper_conn.rs / engram.rs
          │      └── vision_vlm.rs / vision.rs / mtp.rs / tokenizer.rs / sampler.rs
          │
          └──► Hardware Discovery & GPU Backends
                 ├── pocketnpu-hw     (ARM64/x86-64/RISC-V CPUID/cpuinfo, Win32/Unix/macOS RAM & FS, thermal, GPU/NPU probes)
                 └── pocketnpu-vulkan (Dynamic Vulkan 1.1 SPIR-V pipelines + OpenCL probe)
```

---

## 2. Core Subsystem Mapping to Section 5 Specification

1. **Runtime Core:** `BundleInferenceSession` (`runtime.rs`) + `InferenceRuntime` (`runner.rs`) with lock-free `AtomicBool` cancellation.
2. **Hardware Discovery:** `HardwareProfile::collect()` (`pocketnpu-hw/src/lib.rs`) probing ISA flags (`ArmIsaFeatures`, `X86IsaFeatures`, `RiscvIsaFeatures`), RAM/swap, storage mounts, thermal zones, and accelerators at runtime.
3. **Backend Abstraction Layer:** `ComputeBackend` trait (`backend.rs`) decoupling RMSNorm, quantized GEMV, prefill GEMM (`PrefillBackendBridge`), and capability reporting (`BackendRegistry`).
4. **Model Bundle & Format Layer:** `ModelBundle` (`bundle.rs`) + `inspect_model_format_path` (`model_format.rs`) supporting GGUF, SafeTensors header inspection, ONNX header detection, `.pnpu-pack`, and `.pnpu-exp`.
5. **Computational Graph Engine:** `ComputeGraph` (`graph.rs`) emitting inspectable layer execution plans without per-token allocation overhead.
6. **Kernel Execution Engine:** Multi-target SIMD (`kernels.rs`, `kernels_iq.rs`, `kernels_x86.rs`) plus SPIR-V Vulkan (`pocketnpu-vulkan`).
7. **Unified Memory, Storage & Streaming:** `StorageProvider` (`storage_provider.rs`), `ExpertCachePool` (`tensor_store.rs`), `ExpertStoreReader` (`expert_store.rs`), `LayerStagingArena`, and `BundleWeight` (`bundle_weights.rs`).
8. **Hybrid MoE, Multimodal & Speculative Engines:** `HybridMoeModel` (`hybrid_moe.rs`), phased `vision_vlm.rs` + SqueezeNet fallback (`vision.rs`), and `MtpController` (`mtp.rs`).
9. **Adaptive & Distributed Coordination:** `AdaptiveResourceScheduler` (`scheduler.rs`), `schedule_distributed_execution` (`distributed.rs`), and `ThermalThrottleController`.
10. **Public Interface:** `include/pocketnpu.h`, `pocketnpu-jni`, `python/pocketnpu.py`, `pocketnpu` CLI, `serve.rs`, and `pocketnpu-engine.jar`.

---

## 3. End-to-End Inference Dataflow

1. **Discovery & Validation:** `ModelBundle::open()` inspects file headers via `StorageProvider::read_at` (never buffering multi-GiB files into RAM), assigns component roles (`MainPrimary`, `SplitShard`, `MultimodalProjector`, `ExternalMtpHead`, `EngramPleTable`), validates bounds, and flags redundant external MTP tensors when embedded `nextn` weights are present.
2. **Scheduling & Backend Binding:** `HardwareProfile::collect()` and `BackendRegistry::discover(&hw)` feed `AdaptiveResourceScheduler::schedule(...)`, selecting `HybridResidentTrunk` vs. `FullOutOfCore`, expert cache budget, KV cache dtype (`F16` or `Q8_0`), core affinity (`big_cluster` on asymmetric ARM, `all` or `uniform` on SMP x86-64), and `MtpPolicy`.
3. **Optional Phased Multimodal Encode (`Phase A`):** If an image and `mmproj` exist, `vision_vlm::encode_image_phased` streams ViT layers through `LayerStagingArena` (32 MiB), computes continuous 4D M-RoPE visual embeddings, and drops `mmproj` storage before loading the LLM trunk.
4. **Prefill & Decode (`Phase B`):** Dense models reuse prefix KV states in `InferenceRuntime`; Hybrid `qwen4exp` models keep strict `FP32` Gated DeltaNet state and lookup `token_embd` / `IQ4_NL` PLE rows out-of-core while streaming top-8 routed experts through `ExpertCachePool` + `ExpertTransitionPredictor`.
5. **Streaming, Embeddings & Cancellation:** Decoded UTF-8 pieces emit via callbacks (`pocketnpu_token_cb`, JNI, or SSE `/v1/chat/completions`), L2-normalized dense/hybrid hidden states serve `embed_text` / `/v1/embeddings`, and cooperative `AtomicBool` checks abort cleanly between prefill chunks and decode steps while preserving valid KV prefixes.
