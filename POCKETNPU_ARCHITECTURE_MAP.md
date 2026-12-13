# PocketNPU Architecture & Execution Pipeline Map (`POCKETNPU_ARCHITECTURE_MAP.md`)

**Updated Date:** 2026-12-12  
**Workspace Version:** `0.1.0-alpha.5`  
**Toolchain:** Rust (`edition = 2021`, `cargo`), Android NDK 27 (`aarch64-linux-android29`), Android SDK (`javac` + `d8` + `apksigner`, min/target SDK no Gradle bloat)

---

## 1. Repository & Separation of Concerns Map

PocketNPU separates low-level Rust inference primitives, native JNI bindings, the framework-independent Android Engine SDK (`pocketnpu-engine.jar`), and the redesigned Material-inspired Android App UI:

```text
├── Cargo.toml                            # 5-crate Rust workspace (Apache-2.0 OR MIT)
├── crates/
│   ├── pocketnpu-hw/                     # Linux/Android ARM64 ISA, clock/topology, statfs, meminfo, thermal, Vulkan/OpenCL/DSP probes
│   ├── pocketnpu-core/                   # Standalone pure-Rust inference & out-of-core streaming engine (libc + serde only)
│   │   ├── bundle.rs / bundle_weights.rs # Multi-component GGUF bundle discovery, cross-shard tensor index, paged range access
│   │   ├── storage_provider.rs           # StorageProvider trait (local pread, SAF FD, HTTP/HTTPS Range, PersistentBlockCache, RAM)
│   │   ├── expert_store.rs               # 4 KiB-aligned [gate|up|down] .pnpu-exp writer & random-access reader
│   │   ├── tensor_store.rs               # Bounded LRU/LFU ExpertCachePool, ExpertTransitionPredictor, LayerStagingArena
│   │   ├── hybrid_moe.rs / moe.rs        # Hybrid 3:1 Gated-DeltaNet + Full QSA Attention + 256-expert top-8 MoE
│   │   ├── linear_attn.rs / hyper_conn.rs# Strictly-FP32 Gated DeltaNet state & hc=4 residual mixing
│   │   ├── engram.rs                     # Out-of-core IQ4_NL N-gram Per-Layer Embeddings (PLE) + 8,192-row cache + causal conv1d
│   │   ├── vision_vlm.rs / vision.rs     # Phased mmproj (clip/qwen3vl_merger) ViT encoder + SqueezeNet FP16 classifier
│   │   ├── mtp.rs                        # Embedded blk.*.nextn.* & external MTP drafting with MtpPolicy::Auto gate
│   │   ├── kernels.rs / kernels_iq.rs    # ARM64 NEON + DotProd (vdotq_s32) for Q4_0, Q5_0, Q5_1, Q8_0, Q2_K..Q6_K, IQ4_NL/XS
│   │   ├── kv_cache.rs / pack.rs / ops.rs# F16 & Q8_0 paged KV cache, streaming .pnpu-pack builder, MRoPE/RMSNorm/SiLU
│   │   ├── scheduler.rs / memory.rs      # 8 OperatingProfiles, thermal/memory throttling, 384 MiB LMK reserve
│   │   └── runtime.rs                    # Unified BundleInspectReport, BundleInferenceSession (Classic | Hybrid), trim_low_memory
│   ├── pocketnpu-vulkan/                 # Dynamic Vulkan 1.1 compute & OpenCL probe (disabled on SM6375 when slower than CPU)
│   ├── pocketnpu-cli/                    # CLI binary (`hw-report`, `plan`, `bench`, `inspect`, `run`, `image`, `serve`, `version`)
│   └── pocketnpu-jni/                    # C ABI (`include/pocketnpu.h`) + JNI bridge (`Java_com_pocketnpu_engine_PocketNpuNative_*`)
├── android/
│   ├── engine/src/main/java/com/pocketnpu/engine/
│   │   │                                 # 14 UI-free SDK classes -> compiled into android/build/pocketnpu-engine.jar
│   │   ├── PocketNpuNative.java          # Native JNI declarations (16 entry points)
│   │   ├── PocketNpuEngine.java          # Thread-safe session lifecycle, turn queue, memory trim, telemetry state
│   │   ├── BundleSpec.java / BundleSource.java / BundleInspectResult.java
│   │   ├── OperatingProfile.java / MtpPolicy.java
│   │   ├── EngineTurnRequest.java / EngineTurnResult.java / EngineCallbacks.java
│   │   ├── HardwareDiagnostics.java / StorageInspector.java / VisionPreprocessor.java
│   │   └── LocalOpenAiServer.java        # On-device OpenAI-compatible HTTP server with Bearer token & rate guard
│   ├── app/src/main/java/com/pocketnpu/app/
│   │   ├── MainActivity.java             # 5-tab/rail navigation host, theme switcher, window insets, onTrimMemory hook
│   │   ├── ChatScreen.java               # Streaming Markdown/math/code blocks, <think> fold, photo picker, live TPS pill
│   │   ├── ModelsScreen.java             # Multi-component bundle cards, filters, Feasibility Assessor, SAF/folder import
│   │   ├── EngineScreen.java             # Live CPU/RAM/thermal/clocks, MoE cache hit/evict/prefetch gauges, Developer Mode
│   │   ├── ServerScreen.java             # Local HTTP server toggle, API key masking/rotation, QR code, cURL/Python/JS snippets
│   │   ├── SettingsScreen.java           # Theme selector (AMOLED/Dark/Light/System), Storage Manager, Privacy & Clear Cache
│   │   ├── OnboardingDialog.java         # First-launch hardware compatibility & profile recommendation wizard
│   │   ├── ChatStorage.java / ChatSettings.java / PhotoInput.java / PhoneActions.java / McpConnection.java
│   │   └── ui/{DesignTokens,UiKit,SparklineView,MemBarView,QrCodeView,MarkdownRenderer}.java
│   └── tests/PocketNpuAndroidTests.java  # Dual host (`--host`) + live Android ART (`app_process`) engine/UI unit suite
└── scripts/build_android_apk.ps1         # 2-stage build (`android/engine -> pocketnpu-engine.jar -> pocketnpu-app-arm64.apk`)
```

---

## 2. Complete End-to-End Inference Pipeline

```text
  GGUF Sources (Local File / SAF ParcelFileDescriptor / Shards / Directory / HTTP(S) Range + Block Cache)
        │
        ▼
  [1] ModelBundle::discover_and_validate() & inspect_and_plan_bundle()
        ├── Classifies roles: Primary / SecondaryShard / PleTable / MultimodalProjector / MtpHead
        ├── Builds cross-shard BTreeMap<tensor_name, TensorLocation> (no whole-file RAM copy!)
        └── Flags redundant external MTP if embedded blk.*.nextn.* exists
        │
        ▼
  [2] AdaptiveResourceScheduler (8 OperatingProfiles + SM6375 big-cluster [6,7] affinity)
        ├── Auto-sets CPU threads, expert cache budget, mmap vs pread mode
        └── Evaluates MtpPolicy::Auto (disables MTP on <=8704 MiB or FullOutOfCore devices)
        │
        ├──[If Image attached + mmproj present]────────────────────────────────────────┐
        │   [3a] vision_vlm::encode_image_phased(): streams 27 ViT layers through      │
        │        32 MiB LayerStagingArena, emits 4D M-RoPE + projected image tokens,   │
        │        then DROPS & frees all mmproj buffers before loading LLM trunk!       │
        └──────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
  [4] BundleInferenceSession::open() -> Classic (Dense mmap) OR Hybrid (Qwen4 Out-of-Core)
        ├── Resident trunk kept pinned (<1.3-1.8 GiB) + FP32 Gated DeltaNet state (62.8 MiB)
        ├── Out-of-core token_embd & IQ4_NL PLE/N-gram table (8,192-row bounded lookup cache)
        └── Routed MoE Experts (ffn_{gate,up,down}_exps):
              • Evaluates top-8 router -> checks ExpertCachePool (bounded pre-allocated slab)
              • On miss: pread from .pnpu-exp (1 syscall) or split GGUF shards (3 syscalls)
              • Background ExpertTransitionPredictor prefetches likely next-layer experts
              • Evicts coldest LFU/LRU slot back into recycled pre-allocated ring (zero churn)
        │
        ▼
  [5] Java Engine (`PocketNpuEngine`) / JNI (`com.pocketnpu.engine.PocketNpuNative`) / CLI `serve`
        ├── Streams decoded UTF-8 tokens + live telemetry JSON (`ttft`, `tok/s`, `hit%`, `VmRSS`)
        └── Exposed to Android `ChatScreen` (batched rendering) and `LocalOpenAiServer`
```
