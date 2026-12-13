# PocketNPU Compatibility Matrix (`POCKETNPU_COMPATIBILITY_MATRIX.md`)

**Updated Date:** 2026-12-12 | **Workspace Version:** `0.1.0-alpha.5`

---

## 1. Model Architectures & Multi-Component GGUF Support

| Architecture / Component | GGUF Identifiers / Roles | Discovery & Parser (`gguf.rs`, `bundle.rs`) | Execution Status | Evidence / Parity Basis |
|---|---|---|---|---|
| **Llama / Mistral v1–2** | `llama` (`Single` / sharded) | **Supported** | **Implemented & verified** | Classic `TransformerModel` + `BundleInferenceSession::Classic`; `cos >= 0.99976`. |
| **Qwen2 / Qwen2.5** | `qwen2` | **Supported** | **Implemented & verified** | Verified live (`Qwen2.5-0.5B-Instruct` `Q4_K_M`/`Q5_K_M`/`Q8_0`, `Medimind-1.5B` `Q8_0`, live Android APK chat `18.4 t/s`). |
| **Qwen3** | `qwen3` | **Supported** | **Implemented (code + `/think` flag)** | Explicit Q/K norm & reasoning tag handling in `transformer.rs` / `tokenizer.rs` (untested against external Qwen3 GGUF on phone). |
| **Qwen4-35B-A3B / `qwen4exp`** | `qwen4`, `qwen4moe`, `qwen4exp` | **Supported** (`split.no/count`, `PleTable`, embedded/external `MTP`) | **Implemented & verified on `8.01 GiB` >RAM fixture** | Hybrid 30× Gated DeltaNet (`FP32`) + 10× QSA Full-Attn (sigmoid Q-gate + partial MRoPE + indexer) + `hc=4` + `256`-expert top-8 MoE + shared expert + `IQ4_NL` PLE/N-gram; full `32.77 GiB` HF checkpoint unexecuted due to WAN time. |
| **Vision Projectors (`mmproj`)** | `general.type=mmproj`, `clip` (`qwen3vl_merger`) | **Supported** (rejected as standalone LLM; paired in `ModelBundle`) | **Implemented & verified (`mmproj-F32.gguf`)** | Phased ViT encode (`334` F32 tensors, `1.664 GiB`) emitted `16` visual tokens on phone & dropped `mmproj` cleanly before LLM load. *(Fallback SqueezeNet classifier when no `mmproj` attached.)* |
| **MTP Speculative Heads** | `blk.*.nextn.*` / `mtp-*.gguf` (`dflash`/`nextn`) | **Supported** (auto-suppresses redundant external `MTP`) | **Implemented & verified (`MtpPolicy::Auto` disables on SM6375)** | Verified both embedded drafting & empirical `0/7` slowdown (`0.62 t/s`) proving `Auto` disable policy. |
| **Mistral3 / Gemma3 (`rnj-1`)** | `mistral3`, `gemma3` | **Detected & fail-fast rejected** | **Explicitly Unsupported (`UnsupportedArchitecture`)** | Replaced earlier silent-garbage exit (`SEC-02` fix); returns clear UI/CLI error. |

---

## 2. GGUF Quantization Types (`quant.rs`, `kernels.rs`, `kernels_iq.rs`)

| GGML ID | Format | Bytes / Block | Dequant (`F32`) | Fast ARM64 DotProd / NEON Kernel | `.pnpu-pack` / `.pnpu-exp` | Verified Phone / Test Speed (`DEVICE_SERIAL`) |
|---|---|---|---|---|---|---|
| `0` | `F32` | 4 B / 1 w | Native | `f32_neon_4x` | `.pnpu-exp` | `6.37 – 6.68 GOPS` |
| `2` | `Q4_0` | 18 B / 32 w | Native | **DotProd (`q4_0_q8_0_dotprod`)** | Both | `18.44` raw / `19.83 GOPS` packed |
| `6`, `7` | **`Q5_0`, `Q5_1`** | 22 / 24 B / 32 w | Native | **DotProd (`kernels_iq.rs` + `Q8_0` `bsum`/`d_sum`)** | `.pnpu-exp` | Fixed `Qwen2.5-0.5B` `Q5_K_M` (`3.99 -> 20.92 t/s`)! |
| `8` | `Q8_0` | 34 B / 32 w | Native | **DotProd (`q8_0_q8_0_dotprod`)** | Both | `22.89 GOPS` raw / `25.90` packed (`52.97` prefill / `22.27 t/s` decode `0.5B`) |
| `10`, `11` | **`Q2_K`, `Q3_K`** | 84 / 110 B / 256 w | Native | **DotProd (`kernels_iq.rs`)** | `.pnpu-exp` | Unit-tested & DotProd-routed (`F32` fallback removed) |
| `12` | **`Q4_K`** | 144 B / 256 w | Native | **DotProd (`q4_k_q8_k_dotprod`)** | Both | **`30.54 – 37.75 GOPS`** (`48.44` `M=32`, **`47.62` / `22.82–24.58 t/s`** `0.5B`) |
| `13` | `Q5_K` | 176 B / 256 w | Native | **DotProd (`q5_k_q8_k_dotprod`)** | Both | `20.01 GOPS` (`39.01` / `20.92 t/s` `0.5B`) |
| `14` | `Q6_K` | 210 B / 256 w | Native | **DotProd (`q6_k_q8_k_dotprod`)** | Both | `19.28 GOPS` |
| `16`, `17` | **`IQ4_NL`, `IQ4_XS`** | 18 B / 32 w; 136 B / 256 w | Native (`KVALUES_IQ4NL`) | **DotProd + NEON `vqtbl1q_s8` (`kernels_iq.rs`)** | `.pnpu-exp` | Verified live in `16.78M`-row `qwen4exp` PLE table |
| `1`, `30`, `3`, `15` | `F16`, `BF16`, `Q4_1`, `Q8_K` | 2..292 B | Native | `F32DequantFallback` | `.pnpu-exp` | Parity verified (`F16`/`BF16` used in `mmproj`/`mtp` norms & biases) |
| `18..23`, `29`, `34..39` | `IQ1_*`, `IQ2_*`, `IQ3_*`, `TQ*`, `MXFP4` | — | Fallback / Unsupported | **Unsupported / Fallback** | No | Fails/falls back without silent corruption |

---

## 3. Backends, Storage Providers, JNI & Android SDK Matrix

| Component | POCO X4 Pro (`SM6375`) Status | Integration Details |
|---|---|---|
| **ARM64 CPU (`NEON` + `asimddp`)** | **Primary Active Engine** | `2× A78` decode `[6,7]`, big-cluster `M=32` prefill bypasses A55 barrier straggling. |
| **Vulkan 1.1 (`Adreno 619`)** | **Gated Off (`allow_gpu=false`) on SM6375** | Measured `11.42 GFLOPS` vs `48.44 GOPS` CPU; UI & scheduler report honestly rather than faking speedup. |
| **OpenCL / Qualcomm DSP NPU** | **Probe Only / Unsupported** | OpenCL has 0 compute kernels; `libQnn*.so` absent on device (`allow_npu=false`). |
| **Local `f2fs` (`/data`) & `CachedRangeStorageProvider`** | **Supported (Primary Live Tier)** | Positional `pread`, persistent `.bin`/`.idx` LRU cache, offline mode. |
| **SAF `fd` / `sdcard` FUSE / SD / USB OTG / HTTP(S)** | **Supported with Suitability Ranking** | SAF `ParcelFileDescriptor` passes to JNI; `rank_storage_targets` marks SD/USB/Cloud as backing storage. |
| **Android Engine (`pocketnpu-engine.jar`) & App UI** | **Separated & Verified on ART (`app_process` + APK)** | 14 UI-free SDK classes (`com.pocketnpu.engine`) + 5-destination APK (`562 ms` launch, `98.9 MiB` PSS). |
