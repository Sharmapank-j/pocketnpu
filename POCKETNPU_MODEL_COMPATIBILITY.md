# PocketNPU Model & Quantization Compatibility Specification (`POCKETNPU_MODEL_COMPATIBILITY.md`)

**Version:** `0.1.0-alpha.5`  
**Sources:** [model_format.rs](crates/pocketnpu-core/src/model_format.rs), [gguf.rs](crates/pocketnpu-core/src/gguf.rs), [bundle.rs](crates/pocketnpu-core/src/bundle.rs), [quant.rs](crates/pocketnpu-core/src/quant.rs), [kernels.rs](crates/pocketnpu-core/src/kernels.rs), [kernels_iq.rs](crates/pocketnpu-core/src/kernels_iq.rs), [kernels_x86.rs](crates/pocketnpu-core/src/kernels_x86.rs)

---

## 1. Model Format Registry (`model_format.rs`)

| `ModelFormat` | Detection Method | Metadata / Tensor Parsing | Runtime Execution Support | Verified Status (2026-12-13) |
|---|---|---|---|---|
| **GGUF (`gguf`)** | Magic `"GGUF"` (v2/v3, single & `split.no`/`split.count`) | Full bounded metadata, tokenizer, & offset index | **Full Inference + Embeddings** | Verified (`Qwen2.5-0.5B`, `Medimind-1.5B`, `qwen4exp`, `mmproj-F32`, `mtp-*`). |
| **SafeTensors (`safetensors`)** | 8-byte LE header length + `{` JSON validation (64 MiB cap, bounds-checked) | Zero-dependency `JsonCursor` extracts dtype, shape, & `[start, end]` offsets | **Inspection Only (`executable_in_runtime: false`)** | Verified live via `pocketnpu_inspect_model_json` / `pocketnpu.py` (`tiny.safetensors`). |
| **ONNX (`onnx`)** | Protobuf ModelProto field sniffer (`ir_version` + producer/opset wire tags) | Header magic & metadata identification | **Inspection Only (`executable_in_runtime: false`)** | Verified live via `pocketnpu_inspect_model_json` / `pocketnpu.py` (`tiny.onnx`). |
| **PocketNPU Stores (`pnpu_pack`, `pnpu_exp`)** | Magic `"PNPU"` / `"PNPUEXP1"` | Header & checksum validation | **Native Sidecars for GGUF** | `.pnpu-pack` & `.pnpu-exp` verified live. |

---

## 2. Model Architectures & Auxiliary Component Roles

| Architecture / Role | Identifiers (`gguf.rs`, `bundle.rs`) | Discovery & Validation | Execution Pipeline | Verification Basis |
|---|---|---|---|---|
| **Llama / Mistral v1–2** | `general.architecture=llama` | Supported (`MainPrimary` / `SplitShard`) | Classic `TransformerModel` + KV prefix reuse + embeddings | Verified unit/parity suite (`cos >= 0.99976`). |
| **Qwen2 / Qwen2.5** | `general.architecture=qwen2` | Supported | `TransformerModel` + GPT-2 byte-BPE + embeddings | Verified live on Windows `x86_64` & POCO X4 Pro (`Q4_K_M`, `Q5_K_M`, `Q8_0`, `Medimind-1.5B`). |
| **Qwen3** | `general.architecture=qwen3` | Supported | Explicit Q/K norm + `/think` chat template support | Code + unit tests (awaiting external Qwen3 checkpoint run). |
| **Qwen4 MoE / Hybrid** | `qwen4`, `qwen4moe`, `qwen4exp` | Supported (sharded + `PleTable` + embedded/external `MTP`) | 3:1 `FP32` Gated DeltaNet + QSA Full-Attn (`sigmoid` Q-gate, partial MRoPE, indexer) + `hc=4` + `256`-exp top-8 MoE + `IQ4_NL` PLE + embeddings | Verified live on `8.01 GiB` >RAM 2-shard `qwen4exp` fixture on `DEVICE_SERIAL`; full `32.77 GiB` HF weights unexecuted due to WAN time. |
| **Vision Projector (`mmproj`)** | `general.type=mmproj`, `clip` (`qwen3vl_merger`) | Paired inside `ModelBundle`; **fail-fast rejected** as standalone LLM | Phased `vision_vlm.rs` ViT (`27` layers) emits continuous 4D M-RoPE visual tokens & frees storage before LLM load | Verified live on `DEVICE_SERIAL` with real `1.664 GiB mmproj-F32.gguf` (`16` tokens, `421 MiB` `VmHWM`); standalone rejection verified via Python (`MMPROJ inspect`). |
| **MTP Heads (`mtp`)** | Embedded `blk.*.nextn.*` / external `mtp-*.gguf` | Auto-flagged `redundant_external_mtp=true` if embedded exists; rejected standalone | `MtpPolicy::Auto` disables on `<= 8704 MiB` / `FullOutOfCore` | Verified real `1.869 GiB mtp-Qwen4-35B-A3B-Q8_0.gguf` inspection + empirical `0.62 t/s` disable rationale. |
| **Gemma3 (`rnj-1`), Mistral3 (`Ministral-3`), Audio** | `gemma3`, `mistral3`, etc. | Detected cleanly | **Fail-fast rejected (`UnsupportedArchitecture`)** | Verified live via Python `npu.inspect_model(rnj-1-instruct-Q4_K_M.gguf)` returning explicit error. |

---

## 3. Quantization Kernel Coverage (`quant.rs`, `kernels.rs`, `kernels_iq.rs`, `kernels_x86.rs`)

| GGML ID | Format | Bytes / Block | ARM64 (`SM6375` `asimddp`) | `x86_64` (`AVX2 + FMA`) | Universal Scalar Fallback | Parity / Notes |
|---|---|---|---|---|---|---|
| `0` | `F32` | `4 B / 1` | NEON `f32_neon_4x` | `f32_dot_row_avx2_fma` (`12.21 / 25.37 GFLOPS`) | Yes | Exact reference. |
| `1`, `30` | `F16`, `BF16` | `2 B / 1` | Dequant -> F32 | Dequant -> F32 | Yes | Also supported for `KvCacheDtype::F16`. |
| `2` | `Q4_0` | `18 B / 32` | **`q4_0_q8_0_dotprod`** (`21.56 GOPS`) | **`vec_dot_q4_0_q8_0_avx2`** (`44.79 GOPS`) | Yes | `cos = 0.999910`. |
| `6`, `7` | `Q5_0`, `Q5_1` | `22 / 24 B / 32` | **`kernels_iq.rs` DotProd** (`5×` speedup on `0.5B`) | Scalar `vec_dot` (`bsum` optimization applies) | Yes | Fixed `Qwen2.5-0.5B` `Q5_K_M` regression. |
| `8` | `Q8_0` | `34 B / 32` | **`q8_0_q8_0_dotprod`** (`24.88 GOPS`) | **`vec_dot_q8_0_q8_0_avx2`** (`48.22 GOPS` packed) | Yes | Also supported for `KvCacheDtype::Q8_0` (`cos=0.999907`). |
| `10`, `11` | `Q2_K`, `Q3_K` | `84 / 110 B / 256` | **`kernels_iq.rs` DotProd** | Scalar (`F32DequantFallback`) | Yes | Ready for aggressive sub-4-bit `Qwen4-35B`. |
| `12` | **`Q4_K`** | `144 B / 256` | **`q4_k_q8_k_dotprod`** (`53.41 GFLOPS` `M=32`) | **`vec_dot_q4_k_q8_k_avx2`** (`49.07 GFLOPS` `M=32`) | Yes | Primary balanced quant (`cos = 0.999994`). |
| `13` | `Q5_K` | `176 B / 256` | **`q5_k_q8_k_dotprod`** (`26.40 GOPS` packed) | **`vec_dot_q5_k_q8_k_avx2`** (`45.26 GOPS`) | Yes | `cos = 0.999993`. |
| `14` | `Q6_K` | `210 B / 256` | **`q6_k_q8_k_dotprod`** (`26.98 GOPS`) | **`vec_dot_q6_k_q8_k_avx2`** (`42.17 GOPS`) | Yes | Used for `output.weight` / `token_embd` in `Q4_K_M`. |
| `16`, `17` | `IQ4_NL`, `IQ4_XS` | `18 B / 32`, `136 B / 256` | **`kernels_iq.rs` DotProd + `vqtbl1q_s8`** | Scalar | Yes | Verified live in `qwen4exp` `IQ4_NL` PLE table. |
| `3`, `15` | `Q4_1`, `Q8_K` | `20 / 292 B` | Scalar dequant/dot | Scalar | Yes | `Q8_K` used heavily for activation quantization. |
| `18..23`, `29`, `34..39` | `IQ1_*`, `IQ2_*`, `IQ3_*`, `TQ*`, `MXFP4` | — | **Explicitly unaccelerated / unsupported** | **Explicitly unaccelerated / unsupported** | Dequant fallback/error | Never silently returns corrupted weights. |
