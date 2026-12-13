# PocketNPU Prioritised Implementation Roadmap & Execution Record (`POCKETNPU_IMPLEMENTATION_ROADMAP.md`)

**Audit Date:** 2026-12-10 | **Upgrade Verification Completed:** 2026-12-12  
**Overall Engineering Verdict:** Phases 0–4 and the Engine/App Separation + Complete UI/UX Redesign are **implemented, unit-tested on host & Android ART, and verified live on POCO X4 Pro 5G (`DEVICE_SERIAL`)**. Remaining items below reflect post-delivery external download / optional kernel extensions.

---

## Completed & Verified Engineering Phases (`Phase 0 -> Phase 4 + UI Redesign`)

| Phase | Delivered Scope & Key Modules | Verification Evidence (`DEVICE_SERIAL` & Host) | Status |
|---|---|---|---|
| **Phase 0: Hardening & Prerequisites** | Fail-fast `mmproj`/`mistral3`/`gemma3` gate (`gguf.rs:1085`), capped GGUF array pre-alloc (`gguf.rs:1412`), `checked_mul` in `quant.rs:224`, streaming `.pnpu-pack` (`pack.rs:335`) | `rejects_mmproj_clip_and_unsupported_architectures_fail_fast` + `cargo test --workspace` + live APK rejection of incompatible files | **DONE & VERIFIED** |
| **Phase 1: Multi-Component GGUF & Out-of-Core Store** | `ModelBundle` (`bundle.rs`), `StorageProvider` (`storage_provider.rs`: local `pread`, SAF `fd`, HTTP/HTTPS Range, `.bin`/`.idx` persistent block cache), `.pnpu-exp` 4 KiB-aligned builder (`expert_store.rs`), bounded `ExpertCachePool` + `ExpertTransitionPredictor` + `LayerStagingArena` (`tensor_store.rs`) | `8.01 GiB` 2-shard `qwen4exp` + `mmproj` + `mtp` (`10.77 GiB` bundle) inspected (`6.27 MiB` `.pnpu-exp` pack RSS) and streamed live at **`241.4 – 421.0 MiB` `VmHWM`**, **`0 KiB` ZRAM swap**, `1.47×` prefill gain | **DONE & VERIFIED** |
| **Phase 2: ARM64 Quant Speed Tuning & Scheduler** | Native ARM64 DotProd (`vdotq_s32`) + `Q8_0ActivationBlock` `bsum`/`d_sum` for `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `IQ4_NL`, `IQ4_XS` (`kernels.rs`, `kernels_iq.rs`), `big_cluster` affinity fixing A55 `M=32` straggling, Adreno 619 `allow_gpu=false` gate (`scheduler.rs`) | `Q4_K` **`30.54–37.75 GOPS` > `Q5_K` (`20.01`) > `Q6_K` (`19.28`)**; `Qwen2.5-0.5B`: `Q4_K_M` `47.62 / 22.82–24.58 t/s`, `Q5_K_M` `39.01 / 20.92 t/s`, `Q8_0` `52.97 / 22.27 t/s`; `Medimind-1.5B`: `16.43 / 8.55 t/s` | **DONE & VERIFIED** |
| **Phase 3: `qwen4exp` Hybrid Architecture** | `linear_attn.rs` (`FP32` Gated DeltaNet), `hybrid_moe.rs` (QSA + sigmoid gate + partial MRoPE + indexer), `hyper_conn.rs` (`hc=4`), `moe.rs` (`256` experts top-8 + shared expert), `engram.rs` (`IQ4_NL` PLE + `8,192`-row hot cache), `kv_cache.rs` (`F16`/`Q8_0`) | Full unit/parity suites + live 2-shard `qwen4exp` execution on `DEVICE_SERIAL` (`prefetch_hits = 140–141 / 162`, `expert_evictions = 387`, zero crashes) | **DONE & VERIFIED** *(real 40L HF weight parity deferred pending download)* |
| **Phase 4: Phased Vision (`mmproj`) & MTP Policy** | `vision_vlm.rs` (27-layer ViT + `qwen3vl_merger` sequential phase + full unload), `mtp.rs` (`MtpPolicy::Auto` gate disabling MTP on `<= 8704 MiB` / `FullOutOfCore`), SqueezeNet fallback intact | Real `1.664 GiB mmproj-F32.gguf` + PNG -> **`16` visual tokens** (`421.0 MiB` `VmHWM` total, `0` swap); forced MTP proved `1.73 -> 0.62 t/s` (`0/7` accepted), validating `Auto` disable | **DONE & VERIFIED** |
| **Separation & UI Redesign: Engine JAR + 5-Tab App** | Standalone `crates/pocketnpu-jni` (`com.pocketnpu.engine.PocketNpuNative_*`) + `android/engine` -> `pocketnpu-engine.jar` (`LocalOpenAiServer` + Bearer auth, `PocketNpuEngine`), 5-tab UI (`Chat`, `Models`, `Engine`, `Server`, `Settings`), 4 themes (AMOLED default), Onboarding, `MarkdownRenderer`, `QrCodeView`, `SparklineView`/`MemBarView`, `PocketNpuAndroidTests`, `build_android_apk.ps1` | Cold start **`1,719 -> 562–757 ms`**, `TOTAL PSS` **`146.7 -> 98.9–99.2 MiB`**, `gfxinfo` `50th=10-13ms`, live Chat **`18.4 t/s` (`TTFT 741 ms`)**, `EngineScreen` live thermals/clocks/RAM, `GET /health` `200`, unauth `/v1/models` `401`, `PocketNpuAndroidTests` pass on Host & Android ART | **DONE & VERIFIED** |

---

## Remaining Post-Delivery Operational & Optional Follow-Ups

1. **Full `32.77 GiB` HF Checkpoint Validation (Operational / WAN-Bound):** Pull the complete 40-layer `Qwen4-35B-A3B-UD-Q4_K_M` shards onto internal UFS (`~5.5h` over `~1.7 MiB/s` WAN; verified remotely via HTTPS Range) and compare greedy output logits against desktop `llama.cpp` across multi-turn prompts (expected UFS-bound speed on SM6375: `~0.35–0.8 tok/s`).
2. **Optional Sub-3-Bit IQ DotProd Kernels (`kernels_iq.rs`):** Add dedicated DotProd kernels for `IQ1_*` / `IQ2_*` / `IQ3_*` if targeting extreme sub-3-bit quantizations (`IQ4_NL`, `IQ4_XS`, `Q2_K`, `Q3_K`, `Q5_0`, `Q5_1` are already natively accelerated).
3. **Production Release Signing & Play Store Prep:** Replace development `android/debug.keystore` with a release keystore and wire an optional Google Drive OAuth provider via `RemoteRangeTransport` if direct Drive streaming (beyond Android SAF) is desired.
