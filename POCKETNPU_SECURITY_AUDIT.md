# PocketNPU Security & Reliability Audit (`POCKETNPU_SECURITY_AUDIT.md`)

**Initial Audit Date:** 2026-12-10 | **Post-Upgrade Re-Audit Date:** 2026-12-12  
**Scope:** Static source inspection across all 5 Rust crates + `com.pocketnpu.engine` JAR + `com.pocketnpu.app` Android UI, live fault/security verification on `DEVICE_SERIAL`, dependency footprint, and license compliance.

---

## 1. Security & Safety Finding Resolution Matrix

| ID | Original Severity | Component & Location | Status After Upgrade | Verification & Mitigation Evidence |
|---|---|---|---|---|
| **SEC-01** | **High** -> **Resolved** | [gguf.rs:1401-1490](crates/pocketnpu-core/src/gguf.rs#L1401-L1490) | **Fixed & Tested** | `read_array_header` bounds `count <= MAX_GGUF_ARRAY_LEN`, and `read_gguf_string_array` / `read_gguf_{f32,i32,u64,bool}_array` cap initial reservation at `count.min(4096)` / `count.min(16_384)`, preventing crafted `<1 KB` header DoS OOM. |
| **SEC-02** | **High** -> **Resolved** | [gguf.rs:1085-1104](crates/pocketnpu-core/src/gguf.rs#L1085-L1104) | **Fixed & Tested** | Classifier cleanly separates `MultimodalProjector`, `SecondaryShard`, `MtpHead`, and LLM models; `meta.transformer_config()` returns fail-fast `UnsupportedComponent` / `UnsupportedArchitecture` errors (`rejects_mmproj_clip_and_unsupported_architectures_fail_fast`). |
| **SEC-03** | **High** -> **Resolved** | [pack.rs:335-419](crates/pocketnpu-core/src/pack.rs#L335-L419), [expert_store.rs](crates/pocketnpu-core/src/expert_store.rs) | **Fixed & Verified on Phone** | `.pnpu-pack` refactored to bounded streaming (`PNPU_PACK_STREAM_CHUNK_BYTES`, ~4 MiB scratch); `.pnpu-exp` builder verified packing `5.89 GB` (`3,328` experts) at **`6,424 KiB` (`6.27 MiB`) `VmHWM`** and `0 KiB` swap. |
| **SEC-04** | **Medium** -> **Resolved** | [quant.rs:224-229](crates/pocketnpu-core/src/quant.rs#L224-L229) | **Fixed & Tested** | `QuantType::tensor_nbytes` uses `blocks.checked_mul(b_bytes)` returning `Option<u64>`, eliminating integer multiplication wrap prior to bounds checks. |
| **SEC-05 / SEC-06** | **Medium** -> **Mitigated** | [storage_provider.rs](crates/pocketnpu-core/src/storage_provider.rs), [bundle_weights.rs](crates/pocketnpu-core/src/bundle_weights.rs) | **Mitigated for Out-of-Core (`FullOutOfCore`); Classic Windows note remains** | Out-of-core bundles read via `StorageProvider::read_at` positional I/O (`pread(2)` / `seek_read`) with strict range-overflow checks & `Result<Err>` error handling, eliminating FUSE `SIGBUS` crashes and Windows full-file heap reads in streamed mode. *(Classic whole-file `map_file_backing` on non-Unix `cfg(not(unix))` still uses `Vec::read_to_end` when classic path is used on Windows.)* |
| **SEC-07** | **Medium** -> **Mitigated** | [serve.rs:502-507](crates/pocketnpu-cli/src/serve.rs#L502-L507), `LocalOpenAiServer.java` | **Fixed & Verified Live** | All `/v1/*` API endpoints enforce `authorize_bearer` (`401 Unauthorized` without valid Bearer token; only unauthenticated `/health` stays public without leaking protected tokens); remote storage `HttpRangeStorageProvider` redacts URL credentials (`redact_url`), masks Bearer logs (`has_bearer_token`), enforces `max_network_bytes` caps, and never transmits prompts/chats to storage providers. Verified live (`401` unauth `/v1/models`, `200` auth `/v1/models`). |
| **SEC-08** | **Low** (Accepted / Scoped) | `gguf.rs`, `loader.rs`, `kernels.rs`, `kernels_iq.rs`, `pocketnpu-vulkan`, `pocketnpu-jni` | **Audited & Tested** | `unsafe` FFI/SIMD surfaces guarded by upstream `validate_tensor_bounds`, `pocketnpu-jni` handles Android `fds` cleanly across `Java_com_pocketnpu_engine_PocketNpuNative_*`; tested cleanly under `clippy -D warnings` + unit suites. |
| **SEC-09** | **Pass / Verified** | `ChatSettings`, `ChatStorage`, `SettingsScreen`, `ServerScreen` | **Verified** | (1) Scoped Android SAF URIs without broad external storage permissions; (2) API keys masked in `ServerScreen` & clearable; (3) Clear-cache, delete-all-chats, offline-only toggle, & privacy status panel exposed in `SettingsScreen`; (4) `<\|` prompt token sanitization in `tokenizer.rs`. *(Dev reminder: `android/debug.keystore` is strictly for debug APK signing; replace before Play/production distribution.)* |

---

## 2. Concurrency, Resilience & Lifecycle Safety

- **Out-of-Core I/O & Expert Pool (`ExpertCachePool`, `CachedRangeStorageProvider`):** Uses mutex-guarded LRU/LFU metadata with fixed pre-allocated slab slots (`pinned_refs` prevent evicting in-use expert buffers while computing!).
- **Android UI / Engine Boundary (`PocketNpuEngine` & `LocalOpenAiServer`):** Strict package separation (`com.pocketnpu.engine` compiled standalone with zero `android.widget.*` dependencies); handles landscape IME overlays cleanly (`IME_FLAG_NO_EXTRACT_UI`), window insets, background task cancellation, and `onTrimMemory` cleanup without crashes verified in `logcat` & `PocketNpuAndroidTests`.

---

## 3. Supply-Chain & Licensing Verification

- **Minimal Rust Crate Tree (`Cargo.toml` / `Cargo.lock`):** `pocketnpu-core` depends **only** on `pocketnpu-hw`, `serde`, and Unix `libc` (`0.2`); no third-party HTTP/TLS crates (`HttpRangeStorageProvider` uses `std::net::TcpStream` + pluggable `RemoteRangeTransport` or `curl` if HTTPS).
- **Dual License:** **`Apache-2.0 OR MIT`** ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).
- **Embedded SqueezeNet 1.1 Notice:** Attributed under **BSD 3-Clause License** in `crates/pocketnpu-core/assets/NOTICE.txt` and `android/app/src/main/res/raw/vision_notice.txt`.
- **Audit Gap:** `cargo-audit` was not installed/run offline; runtime security verification covered `clippy -D warnings`, workspace unit tests, `PocketNpuAndroidTests`, and live HTTP Bearer rejection on device.
