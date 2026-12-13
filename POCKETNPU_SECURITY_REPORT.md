# PocketNPU Security, Privacy & Reliability Report (`POCKETNPU_SECURITY_REPORT.md`)

**Report Date:** 2026-12-13  
**Workspace Version:** `0.1.0-alpha.5`  
**Prior Baseline & Live Audit Reference:** [POCKETNPU_SECURITY_AUDIT.md](POCKETNPU_SECURITY_AUDIT.md)

---

## 1. Input Parsing, Overflow & Bounds Safety

| Security Domain | Code Controls & Locations | Verification Status |
|---|---|---|
| **GGUF Header & Metadata DoS** | [gguf.rs:1401-1490](crates/pocketnpu-core/src/gguf.rs#L1401-L1490): `read_array_header` rejects `count > MAX_GGUF_ARRAY_LEN`; string/numeric array readers cap initial pre-allocation (`count.min(4096)` / `16_384`), neutralizing `<1 KB` OOM DoS headers. | **Verified via unit suite** |
| **SafeTensors JSON / Range Safety** | [model_format.rs](crates/pocketnpu-core/src/model_format.rs): caps JSON header at `MAX_SAFETENSORS_HEADER_BYTES` (`64 MiB`), parses via zero-dependency `JsonCursor` without recursion DoS, and validates every `data_offsets` range against file length. | **Verified via unit + live Python test** |
| **Tensor Byte Overflow** | [quant.rs:224-229](crates/pocketnpu-core/src/quant.rs#L224-L229): `QuantType::tensor_nbytes` uses checked multiplication (`blocks.checked_mul(b_bytes)`), preventing integer wrap before buffer indexing. | **Verified via unit suite** |
| **Fail-Fast Component Rejection** | [gguf.rs:1085-1104](crates/pocketnpu-core/src/gguf.rs#L1085-L1104) + [bundle.rs](crates/pocketnpu-core/src/bundle.rs): rejects standalone `mmproj`, `mtp` heads, `clip`, `gemma3`, and `mistral3` with structured `UnsupportedArchitecture` / `MissingPrimaryModel` errors. | **Verified live on `mmproj-F32`, `mtp-Qwen4`, and `rnj-1-instruct` (`gemma3`)** |
| **Streaming Sidecar Bounded Writes** | [pack.rs](crates/pocketnpu-core/src/pack.rs) & [expert_store.rs](crates/pocketnpu-core/src/expert_store.rs): bounded chunk writes + optional FNV-1a integrity verification (`ChecksumMismatch`). | **Verified on `DEVICE_SERIAL` (`6.27 MiB` `VmHWM` building `5.89 GB` `.pnpu-exp`)** |

---

## 2. FFI, Memory Lifetime, Concurrency & Crash Resilience

- **FFI Boundary (`c_api.rs` & `lib.rs`):** Every C ABI entry point wraps execution in `std::panic::catch_unwind`, records thread-local diagnostics retrievable via `pocketnpu_last_error_copy()`, sanitizes interior NUL bytes in JSON responses, and exposes explicit cleanup (`pocketnpu_session_free`, `pocketnpu_free_string`).
- **Cancellation Integrity (`runtime.rs`, `runner.rs`, `c_api.rs`):** During 2026-12-13 cross-platform validation, Python streaming callback tests revealed that `SessionEngine::Classic` ignored mid-generation `cancelled()` signals; fixed immediately via `generate_from_mapped_with_session_cancellable`, verified by stopping 24-token generation cleanly after 2 tokens (`stop_reason: "cancelled"`).
- **Concurrency & Anti-Eviction Locks (`tensor_store.rs`, `pool.rs`):** `ExpertCachePool` pairs mutex-protected LRU/LFU metadata with `pinned_refs` so active computing threads cannot have expert slabs overwritten; `ClusterPool` uses cache-line-aligned atomic epochs (`SeqCst`/`Acquire`/`Release`) with zero locks on the hot worker loop.
- **Residual Caveat (`loader.rs`):** In out-of-core mode (`Hybrid`), all reads use positional `pread(2)` / `seek_read` (`StorageProvider::read_at`). Only the legacy classic whole-file path on non-Unix hosts (`cfg(not(unix))`) falls back to reading file bytes if used directly without streaming.

---

## 3. Network, Credential, Privacy & License Hygiene

1. **Zero Forced Network / Telemetry:** All local GGUF inference runs offline with no account login, analytics phone-home, or cloud prompt forwarding.
2. **Bearer Authentication & Bind Safety (`serve.rs`):**
   - `pocketnpu serve` binds `127.0.0.1` by default, rejects remote binding without authentication unless explicitly flagged (`allow_insecure_remote`), enforces `MAX_HEADER_BYTES` (`64 KiB`) and `MAX_BODY_BYTES` (`4 MiB`), and gates `/v1/models`, `/v1/chat/completions`, `/v1/completions`, and **`/v1/embeddings`** behind Bearer tokens (`401 Unauthorized` tested unauthenticated vs `200 OK` authenticated).
3. **Remote Storage Redaction (`storage_provider.rs`):** `HttpRangeStorageProvider` redacts embedded URL credentials (`redact_url`), masks Bearer headers (`has_bearer_token`), enforces configurable `max_network_bytes` budgets, and never sends user prompts to storage endpoints.
4. **Prompt Token Sanitization (`tokenizer.rs`):** Special chat control tokens (`<|...|>`) in user text are escaped/sanitized cleanly.
5. **Licensing & Minimal Dependencies:** Workspace is dual-licensed **`Apache-2.0 OR MIT`** ([LICENSE-APACHE](LICENSE-APACHE), [LICENSE-MIT](LICENSE-MIT)); embedded SqueezeNet 1.1 fallback carries its **BSD 3-Clause** notice ([NOTICE.txt](crates/pocketnpu-core/assets/NOTICE.txt)). `cargo-audit` was not run offline; security verification combines `cargo clippy -- -D warnings` (host + Android), `cargo test --workspace` (`101` tests), Python/C ABI soak checks, and on-device ART/APK verification.
