# PocketNPU Storage Hierarchy & Out-of-Core Streaming (`POCKETNPU_STORAGE_STREAMING.md`)

**Version:** `0.1.0-alpha.5`  
**Primary Source Modules:** [storage_provider.rs](crates/pocketnpu-core/src/storage_provider.rs), [pocketnpu-hw/src/storage.rs](crates/pocketnpu-hw/src/storage.rs), [bundle_weights.rs](crates/pocketnpu-core/src/bundle_weights.rs), [expert_store.rs](crates/pocketnpu-core/src/expert_store.rs), [tensor_store.rs](crates/pocketnpu-core/src/tensor_store.rs)

---

## 1. Storage Provider Interface & Tier Classification

`StorageProvider` (`Send + Sync`) abstracts positional byte-range access (`read_at(offset, dst)`) across local filesystems, Android SAF file descriptors, removable media, and remote byte-range endpoints:

| `StorageTier` | Implementation / Transport | Suitability for Live MoE Weights (`suitable_for_live_weights`) | Observed Hardware Behavior |
|---|---|---|---|
| `InternalFlash` | `LocalFileStorageProvider` (`pread(2)` on Unix/Android, `seek_read` on Windows) | **`true`** on `/data` `f2fs`/`ext4` or host NTFS/SSD | POCO X4 Pro UFS 2.2 (`/data` `dm-41`, `f2fs`): **`488.3 MiB/s`** cold seq, **`184.4 MiB/s`** `256K` rand, **`~260 MiB/s`** `.pnpu-exp` coalesced. Host NTFS `C:\` & `G:\`: probed via `GetDiskFreeSpaceExW` (`ntfs/fixed`). |
| `InternalFlash` (FUSE) | Android `/storage/emulated/0` (`/dev/fuse`) | Deprioritized (`rank_storage_targets`) | FUSE syscall latency & earlier `mmap` `ENOTCONN (107)` fault under stress -> import/stage into internal `f2fs`. |
| `AndroidSafFd` | `ParcelFileDescriptor` (`dup` FD -> `pread(2)`) | `true` for backing/streaming (import recommended for hot experts) | Verified zero-permission scoped access without `READ_EXTERNAL_STORAGE` / all-files hacks. |
| `ExternalRemovable` | MicroSD (`vfat`/`exfat`) / USB OTG | **`false`** (backing/import only) | SD `~17.8 MiB/s` (FAT32 `4 GiB` file limit); USB 2.0 OTG `<= 42 MiB/s`. |
| `HttpRange` | `HttpRangeStorageProvider` (`TcpStream` HTTP/1.1 + optional HTTPS transport) wrapped in `CachedRangeStorageProvider` (`PNPBCAC1` `.idx`/`.bin`) | **`false`** (backing + persistent block cache only) | Verified HTTPS `Range: bytes=...` against Hugging Face (`~1.7 MiB/s` WAN broadband, `~45 ms` rand RTT -> unsuitable as RAM equivalent). |
| `CloudObject` | Authenticated range config (`RemoteProviderConfig`, Google Drive / S3 via caller `RemoteRangeTransport`) | **`false`** (backing + local persistent cache only) | Enforces `max_network_bytes`, offline fallback when cached, credential URL redaction, and never transmits prompts/chats. |
| `InMemory` | `InMemoryStorageProvider` | Unit / self-test only | Deterministic test suites. |

---

## 2. Out-of-Core Execution Loop & Coalescing Architecture

Instead of reading an entire multi-GiB file into physical RAM or letting `mmap` trigger uncontrolled Android ZRAM thrashing:

1. **Cross-Shard Offset Index (`bundle.rs`):** `ModelBundle::open` reads only GGUF headers/tensor descriptors via `ProviderReader`, mapping every tensor name to `(component_idx, byte_offset, nbytes, shape, quant)`.
2. **Contiguous Expert Store (`expert_store.rs`):** Each MoE layer has scattered `ffn_gate_exps`, `ffn_up_exps`, and `ffn_down_exps` slices across shards. `build_expert_store_sidecar` streams them incrementally (`6.27 MiB` peak RSS for `3,328` experts / `5.89 GB`!) into **4 KiB-aligned `[gate|up|down]` records (`PNPUEXP1`)** with optional FNV-1a checksums, reducing cache misses from **3 scattered `pread` calls to 1 coalesced sequential read**.
   - Measured phone speedup (`DEVICE_SERIAL`, `qwen4exp` `low-ram`): prefill jumped **`6.08 -> 8.96 tok/s` (`1.47×`)** and TTFT fell **`4,954.3 ms -> 3,380.4 ms`**.
3. **Router-Driven Fetch + Predictive Prefetch + Pool Recycling (`tensor_store.rs`, `moe.rs`):**
   - Actual MoE top-8 router scores are evaluated **first** (prefetch never alters expert choice).
   - Cache hits read directly from `ExpertCachePool`; misses fetch via `ExpertStoreReader` or 3-`pread` shard fallback into recycled slots (pinning active experts via `pinned_refs`).
   - `ExpertTransitionPredictor` tracks layer-to-layer transition history and schedules asynchronous prefetch jobs on `io_threads` worker threads (`140–141 / 162` prefetch hits in text mode; `514 / 591` in multimodal mode on phone).
4. **Sequential Chunked Non-Expert Streaming (`bundle_weights.rs`):** When `FullOutOfCore` is active, dense layer tensors and huge `output.weight` (`248k` vocab) stream through `LayerStagingArena` in bounded `8 MiB` (`DEFAULT_STREAM_CHUNK_BYTES`) chunks and drop cleanly afterward.
