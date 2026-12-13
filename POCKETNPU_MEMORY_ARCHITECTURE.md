# PocketNPU Memory Architecture & Budget Analysis (`POCKETNPU_MEMORY_ARCHITECTURE.md`)

**Version:** `0.1.0-alpha.5`  
**Primary Source Modules:** [crates/pocketnpu-hw/src/memory.rs](crates/pocketnpu-hw/src/memory.rs), [crates/pocketnpu-core/src/memory.rs](crates/pocketnpu-core/src/memory.rs), [tensor_store.rs](crates/pocketnpu-core/src/tensor_store.rs), [kv_cache.rs](crates/pocketnpu-core/src/kv_cache.rs), [engram.rs](crates/pocketnpu-core/src/engram.rs), [pack.rs](crates/pocketnpu-core/src/pack.rs)

---

## 1. Cross-Platform Physical RAM & Safe Budget Model

PocketNPU probes real available memory on every OS without assuming unlimited swap:

| Platform | OS Probe API | Measured Values | `safe_model_budget_kib` Formula |
|---|---|---|---|
| **Android ARM64 (`DEVICE_SERIAL`)** | `/proc/meminfo` + `/proc/swaps` | `MemTotal = 5,567,608 KiB` (`5.31 GiB`), idle `MemAvailable = 2.86–3.33 GiB` (`2.93 GiB` in 2026-12-13 run), ZRAM `6.00 GiB`, Dalvik `heapgrowthlimit=256m` / `heapsize=512m` | `available - max(384 MiB, 20% available)` = **`~2.29–2.35 GiB`** |
| **Windows `x86_64` Host** | `GlobalMemoryStatusEx` (`KERNEL32`) | `total = 16,478,072 KiB` (`15.71 GiB`), `available = 4,294,840–5,075,xxx KiB` (`4.10–4.84 GiB`), `pagefile.sys = 7.75–8.00 GiB` | `available - 20%` (`~3.44–3.87 GiB` under load) |
| **Linux / macOS** | `/proc/meminfo` / `sysctlbyname("hw.memsize")` + `vm_stat` | Supported in [pocketnpu-hw/src/memory.rs](crates/pocketnpu-hw/src/memory.rs) | Identical reserve floor (`384 MiB` Android, `20%` desktop) |

---

## 2. Memory Tiers & Bounded Pre-Allocated Slabs

To eliminate `lmkd` kills, ZRAM swap thrash, and per-token heap churn during models larger than physical RAM:

1. **Streaming Sidecar Builders (`6.27 MiB` Peak RSS):**
   - `.pnpu-pack` (`pack.rs`) refactored to chunked `PNPU_PACK_STREAM_CHUNK_BYTES` writes instead of buffering whole weight arrays (`2.39 GiB` -> `6.27 MiB`).
   - `.pnpu-exp` (`expert_store.rs`) streams 4 KiB-aligned `[gate|up|down]` records sequentially; packing `3,328` experts (`5.89 GB`) on POCO X4 Pro measured **`6,424 KiB` (`6.27 MiB`) `peak_VmHWM`** and **`0 KiB` `VmSwap`**.
2. **Paged KV Cache (`kv_cache.rs`):**
   - Pre-allocates contiguous `[layer][kv_head][pos]` buffers up front for `F16` (`2 B/elem`) or `Q8_0` (`1.0625 B/elem`), executing tiled causal attention with `KV_TILE = 64` and `PREFILL_TILE_Q = 64` so scratch buffers never grow with context length.
3. **Out-of-Core Weight & Table Separation (`hybrid_moe.rs`, `engram.rs`, `tensor_store.rs`):**
   - `token_embd.weight` (`417–515 MiB` at 248k vocab) and `per_layer_token_embd` (`IQ4_NL` PLE table) remain purely out-of-core via `read_tensor_slice`; `PleEmbeddingTable` retains a bounded `8,192`-row hot cache (`~4 MiB`, `DEFAULT_PLE_ROW_CACHE_CAPACITY`).
   - `ExpertCachePool` manages a fixed count of pre-allocated expert byte slabs with hybrid LFU/LRU decay (`decay_interval = 256`), pin reference counting (`pinned_refs`) so active experts are never evicted mid-matmul, and deterministic slot recycling (`387` clean evictions measured on `DEVICE_SERIAL` at `0 KiB` swap).
   - `LayerStagingArena` bounds transient streaming buffers (`8 MiB` `UltraLowRam` to `32 MiB` phased ViT).
4. **Android Pressure Recovery (`trim_low_memory`):**
   - `MainActivity.onTrimMemory` -> `PocketNpuEngine.trimLowMemory` -> `BundleInferenceSession::trim_low_memory` immediately drops warm expert cache entries and PLE row caches while preserving correctness.

---

## 3. Measured Device Memory Footprints (`DEVICE_SERIAL`)

| Workload (`POCO X4 Pro 5G`, `5.31 GiB` RAM) | Memory Mode | Measured Peak `VmHWM` / `PSS` | `VmSwap` |
|---|---|---|---|
| **Building `5.89 GB` `.pnpu-exp` (`3,328` experts)** | Streaming writer | **`6.27 MiB` (`6,424 KiB`)** | **`0 KiB`** |
| **`Medimind-1.5B` `Q8_0` (`ctx = 2048`)** | Resident dense | `1.135 GiB` (`1,190,184 KiB`) | Clean |
| **`8.01 GiB` `qwen4exp` (`ultra-low-ram`, `126.6 MiB` pool)** | `FullOutOfCore` | **`241.4 MiB` (`247,236 KiB`)** | **`0 KiB`** |
| **`8.01 GiB` `qwen4exp` (`low-ram`, `.pnpu-exp`)** | `FullOutOfCore` | **`404.8 MiB` (`414,472 KiB`)** | **`0 KiB`** |
| **Phased `1.664 GiB mmproj-F32` + `8.01 GiB` `qwen4exp`** | Sequential Phase A -> B | **`421.0 MiB` (`431,124 KiB`)** | **`0 KiB`** |
| **Forced MTP (`blk.12.nextn.*`) `qwen4exp`** | `FullOutOfCore` + MTP | `460.6 MiB` (`471,644 KiB`) | `0 KiB` |
| **Android App UI (`com.pocketnpu.app`)** | Separated Engine JAR | `98.9 – 99.2 MiB` `TOTAL PSS` (`-31%` vs before) | Clean |
