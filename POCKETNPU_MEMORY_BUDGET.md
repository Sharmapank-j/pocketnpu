# POCO X4 Pro Memory Budget & Execution Lifecycle (`POCKETNPU_MEMORY_BUDGET.md`)

**Initial Audit Date:** 2026-12-10 | **Verified Post-Upgrade Measurements:** 2026-12-12  
**Device Memory Specs (`DEVICE_SERIAL`):**
- Physical DRAM (`MemTotal`): **`5,567,608 KiB` (`5.31 GiB`)**
- Idle `MemAvailable`: **`2,827,000 – 3,496,548 KiB` (`2.70 – 3.33 GiB`)** (`2,761 MiB` observed live during active Engine dashboard testing)
- ZRAM Swap: **`6,291,452 KiB` (`6.00 GiB`)** total
- Safe Model Budget (`MemoryInfo::safe_model_budget_kib`): `available - max(384 MiB, 20% available)` = **`~2.29 GiB`** baseline (`384 MiB` Android `lmkd` floor)
- Android Dalvik Caps: `dalvik.vm.heapgrowthlimit=256m`, `heapsize=512m`; `oom 903,168K, restore limit 107,520K`

---

## 1. Before vs. After Memory Consumption (Dense & Streaming Builds)

| Process / Workload | BEFORE Baseline `VmHWM` / `Pss` | AFTER Upgrade `VmHWM` / `Pss` | Swap (`VmSwap`) | Root Cause / Outcome |
|---|---|---|---|---|
| **Sidecar Packing (`.pnpu-pack` vs `.pnpu-exp`)** | **`2,505,900 KiB` (`2.390 GiB`)** + `1.19 GiB` ZRAM thrash on `1.05 GiB` model | **`6,424 KiB` (`6.27 MiB`)** building `3,328`-expert `5.89 GB` `.pnpu-exp` | **`0 KiB`** (`1.19 GiB -> 0`) | Replaced buffered `Vec<Candidate>` with streaming builders (`pack.rs:335`, `expert_store.rs`) |
| **`Medimind-1.5B` Dense Inference (`ctx=512 -> 2048`)** | `1,186,856 KiB` (`1.132 GiB`), `ctx=512 F16` | `1,190,184 KiB` (`1.135 GiB`) at **`ctx=2048 Q8_0`** | Low / Clean | Fits safely within safe budget (`8.55 t/s` decode) |
| **`8.01 GiB` `qwen4exp` Out-of-Core (`low-ram`, `.pnpu-exp`)** | Rejected / Unsupported (`OOM`) | **`414,472 KiB` (`404.8 MiB`)** (`429,200 KiB` without `.pnpu-exp`) | **`0 KiB`** | `10.77 GiB` bundle runs out-of-core cleanly in `<8%` of physical RAM! |
| **`8.01 GiB` `qwen4exp` (`ultra-low-ram`)** | N/A | **`247,236 KiB` (`241.4 MiB`)** | **`0 KiB`** | `126.6 MiB` expert cache + `8 MiB` arena + `387` clean slot evictions |
| **Phased `1.664 GiB mmproj-F32` + `8.01 GiB` `qwen4exp`** | Instant `lmkd` crash if co-loaded (`>3.16 GiB`) | **`431,124 KiB` (`421.0 MiB`)** total peak | **`0 KiB`** | Phase A streams ViT & `munmap`s/frees completely before Phase B LLM trunk |
| **Forced MTP (`blk.12.nextn.*`) `qwen4exp`** | Unsupported | **`471,644 KiB` (`460.6 MiB`)** | `0 KiB` | `MtpPolicy::Auto` disables MTP by default on `<=8.5 GiB` devices |
| **Android APK UI (`com.pocketnpu.app`)** | **`146,668 KiB` (`143.2 MiB`) PSS**, `56,654 KiB` Native Heap | **`101,282 – 101,563 KiB` (`98.9 – 99.2 MiB`) PSS**, `24,906–31,661 KiB` Native, `5.1–5.5 MiB` Java Heap | Clean | `-44 MiB (-31%)` lower UI memory footprint leaves more RAM for inference |

---

## 2. Qwen4-35B-A3B Full 40-Layer Residency Partitioning (`ctx = 2048`)

### 2.1 Fixed Non-Weight Runtime State (Mandatory Resident During LLM Decode)

| Component | Exact Calculation | `ctx = 512` | `ctx = 2048` | `ctx = 4096` |
|---|---|---|---|---|
| **30× Linear-Attn SSM + Conv State (`FP32`)** | `30 × (32 × 128 × 128 × 4 + 3 × 8192 × 4)` | `62.81 MiB` | **`62.81 MiB`** | `62.81 MiB` |
| **10× Full-Attn KV Cache (`F16` / `Q8_0`)** | `10 × 2 × 256 × 2 × (2 B F16 | 1.0625 B Q8_0) × ctx` | `10.0 / 5.31 MiB` | **`40.0 / 21.25 MiB`** | `80.0 / 42.50 MiB` |
| **Tokenizer (`248k`) + `LayerStagingArena` + Ping-Pong Expert Slots** | Bounded buffers + `onTrimMemory` reclaim hook | `~140–170 MiB` | **`~140–170 MiB`** | `~140–170 MiB` |
| **Total Non-Weight Runtime (`F16` / `Q8_0` KV)** | Before resident trunk weights | `~213–243 MiB` | **`~231 / ~212 MiB`** | `~271 / ~233 MiB` |

### 2.2 Streaming vs. Resident Weight Tiers (`40` Layers vs Safe `2.29 GiB` Budget)

- **`token_embd.weight` (`[2048, 248320]`, `417–515 MiB`):** Kept out-of-core on flash (`pread` single token row `~2.1 KiB`).
- **`per_layer_token_embd` PLE / N-gram (`10M × 8`, `IQ4_NL`):** Kept out-of-core with bounded **`8,192`-row hot cache (`DEFAULT_PLE_ROW_CACHE_CAPACITY` ≈ 4 MiB)** in `engram.rs`.
- **Dense Trunk + `output.weight`:** Kept resident (`~1.23 GiB` at `Q4_K` -> leaves **`~883 MiB`** for **`523` (`5.1%`) `Q4_K` routed experts** or **`896` (`8.8%`) `Q2_K` experts** within `2.29 GiB` safe budget; `UltraLowRam` streams with even smaller expert cache, verified down to `241.4 MiB` on the 12L fixture).

---

## 3. Multimodal & MTP Memory Lifecycle Rules

1. **Multimodal (`mmproj`):** Strictly sequential **Phase A (Vision Encode -> emit projected tokens -> close & drop storage) -> Phase B (LLM Prefill/Decode)**. Confirmed live on `DEVICE_SERIAL` with real `1.664 GiB` `mmproj-F32.gguf` fitting at `421.0 MiB` `VmHWM`.
2. **MTP (`blk.*.nextn.*` / `mtp-*.gguf`):** Auto-disabled (`MtpPolicy::Auto`) when `usable_ram_mb <= 8704` or `FullOutOfCore` is active, preventing external `1.87 GiB` duplicate buffers and dual-path expert thrashing.
3. **Android Pressure Recovery:** `MainActivity.onTrimMemory` triggers `PocketNpuEngine.trimLowMemory` -> `BundleInferenceSession::trim_low_memory`, evicting warm cached expert slabs and PLE hot rows cleanly without crashing active sessions.
