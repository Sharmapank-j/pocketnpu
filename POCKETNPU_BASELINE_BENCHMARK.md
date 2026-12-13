# PocketNPU Performance & Comparison Benchmarks (`POCKETNPU_BASELINE_BENCHMARK.md`)

**Device:** POCO X4 Pro 5G (`DEVICE_SERIAL`, `SM6375`, `2× A78 + 6× A55`, `5.31 GiB` RAM, UFS 2.2)  
**Benchmark Integrity Policy:** Zero fabricated numbers. Every row reflects an observed CLI, JNI, or APK run on `DEVICE_SERIAL`.

---

## 1. Dense Quantization Speed Tuning (`Qwen2.5-0.5B` & `Medimind-1.5B`)

Prior to optimization, `Qwen2.5-0.5B-Instruct` (`n_embd = 896`) executed `Q5_0`/`Q5_1` (`133/145` tensors) via `F32DequantFallback` (`3.99–4.25 tok/s`). Implementing native ARM64 DotProd (`vdotq_s32`) kernels for `Q5_0`/`Q5_1` (`kernels_iq.rs`) plus precomputed `bsum`/`d_sum` in `Q8_0ActivationBlock` (`kernels.rs`) lifted dense throughput and restored monotonic speed ordering across quant widths:

### 1.1 Pure Quantized MatVec / GEMM Microbenchmark (`pocketnpu bench --quant` on `big_cluster`)

| Quant Format | Kernel Path | Measured `big_cluster` Speed (`DEVICE_SERIAL`) | Speed Ordering |
|---|---|---|---|
| **`Q4_K`** | Native ARM64 `q4_k` DotProd | **`30.54 – 37.75 GOPS`** | Fastest (`Q4 > Q5 > Q6`) |
| **`Q5_K`** | Native ARM64 `q5_k` DotProd | **`20.01 GOPS`** | Mid-tier |
| **`Q6_K`** | Native ARM64 `q6_k` DotProd | **`19.28 GOPS`** | Slowest among K-quants |
| **Adreno 619 GPU (`Vulkan`)** | Compute shader (`M>=8`) | **`11.42 GFLOPS` peak** (vs `48.44 GOPS` CPU `M=32` `Q4_K`) | Disabled (`2.4×–13.4×` slower than CPU) |

*Scheduling finding preserved in `scheduler.rs`:* Mixed `2× A78 + 6× A55` `M=32` prefill (`12.76 GOPS`) regressed `3.8×` behind `big_cluster` alone (`48.44 GOPS`) because Cortex-A55 straggled behind barriers; big-cluster pinning eliminates the barrier stall.

### 1.2 Live Phone Model Generation Throughput (`DEVICE_SERIAL`)

| Model & Quant | Context / KV | Prefill Speed | Decode Speed | Peak `VmHWM` (`KiB`) | Notes |
|---|---|---|---|---|---|
| **`Qwen2.5-0.5B-Instruct` (`Q4_K_M`)** | CLI `Q8_0` | **`47.62 t/s`** | **`22.82 – 24.58 t/s`** | Fits comfortably | Fastest quantized tier (`>Q5_K_M`) |
| **`Qwen2.5-0.5B-Instruct` (`Q5_K_M`)** | CLI `Q8_0` | **`39.01 t/s`** | **`20.92 t/s`** | Fits comfortably | Fixed `Q5_0`/`Q5_1` DotProd path (`5×` gain over `3.99 t/s` fallback) |
| **`Qwen2.5-0.5B-Instruct` (`Q8_0`)** | CLI `Q8_0` | **`52.97 t/s`** | **`22.27 t/s`** | Fits comfortably | Direct `Q8_0×Q8_0` integer DotProd path |
| **`Medimind-1.5B` (`Q8_0`)** | `ctx = 2048`, `Q8_0` | **`16.43 t/s`** | **`8.55 t/s`** | `1,190,184 KiB` (`1.135 GiB`) | Comparable to earlier `llama.cpp` baseline (`8.77–8.92 t/s`) |
| **Android APK Live Chat (`qwen2.5-0.5b-instruct-q4_k_m`)** | `ctx = 2048`, `FullOutOfCore` | **`TTFT 741 ms`** | **`18.4 t/s`** | `101,563 KiB` (`99.2 MiB` UI PSS idle) | Live end-to-end streaming prompt `"What is the capital of France?"` |

---

## 2. Out-of-Core `>RAM` Execution Benchmarks (`8.01 GiB` `qwen4exp` + `mmproj` + `mtp`)

Executed live on unrooted POCO X4 Pro (`5.31 GiB` physical RAM) against a generated `8,601,939,424 B` (`8.01 GiB`) real-width 2-shard `qwen4exp` fixture (`7,393,979,680 B` Shard 1 + `1,207,959,744 B` Shard 2; `248,320` vocab; 12 trunk + 1 `nextn` layer; `256` `Q4_K` experts/layer; `16.78M`-row `IQ4_NL` PLE shard) paired with **real `mmproj-F32.gguf` (`1.664 GiB`)** and **real `mtp-Qwen4-35B-A3B-Q8_0.gguf` (`1.869 GiB`)** (`10.77 GiB` combined bundle):

| Run / Operation | Profile / Store | Wall Time | `peak_VmHWM` | `peak_VmSwap` | Prefill | Decode | TTFT | Cache / Prefetch / MTP Telemetry |
|---|---|---|---|---|---|---|---|---|
| **`inspect --bundle --exp-store`** | Packs `3,328` experts (`5.89 GB`) | `—` | **`6,424 KiB` (`6.27 MiB`)** | **`0 KiB`** | `—` | `—` | `—` | Zero-OOM streaming `.pnpu-exp` builder; `redundant_external_mtp=true` |
| **`RUN_OOC_NO_EXP`** | `low-ram`, direct 3-`pread` shards | `9 s` | `429,200 KiB` (`419.1 MiB`) | `0 KiB` | `6.08 t/s` | `1.74 t/s` | `4,954.3 ms` | `expert_hits = 515/654 (78.7%)`, `prefetch_hits = 141/162` |
| **`RUN_OOC_WITH_EXP`** | `low-ram`, 4 KiB-aligned `.pnpu-exp` | `8 s` | `414,472 KiB` (`404.8 MiB`) | `0 KiB` | **`8.96 t/s`** (`1.47×`) | `1.73 t/s` | **`3,380.4 ms`** | `prefetch_hits = 140/162`; `1.47×` faster prefill via coalesced read |
| **`RUN_OOC_ULTRA_LOW`** | `ultra-low-ram` (`126.6 MiB` cache, `8 MiB` arena) | `5 s` | **`247,236 KiB` (`241.4 MiB`)** | `0 KiB` | `13.46 t/s` | `1.72 t/s` | `—` | `expert_evictions = 387` clean slot recycles with `0` swap |
| **`RUN_OOC_MMPROJ`** | `low-ram` + phased **`1.664 GiB mmproj-F32`** + `128×128` PNG | `18 s` | `431,124 KiB` (`421.0 MiB`) | `0 KiB` | `7.91 t/s` | `1.75 t/s` | `6,979.1 ms` | `multimodal_tokens_used = 16`, `prefetch_hits = 514/591`, `mmproj` dropped before decode |
| **`RUN_OOC_MTP_ENABLE`** | `--mtp-policy enable` (`blk.12.nextn.*`) | `13 s` | `471,644 KiB` (`460.6 MiB`) | `0 KiB` | `—` | **`0.62 t/s`** | `—` | `mtp_drafted = 7`, **`mtp_accepted = 0`**, `expert_requests = 1,228` (`2.8×` slowdown proves `MtpPolicy::Auto` disable right) |

> **Honest Scope Caveat:** The full 40-layer HF `Qwen4-35B-A3B-UD-Q4_K_M` shards (`32.77 GiB`) were verified remotely via HTTPS Range header inspection, not downloaded onto phone (~`5.5h` over `~1.7 MiB/s` WAN). Scaling from our verified `12`-layer fixture to `40` layers (`~3.33×` expert transfers/token) matches our modeled UFS I/O-bound estimate (`~0.35–0.8 tok/s` depending on quant & cache hit rate).

---

## 3. Android APK UI Redesign: Before vs. After Measurements (`DEVICE_SERIAL`)

*Note on screenshot artifacts:* `ui_before.png` (`229,068 B`) was corrupted by PowerShell `>` UTF-16LE redirection and is therefore excluded as a visual artifact; **BEFORE `dumpsys meminfo` and `am start TotalTime` numbers and all 6 AFTER screenshots (`ui_after_*.png`) + AFTER `meminfo`/`gfxinfo` telemetry are directly verified.**

| Metric | BEFORE (Monolithic UI) | AFTER (Separated Engine JAR + 5-Tab UI) | Delta / Verification |
|---|---|---|---|
| **Cold Launch `TotalTime`** | `1,719 ms` | **`562 – 757 ms`** | **`2.3× – 3.1×` faster startup** |
| **Process `TOTAL PSS`** | `146,668 KiB` (`143.2 MiB`) | **`101,282 – 101,563 KiB` (`98.9 – 99.2 MiB`)** | **`-44 MiB` (`-31%`) resident memory** |
| **Native Heap** | `56,654 KiB` | **`24,906 – 31,661 KiB`** | **`~50%` lower native overhead idle** |
| **Java Heap** | `—` | **`5,172 – 5,460 KiB`** | Ultra-light pure Android View hierarchy (zero Compose/WebView bloat) |
| **UI Frame Pacing (`gfxinfo`)** | `—` | **`50th = 10–13 ms`, `90th = 23–24 ms`, `95th = 34–97 ms`** | Verified during live navigation; zero crashes in `logcat` |
| **OpenAI HTTP Server** | Absent in Java app | `GET /health` `200 OK`; unauth `/v1/models` `401 Unauthorized`; CLI auth `/v1/models` `200 OK` | Verified live on device |
