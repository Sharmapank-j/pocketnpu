# PocketNPU Cross-Platform & Device Benchmark Report (`POCKETNPU_BENCHMARK_REPORT.md`)

**Verification Date:** 2026-12-13  
**Tested Hardware:**
1. **POCO X4 Pro 5G (`adb -s DEVICE_SERIAL`)** — Qualcomm `SM6375` (`2× A78 @ 2208 MHz + 6× A55 @ 1805 MHz`), Adreno 619, `5.31 GiB` LPDDR4X, `UFS 2.2`, unrooted Android 13.
2. **Windows `x86_64` Host** — `13th Gen Intel(R) Core(TM) i5-13450HX` (`16` logical cores, `AVX2+FMA`), NVIDIA GeForce RTX 3050 6GB Laptop GPU, `15.71 GiB` RAM, NTFS NVMe.

> **Benchmark Integrity Policy:** Zero synthetic/fabricated speed claims. All tables below strictly separate directly observed CLI/JNI runs from modeled estimates.

---

## 1. Binary Sizes & Component Footprints (Observed 2026-12-13)

| Artifact | Target | Size |
|---|---|---|
| `pocketnpu.exe` | Windows `x86_64` release CLI | `5,701,632 B` (`5.44 MiB`) |
| `pocketnpu_jni.dll` | Windows `x86_64` release C ABI / Python lib | `5,497,344 B` (`5.24 MiB`) |
| `pocketnpu` | Android `aarch64` release CLI | `5,320,392 B` (`5.07 MiB`) |
| `libpocketnpu_jni.so` | Android `aarch64` release JNI / C ABI | `4,793,688 B` (`4.57 MiB`) |
| `pocketnpu-engine.jar` | Standalone Java Engine SDK (`com.pocketnpu.engine`) | `60,757 B` (`59.3 KiB`) |
| `pocketnpu-app-arm64.apk` | Signed Android APK (`aapt2` + `d8` + `apksigner`) | `4,941,875 B` (`4.71 MiB`) |

---

## 2. `x86_64` AVX2+FMA Gain vs. Scalar Baseline (Host `i5-13450HX`)

| Format (`2048×2048` `M=1` `gguf_raw`, `1x_big`) | Pre-AVX2 Scalar (`GOPS`) | Post-AVX2+FMA (`GOPS`) | `big_cluster` Post-AVX2 (`GOPS`) | Single-Thread Speedup |
|---|---|---|---|---|
| `Q4_K` (`q4_k_q8_k_avx2`) | `10.56` | **`29.63`** | **`47.35`** (`49.07 GFLOPS` `M=32`) | **`2.81×`** |
| `Q5_K` (`q5_k_q8_k_avx2`) | `6.81` | **`25.42`** | **`45.26`** | **`3.73×`** |
| `Q6_K` (`q6_k_q8_k_avx2`) | `6.44` | **`25.77`** | **`42.17`** | **`4.00×`** |
| `Q4_0` (`q4_0_q8_0_avx2`) | `8.76` | **`21.50`** | **`44.79`** | **`2.45×`** |
| `Q8_0` (`q8_0_q8_0_avx2`) | `16.55` | **`19.45`** (`22.34` packed) | `38.97` (**`48.22`** packed) | **`1.18×` (`1.35×` packed)** |

- **Numerical Parity (all 15 checks PASS):** `cos = 0.991584 – 1.000000` (`kernel_vs_dequant_f32` `0.999907–0.999994`, `pnpu_pack_vs_raw = 1.000000`).
- **Sidecar Scheduling Insight on `x86_64`:** `.pnpu-pack` speedup on 1 thread was `Q8_0=1.15×`, whereas packed K-quants ran `0.33×` (`Q4_K`), `0.31×` (`Q5_K`), `0.08×` (`Q6_K`) because the host K-quant packed kernels remain scalar while raw GGUF dispatches AVX2; `ClusterExecutionPlan` therefore defaults `x86_64` to `RawGgufMmap`.

---

## 3. ARM64 DotProd (`DEVICE_SERIAL`) Microbenchmarks & Big-Cluster Pinning

- **2026-12-13 Post-Edit Run (`SoC: SM6375`, `dotprod_hw=true`, `15/15 parity PASS`, thermal `40.1°C -> 46.3°C`):**
  - `M=32` `Q4_K` Prefill GEMM: **`53.41 GFLOPS`** (`big_cluster`, `pinned=2`) vs **`16.19 GFLOPS`** (`mixed_weighted`, `pinned=6`) — **`3.30×` faster** when excluding slow `Cortex-A55` barrier stragglers.
  - `M=1` Decode `1x_big` / `big_cluster`: `Q8_0` `23.74`/`21.21` (`24.88` packed), `Q4_0` `19.14` (`21.56` packed), `Q6_K` `15.43`/`26.98` `GOPS`, `Q5_K` `15.24` (`26.40` packed). *(In cooler baseline runs on `DEVICE_SERIAL`: `Q4_K` measured `27.95/30.65`–`37.75 GOPS`, exceeding `Q5_K` `18.94–20.12` and `Q6_K` `15.36–19.28 GOPS`; thermal throttling at `46.3°C` explains the mid-burst drop on `Q4_K`.)*

---

## 4. Vulkan GPU Parity & Crossover Sweeps (CPU vs. GPU, `N=1024, K=1024 Q8_0`)

| `M` | POCO X4 Pro (`Adreno 619` `VK_Q8` vs `CPU_Q8`) | Winner (SM6375) | Windows Host (`RTX 3050 6GB` `VK_Q8` vs `CPU_Q8`) | Winner (Host) |
|---|---|---|---|---|
| `1` | `5.09 ms` (`0.4 GF/s`) vs `0.88 ms` | `CPU` | `0.25 ms` (`8.4 GF/s`) vs `0.13 ms` | `CPU` |
| `8` | `5.12 ms` (`3.3 GF/s`) vs `1.47 ms` | `CPU` | `1.42 ms` (`11.8 GF/s`) vs `0.39 ms` | `CPU` |
| `32` | `11.49 ms` (`5.8 GF/s`) vs `5.30 ms` | `CPU` | `5.36 ms` (`12.5 GF/s`) vs `0.92 ms` | `CPU` |
| `128` | `24.05 ms` (`11.2 GF/s`) vs `14.42 ms` | `CPU` | `22.93 ms` (`11.7 GF/s`) vs `2.47 ms` | `CPU` |
| `256` | `46.72 ms` (`11.5 GF/s`) vs `20.97 ms` | **`CPU`** (`Crossover M: none`) | `46.53 ms` (`11.5 GF/s`) vs `4.77 ms` | **`CPU`** (`Crossover M: none`) |

Both GPUs pass **`cos = 1.000000` (`rmsnorm`, `gemm_f32`, `gemm_q8_0`)**. Because our initial generic SPIR-V shader is un-tiled and memory-bound at `11.5–12.5 GFLOP/s`, CPU DotProd/AVX2 wins across all tested batch sizes `M <= 256` (hence SM6375 disables Vulkan offload cleanly, and RTX 3050 SPIR-V compute tiling is tracked in [POCKETNPU_DEVELOPMENT_ROADMAP.md](POCKETNPU_DEVELOPMENT_ROADMAP.md)).

---

## 5. End-to-End LLM Generation & Embedding Runs

| Platform & Engine | Model & Quant | KV / Context | TTFT | Prefill Speed | Decode Speed | Peak RAM (`VmHWM`) | Output Verified |
|---|---|---|---|---|---|---|---|
| **Windows `x86_64` AVX2** | `Qwen2.5-0.5B-Instruct` `Q4_K_M` | `Q8_0` | `727.3 ms` | `44.00 t/s` | `18.14 t/s` | Fits | `"The capital of France is Paris."` (`stop=eos`) |
| **Windows `x86_64` AVX2** | `Qwen2.5-0.5B-Instruct` `Q5_K_M` | `Q8_0` | `741.7 ms` | `43.15 t/s` | `18.09 t/s` | Fits | `"The capital of France is Paris."` (`stop=eos`) |
| **Windows `x86_64` AVX2** | `Qwen2.5-0.5B-Instruct` `Q8_0` | `Q8_0` | `403.9 ms` | **`79.23 t/s`** | **`20.67 t/s`** | Fits | `"The capital of France is Paris."` (`stop=eos`) |
| **Windows `x86_64` AVX2** | `Medimind-v2-1.5B` `Q5_K_M` | `Q8_0` | `892.9 ms` | `35.84 t/s` | `14.36 t/s` | Fits | `"Paris is the capital of France."` (`stop=eos`) |
| **Windows Host `embed`** | `Qwen2.5-0.5B-Instruct` `Q4_K_M` | `auto` | `—` | `—` | `—` | Fits | `dims=896, normalized=true` |
| **POCO X4 Pro ARM64 CLI** | `Qwen2.5-0.5B-Instruct` `Q4_K_M` | `Q8_0` | `433.8 ms` | **`59.94 t/s`** | **`19.46 t/s`** | Fits | `"The capital of France is Paris."` + `embed` `dims=896` |
| **POCO X4 Pro ARM64 CLI** | `Medimind-1.5B` `Q8_0` (`ctx=2048`) | `Q8_0` | `—` | `16.43 t/s` | `8.55 t/s` (`vs llama.cpp ~8.8–8.9`) | `1,135 MiB` | Parity within `~3%` |
| **POCO X4 Pro APK Live UI** | `Qwen2.5-0.5B-Instruct` `Q4_K_M` | `Q8_0` | `741 ms` | `—` | `18.4 t/s` | `98.9–99.2 MiB` UI PSS | `562–757 ms` cold launch |
| **POCO X4 Pro `>RAM` Out-of-Core** | `8.01 GiB` `qwen4exp` (`.pnpu-exp` + `mmproj`) | `low-ram` | `3,380.4 ms` (text) | **`8.96 t/s`** (`1.47×`) | `1.73–1.75 t/s` | `241.4–421.0 MiB` (`0` swap) | `78.7%` hit rate; `16` visual tokens |
