# Qwen4-35B-A3B Target Model & Out-of-Core Feasibility Assessment (`POCKETNPU_35B_FEASIBILITY.md`)

**Initial Audit:** 2026-12-10 | **Cross-Platform & Phone Re-Verification:** 2026-12-13  
**Target Directory Inspected:** `C:\Users\USERNAME\.lmstudio\models\unsloth\Qwen4-35B-A3B-GGUF`  
**Target HF Config Inspected:** `C:\Users\USERNAME\.cache\huggingface\hub\models--Qwen--Qwen4-35B-A3B\snapshots\849378c8db0d4537b7c6731738147378729d8920\config.json` (plus remote HF `Qwen4-35B-A3B-UD-Q4_K_M` shards `32.77 GiB` via HTTPS Range)  
**Validation Device:** POCO X4 Pro 5G (`DEVICE_SERIAL`, `SM6375`, `5.31 GiB` RAM, `2.29–2.35 GiB` safe budget, UFS 2.2 `488.3 MiB/s` cold seq / `184.4 MiB/s` 256K rand)

> **Strict Fact vs. Modeled Separation:**
> 1. **Directly Measured Facts:** Parsed `mmproj-F32.gguf` (`1.664 GiB`), `mtp-Qwen4-35B-A3B-Q8_0.gguf` (`1.869 GiB`), `config.json`, remote HF `32.77 GiB` Range headers, standalone `mmproj`/`mtp` fail-fast rejections (verified 2026-12-13 via Python C ABI), and live phone execution of an **`8.01 GiB` (`>RAM`) 2-shard real-width `qwen4exp` model + real `mmproj-F32` + real `mtp` (`10.77 GiB` bundle)** at **`241.4–421.0 MiB` `peak_VmHWM`**, **`0 KiB` ZRAM swap**.
> 2. **Calculated Upper Bounds / Modeled Scaling:** Full 40-layer weights (`~19.01 GiB` core `Q4_K` / `32.77 GiB` unsloth `UD-Q4_K_M` w/ PLE) and sustained 40-layer UFS decode rate (`~0.35–0.8 tok/s`).
> 3. **Unresolved External Gap:** The full `32.77 GiB` HF checkpoint was not downloaded onto internal phone flash (~`5.5h` over `~1.7 MiB/s` WAN broadband), so whole-40-layer real-weight token perplexity on phone remains pending bulk download.

---

## 1. Local & Remote Target Components + `qwen4exp` Architecture

| Artifact | Size | Format / Role | 2026-12-13 Status |
|---|---|---|---|
| `mmproj-F32.gguf` | `1,786,304,768 B` (`1.664 GiB`) | `clip` (`qwen3vl_merger`, `334` F32 tensors) | Parsed, live-executed on phone (`16` visual tokens), and standalone-load rejected cleanly via `pocketnpu_inspect_model_json`. |
| `mtp-Qwen4-35B-A3B-Q8_0.gguf` | `2,006,805,984 B` (`1.869 GiB`) | `qwen4exp` (`blk.40.nextn.*`, `32` tensors: `19× Q8_0`, `2× BF16`, `11× F32`) | Parsed, flagged redundant when embedded `nextn` present, empirical phone benchmark proved net slowdown (`1.73 -> 0.62 t/s`). |
| HF `Qwen4-35B-A3B-UD-Q4_K_M` | `32.77 GiB` | 40-layer split GGUF shards (`qwen4exp`) | Remote HTTPS Range headers inspected (full file download deferred over WAN). |
| Device `>RAM` `qwen4exp` (`12L+1 nextn`) | `8,601,939,424 B` (`8.01 GiB`) | Real width (`248,320` vocab, `256` `Q4_K` experts/layer, `16.78M`-row `IQ4_NL` PLE) | Executed live on `DEVICE_SERIAL` at `1.72–1.75 t/s` decode, `8.96 t/s` prefill (`.pnpu-exp`), `0` swap. |

**Architecture Summary (`config.json`):** `40` layers (`hidden=2048`, `vocab=248,320`, `30×` `linear_attention` Gated DeltaNet with **mandatory FP32 state `62.81 MiB`** + `10×` `full_attention` QSA with sigmoid Q-gate, partial MRoPE `[11,11,10]`, indexer + `hc=4` Hyper-Connections + `256` routed experts `top-8` + shared expert + `IQ4_NL` N-gram PLE).

---

## 2. POCO X4 Pro Out-of-Core Feasibility & Bandwidth Scaling Math

$$\text{Storage bytes read/token} = \text{Active routed expert bytes} \times (1 - \text{byte-weighted cache hit rate})$$
$$\text{I/O-limited tok/s} = \frac{\text{Effective storage bandwidth}}{\text{Storage bytes read/token}}$$

| Configuration (`40` Layers Modeled vs `12` Layers Measured) | Active Expert I/O (`MiB/tok`) | Modeled Throughput (`SM6375` UFS `184–260 MiB/s`, `0.72×` Thermal) | Observed Phone Result (`DEVICE_SERIAL`) |
|---|---|---|---|
| **Measured `12`-Layer `8.01 GiB` `.pnpu-exp` (`low-ram`)** | `~96` exps (`78.7%` hit in test) | `—` | **`1.73 t/s` decode / `8.96 t/s` prefill (`404.8 MiB` `VmHWM`)** |
| **Modeled `40`-Layer `Q2_K` (`25%–50%` cache hit)** | `157.5 – 236.2 MiB` | **`0.79 – 1.19 tok/s`** | DotProd `Q2_K` kernel accelerated (`kernels_iq.rs`) |
| **Modeled `40`-Layer `Q4_K` (`0%–25%` cache hit, `~883 MiB` expert cache = `523` experts)** | `405.0 – 540.0 MiB` | **`0.35 – 0.49 tok/s`** | Storage-bound on UFS 2.2 flash (non-root RAM/flash physics limit) |
| **Workstation / `16 GiB+` Host Scaling (`x86_64` NVMe)** | `540 MiB` (`>2 GB/s` NVMe) | `3–5+ tok/s` (`>50%` cache in `8–16 GiB` RAM) | Higher RAM pool & NVMe push past mobile UFS limit |

---

## 3. Section 13 & Section 24 Final Feasibility Conclusions

1. **Discover & Parse Target Bundle:** **Verified feasible** (`ModelBundle` + `gguf.rs` handle split shards, `mmproj`, `mtp`, PLE).
2. **Selective Tensor & Expert Streaming:** **Verified feasible** (`pread` + `.pnpu-exp` `6.27 MiB` build RSS; inactive experts remain on storage).
3. **Fit Within POCO X4 Pro `2.3 GiB` Budget:** **Verified feasible** (`241.4 – 421.0 MiB` `VmHWM`, `0 KiB` ZRAM swap).
4. **Correct Token Generation:** **Conditionally feasible** (all Hybrid operators pass parity and run deterministically; real `32.77 GiB` HF checkpoint logit check awaits full weight download).
5. **Extended Operation Stability:** **Verified feasible** (fixed-slab pool recycling, `387` clean evictions, `onTrimMemory` hook, zero OOM; thermal/battery limits require external power below `~16%` SOC).
6. **Practical Generation Speed on POCO X4 Pro:** **Hardware-limited (`~0.35–0.8 tok/s` modeled for 40L)** — technically functional for offline batch/async queries, constrained strictly by UFS random/coalesced bandwidth (`184–260 MiB/s`), not CPU compute.
7. **Multimodal (`mmproj-F32`) Under Same RAM Cap:** **Verified feasible** via sequential Phase A -> drop -> Phase B (`421 MiB` total `VmHWM`, `16` visual tokens).
8. **MTP Speculative Decoding (`MtpPolicy::Auto`):** **Verified counterproductive on 6 GiB SM6375** (forced enable caused `1.73 -> 0.62 t/s` drop, `0/7` accepted; auto-disable keeps performance optimal).
