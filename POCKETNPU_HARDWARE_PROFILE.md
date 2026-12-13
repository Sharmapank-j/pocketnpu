# POCO X4 Pro 5G Hardware & Runtime Profile (`POCKETNPU_HARDWARE_PROFILE.md`)

**Inspected Device:** POCO X4 Pro 5G (Xiaomi `2201116PI`, `veux`)  
**ADB Serial:** `DEVICE_SERIAL` (unrooted user build, standard ADB shell + unprivileged app sandbox)  
**Measurement Dates:** Initial HW audit (2026-12-10) + Post-Upgrade Live UI/Inference Telemetry (2026-12-12)

---

## 1. Verified SoC, CPU, ISA & Clock Topology (`pocketnpu hw-report --json`)

| Hardware Attribute | Verified Measurement | PocketNPU Action Taken |
|---|---|---|
| **SoC / Chipset** | Qualcomm Snapdragon 695 5G (`SM6375`) | Hardware capability auto-detected via `/proc/cpuinfo` & `sysfs`. |
| **CPU Cluster (Little)** | `6 × ARM Cortex-A55` (`capacity=439`, `300.0 – 1804.8 MHz`, `schedutil`) | Excluded from `M=1` decode (`[6, 7]` only) & short-prefill lock-step barriers to avoid `3.8×` straggling (`12.76` vs `48.44 GOPS`). |
| **CPU Cluster (Big)** | `2 × ARM Cortex-A78` (`capacity=1024`, `691.2 – 2208.0 MHz`, `schedutil`) | Decode-pinned cores (`max_decode_threads = 2`); `big_cluster` Q4_K peak = `48.44 GOPS` (`M=32`), `27.59–37.75 GOPS` (`M=1`). |
| **ARM64 ISA Features** | `neon=true`, `fp16=true`, `dotprod=true`, `atomics=true`, `rdm=true` | Enables ARMv8.2 `vdotq_s32` DotProd paths (`Q4_0`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`..`Q6_K`, `IQ4_NL`, `IQ4_XS`). |

---

## 2. GPU & NPU Accessibility (`libvulkan.so`, `libOpenCL.so`, Hexagon DSP)

| Accelerator | Driver / Device Status on Unrooted POCO X4 Pro | Compute Benchmark vs CPU | Engine Decision |
|---|---|---|---|
| **Adreno 619 (Vulkan 1.1)** | Available (`libvulkan.so` `api=1.1.128`, `max_wg_invoc=1024`, `subgroup=64`, `fp16_int8=true`) | `11.42 GFLOPS` peak vs `48.44 GOPS` CPU (`2.4×–13.4×` slower than CPU) | **Intentionally disabled (`allow_gpu=false`)** on SM6375 across all 6 scheduler profiles. |
| **Adreno 619 (OpenCL 2.0)** | Driver loads (`OpenCL 2.0 Adreno(TM) 619`, `fp16=true`) | Probe implemented only; zero OpenCL GEMM kernels | **Probe only** — not used for inference. |
| **Qualcomm Hexagon NPU / cDSP** | `dsp_rpc=true` (`v66_or_earlier` hint), **`qnn_dsp=false`, `qnn_htp=false`** (`libQnn*.so` absent) | No accessible QNN/HTP delegate | **Unsupported (`allow_npu=false`)** — UI explicitly reports NPU unsupported rather than faking acceleration. |

---

## 3. Physical RAM, ZRAM, Android Memory Limits & Thermal State

| Metric | Verified Reading (`DEVICE_SERIAL`) | Notes |
|---|---|---|
| **Physical DRAM (`MemTotal`)** | `5,567,608 KiB` (**5.31 GiB** LPDDR4X) | App Java Dalvik limits: `heapgrowthlimit=256m`, `heapsize=512m`; `oom 903,168K`. |
| **Idle Available RAM** | `2,995,128 – 3,496,548 KiB` (**2.86 – 3.33 GiB**); `2,761 MiB` free during live Engine screen check | Safe model budget (`MemAvailable - max(384 MiB, 20%)`) = **`2.29 GiB`** baseline. |
| **ZRAM Swap** | `6,291,452 KiB` (**6.00 GiB**) total | Out-of-core `qwen4exp` test verified **`peak_VmSwap_KiB = 0`** across all 5 runs (`241–461 MiB VmHWM`). |
| **Live Battery & Thermal Capture** | `16%` SOC, `3760 mV` (`USB/AC Charging`), `36.4°C` (`Normal`), CPU clocks `c0..c5: 1804 MHz`, `c6..c7: 2208 MHz` | Read live from `/sys/class/thermal` & `EngineScreen` during post-upgrade verification (battery must remain powered to avoid low-voltage `3.639 V` shutdowns). |

---

## 4. Storage Hierarchy & Measured Suitability (`statfs` / `/proc/mounts` / UFS 2.2)

| Storage Tier / Path | Filesystem | Measured / Modeled Performance | Live Weight Streaming Verdict |
|---|---|---|---|
| **App Sandbox `/data` (`UFS 2.2`)** | `f2fs` (`/dev/block/dm-41`, `51.32 / 101.66 GiB` free baseline) | **`488.3 MiB/s`** cold seq read; **`184.4 MiB/s`** `256K` rand read | **Primary live target** (bypasses FUSE, honors `POSIX_FADV_DONTNEED`, reliable `pread`). |
| **Shared Storage `/storage/emulated/0`** | `/dev/fuse` (`FUSE`) | Higher syscall/FUSE overhead; `mmap` threw `os error 107 (ENOTCONN)` under earlier stress | **Stage / import tier** (`StorageInspector` & `rank_storage_targets` warn & prefer sandbox `f2fs`). |
| **MicroSD / External USB OTG** | `vfat` / `exfat` | SD card `~17.8 MiB/s` (FAT32 `4 GiB` cap); USB 2.0 OTG `<=42 MiB/s` | **Backing storage only** (copy/import into internal UFS; deprioritized for live weights). |
| **Network / HTTP(S) Range / Cloud** | TCP / TLS (`HttpRangeStorageProvider`) | Observed HF broadband `~1.7 MiB/s` (`~45 ms` cloud rand latency model) | **Backing store + persistent block cache** (`CachedRangeStorageProvider`); never treated as zero-latency RAM. |
