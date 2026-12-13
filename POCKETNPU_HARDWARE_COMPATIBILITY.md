# PocketNPU Hardware & Operating System Compatibility (`POCKETNPU_HARDWARE_COMPATIBILITY.md`)

**Version:** `0.1.0-alpha.5`  
**Discovery Crate:** [crates/pocketnpu-hw](crates/pocketnpu-hw/src/lib.rs) (`cpu.rs`, `memory.rs`, `storage.rs`, `thermal.rs`, `accel.rs`, `report.rs`)

---

## 1. Supported Operating Systems & CPU Architectures

| Architecture / OS | Probe Implementation | Compute Execution Path | Verification Level |
|---|---|---|---|
| **Android `aarch64` (ARM64)** | `/proc/cpuinfo`, `sysfs` core capacity & cpufreq, `/proc/meminfo`, `/proc/swaps`, `statfs`, `/sys/class/thermal` + `dlopen` GPU/DSP checks | Native NEON + ARMv8.2 DotProd (`vdotq_s32`) + big.LITTLE pinning `[6,7]` + Vulkan 1.1 (`SM6375` gated off) | **Live verified on POCO X4 Pro 5G (`DEVICE_SERIAL`, Android 13 SDK 33)** |
| **Windows `x86_64`** | `__cpuid` vendor & brand string + `is_x86_feature_detected!`, `GlobalMemoryStatusEx`, `GetDiskFreeSpaceExW` + `GetDriveTypeW`, `LoadLibraryA` (`vulkan-1.dll`, `OpenCL.dll`, `nvcuda.dll`, `amdhip64.dll`, `openvino_c.dll`) | Native `AVX2 + FMA` intrinsics (`kernels_x86.rs`) + Vulkan 1.1 (`RTX 3050 6GB`) | **Live verified on i5-13450HX + RTX 3050 (`Windows`, 101 unit tests + Python + CLI)** |
| **Linux `x86_64` / `aarch64` / `riscv64`** | `/proc/cpuinfo` (`model name`, `cpu MHz`, `Features`, `isa` `rvv`/`zba`/`zbb`), `/proc/meminfo`, `/proc/mounts` + `libc::statfs`, `dlopen` probes | `AVX2+FMA` (`x86_64`), NEON/DotProd (`aarch64`), portable scalar (`riscv64`/generic) | Code complete (`cargo` cross/std paths; awaiting bare-metal Linux/RISC-V test HW) |
| **macOS / Apple Silicon (`aarch64` / `x86_64`)** | `sysctlbyname("hw.memsize")` + `libc::statfs` + `Metal.framework` detection | NEON/scalar CPU (`aarch64`), `AVX2+FMA` (`x86_64`); Metal compute kernels absent (`Unsupported` reported truthfully) | Code inspection complete (untested on macOS machine in this workspace) |
| **ARM32 / Embedded** | Portable scalar fallback + generic `/proc` readers when Unix | Portable scalar F32/quantized execution (zero hard-coded ARM64 asm assumptions in core) | Architectural parity via non-SIMD paths |

---

## 2. Live Probed Hardware Snapshots (2026-12-13)

### 2.1 POCO X4 Pro 5G (`adb -s DEVICE_SERIAL`, Qualcomm `SM6375` / `holi`)
- **CPU:** `8` cores in `2` asymmetric clusters:
  - Cluster 1 (`big`): `2× ARM Cortex-A78` cores `[6, 7]`, `capacity = 1024`, `max_freq = 2208 MHz` (`schedutil`)
  - Cluster 0 (`little`): `6× ARM Cortex-A55` cores `[0..5]`, `capacity = 439`, `max_freq = 1805 MHz` (`schedutil`)
- **ARM ISA:** `neon=true`, `fp16=true`, `dotprod=true`, `atomics=true`, `rdm=true`, `i8mm=false`, `bf16=false`, `sve=false`
- **Memory & Swap:** `total = 5.31 GiB` (`5,567,608 KiB`), idle `available = 2.93 GiB` (`safe_model_budget = 2.35 GiB`), `ZRAM = 6.00 GiB` (verified `0 KiB VmSwap` used during out-of-core streaming).
- **Storage:** `/data` (`/dev/block/dm-41`, `f2fs`) `42.46 / 101.66 GiB` free (`removable=false`); `/storage/emulated/0` (`/dev/fuse`, `42.46 GiB` free).
- **Thermal:** `71` accessible `/sys/class/thermal` zones; observed `30.0–32.0°C` idle modem/skin and **`40.1°C -> 46.3°C`** peak under continuous quantized GEMV bursts.
- **Accelerators:**
  - Vulkan 1.3 instance / `1.1.128` device `Adreno (TM) 619` (`max_wg_invoc=1024`, `subgroup=64`, `fp16_int8=true`, `/dev/kgsl-3d0` `r+w`) -> `VerifiedExecution` (`active_by_default=false`, `11.5 GFLOP/s` max vs `53.41 GFLOPS` CPU prefill).
  - OpenCL `OpenCL 2.0 Adreno(TM) 619` (`fp16=true`) -> `HardwarePresentProbeOnly`.
  - Hexagon DSP `/dev/adsprpc-smd` readable (`libcdsprpc.so` / `libadsprpc.so` present, `v66_or_earlier`), `libQnnHtp.so` & `libQnnDsp.so` **absent (`dlopen=false`)** -> `Unsupported`.

### 2.2 Host Development PC (`Windows x86_64`)
- **CPU:** `GenuineIntel`, **`13th Gen Intel(R) Core(TM) i5-13450HX`**, `16` logical cores (`uniform` cluster model reported via Win32 `available_parallelism`), `sse42=true`, `avx2=true`, `fma=true`, `f16c=true`, `avx512f=false`, `avx512vnni=false`, `amx_tile=false`.
- **Memory:** `total = 15.71 GiB` (`16,478,072 KiB`), `available = 4.10–4.84 GiB` (`safe_model_budget = 3.28–3.87 GiB`), `pagefile.sys = 7.75–8.00 GiB`.
- **Storage:** `C:\` (`ntfs/fixed`, `474.53 GiB` total), `G:\` (`ntfs/fixed`, `474.53 GiB` total).
- **Accelerators:**
  - Vulkan (`vulkan-1.dll` `1.4.341`, device **`NVIDIA GeForce RTX 3050 6GB Laptop GPU` `[DISCRETE_GPU]`** Vulkan `1.4.351`) -> `VerifiedExecution` (`cos=1.000000` parity; `12.5 GFLOP/s` peak with generic un-tiled compute shader vs `AVX2` `0.92 ms` at `M=32`, `Crossover M: none`).
  - OpenCL `OpenCL 3.0 CUDA` (`RTX 3050`) -> `HardwarePresentProbeOnly`.
  - CUDA `nvcuda.dll` -> `HardwarePresentProbeOnly`.
  - ROCm (`amdhip64.dll`), Metal, OpenVINO (`openvino_c.dll`), QNN -> `Unsupported`.
