# PocketNPU Backend Specification (`POCKETNPU_BACKEND_SPECIFICATION.md`)

**Version:** `0.1.0-alpha.5`  
**Contract Source:** [backend.rs](crates/pocketnpu-core/src/backend.rs), [accel.rs](crates/pocketnpu-hw/src/accel.rs), [lib.rs](crates/pocketnpu-vulkan/src/lib.rs)

---

## 1. Backend Capability Truthfulness Contract

Every backend registered in `BackendRegistry::discover(&hw)` MUST declare one of three mutually exclusive `BackendSupportLevel` states:

- **`VerifiedExecution` (`verified_execution`)**: Native compute kernels exist AND execute numerical parity checks against FP32/CPU references.
- **`HardwarePresentProbeOnly` (`hardware_present_probe_only`)**: OS runtime/ICD/driver (`LoadLibraryA` or `dlopen`) and physical device properties were genuinely detected, **but native matmul compute kernels are not yet bound/executed**.
- **`Unsupported` (`unsupported`)**: Runtime libraries, compatible drivers, or kernel delegates are unavailable on the host/OS.

**Strict Rule:** `active_by_default` is NEVER enabled on `HardwarePresentProbeOnly` or `Unsupported` backends, and a `VerifiedExecution` accelerator (`VulkanCompute` on `SM6375`) is still gated `active_by_default = false` when live crossover benchmarking shows CPU kernels outpace it.

---

## 2. Backend Support Matrix (Verified 2026-12-13)

| Backend ID (`BackendKind::as_str`) | Detection Mechanism | Host `x86_64` (`i5-13450HX` + `RTX 3050`) | POCO X4 Pro (`SM6375`) | Execution Implementation |
|---|---|---|---|---|
| `cpu_x86_avx2` | `std::arch::is_x86_feature_detected!("avx2" && "fma")` + `__cpuid` | **`VerifiedExecution` (`default=true`)** | `Unsupported` | [kernels_x86.rs](crates/pocketnpu-core/src/kernels_x86.rs): AVX2+FMA `f32`, `rmsnorm`, `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`. |
| `cpu_arm_dotprod` | `/proc/cpuinfo` `asimddp` / `dotprod` | `Unsupported` | **`VerifiedExecution` (`default=true`)** | [kernels.rs](crates/pocketnpu-core/src/kernels.rs) & [kernels_iq.rs](crates/pocketnpu-core/src/kernels_iq.rs): ARMv8.2 `vdotq_s32` + NEON. |
| `cpu_arm_neon` / `cpu_scalar` | `neon=true` fallback / universal scalar path | Scalar fallback inside `quantized_gemv` | Fallback when `!dotprod` | Universal F32/quantized scalar loops ensure zero-SIMD portability. |
| `cpu_x86_avx512` / `cpu_riscv_rvv` | `avx512f`/`avx512vnni` / `/proc/cpuinfo` `isa` `rvv` | `Unsupported` (detected `false`) | `Unsupported` | Feature-detection flags ready in `pocketnpu-hw`; dedicated kernels future work. |
| `vulkan` | Dynamic `vulkan-1.dll` / `libvulkan.so` load + Vulkan 1.1 device query | **`VerifiedExecution` (`default=true`)** (`Vulkan 1.4.341`) | **`VerifiedExecution` (`default=false`)** (`Adreno 619`, gated off on SM6375) | [pocketnpu-vulkan/src/lib.rs](crates/pocketnpu-vulkan/src/lib.rs): SPIR-V `gemm_f32`, `gemm_q8_0`, `rmsnorm`. |
| `opencl` | Dynamic `OpenCL.dll` / `libOpenCL.so` device query | **`HardwarePresentProbeOnly`** (`RTX 3050`, OpenCL 3.0 CUDA) | **`HardwarePresentProbeOnly`** (`Adreno 619`, OpenCL 2.0 fp16) | [opencl.rs](crates/pocketnpu-vulkan/src/opencl.rs): device enumeration probe only; 0 compute kernels. |
| `cuda` | `LoadLibraryA("nvcuda.dll")` / `dlopen("libcuda.so.1")` | **`HardwarePresentProbeOnly`** (`nvcuda.dll` loaded) | `Unsupported` | Probe-only until PTX/cuBLAS kernel crate is linked. |
| `rocm` / `metal` / `openvino` | `amdhip64.dll`/`libamdhip64.so`, `Metal.framework`, `openvino_c.dll`/`libopenvino_c.so` | `Unsupported` (absent) | `Unsupported` | OS-portable dynamic probes; never faked. |
| `qualcomm_qnn` | `/dev/*rpc*` + `dlopen("libQnnHtp.so" / "libQnnDsp.so")` | `Unsupported` | **`Unsupported`** (`v66_or_earlier` FastRPC only, no `libQnn*.so`) | Strictly gated (`allow_npu = false`); FastRPC presence never misreported as NPU compute. |

---

## 3. Core `ComputeBackend` & `PrefillBackendBridge` Interfaces

```rust
pub trait ComputeBackend: Send {
    fn kind(&self) -> BackendKind;
    fn name(&self) -> &str;
    fn support_level(&self) -> BackendSupportLevel;
    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<(), KernelError>;
    fn gemv_quant(&mut self, quant: QuantType, weights_raw: &[u8], rows: usize, cols: usize, act_f32: &[f32], out: &mut [f32], pool: Option<&ClusterPool>, cluster_weights: Option<&[u32]>) -> Result<(), KernelError>;
    fn gemm_quant(&mut self, quant: QuantType, weights_raw: &[u8], m: usize, n: usize, k: usize, acts_f32: &[f32], out: &mut [f32], pool: Option<&ClusterPool>, cluster_weights: Option<&[u32]>) -> Result<(), KernelError>;
}
```

- `CpuComputeBackend`: Binds `BackendKind` directly from `HardwareProfile::cpu`, keeps optional `ClusterPool`, and implements `ComputeBackend` using runtime ISA dispatch.
- `PrefillBackendBridge`: Adapts any `Box<dyn ComputeBackend>` into `PrefillGemmBackend` (`gemm_f32`, `gemm_quant`, `supports_quant`) for seamless drop-in use inside `TransformerModel` and `HybridMoeModel`.
- `VulkanPrefillBackend`: Dynamically compiles embedded SPIR-V binaries (`gemm_f32.spv`, `gemm_q8_0.spv`, `rmsnorm.spv`), executes CPU-vs-GPU parity verification (`cos >= 0.9999`), and sweeps `M = 1..256` to compute exact crossover thresholds.
