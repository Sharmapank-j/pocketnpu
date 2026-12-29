//! Interchangeable Backend Abstraction Layer & Honest Hardware Capability Registry.
//!
//! Decouples graph/transformer execution from processor/vendor details and ensures
//! unsupported or probe-only backends (`CUDA`, `ROCm`, `Metal`, `OpenVINO`, `OpenCL`, `QNN`)
//! are explicitly reported rather than faked.

use serde::Serialize;

use crate::kernels::{quantized_gemv, KernelError};
use crate::ops::rmsnorm_into;
use crate::pool::ClusterPool;
use crate::quant::QuantType;
use crate::transformer::PrefillGemmBackend;
use pocketnpu_hw::HardwareProfile;

/// Execution backend families known to PocketNPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    CpuScalar,
    CpuArmNeon,
    CpuArmDotProd,
    CpuX86Avx2,
    CpuX86Avx512,
    CpuRiscvRvv,
    VulkanCompute,
    OpenCl,
    Cuda,
    Rocm,
    Metal,
    OpenVino,
    QualcommQnn,
    Distributed,
}

impl BackendKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CpuScalar => "cpu_scalar",
            Self::CpuArmNeon => "cpu_arm_neon",
            Self::CpuArmDotProd => "cpu_arm_dotprod",
            Self::CpuX86Avx2 => "cpu_x86_avx2",
            Self::CpuX86Avx512 => "cpu_x86_avx512",
            Self::CpuRiscvRvv => "cpu_riscv_rvv",
            Self::VulkanCompute => "vulkan",
            Self::OpenCl => "opencl",
            Self::Cuda => "cuda",
            Self::Rocm => "rocm",
            Self::Metal => "metal",
            Self::OpenVino => "openvino",
            Self::QualcommQnn => "qualcomm_qnn",
            Self::Distributed => "distributed",
        }
    }
}

/// Truthful implementation + runtime support state for each backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendSupportLevel {
    VerifiedExecution,
    HardwarePresentProbeOnly,
    Unsupported,
}

/// Runtime descriptor serialized in CLI/C ABI/JSON backend diagnostics.
#[derive(Debug, Clone, Serialize)]
pub struct BackendDescriptor {
    pub kind: BackendKind,
    pub name: String,
    pub support: BackendSupportLevel,
    pub active_by_default: bool,
    pub detail: String,
}

/// Core hardware-independent execution trait implemented by CPU & pluggable accelerator backends.
pub trait ComputeBackend: Send {
    fn kind(&self) -> BackendKind;
    fn name(&self) -> &str;
    fn support_level(&self) -> BackendSupportLevel;

    fn rmsnorm(
        &self,
        x: &[f32],
        weight: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> Result<(), KernelError> {
        rmsnorm_into(x, weight, eps, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv_quant(
        &mut self,
        quant: QuantType,
        weights_raw: &[u8],
        rows: usize,
        cols: usize,
        act_f32: &[f32],
        out: &mut [f32],
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
    ) -> Result<(), KernelError>;
}

/// Primary CPU compute backend dispatching automatically to ARM64 DotProd/NEON, x86 AVX2+FMA, or scalar.
pub struct CpuComputeBackend {
    kind: BackendKind,
    label: String,
}

impl CpuComputeBackend {
    pub fn from_hardware(hw: &HardwareProfile) -> Self {
        let (kind, label) = if hw.cpu.isa.dotprod {
            (BackendKind::CpuArmDotProd, "CPU ARM64 NEON+DotProd")
        } else if hw.cpu.isa.neon {
            (BackendKind::CpuArmNeon, "CPU ARM64 NEON")
        } else if hw.cpu.x86.avx512f && hw.cpu.x86.avx2 && hw.cpu.x86.fma {
            (
                BackendKind::CpuX86Avx2,
                "CPU x86-64 AVX2+FMA (AVX-512 present)",
            )
        } else if hw.cpu.x86.avx2 && hw.cpu.x86.fma {
            (BackendKind::CpuX86Avx2, "CPU x86-64 AVX2+FMA")
        } else if hw.cpu.riscv.rvv {
            (
                BackendKind::CpuScalar,
                "CPU RISC-V Scalar (RVV detected, vector kernels pending)",
            )
        } else {
            (BackendKind::CpuScalar, "CPU Portable Scalar")
        };
        Self {
            kind,
            label: label.to_string(),
        }
    }
}

impl ComputeBackend for CpuComputeBackend {
    fn kind(&self) -> BackendKind {
        self.kind
    }

    fn name(&self) -> &str {
        &self.label
    }

    fn support_level(&self) -> BackendSupportLevel {
        BackendSupportLevel::VerifiedExecution
    }

    fn gemv_quant(
        &mut self,
        quant: QuantType,
        weights_raw: &[u8],
        rows: usize,
        cols: usize,
        act_f32: &[f32],
        out: &mut [f32],
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
    ) -> Result<(), KernelError> {
        quantized_gemv(
            quant,
            weights_raw,
            rows,
            cols,
            act_f32,
            out,
            pool,
            core_weights,
        )
    }
}

/// Wraps any existing [`PrefillGemmBackend`] cleanly as an optional `M > 1` accelerator hook.
pub struct PrefillBackendBridge<'a> {
    pub kind: BackendKind,
    pub backend: &'a mut dyn PrefillGemmBackend,
}

/// Discovers and inventories all real local/remote compute backends without fabricating support.
#[derive(Debug, Clone, Serialize)]
pub struct BackendRegistry {
    pub active_cpu_backend: BackendKind,
    pub backends: Vec<BackendDescriptor>,
}

impl BackendRegistry {
    pub fn discover(hw: &HardwareProfile) -> Self {
        let cpu = CpuComputeBackend::from_hardware(hw);
        let is_sm6375_adreno619 = hw
            .accel
            .vulkan_device
            .as_ref()
            .is_some_and(|v| v.device_name.contains("619"))
            || hw
                .system
                .soc_model
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case("SM6375"));

        let mut backends = vec![BackendDescriptor {
            kind: cpu.kind(),
            name: cpu.name().to_string(),
            support: BackendSupportLevel::VerifiedExecution,
            active_by_default: true,
            detail: format!(
                "arch={} cores={} brand={}",
                hw.cpu.arch,
                hw.cpu.logical_cores,
                hw.cpu.brand.as_deref().unwrap_or("generic")
            ),
        }];

        backends.push(BackendDescriptor {
            kind: BackendKind::VulkanCompute,
            name: "Vulkan 1.1 Compute".to_string(),
            support: if hw.accel.vulkan_available {
                BackendSupportLevel::HardwarePresentProbeOnly
            } else {
                BackendSupportLevel::Unsupported
            },
            // A successful loader probe does not instantiate a backend.
            // Only the explicit Vulkan prefill option attempts initialization.
            active_by_default: false,
            detail: match (&hw.accel.vulkan_device, is_sm6375_adreno619) {
                (Some(v), true) => format!(
                    "{} gated off by default on SM6375 (measured slower than CPU)",
                    v.device_name
                ),
                (Some(v), false) => format!(
                    "{} detected, prefill requires explicit initialization",
                    v.device_name
                ),
                (None, _) if hw.accel.vulkan_available => format!(
                    "Vulkan runtime loaded ({})",
                    hw.accel
                        .vulkan_instance_api_version
                        .as_deref()
                        .unwrap_or("unknown")
                ),
                _ => "Vulkan loader not available".to_string(),
            },
        });

        let probe_entry =
            |kind: BackendKind, name: &str, present: bool, note: String| BackendDescriptor {
                kind,
                name: name.to_string(),
                support: if present {
                    BackendSupportLevel::HardwarePresentProbeOnly
                } else {
                    BackendSupportLevel::Unsupported
                },
                active_by_default: false,
                detail: note,
            };

        backends.push(probe_entry(
            BackendKind::OpenCl,
            "OpenCL GPU Compute",
            hw.accel.opencl_available,
            hw.accel
                .opencl_device_name
                .clone()
                .unwrap_or_else(|| "OpenCL ICD not found".to_string()),
        ));
        backends.push(probe_entry(
            BackendKind::Cuda,
            "NVIDIA CUDA Driver",
            hw.accel.cuda_available,
            if hw.accel.cuda_available {
                "CUDA runtime detected (probe-only; native CUDA kernels not yet linked)".into()
            } else {
                "CUDA driver unavailable".into()
            },
        ));
        backends.push(probe_entry(
            BackendKind::Rocm,
            "AMD ROCm HIP",
            hw.accel.rocm_available,
            if hw.accel.rocm_available {
                "ROCm HIP runtime detected (probe-only)".into()
            } else {
                "ROCm runtime unavailable".into()
            },
        ));
        backends.push(probe_entry(
            BackendKind::Metal,
            "Apple Metal GPU",
            hw.accel.metal_available,
            if hw.accel.metal_available {
                "Apple Metal framework detected (probe-only)".into()
            } else {
                "Apple Metal unavailable on this OS".into()
            },
        ));
        backends.push(probe_entry(
            BackendKind::OpenVino,
            "Intel OpenVINO Runtime",
            hw.accel.openvino_available,
            if hw.accel.openvino_available {
                "OpenVINO C runtime detected (probe-only)".into()
            } else {
                "OpenVINO runtime unavailable".into()
            },
        ));
        backends.push(probe_entry(
            BackendKind::QualcommQnn,
            "Qualcomm Hexagon HTP / QNN",
            hw.accel.qnn_htp_loadable || hw.accel.qnn_dsp_loadable,
            hw.accel
                .hexagon_version_hint
                .clone()
                .unwrap_or_else(|| "QNN HTP/DSP runtime libraries unavailable".into()),
        ));

        Self {
            active_cpu_backend: cpu.kind(),
            backends,
        }
    }

    pub fn get(&self, kind: BackendKind) -> Option<&BackendDescriptor> {
        self.backends.iter().find(|b| b.kind == kind)
    }

    /// Promotes `VulkanCompute` to [`BackendSupportLevel::VerifiedExecution`] only after a
    /// live runtime kernel parity self-test has passed. Loader presence alone never qualifies.
    pub fn promote_verified_vulkan(
        &mut self,
        device_name: &str,
        parity_passed: bool,
        dp4a_supported: bool,
        parity_summary: &str,
        activate_by_default: bool,
    ) -> bool {
        if !parity_passed || parity_summary.trim().is_empty() {
            return false;
        }
        let Some(entry) = self
            .backends
            .iter_mut()
            .find(|b| b.kind == BackendKind::VulkanCompute)
        else {
            return false;
        };
        let is_sm6375_adreno619 = device_name.contains("619");
        entry.support = BackendSupportLevel::VerifiedExecution;
        entry.active_by_default = activate_by_default && !is_sm6375_adreno619;
        entry.detail = format!(
            "{device_name} verified via live self-test (dp4a={dp4a_supported}): {parity_summary}"
        );
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vulkan_loader_probe_never_implies_active_execution() {
        let mut hw = HardwareProfile::collect();
        hw.accel.vulkan_device = None;
        for present in [true, false] {
            hw.accel.vulkan_available = present;
            let registry = BackendRegistry::discover(&hw);
            let v = registry.get(BackendKind::VulkanCompute).unwrap();
            assert!(!v.active_by_default);
            assert_eq!(
                v.support,
                if present {
                    BackendSupportLevel::HardwarePresentProbeOnly
                } else {
                    BackendSupportLevel::Unsupported
                }
            );
        }
    }

    #[test]
    fn registry_discovers_honest_capabilities_without_faking_accelerators() {
        let hw = HardwareProfile::collect();
        let reg = BackendRegistry::discover(&hw);
        let cpu = CpuComputeBackend::from_hardware(&hw);
        assert_eq!(cpu.support_level(), BackendSupportLevel::VerifiedExecution);
        assert!(reg
            .get(reg.active_cpu_backend)
            .is_some_and(|d| d.support == BackendSupportLevel::VerifiedExecution));
        // Unimplemented vendor SDKs must never falsely claim VerifiedExecution.
        if let Some(cuda) = reg.get(BackendKind::Cuda) {
            assert_ne!(cuda.support, BackendSupportLevel::VerifiedExecution);
        }
        if let Some(qnn) = reg.get(BackendKind::QualcommQnn) {
            assert_ne!(qnn.support, BackendSupportLevel::VerifiedExecution);
        }
    }

    #[test]
    fn vulkan_promotion_requires_passing_live_parity_self_test() {
        let mut hw = HardwareProfile::collect();
        hw.accel.vulkan_available = true;
        hw.accel.vulkan_device = None;
        let mut reg = BackendRegistry::discover(&hw);
        assert!(!reg.promote_verified_vulkan("RTX 3050", false, true, "failed cos=0.5", true));
        assert_eq!(
            reg.get(BackendKind::VulkanCompute).unwrap().support,
            BackendSupportLevel::HardwarePresentProbeOnly
        );
        assert!(reg.promote_verified_vulkan(
            "NVIDIA GeForce RTX 3050 6GB Laptop GPU",
            true,
            true,
            "q8_0/q4_k/q5_k cos>=0.9999",
            true
        ));
        let vk = reg.get(BackendKind::VulkanCompute).unwrap();
        assert_eq!(vk.support, BackendSupportLevel::VerifiedExecution);
        assert!(vk.active_by_default);

        // SM6375 Adreno 619 stays gated off by default even after passing self-test.
        assert!(reg.promote_verified_vulkan("Adreno (TM) 619", true, true, "parity ok", true));
        assert!(
            !reg.get(BackendKind::VulkanCompute)
                .unwrap()
                .active_by_default
        );
    }
}
