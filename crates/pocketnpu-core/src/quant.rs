//! GGUF tensor quantization block layouts and v1.0 SIMD kernel routing.

use pocketnpu_hw::cpu::{ArmIsaFeatures, CpuProfile};
use serde::Serialize;

/// Tensor storage/quantization types recognized by PocketNPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[allow(non_camel_case_types)]
pub enum QuantType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
    IQ4_NL,
    IQ4_XS,
    IQ3_XXS,
    IQ3_S,
    IQ2_XXS,
    IQ2_XS,
    IQ2_S,
    IQ1_S,
    IQ1_M,
    /// Unrecognized `ggml_type` enum ID from newer GGUF variants; routes safely to fallback.
    Unknown(u32),
}

/// Execution strategy selected for a given tensor quantization on the host CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelStrategy {
    /// Dedicated fast ARM64 `dotprod` (`vdotq_s32`) microkernel.
    FastSimdDotProd,
    /// Dedicated x86-64 AVX2 + FMA vector kernel.
    FastSimdAvx2,
    /// Baseline NEON vector path (no hardware `asimddp` extension).
    FastSimdNeon,
    /// Universal dequantize-to-`f32` fallback (mixed K/IQ/FP16/BF16 or unknown tensors).
    F32DequantFallback,
}

impl QuantType {
    /// Parse a quantization identifier (case-insensitive, allowing `_M`/`_S`/`_L` aliases).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_uppercase().as_str() {
            "F32" | "FP32" => Some(Self::F32),
            "F16" | "FP16" => Some(Self::F16),
            "BF16" => Some(Self::BF16),
            "Q4_0" => Some(Self::Q4_0),
            "Q4_1" => Some(Self::Q4_1),
            "Q5_0" => Some(Self::Q5_0),
            "Q5_1" => Some(Self::Q5_1),
            "Q8_0" => Some(Self::Q8_0),
            "Q2_K" => Some(Self::Q2_K),
            "Q3_K" | "Q3_K_M" | "Q3_K_S" | "Q3_K_L" => Some(Self::Q3_K),
            "Q4_K" | "Q4_K_M" | "Q4_K_S" => Some(Self::Q4_K),
            "Q5_K" | "Q5_K_M" | "Q5_K_S" => Some(Self::Q5_K),
            "Q6_K" => Some(Self::Q6_K),
            "Q8_K" => Some(Self::Q8_K),
            "IQ4_NL" => Some(Self::IQ4_NL),
            "IQ4_XS" => Some(Self::IQ4_XS),
            "IQ3_XXS" => Some(Self::IQ3_XXS),
            "IQ3_S" | "IQ3_M" => Some(Self::IQ3_S),
            "IQ2_XXS" => Some(Self::IQ2_XXS),
            "IQ2_XS" => Some(Self::IQ2_XS),
            "IQ2_S" => Some(Self::IQ2_S),
            "IQ1_S" => Some(Self::IQ1_S),
            "IQ1_M" => Some(Self::IQ1_M),
            _ => None,
        }
    }

    /// Map a raw `ggml_type` GGUF enum integer to `QuantType` without failing on new types.
    pub fn from_gguf_type(id: u32) -> Self {
        match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2_K,
            11 => Self::Q3_K,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            15 => Self::Q8_K,
            16 => Self::IQ2_XXS,
            17 => Self::IQ2_XS,
            18 => Self::IQ3_XXS,
            19 => Self::IQ1_S,
            20 => Self::IQ4_NL,
            21 => Self::IQ3_S,
            22 => Self::IQ2_S,
            23 => Self::IQ4_XS,
            29 => Self::IQ1_M,
            30 => Self::BF16,
            other => Self::Unknown(other),
        }
    }

    pub fn is_known(&self) -> bool {
        !matches!(self, Self::Unknown(_))
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q2_K => "Q2_K",
            Self::Q3_K => "Q3_K",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::Q8_K => "Q8_K",
            Self::IQ4_NL => "IQ4_NL",
            Self::IQ4_XS => "IQ4_XS",
            Self::IQ3_XXS => "IQ3_XXS",
            Self::IQ3_S => "IQ3_S",
            Self::IQ2_XXS => "IQ2_XXS",
            Self::IQ2_XS => "IQ2_XS",
            Self::IQ2_S => "IQ2_S",
            Self::IQ1_S => "IQ1_S",
            Self::IQ1_M => "IQ1_M",
            Self::Unknown(_) => "UNKNOWN",
        }
    }

    /// Number of scalar elements per GGUF block/superblock (`None` for unrecognized IDs).
    pub fn block_elements(&self) -> Option<usize> {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => Some(1),
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::IQ4_NL => {
                Some(32)
            }
            Self::Q2_K
            | Self::Q3_K
            | Self::Q4_K
            | Self::Q5_K
            | Self::Q6_K
            | Self::Q8_K
            | Self::IQ4_XS
            | Self::IQ3_XXS
            | Self::IQ3_S
            | Self::IQ2_XXS
            | Self::IQ2_XS
            | Self::IQ2_S
            | Self::IQ1_S
            | Self::IQ1_M => Some(256),
            Self::Unknown(_) => None,
        }
    }

    /// Exact packed byte size of one block/superblock in `ggml-common.h` (`None` if unknown).
    pub fn block_nbytes(&self) -> Option<usize> {
        match self {
            Self::F32 => Some(4),
            Self::F16 | Self::BF16 => Some(2),
            // Q4_0 (32): 2B f16 scale + 16B packed nibbles = 18B
            Self::Q4_0 => Some(18),
            // Q4_1 (32): 2B f16 d + 2B f16 m + 16B packed nibbles = 20B
            Self::Q4_1 => Some(20),
            // Q5_0 (32): 2B f16 d + 4B qh + 16B qs = 22B
            Self::Q5_0 => Some(22),
            // Q5_1 (32): 2B f16 d + 2B f16 m + 4B qh + 16B qs = 24B
            Self::Q5_1 => Some(24),
            // Q8_0 (32): 2B f16 scale + 32B i8 quants = 34B
            Self::Q8_0 => Some(34),
            // Q2_K (256): 16B scales + 64B qs + 2B d + 2B dmin = 84B
            Self::Q2_K => Some(84),
            // Q3_K (256): 32B hmask + 64B qs + 12B scales + 2B d = 110B
            Self::Q3_K => Some(110),
            // Q4_K (256): 2B d + 2B dmin + 12B scales + 128B qs = 144B
            Self::Q4_K => Some(144),
            // Q5_K (256): 2B d + 2B dmin + 12B scales + 32B qh + 128B qs = 176B
            Self::Q5_K => Some(176),
            // Q6_K (256): 128B ql (low 4-bit nibbles) + 64B qh (high 2 bits) + 16B scales (16x i8) + 2B d (f16 scale) = 210B
            Self::Q6_K => Some(210),
            // Q8_K (256): 4B f32 d + 256B i8 qs + 32B i16 bsums = 292B
            Self::Q8_K => Some(292),
            // IQ4_NL (32): 2B f16 scale + 16B nibbles = 18B
            Self::IQ4_NL => Some(18),
            // IQ4_XS (256): 2B d + 2B scales_h + 4B scales_l + 128B qs = 136B
            Self::IQ4_XS => Some(136),
            // IQ3_XXS (256): 2B d + 96B qs = 98B
            Self::IQ3_XXS => Some(98),
            // IQ3_S (256): 2B d + 64B qs + 8B qh + 32B signs + 4B scales = 110B
            Self::IQ3_S => Some(110),
            // IQ2_XXS (256): 2B d + 64B qs = 66B
            Self::IQ2_XXS => Some(66),
            // IQ2_XS (256): 2B d + 64B qs + 8B scales = 74B
            Self::IQ2_XS => Some(74),
            // IQ2_S (256): 2B d + 64B qs + 8B qh + 8B scales = 82B
            Self::IQ2_S => Some(82),
            // IQ1_S (256): 2B d + 32B qs + 16B qh = 50B
            Self::IQ1_S => Some(50),
            // IQ1_M (256): 32B qs + 16B qh + 8B scales = 56B
            Self::IQ1_M => Some(56),
            Self::Unknown(_) => None,
        }
    }

    /// Average bits per weight element in GGUF representation.
    pub fn bits_per_weight(&self) -> Option<f64> {
        let nbytes = self.block_nbytes()? as f64;
        let elems = self.block_elements()? as f64;
        Some((nbytes * 8.0) / elems)
    }

    /// Total storage size in bytes for `numel` elements (`None` for unrecognized or overflowing sizes).
    pub fn tensor_nbytes(&self, numel: u64) -> Option<u64> {
        let b_elems = self.block_elements()? as u64;
        let b_bytes = self.block_nbytes()? as u64;
        let blocks = numel.div_ceil(b_elems);
        blocks.checked_mul(b_bytes)
    }

    /// Select the v1.0+ execution kernel path (SIMD DotProd / NEON vs scalar fallback).
    pub fn v1_kernel_strategy(&self, isa: &ArmIsaFeatures) -> KernelStrategy {
        match self {
            Self::Q4_0
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q2_K
            | Self::Q3_K
            | Self::Q4_K
            | Self::Q5_K
            | Self::Q6_K
            | Self::IQ4_NL
            | Self::IQ4_XS => {
                if isa.dotprod {
                    KernelStrategy::FastSimdDotProd
                } else if isa.neon {
                    KernelStrategy::FastSimdNeon
                } else {
                    KernelStrategy::F32DequantFallback
                }
            }
            Self::F32 => {
                if isa.neon {
                    KernelStrategy::FastSimdNeon
                } else {
                    KernelStrategy::F32DequantFallback
                }
            }
            Self::F16
            | Self::BF16
            | Self::Q4_1
            | Self::Q8_K
            | Self::IQ3_XXS
            | Self::IQ3_S
            | Self::IQ2_XXS
            | Self::IQ2_XS
            | Self::IQ2_S
            | Self::IQ1_S
            | Self::IQ1_M
            | Self::Unknown(_) => KernelStrategy::F32DequantFallback,
        }
    }

    /// Cross-platform kernel selection across ARM64, x86-64 AVX2, RISC-V, and scalar targets.
    pub fn v1_kernel_strategy_for_cpu(&self, cpu: &CpuProfile) -> KernelStrategy {
        if cpu.arch == "aarch64" || cpu.isa.neon || cpu.isa.dotprod {
            return self.v1_kernel_strategy(&cpu.isa);
        }
        if (cpu.arch == "x86_64" || cpu.arch == "x86") && cpu.x86.avx2 && cpu.x86.fma {
            return match self {
                Self::F32
                | Self::Q4_0
                | Self::Q5_0
                | Self::Q5_1
                | Self::Q8_0
                | Self::Q4_K
                | Self::Q5_K
                | Self::Q6_K => KernelStrategy::FastSimdAvx2,
                _ => KernelStrategy::F32DequantFallback,
            };
        }
        KernelStrategy::F32DequantFallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_block_sizes_match_spec() {
        assert_eq!(QuantType::Q4_0.tensor_nbytes(32), Some(18));
        assert_eq!(QuantType::Q4_1.tensor_nbytes(32), Some(20));
        assert_eq!(QuantType::Q5_0.tensor_nbytes(32), Some(22));
        assert_eq!(QuantType::Q5_1.tensor_nbytes(32), Some(24));
        assert_eq!(QuantType::Q8_0.tensor_nbytes(32), Some(34));
        assert_eq!(QuantType::Q2_K.tensor_nbytes(256), Some(84));
        assert_eq!(QuantType::Q3_K.tensor_nbytes(256), Some(110));
        assert_eq!(QuantType::Q4_K.tensor_nbytes(256), Some(144));
        assert_eq!(QuantType::Q5_K.tensor_nbytes(256), Some(176));
        assert_eq!(QuantType::Q6_K.tensor_nbytes(256), Some(210));
        assert_eq!(QuantType::Q8_K.tensor_nbytes(256), Some(292));
        assert_eq!(QuantType::IQ4_NL.tensor_nbytes(32), Some(18));
        assert_eq!(QuantType::IQ4_XS.tensor_nbytes(256), Some(136));
        assert_eq!(QuantType::IQ3_XXS.tensor_nbytes(256), Some(98));
        assert_eq!(QuantType::IQ3_S.tensor_nbytes(256), Some(110));
        assert_eq!(QuantType::IQ2_XXS.tensor_nbytes(256), Some(66));
        assert_eq!(QuantType::IQ2_XS.tensor_nbytes(256), Some(74));
        assert_eq!(QuantType::IQ2_S.tensor_nbytes(256), Some(82));
        assert_eq!(QuantType::IQ1_S.tensor_nbytes(256), Some(50));
        assert_eq!(QuantType::IQ1_M.tensor_nbytes(256), Some(56));
        assert_eq!(QuantType::Unknown(999).tensor_nbytes(256), None);
    }

    #[test]
    fn maps_unknown_gguf_types_safely_to_fallback() {
        assert_eq!(QuantType::from_gguf_type(20), QuantType::IQ4_NL);
        assert_eq!(QuantType::from_gguf_type(23), QuantType::IQ4_XS);
        assert_eq!(QuantType::from_gguf_type(999), QuantType::Unknown(999));

        let isa = ArmIsaFeatures {
            neon: true,
            dotprod: true,
            ..Default::default()
        };
        assert_eq!(
            QuantType::Q4_K.v1_kernel_strategy(&isa),
            KernelStrategy::FastSimdDotProd
        );
        assert_eq!(
            QuantType::Q5_0.v1_kernel_strategy(&isa),
            KernelStrategy::FastSimdDotProd
        );
        assert_eq!(
            QuantType::Q5_1.v1_kernel_strategy(&isa),
            KernelStrategy::FastSimdDotProd
        );
        assert_eq!(
            QuantType::IQ4_NL.v1_kernel_strategy(&isa),
            KernelStrategy::FastSimdDotProd
        );
        assert_eq!(
            QuantType::Q2_K.v1_kernel_strategy(&isa),
            KernelStrategy::FastSimdDotProd
        );
        assert_eq!(
            QuantType::IQ4_XS.v1_kernel_strategy(&isa),
            KernelStrategy::FastSimdDotProd
        );
        assert_eq!(
            QuantType::Unknown(999).v1_kernel_strategy(&isa),
            KernelStrategy::F32DequantFallback
        );

        let mut x86_cpu = pocketnpu_hw::cpu::probe_cpu();
        x86_cpu.arch = "x86_64".into();
        x86_cpu.isa = ArmIsaFeatures::default();
        x86_cpu.x86.avx2 = true;
        x86_cpu.x86.fma = true;
        for q in [
            QuantType::F32,
            QuantType::Q4_0,
            QuantType::Q5_0,
            QuantType::Q5_1,
            QuantType::Q8_0,
            QuantType::Q4_K,
            QuantType::Q5_K,
            QuantType::Q6_K,
        ] {
            assert_eq!(
                q.v1_kernel_strategy_for_cpu(&x86_cpu),
                KernelStrategy::FastSimdAvx2,
                "{q:?} should use FastSimdAvx2"
            );
        }
    }

    #[test]
    fn all_new_ggml_ids_map_to_named_variants() {
        for id in [3u32, 6, 7, 15, 17, 19, 21, 22, 29] {
            let q = QuantType::from_gguf_type(id);
            assert!(
                q.is_known(),
                "GGML type ID {id} should map to a named variant, got {q:?}"
            );
            assert!(q.block_nbytes().is_some());
            assert!(q.bits_per_weight().is_some());
        }
    }

    #[test]
    fn tensor_nbytes_checked_overflow_returns_none() {
        assert_eq!(QuantType::F32.tensor_nbytes(u64::MAX), None);
        assert_eq!(QuantType::F16.tensor_nbytes(u64::MAX), None);
        assert_eq!(QuantType::Q8_K.tensor_nbytes(u64::MAX), None);
        // Non-overflowing edge stays exact.
        assert_eq!(QuantType::F32.tensor_nbytes(1024), Some(4096));
    }
}
