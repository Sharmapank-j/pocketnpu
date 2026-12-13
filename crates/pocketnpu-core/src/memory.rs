//! zRAM-safe model footprint and KV-cache budget estimator.

use pocketnpu_hw::memory::MemoryProfile;
use serde::Serialize;

use crate::quant::QuantType;

/// Minimum runtime scratch workspace floor (96 MiB).
const MIN_SCRATCH_ARENA_KIB: u64 = 96 * 1024;
/// Query tile size for online-softmax FlashAttention prefill (SPEC_v0.95.md Section 1.8).
const PREFILL_TILE_Q: u64 = 64;

/// Supported KV cache element storage formats in v1.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum KvCacheDtype {
    F16,
    Q8_0,
}

impl KvCacheDtype {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_uppercase().as_str() {
            "F16" | "FP16" => Some(Self::F16),
            "Q8_0" | "Q8" => Some(Self::Q8_0),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::F16 => "F16",
            Self::Q8_0 => "Q8_0",
        }
    }

    pub fn quant_type(&self) -> QuantType {
        match self {
            Self::F16 => QuantType::F16,
            Self::Q8_0 => QuantType::Q8_0,
        }
    }
}

/// High-level model footprint inputs for pre-load fit assessment.
#[derive(Debug, Clone)]
pub struct ModelBudgetInput {
    pub params_billions: f64,
    pub weight_quant: QuantType,
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub context_len: usize,
    pub kv_dtype: KvCacheDtype,
    /// Exact summed weight bytes from GGUF tensor descriptors (skips mixed-quant overhead heuristic).
    pub exact_weights_bytes: Option<u64>,
}

/// Estimated memory breakdown and fit verdict against physical RAM budget.
#[derive(Debug, Clone, Serialize)]
pub struct ModelFitAssessment {
    pub weights_known: bool,
    pub weights_kib: u64,
    pub kv_cache_kib: u64,
    pub scratch_arena_kib: u64,
    pub total_required_kib: u64,
    pub device_safe_budget_kib: u64,
    pub fits_without_zram_thrash: bool,
    pub headroom_kib: i64,
}

impl ModelFitAssessment {
    /// Estimate resident weights + pre-allocated KV cache + tiled runtime scratch arena.
    pub fn estimate(input: &ModelBudgetInput, mem: &MemoryProfile) -> Self {
        let param_count = (input.params_billions.max(0.0) * 1_000_000_000.0) as u64;
        let (weights_known, weights_bytes) = match input.exact_weights_bytes {
            Some(exact) => (true, exact),
            None => match input.weight_quant.tensor_nbytes(param_count) {
                Some(raw_weight_bytes) => {
                    // Heuristic when estimating from aggregate params without GGUF tensor descriptors:
                    // real GGUF Q4_K_M mixes Q6_K/F32 tensors on embeddings/output/norms (~10% overhead).
                    let mixed_overhead_pct = match input.weight_quant {
                        QuantType::Q4_K | QuantType::Q5_K => 10,
                        QuantType::Q4_0 | QuantType::IQ4_NL | QuantType::IQ4_XS => 5,
                        _ => 2,
                    };
                    (
                        true,
                        raw_weight_bytes + (raw_weight_bytes * mixed_overhead_pct) / 100,
                    )
                }
                None => (false, 0),
            },
        };
        let weights_kib = weights_bytes.div_ceil(1024);

        // K + V tensors across all layers and context tokens.
        let kv_elems = 2u64
            * (input.num_layers as u64)
            * (input.context_len as u64)
            * (input.num_kv_heads as u64)
            * (input.head_dim as u64);
        let kv_cache_kib = input
            .kv_dtype
            .quant_type()
            .tensor_nbytes(kv_elems)
            .unwrap_or(0)
            .div_ceil(1024);

        // Tiled online-softmax prefill workspace: O(PREFILL_TILE_Q * context_len * num_kv_heads * 4B),
        // floored at 96 MiB for activation + tokenizer + dequant scratch.
        let attn_scratch_kib = PREFILL_TILE_Q
            .saturating_mul(input.context_len as u64)
            .saturating_mul(input.num_kv_heads as u64)
            .saturating_mul(4)
            .div_ceil(1024);
        let scratch_arena_kib = attn_scratch_kib.max(MIN_SCRATCH_ARENA_KIB);

        let total_required_kib = weights_kib + kv_cache_kib + scratch_arena_kib;
        let budget = mem.safe_model_budget_kib;
        let headroom_kib = if weights_known {
            budget as i64 - total_required_kib as i64
        } else {
            -1
        };

        Self {
            weights_known,
            weights_kib,
            kv_cache_kib,
            scratch_arena_kib,
            total_required_kib,
            device_safe_budget_kib: budget,
            fits_without_zram_thrash: weights_known && total_required_kib <= budget,
            headroom_kib,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_mem() -> MemoryProfile {
        MemoryProfile {
            total_kib: 5_567_608,
            free_kib: 1_405_080,
            available_kib: 3_285_488,
            buffers_kib: 3_852,
            cached_kib: 1_884_988,
            mlocked_kib: 0,
            swap_total_kib: 6_291_452,
            swap_free_kib: 5_068_028,
            swaps: Vec::new(),
            safe_model_budget_kib: 2_628_391,
        }
    }

    #[test]
    fn qwen_1_5b_q4_k_fits_sm6375_safe_budget() {
        let mem = sample_mem();
        let qwen_1_5b = ModelBudgetInput {
            params_billions: 1.54,
            weight_quant: QuantType::Q4_K,
            num_layers: 28,
            num_kv_heads: 2,
            head_dim: 128,
            context_len: 4096,
            kv_dtype: KvCacheDtype::F16,
            exact_weights_bytes: None,
        };
        let fit = ModelFitAssessment::estimate(&qwen_1_5b, &mem);
        assert!(fit.weights_known);
        assert!(fit.fits_without_zram_thrash);
        // 28 layers * 2 * 2 kv_heads * 128 * 4096 * 2 bytes = ~112 MiB
        assert!(fit.kv_cache_kib > 100_000 && fit.kv_cache_kib < 130_000);
        // Tiled online-softmax: 64 * 4096 * 2 * 4 = 2 MiB -> uses 96 MiB minimum arena.
        assert_eq!(fit.scratch_arena_kib, MIN_SCRATCH_ARENA_KIB);

        let exact = ModelBudgetInput {
            exact_weights_bytes: Some(800 * 1024 * 1024),
            ..qwen_1_5b
        };
        let exact_fit = ModelFitAssessment::estimate(&exact, &mem);
        // Exact GGUF sum must not apply an extra +10% mixed_overhead_pct heuristic.
        assert_eq!(exact_fit.weights_kib, 800 * 1024);
    }

    #[test]
    fn unknown_quant_refuses_false_fit_and_long_ctx_scales_linearly() {
        let mem = sample_mem();
        let long_ctx = ModelBudgetInput {
            params_billions: 1.54,
            weight_quant: QuantType::Q4_K,
            num_layers: 28,
            num_kv_heads: 16,
            head_dim: 64,
            context_len: 32768,
            kv_dtype: KvCacheDtype::F16,
            exact_weights_bytes: None,
        };
        let fit = ModelFitAssessment::estimate(&long_ctx, &mem);
        // 64 * 32768 * 16 * 4 = 128 MiB tiled scratch (not 8 GiB O(N^2)).
        assert_eq!(fit.scratch_arena_kib, 131_072);

        let unknown = ModelBudgetInput {
            weight_quant: QuantType::Unknown(999),
            ..long_ctx
        };
        let unknown_fit = ModelFitAssessment::estimate(&unknown, &mem);
        assert!(!unknown_fit.weights_known);
        assert!(!unknown_fit.fits_without_zram_thrash);
    }
}
