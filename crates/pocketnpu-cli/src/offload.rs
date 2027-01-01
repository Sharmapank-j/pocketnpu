//! Admission control for optional CLI and server Vulkan prefill.
use std::time::{Duration, Instant};

use pocketnpu_core::kernels::quantized_gemm;
use pocketnpu_core::quant::QuantType;
use pocketnpu_core::scheduler::ClusterExecutionPlan;
use pocketnpu_core::transformer::PrefillGemmBackend;
use pocketnpu_vulkan::VulkanPrefillBackend;

#[derive(Default)]
pub(super) struct PrefillOffload {
    gpu: Option<Box<VulkanPrefillBackend>>,
    disabled: bool,
    checked_q8: bool,
    checked_k: bool,
}

impl Drop for PrefillOffload {
    fn drop(&mut self) {
        if let Some(gpu) = &self.gpu {
            if gpu.dispatches > 0 {
                let (used, cap, evictions, hits, misses) = gpu.cache_stats();
                eprintln!(
                    "Vulkan summary ({}): dispatches={} cache={:.1}/{:.1} MiB hits={} misses={} evictions={}",
                    gpu.ctx.device_name,
                    gpu.dispatches,
                    used as f64 / (1024.0 * 1024.0),
                    cap as f64 / (1024.0 * 1024.0),
                    hits,
                    misses,
                    evictions
                );
            }
        }
    }
}

fn too_slow(cpu: Duration, gpu: Duration) -> bool {
    // Ignore sub-millisecond noise and small differences in a cold sample.
    gpu > cpu.saturating_add((cpu / 2).max(Duration::from_micros(500)))
}

impl PrefillOffload {
    pub(super) fn requested(enabled: bool, plan: &ClusterExecutionPlan) -> Option<Self> {
        if !enabled {
            return None;
        }
        if !plan.recommend_gpu_prefill {
            eprintln!("Vulkan prefill skipped by device or thermal policy. Using CPU.");
            return None;
        }
        Some(Self::default())
    }
}

impl PrefillGemmBackend for PrefillOffload {
    fn try_gemm(
        &mut self,
        quant: QuantType,
        weights: &[u8],
        rows: usize,
        cols: usize,
        input: &[f32],
        m: usize,
        out: &mut [f32],
    ) -> Option<()> {
        if self.disabled
            || m < 8
            || rows == 0
            || cols == 0
            || !matches!(
                quant,
                QuantType::F32
                    | QuantType::Q8_0
                    | QuantType::Q4_K
                    | QuantType::Q5_K
                    | QuantType::Q6_K
            )
        {
            return None;
        }
        if self.gpu.is_none() {
            match VulkanPrefillBackend::new(8) {
                Ok(gpu) => self.gpu = Some(Box::new(gpu)),
                Err(err) => {
                    self.disabled = true;
                    eprintln!("Vulkan prefill unavailable ({err}). Using CPU.");
                    return None;
                }
            }
        }
        let gpu = self.gpu.as_mut()?;
        let is_k = matches!(quant, QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K);
        if is_k && !gpu.ctx.dp4a_supported {
            return None;
        }
        let force_vk = std::env::var_os("POCKETNPU_VK_FORCE").is_some_and(|v| v == "1");
        let needs_check = !force_vk
            && ((quant == QuantType::Q8_0 && !self.checked_q8) || (is_k && !self.checked_k));
        if !needs_check {
            return gpu.try_gemm(quant, weights, rows, cols, input, m, out);
        }

        // Time a real projection once per session/family. The serial CPU sample is
        // conservative and uses the existing destination, never a second pool.
        // Its approximate output is never returned. A rejection recomputes the
        // full group with the original model precision and inference pool.
        let start = Instant::now();
        quantized_gemm(quant, weights, rows, cols, input, m, out, None, None).ok()?;
        let cpu = start.elapsed();
        let start = Instant::now();
        let result = gpu.try_gemm(quant, weights, rows, cols, input, m, out);
        let elapsed = start.elapsed();
        if is_k {
            self.checked_k = true;
        } else {
            self.checked_q8 = true;
        }
        if result.is_none() || too_slow(cpu, elapsed) {
            self.disabled = true;
            self.gpu = None;
            eprintln!(
                "{quant:?} prefill selected CPU after Vulkan trial (CPU {cpu:?}, Vulkan {elapsed:?}, completed={}).",
                result.is_some()
            );
            return None;
        }
        eprintln!("{quant:?} prefill selected Vulkan (CPU {cpu:?}, Vulkan {elapsed:?}).");
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offload_skips_unsupported_and_small_batches_without_opening_vulkan() {
        let mut backend = PrefillOffload::default();
        let mut out = [42.0; 8];
        assert!(backend
            .try_gemm(QuantType::Q2_K, &[], 1, 256, &[], 8, &mut out)
            .is_none());
        assert!(backend
            .try_gemm(QuantType::Q8_0, &[], 1, 32, &[], 7, &mut out)
            .is_none());
        assert!(backend.gpu.is_none());
        assert_eq!(out, [42.0; 8]);
    }

    #[test]
    fn slow_gpu_guard_tolerates_small_timing_variation() {
        let us = Duration::from_micros;
        assert!(!too_slow(us(100), us(200)));
        assert!(!too_slow(us(10000), us(11000)));
        assert!(!too_slow(us(10000), us(900)));
        assert!(too_slow(us(1200), us(6000)));
    }
}
