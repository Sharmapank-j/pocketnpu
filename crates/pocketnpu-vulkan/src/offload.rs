//! Shared admission control and runtime timing guard for optional Vulkan prefill offload
//! (reused identically by `pocketnpu-cli` and Android `pocketnpu-jni`).

use std::time::{Duration, Instant};

use pocketnpu_core::backend::BackendRegistry;
use pocketnpu_core::kernels::quantized_gemm;
use pocketnpu_core::quant::QuantType;
use pocketnpu_core::scheduler::ClusterExecutionPlan;
use pocketnpu_core::transformer::PrefillGemmBackend;

use crate::VulkanPrefillBackend;

/// Adaptive `PrefillGemmBackend` wrapper that runs a one-shot CPU-vs-Vulkan timing check per
/// quant family (`Q8_0` vs `Q4_0`/K-quants) and permanently disables Vulkan for the session if
/// the first real projection is slower than CPU beyond noise tolerance.
#[derive(Default)]
pub struct PrefillOffload {
    gpu: Option<Box<VulkanPrefillBackend>>,
    disabled: bool,
    checked_q8: bool,
    checked_k: bool,
    min_m: usize,
}

impl Drop for PrefillOffload {
    fn drop(&mut self) {
        if let Some(gpu) = &self.gpu {
            if gpu.dispatches > 0 {
                let (used, cap, evictions, hits, misses) = gpu.cache_stats();
                eprintln!(
                    "Vulkan summary ({}, {}): dispatches={} cache={:.1}/{:.1} MiB hits={} misses={} evictions={} upload={:.1}ms a_up={:.1}ms gpu={:.1}ms c_dn={:.1}ms",
                    gpu.ctx.device_name,
                    gpu.ctx.device_type,
                    gpu.dispatches,
                    used as f64 / (1024.0 * 1024.0),
                    cap as f64 / (1024.0 * 1024.0),
                    hits,
                    misses,
                    evictions,
                    gpu.weight_upload_ms,
                    gpu.a_upload_ms,
                    gpu.gpu_exec_ms,
                    gpu.c_download_ms
                );
            }
        }
    }
}

fn too_slow(cpu: Duration, gpu: Duration) -> bool {
    // Ignore sub-millisecond noise and small differences in a cold sample.
    gpu > cpu.saturating_add((cpu / 2).max(Duration::from_micros(500)))
}

fn estimated_multicore_cpu_time(serial_cpu: Duration) -> Duration {
    // Trial compares against single-threaded `quantized_gemm(..., None, None)`,
    // whereas real prefill runs across the device's P/big cluster. Scale conservatively
    // (capped at 4x) so Vulkan only activates when it beats multi-core CPU prefill.
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 4) as u32;
    serial_cpu / cores
}

impl PrefillOffload {
    pub fn requested(enabled: bool, plan: &ClusterExecutionPlan) -> Option<Self> {
        if !enabled {
            return None;
        }
        if !plan.recommend_gpu_prefill {
            eprintln!("Vulkan prefill skipped by device or thermal policy. Using CPU.");
            return None;
        }
        Some(Self {
            gpu: None,
            disabled: false,
            checked_q8: false,
            checked_k: false,
            min_m: 8,
        })
    }

    /// Opt-in diagnostic / benchmark constructor for evaluating hardware (e.g. Adreno 619)
    /// while still enforcing the real-time CPU-vs-Vulkan timing guard unless `POCKETNPU_VK_FORCE=1`.
    pub fn requested_override(enabled: bool) -> Option<Self> {
        if !enabled {
            return None;
        }
        Some(Self {
            gpu: None,
            disabled: false,
            checked_q8: false,
            checked_k: false,
            min_m: 8,
        })
    }

    pub fn dispatches(&self) -> usize {
        self.gpu.as_ref().map_or(0, |g| g.dispatches)
    }

    pub fn cache_stats(&self) -> Option<(usize, usize, usize, usize, usize)> {
        self.gpu.as_ref().map(|g| g.cache_stats())
    }

    /// Run a live Vulkan DP4A parity self-test and promote `BackendKind::VulkanCompute` inside
    /// `registry` only when every kernel passes against CPU reference.
    pub fn verify_and_promote(
        registry: &mut BackendRegistry,
        activate_by_default: bool,
    ) -> Result<bool, String> {
        let mut ctx = crate::VulkanContext::new()?;
        if ctx.dp4a_supported {
            let checks = ctx.verify_dp4a_self_test()?;
            let all_pass = !checks.is_empty() && checks.iter().all(|c| c.passed);
            let summary = checks
                .iter()
                .map(|c| format!("{}(cos={:.5})", c.kernel, c.cosine_similarity))
                .collect::<Vec<_>>()
                .join(", ");
            return Ok(registry.promote_verified_vulkan(
                &ctx.device_name,
                all_pass,
                true,
                &summary,
                activate_by_default,
            ));
        }
        let rep = crate::run_vulkan_benchmarks_and_calibrate();
        let all_pass = !rep.parity_checks.is_empty() && rep.parity_checks.iter().all(|c| c.passed);
        Ok(registry.promote_verified_vulkan(
            &ctx.device_name,
            all_pass,
            false,
            "f32/q8_0/rmsnorm parity passed",
            activate_by_default,
        ))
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
        let min_m = self.min_m.max(8);
        if self.disabled
            || m < min_m
            || rows == 0
            || cols == 0
            || !matches!(
                quant,
                QuantType::F32
                    | QuantType::Q8_0
                    | QuantType::Q4_0
                    | QuantType::Q4_K
                    | QuantType::Q5_K
                    | QuantType::Q6_K
            )
        {
            return None;
        }
        if self.gpu.is_none() {
            match VulkanPrefillBackend::new(min_m) {
                Ok(gpu) => self.gpu = Some(Box::new(gpu)),
                Err(err) => {
                    self.disabled = true;
                    eprintln!("Vulkan prefill unavailable ({err}). Using CPU.");
                    return None;
                }
            }
        }
        let gpu = self.gpu.as_mut()?;
        let is_dp4a_k = matches!(
            quant,
            QuantType::Q4_0 | QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K
        );
        if is_dp4a_k && !gpu.ctx.dp4a_supported {
            return None;
        }
        let force_vk = std::env::var_os("POCKETNPU_VK_FORCE").is_some_and(|v| v == "1");
        let needs_check = !force_vk
            && ((quant == QuantType::Q8_0 && !self.checked_q8) || (is_dp4a_k && !self.checked_k));
        if !needs_check {
            return gpu.try_gemm(quant, weights, rows, cols, input, m, out);
        }

        // Time a real projection once per session/family (including the upload cost on cold hit).
        let start = Instant::now();
        quantized_gemm(quant, weights, rows, cols, input, m, out, None, None).ok()?;
        let serial_cpu = start.elapsed();
        let est_cpu = estimated_multicore_cpu_time(serial_cpu);
        let start = Instant::now();
        let result = gpu.try_gemm(quant, weights, rows, cols, input, m, out);
        let elapsed = start.elapsed();
        if is_dp4a_k {
            self.checked_k = true;
        } else {
            self.checked_q8 = true;
        }
        if result.is_none() || too_slow(est_cpu, elapsed) {
            self.disabled = true;
            self.gpu = None;
            eprintln!(
                "{quant:?} prefill selected CPU after Vulkan trial (CPU_1T {serial_cpu:?}, est_pool {est_cpu:?}, Vulkan {elapsed:?}, completed={}).",
                result.is_some()
            );
            return None;
        }
        eprintln!(
            "{quant:?} prefill selected Vulkan (CPU_1T {serial_cpu:?}, est_pool {est_cpu:?}, Vulkan {elapsed:?})."
        );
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
