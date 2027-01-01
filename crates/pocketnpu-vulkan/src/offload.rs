//! Shared admission control and runtime timing guard for optional Vulkan prefill offload
//! (reused identically by `pocketnpu-cli` and Android `pocketnpu-jni`).

use std::time::{Duration, Instant};

use pocketnpu_core::backend::BackendRegistry;
use pocketnpu_core::kernels::quantized_gemm;
use pocketnpu_core::quant::QuantType;
use pocketnpu_core::scheduler::ClusterExecutionPlan;
use pocketnpu_core::transformer::{GemmProjection, PrefillGemmBackend};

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
                let (policy, stream_misses, stream_allocs, groups) = gpu.offload_stats();
                eprintln!(
                    "Vulkan summary ({}, {}, policy={}): dispatches={} groups={} cache={:.1}/{:.1} MiB hits={} misses={} stream={} (allocs={}) evictions={} upload={:.1}ms a_up={:.1}ms gpu={:.1}ms c_dn={:.1}ms",
                    gpu.ctx.device_name,
                    gpu.ctx.device_type,
                    policy.as_str(),
                    gpu.dispatches,
                    groups,
                    used as f64 / (1024.0 * 1024.0),
                    cap as f64 / (1024.0 * 1024.0),
                    hits,
                    misses,
                    stream_misses,
                    stream_allocs,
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
    // Require genuine steady-state gain over multi-core CPU (tiny 200 us noise cushion only).
    gpu > cpu.saturating_add(Duration::from_micros(200))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OffloadMode {
    Auto,
    Warm,
    Force,
}

fn offload_mode() -> OffloadMode {
    if std::env::var_os("POCKETNPU_VK_FORCE").is_some_and(|v| v == "1") {
        return OffloadMode::Force;
    }
    match std::env::var("POCKETNPU_VK_OFFLOAD")
        .ok()
        .as_deref()
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("force") => OffloadMode::Force,
        Some("warm") => OffloadMode::Warm,
        _ => OffloadMode::Auto,
    }
}

fn configured_min_m() -> usize {
    std::env::var("POCKETNPU_VK_MIN_M")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|m| m.max(2))
        .unwrap_or(8)
}

fn estimated_multicore_cpu_time(serial_cpu: Duration) -> Duration {
    // Trial compares against single-threaded `quantized_gemm(..., None, None)`,
    // whereas real prefill runs across the device's P/big cluster (up to 6x).
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 6) as u32;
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
            min_m: configured_min_m(),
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
            min_m: configured_min_m(),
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
        let min_m = if self.min_m == 0 {
            8
        } else {
            self.min_m.max(2)
        };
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
        let mode = offload_mode();
        let needs_check = mode != OffloadMode::Force
            && ((quant == QuantType::Q8_0 && !self.checked_q8) || (is_dp4a_k && !self.checked_k));
        if !needs_check {
            return gpu.try_gemm(quant, weights, rows, cols, input, m, out);
        }

        // Measure CPU reference vs cold upload + steady-state warm Vulkan dispatch once per family.
        let start = Instant::now();
        quantized_gemm(quant, weights, rows, cols, input, m, out, None, None).ok()?;
        let serial_cpu = start.elapsed();
        let est_cpu = estimated_multicore_cpu_time(serial_cpu);

        let cold_start = Instant::now();
        let cold_res = gpu.try_gemm(quant, weights, rows, cols, input, m, out);
        let cold_elapsed = cold_start.elapsed();
        let warm_elapsed = if cold_res.is_some() {
            let ws = Instant::now();
            let wr = gpu.try_gemm(quant, weights, rows, cols, input, m, out);
            if wr.is_some() {
                Some(ws.elapsed())
            } else {
                None
            }
        } else {
            None
        };
        if is_dp4a_k {
            self.checked_k = true;
        } else {
            self.checked_q8 = true;
        }
        let Some(warm_ms) = warm_elapsed else {
            self.disabled = true;
            self.gpu = None;
            eprintln!(
                "{quant:?} prefill selected CPU after failed Vulkan trial (CPU_1T {serial_cpu:?}, cold {cold_elapsed:?})."
            );
            return None;
        };
        let cold_too_slow = mode == OffloadMode::Auto && cold_elapsed > est_cpu.saturating_mul(4);
        if too_slow(est_cpu, warm_ms) || cold_too_slow {
            self.disabled = true;
            self.gpu = None;
            eprintln!(
                "{quant:?} prefill selected CPU after Vulkan trial (CPU_1T {serial_cpu:?}, est_pool {est_cpu:?}, cold {cold_elapsed:?}, warm {warm_ms:?})."
            );
            return None;
        }
        eprintln!(
            "{quant:?} prefill selected Vulkan (CPU_1T {serial_cpu:?}, est_pool {est_cpu:?}, cold {cold_elapsed:?}, warm {warm_ms:?})."
        );
        cold_res
    }

    fn try_gemm_group(
        &mut self,
        projections: &[GemmProjection<'_>],
        input: &[f32],
        m: usize,
        outs: &mut [&mut [f32]],
    ) -> Option<()> {
        let min_m = if self.min_m == 0 {
            8
        } else {
            self.min_m.max(2)
        };
        if self.disabled
            || m < min_m
            || projections.is_empty()
            || projections.len() != outs.len()
            || !projections.iter().all(|p| {
                p.rows > 0
                    && p.cols > 0
                    && matches!(
                        p.quant,
                        QuantType::F32
                            | QuantType::Q8_0
                            | QuantType::Q4_0
                            | QuantType::Q4_K
                            | QuantType::Q5_K
                            | QuantType::Q6_K
                    )
            })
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
        let dp4a_ok = self.gpu.as_ref()?.ctx.dp4a_supported;
        let has_dp4a_k = projections.iter().any(|p| {
            matches!(
                p.quant,
                QuantType::Q4_0 | QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K
            )
        });
        if has_dp4a_k && !dp4a_ok {
            return None;
        }
        let needs_check = offload_mode() != OffloadMode::Force
            && ((projections.iter().any(|p| p.quant == QuantType::Q8_0) && !self.checked_q8)
                || (has_dp4a_k && !self.checked_k));
        if needs_check {
            // Trial first projection once so both cold upload and warm dispatch are verified.
            let p0 = projections[0];
            self.try_gemm(
                p0.quant,
                p0.weights_raw,
                p0.rows,
                p0.cols,
                input,
                m,
                outs[0],
            )?;
            if projections.len() == 1 {
                return Some(());
            }
            return self
                .gpu
                .as_mut()?
                .try_gemm_group(&projections[1..], input, m, &mut outs[1..]);
        }
        self.gpu
            .as_mut()?
            .try_gemm_group(projections, input, m, outs)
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
    fn slow_gpu_guard_requires_net_win_with_small_noise_floor() {
        let us = Duration::from_micros;
        assert!(!too_slow(us(100), us(200)));
        assert!(!too_slow(us(1000), us(1150)));
        assert!(!too_slow(us(10000), us(900)));
        assert!(too_slow(us(1060), us(1400)));
        assert!(too_slow(us(1200), us(6000)));
    }
}
