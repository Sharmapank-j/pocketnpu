//! Heterogeneous big.LITTLE CPU scheduling, thermal throttling, benchmark calibration, and runtime layout policy.

use std::time::{Duration, Instant};

use pocketnpu_hw::cpu::ClusterRole;
use pocketnpu_hw::memory::MemoryProfile;
use pocketnpu_hw::thermal::{probe_thermal, AndroidThermalStatus, ThermalProfile};
use pocketnpu_hw::HardwareProfile;
use serde::Serialize;

use crate::bench::BenchmarkReport;
use crate::hybrid_moe::OutOfCoreMemoryMode;
use crate::memory::KvCacheDtype;
use crate::mtp::MtpPolicy;
use crate::storage_provider::StorageCapabilities;

/// Discrete thermal throttling severity derived from NDK thermal status, headroom, and sysfs sensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub enum ThermalRegime {
    Normal,
    Cooldown,
    BigCoreEvicted,
    Critical,
}

impl ThermalRegime {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Cooldown => "cooldown",
            Self::BigCoreEvicted => "big_core_evicted",
            Self::Critical => "critical",
        }
    }

    /// Map a dual-tier `ThermalProfile` snapshot to an execution throttling regime.
    pub fn from_profile(thermal: &ThermalProfile) -> Self {
        let mut regime = match thermal.ndk_thermal_status.as_ref() {
            Some(
                AndroidThermalStatus::Critical
                | AndroidThermalStatus::Emergency
                | AndroidThermalStatus::Shutdown,
            ) => Self::Critical,
            Some(AndroidThermalStatus::Severe) => Self::BigCoreEvicted,
            Some(AndroidThermalStatus::Moderate) => Self::Cooldown,
            _ => Self::Normal,
        };

        if let Some(headroom) = thermal.ndk_headroom_10s {
            let hr_regime = if headroom >= 1.1 {
                Self::Critical
            } else if headroom >= 0.95 {
                Self::BigCoreEvicted
            } else if headroom >= 0.85 {
                Self::Cooldown
            } else {
                Self::Normal
            };
            regime = regime.max(hr_regime);
        }

        if let Some(temp_c) = max_plausible_temp_c(thermal) {
            let sysfs_regime = if temp_c >= 90.0 {
                Self::Critical
            } else if temp_c >= 80.0 {
                Self::BigCoreEvicted
            } else if temp_c >= 70.0 {
                Self::Cooldown
            } else {
                Self::Normal
            };
            regime = regime.max(sysfs_regime);
        }

        regime
    }
}

fn max_plausible_temp_c(thermal: &ThermalProfile) -> Option<f32> {
    thermal
        .zones
        .iter()
        .filter(|z| (0..=130_000).contains(&z.temp_millicelsius))
        .map(|z| z.temp_millicelsius as f32 / 1000.0)
        .reduce(f32::max)
}

/// Pacing and core-pinning directive returned by `ThermalThrottleController`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ThermalPacingDecision {
    pub regime: ThermalRegime,
    pub disable_gpu_prefill: bool,
    pub pause_ms: u64,
    pub use_evicted_decode_pool: bool,
}

impl ThermalPacingDecision {
    pub fn from_regime(regime: ThermalRegime) -> Self {
        match regime {
            ThermalRegime::Normal => Self {
                regime,
                disable_gpu_prefill: false,
                pause_ms: 0,
                use_evicted_decode_pool: false,
            },
            ThermalRegime::Cooldown => Self {
                regime,
                disable_gpu_prefill: true,
                pause_ms: 5,
                use_evicted_decode_pool: false,
            },
            ThermalRegime::BigCoreEvicted => Self {
                regime,
                disable_gpu_prefill: true,
                pause_ms: 15,
                use_evicted_decode_pool: true,
            },
            ThermalRegime::Critical => Self {
                regime,
                disable_gpu_prefill: true,
                pause_ms: 50,
                use_evicted_decode_pool: true,
            },
        }
    }
}

type ThermalSlot = std::sync::Mutex<Option<(Instant, ThermalProfile)>>;

// A policy ceiling is a load signal, not proof of thermal throttling.
// Compare only frequencies on the same core. Missing sysfs files are common.
#[cfg(target_os = "android")]
fn reduced_ceiling(core: usize) -> bool {
    let read = |field: &str| {
        std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{core}/cpufreq/{field}"))
            .ok()?
            .trim()
            .parse::<u32>()
            .ok()
    };
    matches!((read("scaling_max_freq"),read("cpuinfo_max_freq")),
        (Some(cap),Some(max)) if cap>0 && cap<max)
}

fn prefer_parking(p: &ThermalProfile, limited: bool) -> bool {
    limited
        || matches!(p.ndk_thermal_status, Some(AndroidThermalStatus::Light))
        || ThermalRegime::from_profile(p) != ThermalRegime::Normal
}

/// Per-request reader for Android devices where scanning thermal zones can take
/// hundreds of milliseconds. Dropping the sender wakes the idle worker immediately.
pub(crate) struct ThermalReader {
    samples: Option<std::sync::Arc<ThermalSlot>>,
    conserve: std::sync::Arc<std::sync::atomic::AtomicBool>,
    _stop: Option<std::sync::mpsc::Sender<()>>,
}

impl ThermalReader {
    pub(crate) fn start(ctrl: &ThermalThrottleController) -> Self {
        Self::for_core(ctrl, None)
    }

    pub(crate) fn for_core(ctrl: &ThermalThrottleController, core: Option<usize>) -> Self {
        if cfg!(target_os = "android") {
            if let Some(reader) = Self::spawn(ctrl.poll_interval, core, probe_thermal) {
                return reader;
            }
        }
        Self {
            samples: None,
            conserve: Default::default(),
            _stop: None,
        }
    }

    fn spawn(
        interval: Duration,
        _core: Option<usize>,
        probe: impl Fn() -> ThermalProfile + Send + 'static,
    ) -> Option<Self> {
        use std::sync::mpsc::{channel, RecvTimeoutError};
        let (stop, shutdown) = channel();
        let samples = std::sync::Arc::new(std::sync::Mutex::new(None));
        let pending = samples.clone();
        let conserve = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let hint = conserve.clone();
        std::thread::Builder::new()
            .name("pnpu-thermal".into())
            .spawn(move || {
                let mut wait = Duration::ZERO;
                let mut remaining = 0u8;
                while let Err(RecvTimeoutError::Timeout) = shutdown.recv_timeout(wait) {
                    let start = Instant::now();
                    let profile = probe();
                    #[cfg(target_os = "android")]
                    let limited = _core.is_some_and(reduced_ceiling);
                    #[cfg(not(target_os = "android"))]
                    let limited = false;
                    // Require two clear samples before resuming the longer spin.
                    remaining = if prefer_parking(&profile, limited) {
                        2
                    } else {
                        remaining.saturating_sub(1)
                    };
                    hint.store(remaining != 0, std::sync::atomic::Ordering::Relaxed);
                    Self::record(&pending, profile);
                    wait = interval.saturating_sub(start.elapsed());
                }
            })
            .ok()?;
        Some(Self {
            samples: Some(samples),
            conserve,
            _stop: Some(stop),
        })
    }

    pub(crate) fn conserve_idle_cycles(&self) -> bool {
        self.conserve.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn record(samples: &ThermalSlot, profile: ThermalProfile) {
        // Never block sampling on long prefill. Retain the hottest unread decision.
        let mut slot = samples.lock().unwrap_or_else(|err| err.into_inner());
        if let Some((time, previous)) = slot.as_mut() {
            *time = Instant::now();
            if ThermalRegime::from_profile(previous) > ThermalRegime::from_profile(&profile) {
                return;
            }
        }
        *slot = Some((Instant::now(), profile));
    }

    pub(crate) fn poll(&mut self, ctrl: &mut ThermalThrottleController) -> ThermalPacingDecision {
        let Some(samples) = &self.samples else {
            return ctrl.poll_if_due().clone();
        };
        let stale = ctrl.poll_interval.saturating_mul(2);
        let sample = samples.lock().unwrap_or_else(|err| err.into_inner()).take();
        if let Some((at, profile)) = sample {
            ctrl.last_poll = at;
            ctrl.evaluate_profile(&profile);
        }
        if ctrl.last_poll.elapsed() >= stale {
            // A stalled or failed worker must never silently disable thermal pacing.
            self.samples = None;
            self._stop = None;
            return ctrl.poll_if_due().clone();
        }
        ctrl.last_decision().clone()
    }
}

/// Dynamic runtime thermal monitor that rate-limits sensor probes and escalates decode pacing.
#[derive(Debug, Clone)]
pub struct ThermalThrottleController {
    poll_interval: Duration,
    last_poll: Instant,
    last_decision: ThermalPacingDecision,
    peak_temp_c: Option<f32>,
    throttle_events: usize,
}

impl ThermalThrottleController {
    /// Initialize from an already-captured `ThermalProfile` snapshot.
    pub fn new(initial: &ThermalProfile, poll_interval: Duration) -> Self {
        let decision = ThermalPacingDecision::from_regime(ThermalRegime::from_profile(initial));
        let throttle_events = usize::from(decision.regime != ThermalRegime::Normal);
        Self {
            poll_interval,
            last_poll: Instant::now(),
            last_decision: decision,
            peak_temp_c: max_plausible_temp_c(initial),
            throttle_events,
        }
    }

    /// Poll host thermal sensors if `poll_interval` has elapsed; otherwise return the cached decision.
    pub fn poll_if_due(&mut self) -> &ThermalPacingDecision {
        if self.last_poll.elapsed() >= self.poll_interval {
            self.last_poll = Instant::now();
            let profile = probe_thermal();
            return self.evaluate_profile(&profile);
        }
        &self.last_decision
    }

    /// Evaluate an explicit `ThermalProfile` snapshot and update hysteresis/telemetry counters.
    pub fn evaluate_profile(&mut self, thermal: &ThermalProfile) -> &ThermalPacingDecision {
        if let Some(temp_c) = max_plausible_temp_c(thermal) {
            self.peak_temp_c = Some(self.peak_temp_c.map_or(temp_c, |prev| prev.max(temp_c)));
        }
        let decision = ThermalPacingDecision::from_regime(ThermalRegime::from_profile(thermal));
        if decision.regime != ThermalRegime::Normal {
            self.throttle_events += 1;
        }
        self.last_decision = decision;
        &self.last_decision
    }

    pub fn last_decision(&self) -> &ThermalPacingDecision {
        &self.last_decision
    }

    pub fn throttle_events(&self) -> usize {
        self.throttle_events
    }

    pub fn peak_temp_c(&self) -> Option<f32> {
        self.peak_temp_c
    }
}

/// Select non-Big cluster core IDs for thermally throttled decode, falling back to primary cores.
pub fn non_big_decode_cores(hw: &HardwareProfile) -> Vec<usize> {
    let mut cores = Vec::new();
    for cluster in hw
        .cpu
        .clusters
        .iter()
        .filter(|c| c.role != ClusterRole::Big)
    {
        cores.extend_from_slice(&cluster.core_ids);
    }
    if cores.is_empty() {
        if let Some(primary) = hw.cpu.clusters.first() {
            cores.extend_from_slice(&primary.core_ids);
        }
    }
    cores
}

/// Per-core work share per-mille (`0..=1000`) for asymmetric prefill barriers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CoreWorkShare {
    pub core_id: usize,
    pub role: ClusterRole,
    pub weight_permille: u32,
}

/// Recommended weight storage layout on disk/memory for the host CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum WeightLayoutMode {
    /// Zero-copy `mmap` directly over raw GGUF weight blocks.
    RawGgufMmap,
    /// Zero-copy `mmap` fallback with optional `.pnpu-pack` SIMD-aligned sidecar cache.
    MmapWithRepackSidecar,
}

/// Execution plan generated from `HardwareProfile` and optional live `BenchmarkReport` calibration.
#[derive(Debug, Clone, Serialize)]
pub struct ClusterExecutionPlan {
    /// Performance-pinned cores for memory-bound `M=1` autoregressive decode.
    pub decode_cores: Vec<usize>,
    /// Explicit thread count ceiling matching active `decode_cores.len()`.
    pub max_decode_threads: usize,
    /// Asymmetric work shares across clusters for compute-bound `M>1` prefill (sum == 1000).
    pub prefill_shares: Vec<CoreWorkShare>,
    pub weight_layout: WeightLayoutMode,
    pub use_dotprod_kernels: bool,
    pub recommend_gpu_prefill: bool,
    pub calibration_applied: bool,
    pub calibration_summary: Option<String>,
    /// Present when NDK thermal status is `Severe` or higher and big cores should yield.
    pub thermal_throttle_recommendation: Option<String>,
}

impl ClusterExecutionPlan {
    /// Derive a hardware-aware, thermal-safe CPU execution plan using static topology metrics.
    pub fn from_hardware(hw: &HardwareProfile) -> Self {
        Self::from_hardware_calibrated(hw, None)
    }

    /// Derive a calibrated CPU execution plan replacing theoretical `cpu_capacity` with
    /// measured GEMV/GEMM performance from Phase 2 microbenchmarks when available.
    pub fn from_hardware_calibrated(hw: &HardwareProfile, bench: Option<&BenchmarkReport>) -> Self {
        let thermal_regime = ThermalRegime::from_profile(&hw.thermal);
        let thermally_throttled = matches!(
            thermal_regime,
            ThermalRegime::BigCoreEvicted | ThermalRegime::Critical
        );

        let mut decode_cores = Vec::new();
        let mut thermal_throttle_recommendation = None;

        if thermally_throttled {
            decode_cores = non_big_decode_cores(hw);
            let status_label = hw
                .thermal
                .ndk_thermal_status
                .as_ref()
                .map(|s| s.as_str())
                .unwrap_or_else(|| thermal_regime.as_str());
            thermal_throttle_recommendation = Some(format!(
                "Thermal regime = {} ({status_label}); big cores excluded from decode plan. \
                 Reduce context length or enable Q8_0 KV quantization.",
                thermal_regime.as_str()
            ));
        } else {
            match bench.map(|b| b.calibration.recommended_decode_cluster.as_str()) {
                Some("1x_big") => {
                    if let Some(primary) = hw.cpu.clusters.first() {
                        if let Some(&first_core) = primary.core_ids.first() {
                            decode_cores.push(first_core);
                        }
                    }
                }
                Some("mixed_weighted") => {
                    for cluster in &hw.cpu.clusters {
                        decode_cores.extend_from_slice(&cluster.core_ids);
                    }
                }
                _ => {
                    if let Some(primary) = hw.cpu.clusters.first() {
                        if primary.role == ClusterRole::Uniform {
                            for cluster in hw
                                .cpu
                                .clusters
                                .iter()
                                .filter(|c| c.role == ClusterRole::Uniform)
                            {
                                decode_cores.extend_from_slice(&cluster.core_ids);
                            }
                        } else {
                            decode_cores.extend_from_slice(&primary.core_ids);
                        }
                    }
                }
            }
        }

        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        let performance_threads =
            if bench.is_none() && !thermally_throttled && hw.cpu.clusters.len() == 1 {
                crate::pool::performance_cores(&decode_cores).map(|(cores, threads)| {
                    decode_cores = cores;
                    threads
                })
            } else {
                None
            };
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let performance_threads = if bench.is_none()
            && !thermally_throttled
            && hw
                .cpu
                .clusters
                .iter()
                .all(|c| c.role == ClusterRole::Uniform)
        {
            crate::pool::linux_allowed_x86_threads(&decode_cores).map(|(cores, threads)| {
                decode_cores = cores;
                threads
            })
        } else {
            None
        };
        let max_decode_threads = decode_cores.len().max(1);

        let measured_ratio = bench.and_then(|b| b.calibration.recommended_big_little_ratio);
        let heterogeneous = hw.cpu.clusters.len() > 1;
        let mut prefill_raw: Vec<(usize, ClusterRole, u64)> = Vec::new();
        for cluster in &hw.cpu.clusters {
            let score = match (measured_ratio, cluster.role) {
                (Some(ratio), ClusterRole::Big) => (ratio * 1000.0).round().max(100.0) as u64,
                (Some(_), _) => 1000u64,
                (None, role) => {
                    let base = cluster
                        .capacity_per_core
                        .map(|c| c as u64)
                        .or_else(|| cluster.max_freq_khz.map(|f| f / 1000))
                        .unwrap_or(100);
                    // Scalar cpu_capacity (~2.3x) greatly understates DotProd SIMD + LPDDR4X throughput of big cores vs A55.
                    if heterogeneous && role == ClusterRole::Big {
                        base.saturating_mul(4)
                    } else {
                        base
                    }
                }
            };
            for &core_id in &cluster.core_ids {
                prefill_raw.push((core_id, cluster.role, score));
            }
        }

        // Exclude efficiency cores from the uncalibrated hybrid desktop pool.
        // Keep both SMT siblings for prompt tiles, one worker per core for decode.
        #[cfg(all(
            any(target_os = "linux", target_os = "windows"),
            target_arch = "x86_64"
        ))]
        if let Some(threads) = performance_threads {
            prefill_raw.retain(|(id, _, _)| threads.contains(id));
        }
        if thermally_throttled {
            prefill_raw.retain(|(id, _, _)| decode_cores.contains(id));
        }
        let prefill_shares = normalize_prefill_shares(prefill_raw);

        let weight_layout = if hw.cpu.isa.dotprod {
            WeightLayoutMode::MmapWithRepackSidecar
        } else {
            WeightLayoutMode::RawGgufMmap
        };

        let (calibration_applied, calibration_summary) = match bench {
            Some(b) => {
                let cal = &b.calibration;
                let summary = format!(
                    "Calibrated: memcpy={:.2} GiB/s | dotprod_speedup={} | big/little_ratio={} | decode={}",
                    cal.best_memcpy_gib_s.unwrap_or(0.0),
                    cal.dotprod_vs_scalar_speedup
                        .map(|s| format!("{s:.2}x"))
                        .unwrap_or_else(|| "n/a".into()),
                    cal.recommended_big_little_ratio
                        .map(|r| format!("{r:.2}x"))
                        .unwrap_or_else(|| "n/a".into()),
                    cal.recommended_decode_cluster
                );
                (true, Some(summary))
            }
            None => (false, None),
        };

        let is_adreno_619_or_sm6375 =
            hw.system
                .soc_model
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case("SM6375"))
                || hw.accel.vulkan_device.as_ref().is_some_and(|d| {
                    d.device_name.contains("Adreno") && d.device_name.contains("619")
                });
        let recommend_gpu_prefill = hw.accel.vulkan_available
            && hw
                .accel
                .vulkan_device
                .as_ref()
                .is_some_and(|v| v.prefill_eligible)
            && !is_adreno_619_or_sm6375
            && thermal_regime == ThermalRegime::Normal;

        Self {
            decode_cores,
            max_decode_threads,
            prefill_shares,
            weight_layout,
            use_dotprod_kernels: hw.cpu.isa.dotprod,
            recommend_gpu_prefill,
            calibration_applied,
            calibration_summary,
            thermal_throttle_recommendation,
        }
    }

    /// Apply the selected profile to the actual pools, including dense sessions.
    pub fn limit_threads(&mut self, decode: usize, prefill: usize) {
        self.decode_cores.truncate(decode.max(1));
        self.max_decode_threads = self.decode_cores.len().max(1);
        if self.prefill_shares.len() > prefill.max(1) {
            let raw = self
                .prefill_shares
                .iter()
                .take(prefill.max(1))
                .map(|s| (s.core_id, s.role, u64::from(s.weight_permille.max(1))))
                .collect();
            self.prefill_shares = normalize_prefill_shares(raw);
        }
    }
}

/// Normalize raw per-core performance scores to exact integer weights summing to 1000
/// via largest-remainder allocation.
fn normalize_prefill_shares(prefill_raw: Vec<(usize, ClusterRole, u64)>) -> Vec<CoreWorkShare> {
    if prefill_raw.is_empty() {
        return Vec::new();
    }
    let total_score: u64 = prefill_raw.iter().map(|(_, _, s)| *s).sum::<u64>().max(1);
    let mut shares: Vec<CoreWorkShare> = Vec::with_capacity(prefill_raw.len());
    let mut remainders: Vec<(usize, u64)> = Vec::with_capacity(prefill_raw.len());
    let mut sum: u32 = 0;

    for (idx, (core_id, role, score)) in prefill_raw.into_iter().enumerate() {
        let num = score * 1000;
        let base = (num / total_score) as u32;
        let rem = num % total_score;
        sum += base;
        shares.push(CoreWorkShare {
            core_id,
            role,
            weight_permille: base,
        });
        remainders.push((idx, rem));
    }

    let deficit = 1000u32.saturating_sub(sum);
    if deficit > 0 {
        remainders.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &(idx, _) in remainders.iter().take(deficit as usize) {
            shares[idx].weight_permille += 1;
        }
    }

    shares
}

/// High-level runtime operating profiles coordinating compute, RAM budget, storage caching,
/// thermals, offline/cloud policy, Distributed execution, Cost optimisation, and MTP activation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum OperatingProfile {
    Automatic,
    MaxPerformance,
    Balanced,
    BatterySaver,
    LowRam,
    UltraLowRam,
    StorageStreaming,
    OfflineOnly,
    CloudAssisted,
    DistributedExecution,
    CostOptimised,
}

impl OperatingProfile {
    /// Apply offline policy before discovery can probe a remote model or sidecar.
    pub fn requires_offline(self) -> bool {
        matches!(
            self,
            Self::OfflineOnly | Self::BatterySaver | Self::CostOptimised
        )
    }

    pub fn parse(raw: &str) -> Option<Self> {
        let norm = raw.trim().to_ascii_lowercase().replace('_', "-");
        match norm.as_str() {
            "automatic" | "auto" => Some(Self::Automatic),
            "max-performance" | "max" | "performance" => Some(Self::MaxPerformance),
            "balanced" | "default" => Some(Self::Balanced),
            "battery-saver" | "battery" | "powersave" | "energy-efficient" => {
                Some(Self::BatterySaver)
            }
            "low-ram" | "lowram" | "minimum-memory" => Some(Self::LowRam),
            "ultra-low-ram" | "ultralowram" | "ultra" | "ultra-low-memory" => {
                Some(Self::UltraLowRam)
            }
            "storage-streaming" | "streaming" => Some(Self::StorageStreaming),
            "offline-only" | "offline" => Some(Self::OfflineOnly),
            "cloud-assisted" | "cloud" => Some(Self::CloudAssisted),
            "distributed" | "distributed-execution" => Some(Self::DistributedExecution),
            "cost-optimised" | "cost-optimized" | "cost" => Some(Self::CostOptimised),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Automatic => "automatic",
            Self::MaxPerformance => "max-performance",
            Self::Balanced => "balanced",
            Self::BatterySaver => "battery-saver",
            Self::LowRam => "low-ram",
            Self::UltraLowRam => "ultra-low-ram",
            Self::StorageStreaming => "storage-streaming",
            Self::OfflineOnly => "offline-only",
            Self::CloudAssisted => "cloud-assisted",
            Self::DistributedExecution => "distributed",
            Self::CostOptimised => "cost-optimised",
        }
    }
}

/// Inputs required by [`AdaptiveResourceScheduler::plan`] to adapt all engine subsystems.
#[derive(Debug, Clone)]
pub struct AdaptiveScheduleInput<'a> {
    pub hardware: &'a HardwareProfile,
    pub memory: &'a MemoryProfile,
    pub storage: &'a StorageCapabilities,
    pub benchmark: Option<&'a BenchmarkReport>,
    pub profile: OperatingProfile,
    pub trunk_non_expert_bytes: usize,
    pub total_model_bytes: u64,
    pub requested_context_len: Option<usize>,
    pub requested_mtp_policy: MtpPolicy,
}

/// Coordinated execution policy emitted by [`AdaptiveResourceScheduler`].
#[derive(Debug, Clone, Serialize)]
pub struct AdaptiveScheduleDecision {
    pub profile: OperatingProfile,
    pub memory_mode: OutOfCoreMemoryMode,
    pub expert_cache_budget_bytes: usize,
    pub staging_arena_bytes: usize,
    pub max_context_len: usize,
    pub kv_dtype: KvCacheDtype,
    pub prefill_threads: usize,
    pub decode_threads: usize,
    pub io_threads: usize,
    pub chunk_size: usize,
    pub enable_prefetch: bool,
    pub allow_gpu: bool,
    pub allow_npu: bool,
    pub allow_remote_streaming: bool,
    pub offline_only: bool,
    pub mtp_recommended: bool,
    pub mtp_reason: String,
    pub lmkd_trim_recommended: bool,
    pub thermal_regime: ThermalRegime,
    pub notes: Vec<String>,
}

/// Central resource coordinator bridging live Android/host telemetry, thermal throttling, storage
/// tier capabilities, and the 8 [`OperatingProfile`] targets.
pub struct AdaptiveResourceScheduler;

impl AdaptiveResourceScheduler {
    pub fn plan(input: &AdaptiveScheduleInput<'_>) -> AdaptiveScheduleDecision {
        let cluster =
            ClusterExecutionPlan::from_hardware_calibrated(input.hardware, input.benchmark);
        let thermal = ThermalPacingDecision::from_regime(ThermalRegime::from_profile(
            &input.hardware.thermal,
        ));
        let avail_bytes = input.memory.available_kib.saturating_mul(1024);
        let total_bytes = input.memory.total_kib.saturating_mul(1024);
        let safe_budget = input
            .memory
            .safe_model_budget_kib
            .saturating_mul(1024)
            .min(avail_bytes);
        let avail_mb = (avail_bytes / (1024 * 1024)) as usize;
        let total_mb = (total_bytes / (1024 * 1024)) as usize;
        let mib = 1024usize * 1024;
        let mut notes = Vec::new();

        // Hard rule: never claim or enable unverified/blocked GPU compute or QNN NPU paths.
        let allow_gpu = cluster.recommend_gpu_prefill;
        let allow_npu = false;
        if !allow_gpu {
            notes.push("CPU prefill selected by device capability and thermal checks".into());
        }

        let trunk_fits_safe = input.trunk_non_expert_bytes > 0
            && (input.trunk_non_expert_bytes as u64) <= (safe_budget.saturating_mul(55) / 100)
            && input.total_model_bytes > 0;

        let (
            memory_mode,
            mut cache_bytes,
            mut ctx_cap,
            kv_dtype,
            mut prefill_threads,
            mut decode_threads,
            mut io_threads,
            chunk_size,
            mut enable_prefetch,
            offline_only,
            allow_remote_streaming,
            allow_mtp_profile,
        ) = match input.profile {
            OperatingProfile::MaxPerformance => {
                let c = (avail_mb / 3).clamp(384, 880) * mib;
                (
                    if trunk_fits_safe && total_mb >= 7000 {
                        OutOfCoreMemoryMode::HybridResidentTrunk
                    } else {
                        OutOfCoreMemoryMode::FullOutOfCore
                    },
                    c,
                    8192,
                    KvCacheDtype::F16,
                    cluster.prefill_shares.len().max(1),
                    cluster.max_decode_threads,
                    3,
                    512,
                    true,
                    false,
                    false,
                    true,
                )
            }
            OperatingProfile::Balanced => {
                let c = (avail_mb / 4).clamp(300, 640) * mib;
                (
                    if trunk_fits_safe && avail_mb >= 3800 {
                        OutOfCoreMemoryMode::HybridResidentTrunk
                    } else {
                        OutOfCoreMemoryMode::FullOutOfCore
                    },
                    c,
                    4096,
                    if avail_mb < 3500 {
                        KvCacheDtype::Q8_0
                    } else {
                        KvCacheDtype::F16
                    },
                    cluster.prefill_shares.len().max(1),
                    cluster.max_decode_threads,
                    2,
                    256,
                    input.storage.suitable_for_live_weights,
                    false,
                    false,
                    false,
                )
            }
            OperatingProfile::BatterySaver => {
                let c = (avail_mb / 5).clamp(192, 320) * mib;
                (
                    OutOfCoreMemoryMode::FullOutOfCore,
                    c,
                    2048,
                    KvCacheDtype::Q8_0,
                    cluster.max_decode_threads.max(2),
                    cluster.max_decode_threads.min(2),
                    1,
                    128,
                    false,
                    true,
                    false,
                    false,
                )
            }
            OperatingProfile::LowRam => {
                let c = (avail_mb / 6).clamp(128, 300) * mib;
                (
                    OutOfCoreMemoryMode::FullOutOfCore,
                    c,
                    2048,
                    KvCacheDtype::Q8_0,
                    cluster.prefill_shares.len().clamp(1, 6),
                    cluster.max_decode_threads.min(2),
                    1,
                    128,
                    input.storage.suitable_for_live_weights,
                    false,
                    false,
                    false,
                )
            }
            OperatingProfile::UltraLowRam => {
                let c = (avail_mb / 10).clamp(32, 128) * mib;
                (
                    OutOfCoreMemoryMode::FullOutOfCore,
                    c,
                    1024,
                    KvCacheDtype::Q8_0,
                    cluster.max_decode_threads.max(2),
                    cluster.max_decode_threads.min(2),
                    1,
                    64,
                    false,
                    false,
                    false,
                    false,
                )
            }
            OperatingProfile::StorageStreaming => {
                let c = (avail_mb / 3).clamp(320, 768) * mib;
                (
                    OutOfCoreMemoryMode::FullOutOfCore,
                    c,
                    4096,
                    KvCacheDtype::Q8_0,
                    cluster.prefill_shares.len().max(1),
                    cluster.max_decode_threads,
                    if input.storage.suitable_for_live_weights {
                        3
                    } else {
                        2
                    },
                    256,
                    true,
                    false,
                    input.storage.is_remote,
                    false,
                )
            }
            OperatingProfile::OfflineOnly => {
                let c = (avail_mb / 4).clamp(256, 512) * mib;
                (
                    if trunk_fits_safe && avail_mb >= 3800 {
                        OutOfCoreMemoryMode::HybridResidentTrunk
                    } else {
                        OutOfCoreMemoryMode::FullOutOfCore
                    },
                    c,
                    4096,
                    KvCacheDtype::Q8_0,
                    cluster.prefill_shares.len().max(1),
                    cluster.max_decode_threads,
                    2,
                    256,
                    input.storage.suitable_for_live_weights,
                    true,
                    false,
                    false,
                )
            }
            OperatingProfile::CloudAssisted => {
                let c = (avail_mb / 4).clamp(256, 640) * mib;
                (
                    OutOfCoreMemoryMode::FullOutOfCore,
                    c,
                    4096,
                    KvCacheDtype::Q8_0,
                    cluster.prefill_shares.len().max(1),
                    cluster.max_decode_threads,
                    3,
                    256,
                    true,
                    false,
                    true,
                    false,
                )
            }
            OperatingProfile::Automatic => {
                let c = (avail_mb / 4).clamp(192, 640) * mib;
                (
                    if trunk_fits_safe && avail_mb >= 4500 {
                        OutOfCoreMemoryMode::HybridResidentTrunk
                    } else {
                        OutOfCoreMemoryMode::FullOutOfCore
                    },
                    c,
                    if avail_mb < 2200 { 2048 } else { 4096 },
                    if avail_mb < 3500 {
                        KvCacheDtype::Q8_0
                    } else {
                        KvCacheDtype::F16
                    },
                    cluster.prefill_shares.len().max(1),
                    cluster.max_decode_threads,
                    if input.storage.suitable_for_live_weights {
                        2
                    } else {
                        1
                    },
                    if avail_mb < 2200 { 128 } else { 256 },
                    true,
                    false,
                    false,
                    false,
                )
            }
            OperatingProfile::DistributedExecution => {
                let c = (avail_mb / 3).clamp(256, 768) * mib;
                (
                    if trunk_fits_safe && total_mb >= 6500 {
                        OutOfCoreMemoryMode::HybridResidentTrunk
                    } else {
                        OutOfCoreMemoryMode::FullOutOfCore
                    },
                    c,
                    4096,
                    KvCacheDtype::Q8_0,
                    cluster.prefill_shares.len().max(1),
                    cluster.max_decode_threads,
                    2,
                    256,
                    true,
                    false,
                    true,
                    false,
                )
            }
            OperatingProfile::CostOptimised => {
                let c = (avail_mb / 4).clamp(128, 384) * mib;
                (
                    OutOfCoreMemoryMode::FullOutOfCore,
                    c,
                    2048,
                    KvCacheDtype::Q8_0,
                    cluster.prefill_shares.len().clamp(1, 4),
                    cluster.max_decode_threads,
                    1,
                    128,
                    true,
                    true,
                    false,
                    false,
                )
            }
        };

        // Leave space for staging, in-flight reads and KV even on small devices.
        let max_cache_safe = usize::try_from(safe_budget / 2).unwrap_or(usize::MAX);
        if cache_bytes > max_cache_safe {
            cache_bytes = max_cache_safe;
            notes.push(format!(
                "Clamped expert cache budget to {} MiB to fit live safe RAM budget",
                cache_bytes / mib
            ));
        }
        if !input.storage.suitable_for_live_weights {
            notes.push(format!(
                "Storage tier '{}' ({:.0} MB/s) is not optimal for live random-access streaming; prefetch tuned defensively",
                input.storage.kind.as_str(),
                input.storage.est_seq_mb_s
            ));
            io_threads = 1;
            enable_prefetch = false;
        }

        if let Some(req) = input.requested_context_len {
            ctx_cap = ctx_cap.min(req.max(128));
        }

        let lmkd_trim_recommended =
            avail_mb < 650 || (total_mb > 0 && (avail_mb * 100 / total_mb) < 12);
        if lmkd_trim_recommended {
            cache_bytes = cache_bytes.min(96 * mib);
            enable_prefetch = false;
            io_threads = 1;
            notes.push(format!(
                "Low available RAM ({avail_mb} MiB / {total_mb} MiB): lmkd trim active, expert cache bounded to {} MiB",
                cache_bytes / mib
            ));
        }
        if matches!(
            thermal.regime,
            ThermalRegime::BigCoreEvicted | ThermalRegime::Critical
        ) {
            decode_threads = decode_threads.min(cluster.max_decode_threads);
            prefill_threads = prefill_threads.min(decode_threads.max(2));
            enable_prefetch = false;
            notes.push(format!(
                "Thermal regime '{}' active: disabled background prefetch and derated threads",
                thermal.regime.as_str()
            ));
        }

        prefill_threads = prefill_threads.clamp(1, cluster.prefill_shares.len().max(1));
        decode_threads = decode_threads.clamp(1, cluster.decode_cores.len().max(1));
        let mtp_recommended = match input.requested_mtp_policy {
            MtpPolicy::ForceEnable => true,
            MtpPolicy::ForceDisable => false,
            MtpPolicy::Auto => {
                allow_mtp_profile
                    && memory_mode == OutOfCoreMemoryMode::HybridResidentTrunk
                    && total_mb > 8704
                    && !lmkd_trim_recommended
                    && !matches!(
                        thermal.regime,
                        ThermalRegime::BigCoreEvicted | ThermalRegime::Critical
                    )
            }
        };
        let mtp_reason = if mtp_recommended {
            "MTP permitted by profile and RAM/thermal headroom".into()
        } else {
            format!(
                "MTP disabled ({}, {} MiB RAM, {:?})",
                input.profile.as_str(),
                total_mb,
                memory_mode
            )
        };

        let staging_arena_bytes = match input.profile {
            OperatingProfile::UltraLowRam | OperatingProfile::LowRam => 8 * mib,
            _ => 16 * mib,
        };

        AdaptiveScheduleDecision {
            profile: input.profile,
            memory_mode,
            expert_cache_budget_bytes: cache_bytes,
            staging_arena_bytes,
            max_context_len: ctx_cap,
            kv_dtype,
            prefill_threads,
            decode_threads,
            io_threads,
            chunk_size,
            enable_prefetch,
            allow_gpu,
            allow_npu,
            allow_remote_streaming,
            offline_only,
            mtp_recommended,
            mtp_reason,
            lmkd_trim_recommended,
            thermal_regime: thermal.regime,
            notes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::{run_benchmarks, BenchConfig};
    use pocketnpu_hw::accel::AcceleratorProfile;
    use pocketnpu_hw::cpu::{ArmIsaFeatures, CpuCluster, CpuProfile};
    use pocketnpu_hw::memory::MemoryProfile;
    use pocketnpu_hw::thermal::ThermalProfile;
    use pocketnpu_hw::SystemIdentity;

    fn sample_sm6375_hw() -> HardwareProfile {
        HardwareProfile {
            system: SystemIdentity {
                os: "android".into(),
                arch: "aarch64".into(),
                kernel_release: None,
                device_model: Some("2201116PI".into()),
                soc_model: Some("SM6375".into()),
                board_platform: Some("holi".into()),
                android_release: Some("13".into()),
                android_sdk: Some("33".into()),
                selinux_mode: Some("Permissive".into()),
                euid: Some(2000),
            },
            cpu: CpuProfile {
                arch: "aarch64".into(),
                vendor: Some("ARM".into()),
                brand: Some("Qualcomm Snapdragon 695 (SM6375)".into()),
                logical_cores: 8,
                clusters: vec![
                    CpuCluster {
                        cluster_id: 1,
                        microarch: "ARM Cortex-A78".into(),
                        core_ids: vec![6, 7],
                        capacity_per_core: Some(1024),
                        max_freq_khz: Some(2_208_000),
                        role: ClusterRole::Big,
                    },
                    CpuCluster {
                        cluster_id: 0,
                        microarch: "ARM Cortex-A55".into(),
                        core_ids: vec![0, 1, 2, 3, 4, 5],
                        capacity_per_core: Some(439),
                        max_freq_khz: Some(1_804_800),
                        role: ClusterRole::Little,
                    },
                ],
                cores: Vec::new(),
                isa: ArmIsaFeatures {
                    neon: true,
                    fp16: true,
                    dotprod: true,
                    ..Default::default()
                },
                x86: pocketnpu_hw::cpu::X86IsaFeatures::default(),
                riscv: pocketnpu_hw::cpu::RiscvIsaFeatures::default(),
            },
            memory: MemoryProfile {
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
            },
            storage: Vec::new(),
            usb_otg_mounts: Vec::new(),
            thermal: ThermalProfile {
                sysfs_accessible: true,
                zones: Vec::new(),
                ndk_thermal_status: None,
                ndk_headroom_10s: None,
            },
            accel: AcceleratorProfile {
                device_nodes: Vec::new(),
                public_libraries: Vec::new(),
                vulkan_available: true,
                vulkan_instance_api_version: Some("1.3.0".into()),
                vulkan_device: None,
                opencl_available: true,
                opencl_device_name: None,
                opencl_version: None,
                opencl_fp16_support: false,
                cuda_available: false,
                rocm_available: false,
                metal_available: false,
                openvino_available: false,
                dsp_rpc_loadable: true,
                qnn_dsp_loadable: false,
                qnn_htp_loadable: false,
                hexagon_version_hint: Some(
                    "v66_or_earlier (FastRPC only, no QNN runtime bundled)".into(),
                ),
                libraries: Vec::new(),
            },
        }
    }

    #[test]
    fn pins_decode_to_kryo_gold_cores_and_splits_prefill_asymmetrically() {
        let hw = sample_sm6375_hw();
        let plan = ClusterExecutionPlan::from_hardware(&hw);
        assert_eq!(plan.decode_cores, vec![6, 7]);
        assert_eq!(plan.max_decode_threads, 2);
        assert!(plan.use_dotprod_kernels);
        assert!(!plan.calibration_applied);
        assert!(!plan.recommend_gpu_prefill);
        assert_eq!(plan.weight_layout, WeightLayoutMode::MmapWithRepackSidecar);
        assert!(plan.thermal_throttle_recommendation.is_none());
        let sum: u32 = plan.prefill_shares.iter().map(|s| s.weight_permille).sum();
        assert_eq!(sum, 1000);
        // Each A78 core should receive more than 2x the prefill work share of each A55 core.
        let big_share = plan.prefill_shares[0].weight_permille;
        let little_share = plan.prefill_shares[2].weight_permille;
        assert!(big_share > little_share * 2);
    }

    #[test]
    fn thermal_severe_excludes_big_cores() {
        let mut hw = sample_sm6375_hw();
        hw.thermal.ndk_thermal_status = Some(AndroidThermalStatus::Critical);
        let plan = ClusterExecutionPlan::from_hardware(&hw);
        assert_eq!(plan.decode_cores, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(plan.max_decode_threads, 6);
        assert_eq!(plan.prefill_shares.len(), 6);
        assert!(plan
            .prefill_shares
            .iter()
            .all(|s| plan.decode_cores.contains(&s.core_id)));
        let mut limited = plan.clone();
        limited.limit_threads(2, 3);
        assert_eq!(limited.decode_cores.len(), 2);
        assert_eq!(limited.max_decode_threads, 2);
        assert_eq!(limited.prefill_shares.len(), 3);
        assert_eq!(
            limited
                .prefill_shares
                .iter()
                .map(|s| s.weight_permille)
                .sum::<u32>(),
            1000
        );
        assert!(plan.thermal_throttle_recommendation.is_some());
    }

    #[test]
    fn calibrated_plan_uses_measured_benchmark_ratios() {
        let hw = sample_sm6375_hw();
        let cfg = BenchConfig {
            run_memcpy: true,
            run_gemv: true,
            run_dotprod: false,
            run_gemm: true,
            warmup_ms: 5,
            measure_ms: 10,
        };
        let report = run_benchmarks(&hw, &cfg);
        let plan = ClusterExecutionPlan::from_hardware_calibrated(&hw, Some(&report));
        assert!(plan.calibration_applied);
        assert!(plan.calibration_summary.is_some());
        assert_eq!(
            plan.prefill_shares
                .iter()
                .map(|s| s.weight_permille)
                .sum::<u32>(),
            1000
        );
    }

    #[test]
    fn reduced_clock_or_light_warning_only_changes_idle_policy() {
        let mut p = sample_sm6375_hw().thermal;
        assert!(!prefer_parking(&p, false));
        assert!(prefer_parking(&p, true));
        p.ndk_thermal_status = Some(AndroidThermalStatus::Light);
        assert!(prefer_parking(&p, false));
        assert_eq!(ThermalRegime::from_profile(&p), ThermalRegime::Normal);
        p.ndk_thermal_status = Some(AndroidThermalStatus::Severe);
        assert!(prefer_parking(&p, false));
        assert_eq!(
            ThermalRegime::from_profile(&p),
            ThermalRegime::BigCoreEvicted
        );
    }

    #[test]
    fn thermal_reader_applies_hottest_pending_sample_and_stops() {
        let mut profile = sample_sm6375_hw().thermal;
        let mut ctrl = ThermalThrottleController::new(&profile, Duration::from_secs(5));
        let samples = std::sync::Arc::new(ThermalSlot::new(None));
        let mut reader = ThermalReader {
            samples: Some(samples.clone()),
            conserve: Default::default(),
            _stop: None,
        };
        profile.ndk_thermal_status = Some(AndroidThermalStatus::Critical);
        ThermalReader::record(&samples, profile.clone());
        profile.ndk_thermal_status = Some(AndroidThermalStatus::None);
        for _ in 0..5 {
            ThermalReader::record(&samples, profile.clone());
        }
        let hot = reader.poll(&mut ctrl);
        assert_eq!(hot.regime, ThermalRegime::Critical);
        assert!(hot.use_evicted_decode_pool && hot.pause_ms > 0);
        assert_eq!(ctrl.throttle_events(), 1);
        ThermalReader::record(&samples, profile.clone());
        assert_eq!(reader.poll(&mut ctrl).regime, ThermalRegime::Normal);

        let (alive, closed) = std::sync::mpsc::channel();
        let reader = ThermalReader::spawn(Duration::from_secs(60), None, move || {
            alive.send(()).unwrap();
            profile.clone()
        })
        .unwrap();
        closed.recv_timeout(Duration::from_secs(3)).unwrap();
        drop(reader);
        assert_eq!(
            closed.recv_timeout(Duration::from_secs(3)),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
        );
    }

    #[test]
    fn thermal_throttle_controller_escalates_and_pauses_under_heat() {
        let hw = sample_sm6375_hw();
        let mut ctrl = ThermalThrottleController::new(&hw.thermal, Duration::from_millis(500));
        assert_eq!(ctrl.last_decision().regime, ThermalRegime::Normal);
        assert_eq!(ctrl.last_decision().pause_ms, 0);
        assert_eq!(ctrl.throttle_events(), 0);

        let mut warm = hw.thermal.clone();
        warm.ndk_thermal_status = Some(AndroidThermalStatus::Moderate);
        let d_warm = ctrl.evaluate_profile(&warm).clone();
        assert_eq!(d_warm.regime, ThermalRegime::Cooldown);
        assert!(d_warm.disable_gpu_prefill);
        assert_eq!(d_warm.pause_ms, 5);
        assert!(!d_warm.use_evicted_decode_pool);

        let mut hot = hw.thermal.clone();
        hot.zones.push(pocketnpu_hw::thermal::ThermalZone {
            name: "thermal_zone0".to_string(),
            zone_type: "cpu-0-0".to_string(),
            temp_millicelsius: 83_500,
        });
        let d_hot = ctrl.evaluate_profile(&hot).clone();
        assert_eq!(d_hot.regime, ThermalRegime::BigCoreEvicted);
        assert!(d_hot.use_evicted_decode_pool);
        assert_eq!(d_hot.pause_ms, 15);
        assert!((ctrl.peak_temp_c().unwrap_or(0.0) - 83.5).abs() < 0.01);

        let mut crit = hw.thermal;
        crit.ndk_headroom_10s = Some(1.15);
        let d_crit = ctrl.evaluate_profile(&crit).clone();
        assert_eq!(d_crit.regime, ThermalRegime::Critical);
        assert_eq!(d_crit.pause_ms, 50);
        assert_eq!(ctrl.throttle_events(), 3);
    }

    #[test]
    fn operating_profiles_tune_sm6375_and_trigger_lmkd_trim() {
        let hw = sample_sm6375_hw();
        let ufs_caps = StorageCapabilities {
            kind: crate::storage_provider::StorageTier::InternalFlash,
            total_bytes: 128 * 1024 * 1024 * 1024,
            est_seq_mb_s: 520.0,
            est_rand_latency_us: 140.0,
            est_rand_iops: 35_000.0,
            energy_cost_score: 1,
            suitable_for_live_weights: true,
            supports_range_reads: true,
            is_remote: false,
            filesystem: Some("f2fs".into()),
        };

        let max_perf = AdaptiveResourceScheduler::plan(&AdaptiveScheduleInput {
            hardware: &hw,
            memory: &hw.memory,
            storage: &ufs_caps,
            benchmark: None,
            profile: OperatingProfile::MaxPerformance,
            trunk_non_expert_bytes: 1_200_000_000,
            total_model_bytes: 18_000_000_000,
            requested_context_len: None,
            requested_mtp_policy: MtpPolicy::Auto,
        });
        assert!(!max_perf.allow_gpu);
        assert!(!max_perf.allow_npu);
        assert!(!max_perf.mtp_recommended);
        assert_eq!(max_perf.memory_mode, OutOfCoreMemoryMode::FullOutOfCore);
        assert!(max_perf.expert_cache_budget_bytes >= 384 * 1024 * 1024);

        let ultra = AdaptiveResourceScheduler::plan(&AdaptiveScheduleInput {
            hardware: &hw,
            memory: &hw.memory,
            storage: &ufs_caps,
            benchmark: None,
            profile: OperatingProfile::UltraLowRam,
            trunk_non_expert_bytes: 1_200_000_000,
            total_model_bytes: 18_000_000_000,
            requested_context_len: None,
            requested_mtp_policy: MtpPolicy::Auto,
        });
        assert_eq!(ultra.memory_mode, OutOfCoreMemoryMode::FullOutOfCore);
        assert!(ultra.expert_cache_budget_bytes <= 128 * 1024 * 1024);
        assert_eq!(ultra.max_context_len, 1024);
        assert_eq!(ultra.chunk_size, 64);

        let mut low_mem = hw.memory.clone();
        low_mem.available_kib = 400 * 1024;
        low_mem.safe_model_budget_kib = 280 * 1024;
        let lmkd = AdaptiveResourceScheduler::plan(&AdaptiveScheduleInput {
            hardware: &hw,
            memory: &low_mem,
            storage: &ufs_caps,
            benchmark: None,
            profile: OperatingProfile::Balanced,
            trunk_non_expert_bytes: 1_200_000_000,
            total_model_bytes: 18_000_000_000,
            requested_context_len: None,
            requested_mtp_policy: MtpPolicy::Auto,
        });
        assert!(lmkd.lmkd_trim_recommended);
        assert!(lmkd.expert_cache_budget_bytes <= 140 * 1024 * 1024);
        assert!(!lmkd.enable_prefetch);
        assert_eq!(lmkd.io_threads, 1);
        low_mem.safe_model_budget_kib = 8 * 1024;
        let tiny = AdaptiveResourceScheduler::plan(&AdaptiveScheduleInput {
            hardware: &hw,
            memory: &low_mem,
            storage: &ufs_caps,
            benchmark: None,
            profile: OperatingProfile::StorageStreaming,
            trunk_non_expert_bytes: 1024,
            total_model_bytes: 1024,
            requested_context_len: None,
            requested_mtp_policy: MtpPolicy::Auto,
        });
        assert_eq!(tiny.expert_cache_budget_bytes, 4 * 1024 * 1024);
    }

    #[test]
    fn prefill_needs_a_capable_adapter_and_thermal_headroom() {
        let mut hw = sample_sm6375_hw();
        hw.system.soc_model = None;
        assert!(!ClusterExecutionPlan::from_hardware(&hw).recommend_gpu_prefill);
        hw.accel.vulkan_device = Some(pocketnpu_hw::accel::VulkanDeviceInfo {
            device_name: "test GPU".into(),
            compute_queue_family: 1,
            prefill_eligible: true,
            api_version: (1, 3, 300),
            driver_version: 0,
            max_compute_workgroup_invocations: 256,
            subgroup_size: 32,
            float16_int8_support: false,
            device_local_bytes: 0,
            device_type: Some("DISCRETE_GPU".into()),
        });
        assert!(ClusterExecutionPlan::from_hardware(&hw).recommend_gpu_prefill);
        hw.thermal.ndk_thermal_status = Some(AndroidThermalStatus::Moderate);
        assert!(!ClusterExecutionPlan::from_hardware(&hw).recommend_gpu_prefill);
    }
}
