//! Phase 2 microbenchmark suite: LPDDR4X memory bandwidth, NEON F32 GEMV/GEMM,
//! and ARM64 `dotprod` (`vdotq_s32`) throughput across pinned CPU clusters.
//!
//! All measurements warm up cores cleanly before timing via `std::time::Instant` and
//! evaluate Big, Little, and Mixed clusters separately for scheduler calibration.

use std::fmt::Write as _;
use std::hint::black_box;
use std::time::{Duration, Instant};

use pocketnpu_hw::cpu::ClusterRole;
use pocketnpu_hw::thermal::ThermalProfile;
use pocketnpu_hw::HardwareProfile;
use serde::Serialize;

use crate::bench as self_bench;
use crate::kernels::{
    compute_parity_stats, dequantize_row_to_f32, quant_kernel_label_for_cpu,
    quantize_row_to_gguf_q4_0, quantize_row_to_gguf_q4_k, quantize_row_to_gguf_q5_k,
    quantize_row_to_gguf_q6_k, quantize_row_to_gguf_q8_0, quantized_gemm, quantized_gemv,
    ParityStats,
};
use crate::loader::MappedGgufFile;
use crate::pack::{packed_gemv, packed_row_stride, repack_matrix_bytes};
use crate::pool::{ClusterPool, PoolAffinityStats};
use crate::quant::QuantType;

const MEMCPY_BYTES: usize = 32 * 1024 * 1024;
const GEMV_ROWS: usize = 2048;
const GEMV_COLS: usize = 2048;
const GEMM_M: usize = 32;
const GEMM_N: usize = 512;
const GEMM_K: usize = 512;

#[derive(Debug, Clone)]
pub struct BenchConfig {
    pub run_memcpy: bool,
    pub run_gemv: bool,
    pub run_dotprod: bool,
    pub run_gemm: bool,
    pub warmup_ms: u64,
    pub measure_ms: u64,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            run_memcpy: true,
            run_gemv: true,
            run_dotprod: true,
            run_gemm: true,
            warmup_ms: 500,
            measure_ms: 300,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ThermalSnapshot {
    pub ndk_status: Option<String>,
    pub max_sysfs_temp_c: Option<f64>,
}

impl ThermalSnapshot {
    pub fn from_profile(t: &ThermalProfile) -> Self {
        let max_sysfs_temp_c = t
            .zones
            .iter()
            .map(|z| z.temp_millicelsius as f64 / 1000.0)
            .filter(|&c| c > 0.0 && c < 150.0)
            .reduce(f64::max);
        Self {
            ndk_status: t
                .ndk_thermal_status
                .as_ref()
                .map(|s| s.as_str().to_string()),
            max_sysfs_temp_c,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct MemcpyMeasurement {
    pub config_name: String,
    pub affinity: PoolAffinityStats,
    pub buffer_mib: usize,
    pub iterations: u64,
    pub elapsed_ms: f64,
    /// Logical unidirectional copy bandwidth (bytes written per second in GiB/s).
    pub copy_gib_s: f64,
    /// Total DRAM read + write bus traffic (2 * copy_gib_s).
    pub dram_rw_gib_s: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct KernelMeasurement {
    pub config_name: String,
    pub kernel_name: String,
    pub affinity: PoolAffinityStats,
    pub iterations: u64,
    pub elapsed_ms: f64,
    pub gops: f64,
    pub eff_weight_gbs: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CalibrationSummary {
    pub best_memcpy_gib_s: Option<f64>,
    pub big_gemv_gflops: Option<f64>,
    pub little_gemv_gflops: Option<f64>,
    pub mixed_gemv_gflops: Option<f64>,
    pub big_dotprod_gops: Option<f64>,
    pub dotprod_vs_scalar_speedup: Option<f64>,
    pub big_per_core_gemm_gflops: Option<f64>,
    pub little_per_core_gemm_gflops: Option<f64>,
    pub recommended_decode_cluster: String,
    pub recommended_big_little_ratio: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkReport {
    pub soc_model: Option<String>,
    pub warmup_ms: u64,
    pub measure_ms: u64,
    pub dotprod_hw_enabled: bool,
    pub thermal_before: ThermalSnapshot,
    pub thermal_after: ThermalSnapshot,
    pub memcpy: Vec<MemcpyMeasurement>,
    pub f32_gemv: Vec<KernelMeasurement>,
    pub i8_dotprod_gemv: Vec<KernelMeasurement>,
    pub f32_gemm: Vec<KernelMeasurement>,
    pub calibration: CalibrationSummary,
}

struct ClusterGroups {
    single_big: Vec<usize>,
    big: Vec<usize>,
    little: Vec<usize>,
    mixed_cores: Vec<usize>,
    mixed_weights: Vec<u32>,
}

fn discover_cluster_groups(hw: &HardwareProfile) -> ClusterGroups {
    let mut big = Vec::new();
    let mut little = Vec::new();
    let mut mixed_cores = Vec::new();
    let mut mixed_weights = Vec::new();

    for c in &hw.cpu.clusters {
        let weight = c
            .capacity_per_core
            .or_else(|| c.max_freq_khz.map(|f| (f / 1000) as u32))
            .unwrap_or(100);
        for &id in &c.core_ids {
            mixed_cores.push(id);
            mixed_weights.push(weight);
        }
        if c.role == ClusterRole::Big || (hw.cpu.clusters.len() == 1 && big.is_empty()) {
            big.extend_from_slice(&c.core_ids);
        } else {
            little.extend_from_slice(&c.core_ids);
        }
    }

    if big.is_empty() {
        big = (0..hw.cpu.logical_cores.max(1)).collect();
    }
    if mixed_cores.is_empty() {
        mixed_cores = big.clone();
        mixed_weights = vec![100; mixed_cores.len()];
    }
    let single_big = vec![big[0]];

    ClusterGroups {
        single_big,
        big,
        little,
        mixed_cores,
        mixed_weights,
    }
}

/// Run selected Phase 2 microbenchmarks sequentially across distinct CPU cluster configurations.
pub fn run_benchmarks(hw: &HardwareProfile, cfg: &BenchConfig) -> BenchmarkReport {
    let groups = discover_cluster_groups(hw);
    let thermal_before = ThermalSnapshot::from_profile(&hw.thermal);
    let warmup = Duration::from_millis(cfg.warmup_ms);
    let measure = Duration::from_millis(cfg.measure_ms);

    let mut memcpy = Vec::new();
    if cfg.run_memcpy {
        memcpy.push(bench_memcpy(
            "1x_big",
            &groups.single_big,
            None,
            warmup,
            measure,
        ));
        if groups.big.len() > 1 {
            memcpy.push(bench_memcpy(
                "big_cluster",
                &groups.big,
                None,
                warmup,
                measure,
            ));
        }
        if !groups.little.is_empty() {
            memcpy.push(bench_memcpy(
                "little_cluster",
                &groups.little,
                None,
                warmup,
                measure,
            ));
            memcpy.push(bench_memcpy(
                "mixed_weighted",
                &groups.mixed_cores,
                Some(&groups.mixed_weights),
                warmup,
                measure,
            ));
        }
    }

    let mut f32_gemv = Vec::new();
    if cfg.run_gemv {
        f32_gemv.push(bench_f32_gemv(
            "1x_big",
            &groups.single_big,
            None,
            warmup,
            measure,
        ));
        if groups.big.len() > 1 {
            f32_gemv.push(bench_f32_gemv(
                "big_cluster",
                &groups.big,
                None,
                warmup,
                measure,
            ));
        }
        if !groups.little.is_empty() {
            f32_gemv.push(bench_f32_gemv(
                "little_cluster",
                &groups.little,
                None,
                warmup,
                measure,
            ));
            f32_gemv.push(bench_f32_gemv(
                "mixed_weighted",
                &groups.mixed_cores,
                Some(&groups.mixed_weights),
                warmup,
                measure,
            ));
        }
    }

    let mut i8_dotprod_gemv = Vec::new();
    let dotprod_hw_enabled = dotprod_available();
    if cfg.run_dotprod {
        // Measure scalar 1-thread baseline first for direct ISA speedup comparison.
        i8_dotprod_gemv.push(bench_i8_gemv(
            "1x_big_scalar",
            &groups.single_big,
            None,
            true,
            warmup,
            measure,
        ));
        i8_dotprod_gemv.push(bench_i8_gemv(
            "1x_big",
            &groups.single_big,
            None,
            false,
            warmup,
            measure,
        ));
        if groups.big.len() > 1 {
            i8_dotprod_gemv.push(bench_i8_gemv(
                "big_cluster",
                &groups.big,
                None,
                false,
                warmup,
                measure,
            ));
        }
        if !groups.little.is_empty() {
            i8_dotprod_gemv.push(bench_i8_gemv(
                "little_cluster",
                &groups.little,
                None,
                false,
                warmup,
                measure,
            ));
            i8_dotprod_gemv.push(bench_i8_gemv(
                "mixed_weighted",
                &groups.mixed_cores,
                Some(&groups.mixed_weights),
                false,
                warmup,
                measure,
            ));
        }
    }

    let mut f32_gemm = Vec::new();
    if cfg.run_gemm {
        f32_gemm.push(bench_f32_gemm(
            "big_cluster",
            &groups.big,
            None,
            warmup,
            measure,
        ));
        if !groups.little.is_empty() {
            f32_gemm.push(bench_f32_gemm(
                "little_cluster",
                &groups.little,
                None,
                warmup,
                measure,
            ));
            f32_gemm.push(bench_f32_gemm(
                "mixed_weighted",
                &groups.mixed_cores,
                Some(&groups.mixed_weights),
                warmup,
                measure,
            ));
        }
    }

    let thermal_after_hw = pocketnpu_hw::thermal::probe_thermal();
    let thermal_after = ThermalSnapshot::from_profile(&thermal_after_hw);

    let calibration =
        build_calibration_summary(&groups, &memcpy, &f32_gemv, &i8_dotprod_gemv, &f32_gemm);

    BenchmarkReport {
        soc_model: hw.system.soc_model.clone(),
        warmup_ms: cfg.warmup_ms,
        measure_ms: cfg.measure_ms,
        dotprod_hw_enabled,
        thermal_before,
        thermal_after,
        memcpy,
        f32_gemv,
        i8_dotprod_gemv,
        f32_gemm,
        calibration,
    }
}

fn build_calibration_summary(
    groups: &ClusterGroups,
    memcpy: &[MemcpyMeasurement],
    f32_gemv: &[KernelMeasurement],
    i8_gemv: &[KernelMeasurement],
    f32_gemm: &[KernelMeasurement],
) -> CalibrationSummary {
    let find_gops = |list: &[KernelMeasurement], name: &str| {
        list.iter().find(|m| m.config_name == name).map(|m| m.gops)
    };

    let best_memcpy_gib_s = memcpy.iter().map(|m| m.copy_gib_s).reduce(f64::max);

    let single_big_gemv = find_gops(f32_gemv, "1x_big");
    let big_gemv_gflops = find_gops(f32_gemv, "big_cluster").or(single_big_gemv);
    let little_gemv_gflops = find_gops(f32_gemv, "little_cluster");
    let mixed_gemv_gflops = find_gops(f32_gemv, "mixed_weighted");

    let scalar_1x = find_gops(i8_gemv, "1x_big_scalar");
    let dotprod_1x = find_gops(i8_gemv, "1x_big");
    let big_dotprod_gops = find_gops(i8_gemv, "big_cluster").or(dotprod_1x);
    let dotprod_vs_scalar_speedup = match (dotprod_1x, scalar_1x) {
        (Some(d), Some(s)) if s > 0.0 => Some(d / s),
        _ => None,
    };

    let big_gemm_total = find_gops(f32_gemm, "big_cluster");
    let little_gemm_total = find_gops(f32_gemm, "little_cluster");
    let big_per_core_gemm_gflops = big_gemm_total.map(|g| g / (groups.big.len().max(1) as f64));
    let little_per_core_gemm_gflops = if groups.little.is_empty() {
        None
    } else {
        little_gemm_total.map(|g| g / (groups.little.len() as f64))
    };

    let recommended_big_little_ratio = match (big_per_core_gemm_gflops, little_per_core_gemm_gflops)
    {
        (Some(b), Some(l)) if l > 0.0 => Some(b / l),
        _ => None,
    };

    let decode_candidates: &[(&str, Option<f64>)] = if groups.little.is_empty() {
        &[
            ("1x_big", find_gops(i8_gemv, "1x_big").or(single_big_gemv)),
            (
                "big_cluster",
                find_gops(i8_gemv, "big_cluster").or(big_gemv_gflops),
            ),
            (
                "mixed_weighted",
                find_gops(i8_gemv, "mixed_weighted").or(mixed_gemv_gflops),
            ),
        ]
    } else {
        // On heterogeneous big.LITTLE SoCs, efficiency cores bottleneck memory-bound M=1 decode.
        &[
            ("1x_big", find_gops(i8_gemv, "1x_big").or(single_big_gemv)),
            (
                "big_cluster",
                find_gops(i8_gemv, "big_cluster").or(big_gemv_gflops),
            ),
        ]
    };
    let recommended_decode_cluster = if !groups.little.is_empty() && groups.big.len() >= 2 {
        // Multi-core big cluster saturates LPDDR4X cleanly for real LLM decode; tiny cache-resident GEMV can favor 1x_big.
        "big_cluster".to_string()
    } else {
        decode_candidates
            .iter()
            .filter_map(|(name, v)| v.map(|score| (*name, score)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(name, _)| name.to_string())
            .unwrap_or_else(|| "big_cluster".to_string())
    };

    CalibrationSummary {
        best_memcpy_gib_s,
        big_gemv_gflops,
        little_gemv_gflops,
        mixed_gemv_gflops,
        big_dotprod_gops,
        dotprod_vs_scalar_speedup,
        big_per_core_gemm_gflops,
        little_per_core_gemm_gflops,
        recommended_decode_cluster,
        recommended_big_little_ratio,
    }
}

/// Format a human-readable Phase 2 benchmark table.
pub fn format_bench_text(r: &BenchmarkReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "=== PocketNPU Phase 2 Compute & Bandwidth Benchmarks ==="
    );
    let _ = writeln!(
        out,
        "SoC: {} | dotprod_hw={} | warmup={}ms | measure={}ms",
        r.soc_model.as_deref().unwrap_or("host"),
        r.dotprod_hw_enabled,
        r.warmup_ms,
        r.measure_ms,
    );
    let _ = writeln!(
        out,
        "Thermal before -> after: status={:?}->{:?} max_temp={}->{}\n",
        r.thermal_before.ndk_status.as_deref().unwrap_or("n/a"),
        r.thermal_after.ndk_status.as_deref().unwrap_or("n/a"),
        r.thermal_before
            .max_sysfs_temp_c
            .map(|t| format!("{t:.1}C"))
            .unwrap_or_else(|| "n/a".to_string()),
        r.thermal_after
            .max_sysfs_temp_c
            .map(|t| format!("{t:.1}C"))
            .unwrap_or_else(|| "n/a".to_string()),
    );

    if !r.memcpy.is_empty() {
        let _ = writeln!(
            out,
            "[Memory Bandwidth: {} MiB copy]",
            MEMCPY_BYTES / (1024 * 1024)
        );
        for m in &r.memcpy {
            let _ = writeln!(
                out,
                "  {:<15} | threads={} pinned={} | iters={:>3} ({:>5.1}ms) | copy={:>5.2} GiB/s (bus_rw={:>5.2} GiB/s)",
                m.config_name,
                m.affinity.worker_count,
                m.affinity.pinned_workers,
                m.iterations,
                m.elapsed_ms,
                m.copy_gib_s,
                m.dram_rw_gib_s,
            );
        }
        let _ = writeln!(out);
    }

    if !r.f32_gemv.is_empty() {
        let _ = writeln!(
            out,
            "[F32 GEMV M=1 ({}x{} = {:.1} MiB weights)]",
            GEMV_ROWS,
            GEMV_COLS,
            (GEMV_ROWS * GEMV_COLS * 4) as f64 / (1024.0 * 1024.0)
        );
        for m in &r.f32_gemv {
            let _ = writeln!(
                out,
                "  {:<15} [{}] | pinned={} | {:>5.2} GFLOPS | eff_bw={:>5.2} GB/s | iters={}",
                m.config_name,
                m.kernel_name,
                m.affinity.pinned_workers,
                m.gops,
                m.eff_weight_gbs,
                m.iterations,
            );
        }
        let _ = writeln!(out);
    }

    if !r.i8_dotprod_gemv.is_empty() {
        let _ = writeln!(
            out,
            "[Int8 DotProd GEMV M=1 ({}x{} = {:.1} MiB weights)]",
            GEMV_ROWS,
            GEMV_COLS,
            (GEMV_ROWS * GEMV_COLS) as f64 / (1024.0 * 1024.0)
        );
        for m in &r.i8_dotprod_gemv {
            let _ = writeln!(
                out,
                "  {:<15} [{}] | pinned={} | {:>5.2} GOPS   | eff_bw={:>5.2} GB/s | iters={}",
                m.config_name,
                m.kernel_name,
                m.affinity.pinned_workers,
                m.gops,
                m.eff_weight_gbs,
                m.iterations,
            );
        }
        let _ = writeln!(out);
    }

    if !r.f32_gemm.is_empty() {
        let _ = writeln!(
            out,
            "[F32 GEMM Prefill M={} x K={} x N={}]",
            GEMM_M, GEMM_K, GEMM_N
        );
        for m in &r.f32_gemm {
            let _ = writeln!(
                out,
                "  {:<15} [{}] | pinned={} | {:>5.2} GFLOPS | iters={}",
                m.config_name, m.kernel_name, m.affinity.pinned_workers, m.gops, m.iterations,
            );
        }
        let _ = writeln!(out);
    }

    let c = &r.calibration;
    let _ = writeln!(out, "[Scheduler Calibration Summary]");
    let _ = writeln!(
        out,
        "  Peak memcpy: {} | DotProd vs Scalar (1T): {}",
        c.best_memcpy_gib_s
            .map(|v| format!("{v:.2} GiB/s"))
            .unwrap_or_else(|| "n/a".into()),
        c.dotprod_vs_scalar_speedup
            .map(|v| format!("{v:.2}x"))
            .unwrap_or_else(|| "n/a".into()),
    );
    let _ = writeln!(
        out,
        "  GEMM per-core: big={} vs little={} | Measured Big/Little ratio={}",
        c.big_per_core_gemm_gflops
            .map(|v| format!("{v:.2} GFLOPS"))
            .unwrap_or_else(|| "n/a".into()),
        c.little_per_core_gemm_gflops
            .map(|v| format!("{v:.2} GFLOPS"))
            .unwrap_or_else(|| "n/a".into()),
        c.recommended_big_little_ratio
            .map(|v| format!("{v:.2}x"))
            .unwrap_or_else(|| "n/a".into()),
    );
    let _ = writeln!(
        out,
        "  Recommended M=1 decode cluster: {}",
        c.recommended_decode_cluster
    );

    out
}

fn bench_memcpy(
    config_name: &str,
    cores: &[usize],
    weights: Option<&[u32]>,
    warmup: Duration,
    measure: Duration,
) -> MemcpyMeasurement {
    // Fault in every page upfront so timing reflects DRAM bandwidth rather than kernel zero-page faults.
    let src = vec![0xA5u8; MEMCPY_BYTES];
    let mut dst = vec![0x5Au8; MEMCPY_BYTES];
    let uniform = vec![100u32; cores.len()];
    let w_slice = weights.unwrap_or(&uniform);
    let pool = ClusterPool::new(cores);

    let src_addr = src.as_ptr() as usize;
    let dst_addr = dst.as_mut_ptr() as usize;

    let run_once = || {
        pool.execute_weighted(MEMCPY_BYTES, w_slice, |_idx, range| {
            let len = range.end - range.start;
            unsafe {
                let s = (src_addr as *const u8).add(range.start);
                let d = (dst_addr as *mut u8).add(range.start);
                std::ptr::copy_nonoverlapping(s, d, len);
            }
        });
        black_box(unsafe { *(dst_addr as *const u8) });
    };

    let warm_start = Instant::now();
    while warm_start.elapsed() < warmup {
        run_once();
    }

    let start = Instant::now();
    let mut iterations = 0u64;
    loop {
        run_once();
        iterations += 1;
        if start.elapsed() >= measure && iterations >= 2 {
            break;
        }
    }
    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64().max(1e-9);
    let total_bytes = (MEMCPY_BYTES as f64) * (iterations as f64);
    let copy_gib_s = total_bytes / (1024.0 * 1024.0 * 1024.0) / secs;

    MemcpyMeasurement {
        config_name: config_name.to_string(),
        affinity: pool.affinity_stats(),
        buffer_mib: MEMCPY_BYTES / (1024 * 1024),
        iterations,
        elapsed_ms: secs * 1000.0,
        copy_gib_s,
        dram_rw_gib_s: copy_gib_s * 2.0,
    }
}

fn bench_f32_gemv(
    config_name: &str,
    cores: &[usize],
    weights: Option<&[u32]>,
    warmup: Duration,
    measure: Duration,
) -> KernelMeasurement {
    let weights_mat: Vec<f32> = (0..GEMV_ROWS * GEMV_COLS)
        .map(|i| ((i % 97) as f32 - 48.0) * 0.01)
        .collect();
    let x: Vec<f32> = (0..GEMV_COLS)
        .map(|i| ((i % 31) as f32 - 15.0) * 0.05)
        .collect();
    let mut y = vec![0.0f32; GEMV_ROWS];

    let uniform = vec![100u32; cores.len()];
    let w_slice = weights.unwrap_or(&uniform);
    let pool = ClusterPool::new(cores);

    let mat_addr = weights_mat.as_ptr() as usize;
    let x_addr = x.as_ptr() as usize;
    let y_addr = y.as_mut_ptr() as usize;

    let run_once = || {
        pool.execute_weighted(GEMV_ROWS, w_slice, |_idx, range| {
            let mat = unsafe {
                std::slice::from_raw_parts(mat_addr as *const f32, GEMV_ROWS * GEMV_COLS)
            };
            let x_ref = unsafe { std::slice::from_raw_parts(x_addr as *const f32, GEMV_COLS) };
            let y_ptr = y_addr as *mut f32;
            for r in range {
                let row = &mat[r * GEMV_COLS..(r + 1) * GEMV_COLS];
                let val = f32_dot_row(row, x_ref);
                unsafe {
                    *y_ptr.add(r) = val;
                }
            }
        });
        black_box(unsafe { *(y_addr as *const f32) });
    };

    let warm_start = Instant::now();
    while warm_start.elapsed() < warmup {
        run_once();
    }

    let start = Instant::now();
    let mut iterations = 0u64;
    loop {
        run_once();
        iterations += 1;
        if start.elapsed() >= measure && iterations >= 4 {
            break;
        }
    }
    let secs = start.elapsed().as_secs_f64().max(1e-9);
    let ops = 2.0 * (GEMV_ROWS as f64) * (GEMV_COLS as f64) * (iterations as f64);
    let weight_bytes = (GEMV_ROWS * GEMV_COLS * 4) as f64 * (iterations as f64);

    let kernel_name = if cfg!(target_arch = "aarch64") {
        "neon_f32_4x"
    } else if crate::kernels_x86::has_avx2_fma() {
        "avx2_fma_f32_8x"
    } else {
        "scalar_f32"
    };

    KernelMeasurement {
        config_name: config_name.to_string(),
        kernel_name: kernel_name.to_string(),
        affinity: pool.affinity_stats(),
        iterations,
        elapsed_ms: secs * 1000.0,
        gops: ops / secs / 1e9,
        eff_weight_gbs: weight_bytes / secs / 1e9,
    }
}

fn bench_i8_gemv(
    config_name: &str,
    cores: &[usize],
    weights: Option<&[u32]>,
    force_scalar: bool,
    warmup: Duration,
    measure: Duration,
) -> KernelMeasurement {
    let weights_mat: Vec<i8> = (0..GEMV_ROWS * GEMV_COLS)
        .map(|i| ((i % 127) as i8).wrapping_sub(63))
        .collect();
    let x: Vec<i8> = (0..GEMV_COLS)
        .map(|i| ((i % 61) as i8).wrapping_sub(30))
        .collect();
    let mut y = vec![0i32; GEMV_ROWS];

    let uniform = vec![100u32; cores.len()];
    let w_slice = weights.unwrap_or(&uniform);
    let pool = ClusterPool::new(cores);

    let mat_addr = weights_mat.as_ptr() as usize;
    let x_addr = x.as_ptr() as usize;
    let y_addr = y.as_mut_ptr() as usize;

    let run_once = || {
        pool.execute_weighted(GEMV_ROWS, w_slice, |_idx, range| {
            let mat =
                unsafe { std::slice::from_raw_parts(mat_addr as *const i8, GEMV_ROWS * GEMV_COLS) };
            let x_ref = unsafe { std::slice::from_raw_parts(x_addr as *const i8, GEMV_COLS) };
            let y_ptr = y_addr as *mut i32;
            for r in range {
                let row = &mat[r * GEMV_COLS..(r + 1) * GEMV_COLS];
                let val = if force_scalar {
                    i8_dot_row_scalar(row, x_ref)
                } else {
                    i8_dot_row(row, x_ref)
                };
                unsafe {
                    *y_ptr.add(r) = val;
                }
            }
        });
        black_box(unsafe { *(y_addr as *const i32) });
    };

    let warm_start = Instant::now();
    while warm_start.elapsed() < warmup {
        run_once();
    }

    let start = Instant::now();
    let mut iterations = 0u64;
    loop {
        run_once();
        iterations += 1;
        if start.elapsed() >= measure && iterations >= 4 {
            break;
        }
    }
    let secs = start.elapsed().as_secs_f64().max(1e-9);
    let ops = 2.0 * (GEMV_ROWS as f64) * (GEMV_COLS as f64) * (iterations as f64);
    let weight_bytes = (GEMV_ROWS * GEMV_COLS) as f64 * (iterations as f64);

    let kernel_name = if force_scalar {
        "scalar_i8"
    } else if dotprod_available() {
        "vdotq_s32"
    } else {
        "scalar_i8"
    };

    KernelMeasurement {
        config_name: config_name.to_string(),
        kernel_name: kernel_name.to_string(),
        affinity: pool.affinity_stats(),
        iterations,
        elapsed_ms: secs * 1000.0,
        gops: ops / secs / 1e9,
        eff_weight_gbs: weight_bytes / secs / 1e9,
    }
}

fn bench_f32_gemm(
    config_name: &str,
    cores: &[usize],
    weights: Option<&[u32]>,
    warmup: Duration,
    measure: Duration,
) -> KernelMeasurement {
    // A: [M, K], B transposed: [N, K], C: [N, M]
    let a: Vec<f32> = (0..GEMM_M * GEMM_K)
        .map(|i| ((i % 83) as f32 - 41.0) * 0.02)
        .collect();
    let b_t: Vec<f32> = (0..GEMM_N * GEMM_K)
        .map(|i| ((i % 79) as f32 - 39.0) * 0.02)
        .collect();
    let mut c_out = vec![0.0f32; GEMM_N * GEMM_M];

    let uniform = vec![100u32; cores.len()];
    let w_slice = weights.unwrap_or(&uniform);
    let pool = ClusterPool::new(cores);

    let a_addr = a.as_ptr() as usize;
    let b_addr = b_t.as_ptr() as usize;
    let c_addr = c_out.as_mut_ptr() as usize;

    let run_once = || {
        // Split output columns N across workers proportionally to cluster weights.
        pool.execute_weighted(GEMM_N, w_slice, |_idx, n_range| {
            let a_ref =
                unsafe { std::slice::from_raw_parts(a_addr as *const f32, GEMM_M * GEMM_K) };
            let b_ref =
                unsafe { std::slice::from_raw_parts(b_addr as *const f32, GEMM_N * GEMM_K) };
            let c_ptr = c_addr as *mut f32;
            for n in n_range {
                let b_row = &b_ref[n * GEMM_K..(n + 1) * GEMM_K];
                let mut m = 0usize;
                while m + 4 <= GEMM_M {
                    let a0 = &a_ref[m * GEMM_K..(m + 1) * GEMM_K];
                    let a1 = &a_ref[(m + 1) * GEMM_K..(m + 2) * GEMM_K];
                    let a2 = &a_ref[(m + 2) * GEMM_K..(m + 3) * GEMM_K];
                    let a3 = &a_ref[(m + 3) * GEMM_K..(m + 4) * GEMM_K];
                    let [v0, v1, v2, v3] = f32_dot_row_4m(a0, a1, a2, a3, b_row);
                    unsafe {
                        let base = c_ptr.add(n * GEMM_M + m);
                        *base = v0;
                        *base.add(1) = v1;
                        *base.add(2) = v2;
                        *base.add(3) = v3;
                    }
                    m += 4;
                }
                while m < GEMM_M {
                    let a_row = &a_ref[m * GEMM_K..(m + 1) * GEMM_K];
                    let val = f32_dot_row(a_row, b_row);
                    unsafe {
                        *c_ptr.add(n * GEMM_M + m) = val;
                    }
                    m += 1;
                }
            }
        });
        black_box(unsafe { *(c_addr as *const f32) });
    };

    let warm_start = Instant::now();
    while warm_start.elapsed() < warmup {
        run_once();
    }

    let start = Instant::now();
    let mut iterations = 0u64;
    loop {
        run_once();
        iterations += 1;
        if start.elapsed() >= measure && iterations >= 4 {
            break;
        }
    }
    let secs = start.elapsed().as_secs_f64().max(1e-9);
    let ops = 2.0 * (GEMM_M as f64) * (GEMM_N as f64) * (GEMM_K as f64) * (iterations as f64);
    let weight_bytes = (GEMM_N * GEMM_K * 4) as f64 * (iterations as f64);

    let kernel_name = if cfg!(target_arch = "aarch64") {
        "neon_4x1_tiled"
    } else if crate::kernels_x86::has_avx2_fma() {
        "avx2_fma_4x1"
    } else {
        "scalar_4x1"
    };

    KernelMeasurement {
        config_name: config_name.to_string(),
        kernel_name: kernel_name.to_string(),
        affinity: pool.affinity_stats(),
        iterations,
        elapsed_ms: secs * 1000.0,
        gops: ops / secs / 1e9,
        eff_weight_gbs: weight_bytes / secs / 1e9,
    }
}

fn dotprod_available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// F32 vector dot product using ARM64 NEON FMA, x86-64 AVX2+FMA, or scalar fallback.
pub fn f32_dot_row(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: ASIMD/NEON is baseline mandatory on all AArch64 targets.
        unsafe { f32_dot_row_neon(a, b) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::kernels_x86::has_avx2_fma() {
            return unsafe { crate::kernels_x86::f32_dot_row_avx2_fma(a, b) };
        }
        f32_dot_row_scalar(a, b)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        f32_dot_row_scalar(a, b)
    }
}

#[cfg_attr(all(target_arch = "aarch64", not(test)), allow(dead_code))]
fn f32_dot_row_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
unsafe fn f32_dot_row_neon(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::aarch64::*;
    let n = a.len().min(b.len());
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
        acc2 = vfmaq_f32(acc2, vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
        acc3 = vfmaq_f32(acc3, vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
        i += 16;
    }
    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    while i + 4 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        i += 4;
    }
    let mut sum = vaddvq_f32(acc0);
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

/// 4-row-reusing F32 micro-tile loading `b` once for 4 activation vectors simultaneously.
pub fn f32_dot_row_4m(a0: &[f32], a1: &[f32], a2: &[f32], a3: &[f32], b: &[f32]) -> [f32; 4] {
    assert!([a0, a1, a2, a3].iter().all(|a| a.len() == b.len()));
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { f32_dot_row_4m_neon(a0, a1, a2, a3, b) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::kernels_x86::has_avx2_fma() {
            return unsafe { crate::kernels_x86::f32_dot_row_4m_avx2_fma(a0, a1, a2, a3, b) };
        }
        [
            f32_dot_row_scalar(a0, b),
            f32_dot_row_scalar(a1, b),
            f32_dot_row_scalar(a2, b),
            f32_dot_row_scalar(a3, b),
        ]
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        [
            f32_dot_row_scalar(a0, b),
            f32_dot_row_scalar(a1, b),
            f32_dot_row_scalar(a2, b),
            f32_dot_row_scalar(a3, b),
        ]
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn f32_dot_row_4m_neon(
    a0: &[f32],
    a1: &[f32],
    a2: &[f32],
    a3: &[f32],
    b: &[f32],
) -> [f32; 4] {
    use core::arch::aarch64::*;
    // Keep the same four accumulators and reduction tree as single-row decode.
    let rows = [a0, a1, a2, a3];
    let mut sums = [[vdupq_n_f32(0.0); 4]; 4];
    let mut i = 0;
    while i + 16 <= b.len() {
        for j in 0..4 {
            let k = i + j * 4;
            let weight = vld1q_f32(b.as_ptr().add(k));
            for (sum, row) in sums.iter_mut().zip(rows) {
                sum[j] = vfmaq_f32(sum[j], vld1q_f32(row.as_ptr().add(k)), weight);
            }
        }
        i += 16;
    }
    let mut reduced = sums.map(|s| vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
    while i + 4 <= b.len() {
        let weight = vld1q_f32(b.as_ptr().add(i));
        for (acc, row) in reduced.iter_mut().zip(rows) {
            *acc = vfmaq_f32(*acc, vld1q_f32(row.as_ptr().add(i)), weight);
        }
        i += 4;
    }
    let mut out = reduced.map(|v| vaddvq_f32(v));
    while i < b.len() {
        for (acc, row) in out.iter_mut().zip(rows) {
            *acc += row[i] * b[i];
        }
        i += 1;
    }
    out
}

/// Int8 vector dot product, dispatching to `vdotq_s32` when ARM `dotprod` is present.
pub fn i8_dot_row(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { i8_dot_row_dotprod(a, b) };
        }
    }
    i8_dot_row_scalar(a, b)
}

pub fn i8_dot_row_scalar(a: &[i8], b: &[i8]) -> i32 {
    let n = a.len().min(b.len());
    let mut sum = 0i32;
    for i in 0..n {
        sum += (a[i] as i32) * (b[i] as i32);
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn i8_dot_row_dotprod(a: &[i8], b: &[i8]) -> i32 {
    use core::arch::aarch64::*;
    let n = a.len().min(b.len());
    let mut acc0 = vdupq_n_s32(0);
    let mut acc1 = vdupq_n_s32(0);
    let mut acc2 = vdupq_n_s32(0);
    let mut acc3 = vdupq_n_s32(0);
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;
    while i + 64 <= n {
        acc0 = vdotq_s32(acc0, vld1q_s8(ap.add(i)), vld1q_s8(bp.add(i)));
        acc1 = vdotq_s32(acc1, vld1q_s8(ap.add(i + 16)), vld1q_s8(bp.add(i + 16)));
        acc2 = vdotq_s32(acc2, vld1q_s8(ap.add(i + 32)), vld1q_s8(bp.add(i + 32)));
        acc3 = vdotq_s32(acc3, vld1q_s8(ap.add(i + 48)), vld1q_s8(bp.add(i + 48)));
        i += 64;
    }
    acc0 = vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3));
    while i + 16 <= n {
        acc0 = vdotq_s32(acc0, vld1q_s8(ap.add(i)), vld1q_s8(bp.add(i)));
        i += 16;
    }
    let mut sum = vaddvq_s32(acc0);
    while i < n {
        sum += (*ap.add(i) as i32) * (*bp.add(i) as i32);
        i += 1;
    }
    sum
}

/// Phase 4 numerical accuracy record comparing a quantized or packed kernel output vs reference.
#[derive(Debug, Clone, Serialize)]
pub struct QuantParityCheck {
    pub quant: String,
    pub comparison: String,
    pub stats: ParityStats,
    pub min_cosine_required: f64,
    pub passed: bool,
}

/// Phase 4 quantized kernel benchmark result (`M=1` decode GEMV or `M>1` prefill GEMM).
#[derive(Debug, Clone, Serialize)]
pub struct QuantKernelBenchmark {
    pub quant: String,
    pub layout: String,
    pub config_name: String,
    pub kernel_name: String,
    pub m_rows: usize,
    pub rows: usize,
    pub cols: usize,
    pub weight_bytes: usize,
    pub affinity: PoolAffinityStats,
    pub iterations: u64,
    pub elapsed_ms: f64,
    pub gops: f64,
    pub eff_weight_gbs: f64,
}

/// Combined Phase 4 numerical parity + GFLOPS/GB/s + `.pnpu-pack` speedup report.
#[derive(Debug, Clone, Serialize)]
pub struct QuantBenchmarkReport {
    pub soc_model: Option<String>,
    pub dotprod_hw_enabled: bool,
    pub warmup_ms: u64,
    pub measure_ms: u64,
    pub thermal_before: ThermalSnapshot,
    pub thermal_after: ThermalSnapshot,
    pub all_parity_passed: bool,
    pub q4_k_pack_speedup: Option<f64>,
    pub q5_k_pack_speedup: Option<f64>,
    pub q6_k_pack_speedup: Option<f64>,
    pub q8_0_pack_speedup: Option<f64>,
    pub parity_checks: Vec<QuantParityCheck>,
    pub decode_gemv: Vec<QuantKernelBenchmark>,
    pub prefill_gemm: Vec<QuantKernelBenchmark>,
}

/// Real GGUF quant distribution + live tensor kernel parity summary (`inspect --verify-kernels`).
#[derive(Debug, Clone, Serialize)]
pub struct GgufKernelSummary {
    pub tensor_count: usize,
    pub quant_counts: Vec<(String, usize)>,
    pub tested_tensor: Option<String>,
    pub tested_quant: Option<String>,
    pub tested_shape: Option<(usize, usize)>,
    pub tested_rows_checked: usize,
    pub parity_vs_dequant: Option<ParityStats>,
    pub kernel_passed: bool,
}

/// Summarize tensor quant types in `mapped` and verify Phase 4 GEMV execution on its first 2D matrix tensor.
pub fn verify_mapped_gguf_kernels(mapped: &MappedGgufFile) -> GgufKernelSummary {
    use std::collections::BTreeMap;
    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for t in &mapped.meta().tensors {
        *counts.entry(t.quant_type.as_str()).or_insert(0) += 1;
    }
    let quant_counts: Vec<(String, usize)> = counts
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();

    let candidate =
        mapped.meta().tensors.iter().find(|t| {
            t.dims.len() >= 2 && t.dims[0] > 0 && t.quant_type.block_elements().is_some()
        });

    let Some(desc) = candidate else {
        return GgufKernelSummary {
            tensor_count: mapped.meta().tensors.len(),
            quant_counts,
            tested_tensor: None,
            tested_quant: None,
            tested_shape: None,
            tested_rows_checked: 0,
            parity_vs_dequant: None,
            kernel_passed: true,
        };
    };

    let cols = desc.dims[0] as usize;
    let total_rows = (desc.numel / (cols as u64)).max(1) as usize;
    let rows_to_check = total_rows.min(16);

    let Ok(view) = mapped.weight_view(&desc.name) else {
        return GgufKernelSummary {
            tensor_count: mapped.meta().tensors.len(),
            quant_counts,
            tested_tensor: Some(desc.name.clone()),
            tested_quant: Some(desc.quant_type.as_str().to_string()),
            tested_shape: Some((total_rows, cols)),
            tested_rows_checked: 0,
            parity_vs_dequant: None,
            kernel_passed: false,
        };
    };

    let Some(row_bytes) = desc
        .quant_type
        .tensor_nbytes(cols as u64)
        .map(|b| b as usize)
    else {
        return GgufKernelSummary {
            tensor_count: mapped.meta().tensors.len(),
            quant_counts,
            tested_tensor: Some(desc.name.clone()),
            tested_quant: Some(desc.quant_type.as_str().to_string()),
            tested_shape: Some((total_rows, cols)),
            tested_rows_checked: 0,
            parity_vs_dequant: None,
            kernel_passed: false,
        };
    };

    let act: Vec<f32> = (0..cols)
        .map(|i| (((i * 19) % 100) as f32 - 50.0) * 0.01)
        .collect();
    let sub_weights = &view.bytes[..rows_to_check * row_bytes];
    let mut kernel_out = vec![0.0f32; rows_to_check];
    let mut ref_out = vec![0.0f32; rows_to_check];
    let mut deq_buf = vec![0.0f32; cols];

    let ok_kernel = quantized_gemv(
        desc.quant_type,
        sub_weights,
        rows_to_check,
        cols,
        &act,
        &mut kernel_out,
        None,
        None,
    )
    .is_ok();

    let mut ok_deq = true;
    for r in 0..rows_to_check {
        let w_row = &sub_weights[r * row_bytes..(r + 1) * row_bytes];
        if dequantize_row_to_f32(desc.quant_type, w_row, cols, &mut deq_buf).is_err() {
            ok_deq = false;
            break;
        }
        ref_out[r] = self_bench::f32_dot_row(&deq_buf, &act);
    }

    let parity = if ok_kernel && ok_deq {
        Some(compute_parity_stats(&ref_out, &kernel_out))
    } else {
        None
    };
    let kernel_passed = parity
        .as_ref()
        .map(|p| p.cosine_similarity >= 0.998 && ref_out.iter().all(|v| v.is_finite()))
        .unwrap_or(false);

    GgufKernelSummary {
        tensor_count: mapped.meta().tensors.len(),
        quant_counts,
        tested_tensor: Some(desc.name.clone()),
        tested_quant: Some(desc.quant_type.as_str().to_string()),
        tested_shape: Some((total_rows, cols)),
        tested_rows_checked: rows_to_check,
        parity_vs_dequant: parity,
        kernel_passed,
    }
}

fn tile_quantized_rows(seed_rows: &[Vec<u8>], total_rows: usize) -> Vec<u8> {
    let row_bytes = seed_rows[0].len();
    let mut out = Vec::with_capacity(total_rows * row_bytes);
    for r in 0..total_rows {
        out.extend_from_slice(&seed_rows[r % seed_rows.len()]);
    }
    out
}

/// Run Phase 4 numerical error bounds check + quantized/packed kernel benchmarks on device clusters.
pub fn run_quant_benchmarks(
    hw: &HardwareProfile,
    warmup_ms: u64,
    measure_ms: u64,
) -> QuantBenchmarkReport {
    let groups = discover_cluster_groups(hw);
    let thermal_before = ThermalSnapshot::from_profile(&hw.thermal);
    let warmup = Duration::from_millis(warmup_ms);
    let measure = Duration::from_millis(measure_ms);

    let p_cols = 2048usize;
    let p_rows = 8usize;
    let mut weights_f32 = vec![0.0f32; p_rows * p_cols];
    for r in 0..p_rows {
        for c in 0..p_cols {
            weights_f32[r * p_cols + c] = (((r * 41 + c * 17) % 180) as f32 - 90.0) * 0.015;
        }
    }
    let act: Vec<f32> = (0..p_cols)
        .map(|c| (((c * 31) % 140) as f32 - 70.0) * 0.02)
        .collect();
    let mut fp32_ref = vec![0.0f32; p_rows];
    for r in 0..p_rows {
        fp32_ref[r] = f32_dot_row(&weights_f32[r * p_cols..(r + 1) * p_cols], &act);
    }

    type RowEnc = fn(&[f32]) -> Vec<u8>;
    let specs: [(QuantType, f64, RowEnc); 5] = [
        (QuantType::Q8_0, 0.9995, quantize_row_to_gguf_q8_0),
        (QuantType::Q4_0, 0.990, quantize_row_to_gguf_q4_0),
        (QuantType::Q4_K, 0.990, quantize_row_to_gguf_q4_k),
        (QuantType::Q5_K, 0.997, quantize_row_to_gguf_q5_k),
        (QuantType::Q6_K, 0.999, quantize_row_to_gguf_q6_k),
    ];

    let mut parity_checks = Vec::new();
    let mut seed_matrices: Vec<(QuantType, Vec<Vec<u8>>)> = Vec::new();

    for (qtype, min_cos_fp32, enc) in specs {
        let mut seed_rows = Vec::with_capacity(p_rows);
        let mut raw_small = Vec::new();
        let mut deq_ref = vec![0.0f32; p_rows];
        let mut deq_buf = vec![0.0f32; p_cols];
        for r in 0..p_rows {
            let rb = enc(&weights_f32[r * p_cols..(r + 1) * p_cols]);
            let _ = dequantize_row_to_f32(qtype, &rb, p_cols, &mut deq_buf);
            deq_ref[r] = f32_dot_row(&deq_buf, &act);
            raw_small.extend_from_slice(&rb);
            seed_rows.push(rb);
        }

        let mut kernel_out = vec![0.0f32; p_rows];
        let _ = quantized_gemv(
            qtype,
            &raw_small,
            p_rows,
            p_cols,
            &act,
            &mut kernel_out,
            None,
            None,
        );

        let st_fp32 = compute_parity_stats(&fp32_ref, &kernel_out);
        parity_checks.push(QuantParityCheck {
            quant: qtype.as_str().to_string(),
            comparison: "kernel_vs_fp32".to_string(),
            passed: st_fp32.cosine_similarity >= min_cos_fp32,
            stats: st_fp32,
            min_cosine_required: min_cos_fp32,
        });

        let st_deq = compute_parity_stats(&deq_ref, &kernel_out);
        parity_checks.push(QuantParityCheck {
            quant: qtype.as_str().to_string(),
            comparison: "kernel_vs_dequant_f32".to_string(),
            passed: st_deq.cosine_similarity >= 0.999,
            stats: st_deq,
            min_cosine_required: 0.999,
        });

        if matches!(
            qtype,
            QuantType::Q4_0 | QuantType::Q8_0 | QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K
        ) {
            if let Ok((packed, stride)) = repack_matrix_bytes(qtype, &raw_small, p_rows, p_cols) {
                let mut pack_out = vec![0.0f32; p_rows];
                let _ = packed_gemv(
                    qtype,
                    &packed,
                    p_rows,
                    p_cols,
                    stride,
                    &act,
                    &mut pack_out,
                    None,
                    None,
                );
                let st_pack = compute_parity_stats(&kernel_out, &pack_out);
                parity_checks.push(QuantParityCheck {
                    quant: qtype.as_str().to_string(),
                    comparison: "pnpu_pack_vs_raw".to_string(),
                    passed: st_pack.cosine_similarity >= 0.99999 && st_pack.max_abs_err <= 1e-3,
                    stats: st_pack,
                    min_cosine_required: 0.99999,
                });
            }
        }
        seed_matrices.push((qtype, seed_rows));
    }

    let all_parity_passed = parity_checks.iter().all(|c| c.passed);

    // Build 2048x2048 DRAM-scale matrices cleanly by tiling the 8 encoded rows.
    let mut decode_gemv = Vec::new();
    for qtype in [
        QuantType::Q8_0,
        QuantType::Q4_0,
        QuantType::Q4_K,
        QuantType::Q5_K,
        QuantType::Q6_K,
    ] {
        let seed = &seed_matrices.iter().find(|(q, _)| *q == qtype).unwrap().1;
        let raw_mat = tile_quantized_rows(seed, GEMV_ROWS);
        let kname = quant_kernel_label_for_cpu(qtype, &hw.cpu);

        decode_gemv.push(bench_quant_gemv_raw(
            qtype,
            "gguf_raw",
            "1x_big",
            kname,
            &raw_mat,
            &act,
            &groups.single_big,
            None,
            warmup,
            measure,
        ));
        if groups.big.len() > 1 {
            decode_gemv.push(bench_quant_gemv_raw(
                qtype,
                "gguf_raw",
                "big_cluster",
                kname,
                &raw_mat,
                &act,
                &groups.big,
                None,
                warmup,
                measure,
            ));
        }
        if matches!(
            qtype,
            QuantType::Q8_0 | QuantType::Q4_0 | QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K
        ) {
            if let Ok((packed_mat, stride)) =
                repack_matrix_bytes(qtype, &raw_mat, GEMV_ROWS, GEMV_COLS)
            {
                let suffix = if hw.cpu.isa.dotprod {
                    "dotprod"
                } else if (hw.cpu.arch == "x86_64" || hw.cpu.arch == "x86") && hw.cpu.x86.avx2 {
                    "avx2"
                } else if hw.cpu.isa.neon {
                    "neon"
                } else {
                    "scalar"
                };
                let pack_kname = match (qtype, suffix) {
                    (QuantType::Q8_0, "dotprod") => "packed_q8_0_dotprod",
                    (QuantType::Q4_0, "dotprod") => "packed_q4_0_dotprod",
                    (QuantType::Q4_K, "dotprod") => "packed_q4_k_dotprod",
                    (QuantType::Q5_K, "dotprod") => "packed_q5_k_dotprod",
                    (QuantType::Q6_K, "dotprod") => "packed_q6_k_dotprod",
                    (QuantType::Q8_0, "avx2") => "packed_q8_0_avx2",
                    (QuantType::Q4_0, "avx2") => "packed_q4_0_avx2",
                    (QuantType::Q4_K, "avx2") => "packed_q4_k_avx2",
                    (QuantType::Q5_K, "avx2") => "packed_q5_k_avx2",
                    (QuantType::Q6_K, "avx2") => "packed_q6_k_avx2",
                    (QuantType::Q8_0, _) => "packed_q8_0_scalar",
                    (QuantType::Q4_0, _) => "packed_q4_0_scalar",
                    (QuantType::Q4_K, _) => "packed_q4_k_scalar",
                    (QuantType::Q5_K, _) => "packed_q5_k_scalar",
                    (QuantType::Q6_K, _) => "packed_q6_k_scalar",
                    _ => kname,
                };
                decode_gemv.push(bench_quant_gemv_packed(
                    qtype,
                    &packed_mat,
                    stride,
                    "1x_big",
                    pack_kname,
                    &act,
                    &groups.single_big,
                    None,
                    warmup,
                    measure,
                ));
                if groups.big.len() > 1 {
                    decode_gemv.push(bench_quant_gemv_packed(
                        qtype,
                        &packed_mat,
                        stride,
                        "big_cluster",
                        pack_kname,
                        &act,
                        &groups.big,
                        None,
                        warmup,
                        measure,
                    ));
                }
            }
        }
    }

    // Measure Prefill GEMM M=32 on Q4_K (big_cluster vs mixed_weighted).
    let mut prefill_gemm = Vec::new();
    let q4k_seed = &seed_matrices
        .iter()
        .find(|(q, _)| *q == QuantType::Q4_K)
        .unwrap()
        .1;
    let q4k_gemm_seed_rows: Vec<Vec<u8>> = q4k_seed
        .iter()
        .enumerate()
        .map(|(r, _)| quantize_row_to_gguf_q4_k(&weights_f32[r * p_cols..r * p_cols + GEMM_K]))
        .collect();
    let q4k_gemm_mat = tile_quantized_rows(&q4k_gemm_seed_rows, GEMM_N);
    let act_m = vec![0.05f32; GEMM_M * GEMM_K];
    let q4k_name = quant_kernel_label_for_cpu(QuantType::Q4_K, &hw.cpu);

    prefill_gemm.push(bench_quant_gemm_raw(
        QuantType::Q4_K,
        "big_cluster",
        q4k_name,
        &q4k_gemm_mat,
        &act_m,
        &groups.big,
        None,
        warmup,
        measure,
    ));
    if !groups.little.is_empty() {
        prefill_gemm.push(bench_quant_gemm_raw(
            QuantType::Q4_K,
            "mixed_weighted",
            q4k_name,
            &q4k_gemm_mat,
            &act_m,
            &groups.mixed_cores,
            Some(&groups.mixed_weights),
            warmup,
            measure,
        ));
    }

    let find_1x = |q: &str, layout: &str| {
        decode_gemv
            .iter()
            .find(|m| m.quant == q && m.layout == layout && m.config_name == "1x_big")
            .map(|m| m.gops)
    };
    let q4_k_pack_speedup = find_1x("Q4_K", "gguf_raw")
        .zip(find_1x("Q4_K", "pnpu_pack"))
        .filter(|(r, _)| *r > 0.0)
        .map(|(r, p)| p / r);
    let q5_k_pack_speedup = find_1x("Q5_K", "gguf_raw")
        .zip(find_1x("Q5_K", "pnpu_pack"))
        .filter(|(r, _)| *r > 0.0)
        .map(|(r, p)| p / r);
    let q6_k_pack_speedup = find_1x("Q6_K", "gguf_raw")
        .zip(find_1x("Q6_K", "pnpu_pack"))
        .filter(|(r, _)| *r > 0.0)
        .map(|(r, p)| p / r);
    let q8_0_pack_speedup = find_1x("Q8_0", "gguf_raw")
        .zip(find_1x("Q8_0", "pnpu_pack"))
        .filter(|(r, _)| *r > 0.0)
        .map(|(r, p)| p / r);

    let hw_after = HardwareProfile::collect();
    let thermal_after = ThermalSnapshot::from_profile(&hw_after.thermal);

    QuantBenchmarkReport {
        soc_model: hw.system.soc_model.clone(),
        dotprod_hw_enabled: hw.cpu.isa.dotprod,
        warmup_ms,
        measure_ms,
        thermal_before,
        thermal_after,
        all_parity_passed,
        q4_k_pack_speedup,
        q5_k_pack_speedup,
        q6_k_pack_speedup,
        q8_0_pack_speedup,
        parity_checks,
        decode_gemv,
        prefill_gemm,
    }
}

#[allow(clippy::too_many_arguments)]
fn bench_quant_gemv_raw(
    qtype: QuantType,
    layout: &str,
    config_name: &str,
    kernel_name: &str,
    raw_mat: &[u8],
    act: &[f32],
    cores: &[usize],
    weights: Option<&[u32]>,
    warmup: Duration,
    measure: Duration,
) -> QuantKernelBenchmark {
    let mut out = vec![0.0f32; GEMV_ROWS];
    let pool = ClusterPool::new(cores);
    let warm_start = Instant::now();
    while warm_start.elapsed() < warmup {
        let _ = quantized_gemv(
            qtype,
            raw_mat,
            GEMV_ROWS,
            GEMV_COLS,
            act,
            &mut out,
            Some(&pool),
            weights,
        );
        black_box(out[0]);
    }
    let start = Instant::now();
    let mut iters = 0u64;
    while start.elapsed() < measure || iters < 3 {
        let _ = quantized_gemv(
            qtype,
            raw_mat,
            GEMV_ROWS,
            GEMV_COLS,
            act,
            &mut out,
            Some(&pool),
            weights,
        );
        black_box(out[0]);
        iters += 1;
    }
    let secs = start.elapsed().as_secs_f64().max(1e-6);
    let ops = (iters as f64) * 2.0 * (GEMV_ROWS as f64) * (GEMV_COLS as f64);
    let bytes = (iters as f64) * (raw_mat.len() as f64);
    QuantKernelBenchmark {
        quant: qtype.as_str().to_string(),
        layout: layout.to_string(),
        config_name: config_name.to_string(),
        kernel_name: kernel_name.to_string(),
        m_rows: 1,
        rows: GEMV_ROWS,
        cols: GEMV_COLS,
        weight_bytes: raw_mat.len(),
        affinity: pool.affinity_stats(),
        iterations: iters,
        elapsed_ms: secs * 1000.0,
        gops: (ops / secs) / 1e9,
        eff_weight_gbs: (bytes / secs) / 1e9,
    }
}

#[allow(clippy::too_many_arguments)]
fn bench_quant_gemv_packed(
    qtype: QuantType,
    packed_mat: &[u8],
    row_stride: usize,
    config_name: &str,
    kernel_name: &str,
    act: &[f32],
    cores: &[usize],
    weights: Option<&[u32]>,
    warmup: Duration,
    measure: Duration,
) -> QuantKernelBenchmark {
    let mut out = vec![0.0f32; GEMV_ROWS];
    let pool = ClusterPool::new(cores);
    let _ = packed_row_stride(qtype, GEMV_COLS);
    let warm_start = Instant::now();
    while warm_start.elapsed() < warmup {
        let _ = packed_gemv(
            qtype,
            packed_mat,
            GEMV_ROWS,
            GEMV_COLS,
            row_stride,
            act,
            &mut out,
            Some(&pool),
            weights,
        );
        black_box(out[0]);
    }
    let start = Instant::now();
    let mut iters = 0u64;
    while start.elapsed() < measure || iters < 3 {
        let _ = packed_gemv(
            qtype,
            packed_mat,
            GEMV_ROWS,
            GEMV_COLS,
            row_stride,
            act,
            &mut out,
            Some(&pool),
            weights,
        );
        black_box(out[0]);
        iters += 1;
    }
    let secs = start.elapsed().as_secs_f64().max(1e-6);
    let ops = (iters as f64) * 2.0 * (GEMV_ROWS as f64) * (GEMV_COLS as f64);
    let bytes = (iters as f64) * (packed_mat.len() as f64);
    QuantKernelBenchmark {
        quant: qtype.as_str().to_string(),
        layout: "pnpu_pack".to_string(),
        config_name: config_name.to_string(),
        kernel_name: kernel_name.to_string(),
        m_rows: 1,
        rows: GEMV_ROWS,
        cols: GEMV_COLS,
        weight_bytes: packed_mat.len(),
        affinity: pool.affinity_stats(),
        iterations: iters,
        elapsed_ms: secs * 1000.0,
        gops: (ops / secs) / 1e9,
        eff_weight_gbs: (bytes / secs) / 1e9,
    }
}

#[allow(clippy::too_many_arguments)]
fn bench_quant_gemm_raw(
    qtype: QuantType,
    config_name: &str,
    kernel_name: &str,
    raw_mat: &[u8],
    act_m: &[f32],
    cores: &[usize],
    weights: Option<&[u32]>,
    warmup: Duration,
    measure: Duration,
) -> QuantKernelBenchmark {
    let mut out_m = vec![0.0f32; GEMM_M * GEMM_N];
    let pool = ClusterPool::new(cores);
    let warm_start = Instant::now();
    while warm_start.elapsed() < warmup {
        let _ = quantized_gemm(
            qtype,
            raw_mat,
            GEMM_N,
            GEMM_K,
            act_m,
            GEMM_M,
            &mut out_m,
            Some(&pool),
            weights,
        );
        black_box(out_m[0]);
    }
    let start = Instant::now();
    let mut iters = 0u64;
    while start.elapsed() < measure || iters < 3 {
        let _ = quantized_gemm(
            qtype,
            raw_mat,
            GEMM_N,
            GEMM_K,
            act_m,
            GEMM_M,
            &mut out_m,
            Some(&pool),
            weights,
        );
        black_box(out_m[0]);
        iters += 1;
    }
    let secs = start.elapsed().as_secs_f64().max(1e-6);
    let ops = (iters as f64) * 2.0 * (GEMM_M as f64) * (GEMM_N as f64) * (GEMM_K as f64);
    let bytes = (iters as f64) * (raw_mat.len() as f64);
    QuantKernelBenchmark {
        quant: qtype.as_str().to_string(),
        layout: "gguf_raw".to_string(),
        config_name: config_name.to_string(),
        kernel_name: kernel_name.to_string(),
        m_rows: GEMM_M,
        rows: GEMM_N,
        cols: GEMM_K,
        weight_bytes: raw_mat.len(),
        affinity: pool.affinity_stats(),
        iterations: iters,
        elapsed_ms: secs * 1000.0,
        gops: (ops / secs) / 1e9,
        eff_weight_gbs: (bytes / secs) / 1e9,
    }
}

/// Format Phase 4 numerical parity & GFLOPS/GB/s kernel benchmark report.
pub fn format_quant_bench_text(r: &QuantBenchmarkReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "=== PocketNPU Phase 4 Quantized Kernels & .pnpu-pack ==="
    );
    let _ = writeln!(
        out,
        "SoC: {} | dotprod_hw={} | parity={}",
        r.soc_model.as_deref().unwrap_or("unknown"),
        r.dotprod_hw_enabled,
        if r.all_parity_passed {
            "ALL PASS"
        } else {
            "FAIL"
        }
    );
    let _ = writeln!(
        out,
        "Thermal before -> after: max_temp={} -> {}\n",
        r.thermal_before
            .max_sysfs_temp_c
            .map(|c| format!("{c:.1}C"))
            .unwrap_or_else(|| "n/a".into()),
        r.thermal_after
            .max_sysfs_temp_c
            .map(|c| format!("{c:.1}C"))
            .unwrap_or_else(|| "n/a".into()),
    );

    let _ = writeln!(out, "[Numerical Error Bounds (cols=2048)]");
    for c in &r.parity_checks {
        let _ = writeln!(
            out,
            "  {:<5} {:<22} | cos={:.6} (min {:.4}) | rms={:.4} max={:.4} -> {}",
            c.quant,
            c.comparison,
            c.stats.cosine_similarity,
            c.min_cosine_required,
            c.stats.rms_err,
            c.stats.max_abs_err,
            if c.passed { "PASS" } else { "FAIL" }
        );
    }

    let _ = writeln!(out, "\n[Decode GEMV M=1 (2048x2048 weights)]");
    for m in &r.decode_gemv {
        let _ = writeln!(
            out,
            "  {:<5} {:<9} {:<12} [{}] | pinned={} | {:>5.2} GOPS | eff_bw={:>5.2} GB/s | {:.2} MiB | iters={}",
            m.quant,
            m.layout,
            m.config_name,
            m.kernel_name,
            m.affinity.pinned_workers,
            m.gops,
            m.eff_weight_gbs,
            m.weight_bytes as f64 / (1024.0 * 1024.0),
            m.iterations
        );
    }

    if !r.prefill_gemm.is_empty() {
        let _ = writeln!(
            out,
            "\n[Prefill GEMM M={} x K={} x N={}]",
            GEMM_M, GEMM_K, GEMM_N
        );
        for m in &r.prefill_gemm {
            let _ = writeln!(
                out,
                "  {:<5} {:<15} [{}] | pinned={} | {:>5.2} GFLOPS | iters={}",
                m.quant,
                m.config_name,
                m.kernel_name,
                m.affinity.pinned_workers,
                m.gops,
                m.iterations
            );
        }
    }

    let _ = writeln!(
        out,
        "\n[.pnpu-pack Sidecar Speedup (1x_big)] Q4_K={} | Q5_K={} | Q6_K={} | Q8_0={}",
        r.q4_k_pack_speedup
            .map(|v| format!("{v:.2}x"))
            .unwrap_or_else(|| "n/a".into()),
        r.q5_k_pack_speedup
            .map(|v| format!("{v:.2}x"))
            .unwrap_or_else(|| "n/a".into()),
        r.q6_k_pack_speedup
            .map(|v| format!("{v:.2}x"))
            .unwrap_or_else(|| "n/a".into()),
        r.q8_0_pack_speedup
            .map(|v| format!("{v:.2}x"))
            .unwrap_or_else(|| "n/a".into()),
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use pocketnpu_hw::accel::AcceleratorProfile;
    use pocketnpu_hw::cpu::{ArmIsaFeatures, CpuCluster, CpuProfile};
    use pocketnpu_hw::memory::MemoryProfile;
    use pocketnpu_hw::thermal::ThermalProfile;
    use pocketnpu_hw::SystemIdentity;

    #[test]
    fn four_row_projection_matches_sequential_decode_exactly() {
        for n in [3, 16, 41, 63, 128, 1536] {
            let vector = |offset: usize| {
                (0..n)
                    .map(|i| ((i * 13 + offset) % 97) as f32 * 0.013 - 0.4)
                    .collect::<Vec<_>>()
            };
            let b = vector(31);
            let rows = [vector(0), vector(1), vector(2), vector(3)];
            let expected = rows.each_ref().map(|row| f32_dot_row(row, &b));
            assert_eq!(
                f32_dot_row_4m(&rows[0], &rows[1], &rows[2], &rows[3], &b),
                expected
            );
        }
    }

    #[test]
    fn dot_kernels_match_scalar_reference() {
        let a: Vec<i8> = (0..133).map(|i| ((i % 73) as i8) - 36).collect();
        let b: Vec<i8> = (0..133).map(|i| ((i % 59) as i8) - 29).collect();
        assert_eq!(i8_dot_row(&a, &b), i8_dot_row_scalar(&a, &b));

        let fa: Vec<f32> = (0..133).map(|i| (i as f32) * 0.25 - 10.0).collect();
        let fb: Vec<f32> = (0..133).map(|i| ((i % 17) as f32) * 0.5 - 4.0).collect();
        assert!((f32_dot_row(&fa, &fb) - f32_dot_row_scalar(&fa, &fb)).abs() < 1e-3);
    }

    fn sample_test_hw() -> HardwareProfile {
        HardwareProfile {
            system: SystemIdentity {
                os: "test".into(),
                arch: "test".into(),
                kernel_release: None,
                device_model: None,
                soc_model: Some("TEST".into()),
                board_platform: None,
                android_release: None,
                android_sdk: None,
                selinux_mode: None,
                euid: None,
            },
            cpu: CpuProfile {
                arch: "test".into(),
                vendor: None,
                brand: None,
                logical_cores: 4,
                clusters: vec![
                    CpuCluster {
                        cluster_id: 1,
                        microarch: "Big".into(),
                        core_ids: vec![2, 3],
                        capacity_per_core: Some(1024),
                        max_freq_khz: Some(2_200_000),
                        role: ClusterRole::Big,
                    },
                    CpuCluster {
                        cluster_id: 0,
                        microarch: "Little".into(),
                        core_ids: vec![0, 1],
                        capacity_per_core: Some(439),
                        max_freq_khz: Some(1_800_000),
                        role: ClusterRole::Little,
                    },
                ],
                cores: Vec::new(),
                isa: ArmIsaFeatures::default(),
                x86: pocketnpu_hw::cpu::X86IsaFeatures::default(),
                riscv: pocketnpu_hw::cpu::RiscvIsaFeatures::default(),
            },
            memory: MemoryProfile {
                total_kib: 1024,
                free_kib: 512,
                available_kib: 512,
                buffers_kib: 0,
                cached_kib: 0,
                mlocked_kib: 0,
                swap_total_kib: 0,
                swap_free_kib: 0,
                swaps: Vec::new(),
                safe_model_budget_kib: 256,
            },
            storage: Vec::new(),
            usb_otg_mounts: Vec::new(),
            thermal: ThermalProfile {
                sysfs_accessible: false,
                zones: Vec::new(),
                ndk_thermal_status: None,
                ndk_headroom_10s: None,
            },
            accel: AcceleratorProfile {
                device_nodes: Vec::new(),
                public_libraries: Vec::new(),
                vulkan_available: false,
                vulkan_instance_api_version: None,
                vulkan_device: None,
                opencl_available: false,
                opencl_device_name: None,
                opencl_version: None,
                opencl_fp16_support: false,
                cuda_available: false,
                rocm_available: false,
                metal_available: false,
                openvino_available: false,
                dsp_rpc_loadable: false,
                qnn_dsp_loadable: false,
                qnn_htp_loadable: false,
                hexagon_version_hint: None,
                libraries: Vec::new(),
            },
        }
    }

    #[test]
    fn quick_host_benchmark_produces_valid_calibration() {
        let hw = sample_test_hw();
        let cfg = BenchConfig {
            run_memcpy: true,
            run_gemv: true,
            run_dotprod: true,
            run_gemm: true,
            warmup_ms: 10,
            measure_ms: 20,
        };
        let rep = run_benchmarks(&hw, &cfg);
        assert!(!rep.memcpy.is_empty());
        assert!(!rep.f32_gemv.is_empty());
        assert!(!rep.i8_dotprod_gemv.is_empty());
        assert!(!rep.f32_gemm.is_empty());
        assert!(rep.calibration.best_memcpy_gib_s.unwrap_or(0.0) > 0.0);
        assert!(rep.calibration.recommended_big_little_ratio.is_some());
    }

    #[test]
    fn quick_quant_benchmark_verifies_parity_and_pack_speedup() {
        let hw = sample_test_hw();
        let rep = run_quant_benchmarks(&hw, 5, 10);
        let failed: Vec<_> = rep.parity_checks.iter().filter(|c| !c.passed).collect();
        assert!(rep.all_parity_passed, "failed parity checks: {failed:#?}");
        assert!(!rep.decode_gemv.is_empty());
        assert!(!rep.prefill_gemm.is_empty());
        assert!(rep.q4_k_pack_speedup.unwrap_or(0.0) > 0.0);
        assert!(rep.q5_k_pack_speedup.unwrap_or(0.0) > 0.0);
        assert!(rep.q6_k_pack_speedup.unwrap_or(0.0) > 0.0);
        assert!(rep.q8_0_pack_speedup.unwrap_or(0.0) > 0.0);
        let text = format_quant_bench_text(&rep);
        assert!(text.contains("ALL PASS"));
    }
}
