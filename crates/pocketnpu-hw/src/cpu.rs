//! CPU topology, ARM64 microarchitecture identification, and ISA feature probing.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::Serialize;

/// Reference capacity scale maximum defined by Linux Energy-Aware Scheduling (EAS).
pub const ARM_CPU_CAPACITY_SCALE: u32 = 1024;

/// Detected ARM/CPU SIMD and matrix extension support.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ArmIsaFeatures {
    pub neon: bool,
    pub fp16: bool,
    pub dotprod: bool,
    pub i8mm: bool,
    pub bf16: bool,
    pub sve: bool,
    pub atomics: bool,
    pub rdm: bool,
    pub aes: bool,
    pub sha2: bool,
    pub raw_flags: Vec<String>,
}

/// Detected x86/x86-64 vector and matrix ISA extensions.
#[derive(Debug, Clone, Default, Serialize)]
pub struct X86IsaFeatures {
    pub sse42: bool,
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    pub avx512f: bool,
    pub avx512vnni: bool,
    pub amx_tile: bool,
}

/// Detected RISC-V vector & bitmanip extensions.
#[derive(Debug, Clone, Default, Serialize)]
pub struct RiscvIsaFeatures {
    pub rvv: bool,
    pub zba: bool,
    pub zbb: bool,
}

/// Microarchitectural cluster classification for heterogeneous ARM SoCs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ClusterRole {
    Big,
    Mid,
    Little,
    Uniform,
}

impl ClusterRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            ClusterRole::Big => "big",
            ClusterRole::Mid => "mid",
            ClusterRole::Little => "little",
            ClusterRole::Uniform => "uniform",
        }
    }
}

/// Per-core topology record parsed from `/proc/cpuinfo` and sysfs.
#[derive(Debug, Clone, Serialize)]
pub struct CpuCoreInfo {
    pub id: usize,
    pub cluster_id: usize,
    pub implementer: Option<u32>,
    pub part: Option<u32>,
    pub microarch: String,
    pub capacity: Option<u32>,
    pub min_freq_khz: Option<u64>,
    pub max_freq_khz: Option<u64>,
    pub current_governor: Option<String>,
}

/// Aggregated physical CPU cluster (e.g., Kryo 660 Gold vs Silver).
#[derive(Debug, Clone, Serialize)]
pub struct CpuCluster {
    pub cluster_id: usize,
    pub microarch: String,
    pub core_ids: Vec<usize>,
    pub capacity_per_core: Option<u32>,
    pub max_freq_khz: Option<u64>,
    pub role: ClusterRole,
}

/// Complete CPU profile for the host or device.
#[derive(Debug, Clone, Serialize)]
pub struct CpuProfile {
    pub arch: String,
    pub vendor: Option<String>,
    pub brand: Option<String>,
    pub logical_cores: usize,
    pub clusters: Vec<CpuCluster>,
    pub cores: Vec<CpuCoreInfo>,
    pub isa: ArmIsaFeatures,
    pub x86: X86IsaFeatures,
    pub riscv: RiscvIsaFeatures,
}

/// Probe live CPU topology and instruction-set features across ARM64, x86-64, RISC-V, Windows, Linux & macOS.
pub fn probe_cpu() -> CpuProfile {
    let arch = std::env::consts::ARCH.to_string();
    let cpuinfo = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let (mut cores, mut isa, mut riscv, linux_vendor, linux_brand) =
        parse_proc_cpuinfo_extended(&cpuinfo);
    let mut x86 = X86IsaFeatures::default();

    let (cpuid_vendor, cpuid_brand) = probe_host_vendor_brand();
    let vendor = linux_vendor.or(cpuid_vendor);
    let brand = linux_brand.or(cpuid_brand);

    let allowed = allowed_core_ids();
    if let Some(ids) = allowed.as_deref() {
        cores.retain(|core| ids.binary_search(&core.id).is_ok());
    }
    if cores.is_empty() {
        let count = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let default_microarch = brand
            .as_deref()
            .unwrap_or(if cfg!(target_os = "macos") && arch == "aarch64" {
                "Apple Silicon"
            } else {
                "unknown"
            })
            .to_string();
        for id in allowed.unwrap_or_else(|| (0..count).collect()) {
            cores.push(CpuCoreInfo {
                id,
                cluster_id: 0,
                implementer: None,
                part: None,
                microarch: default_microarch.clone(),
                capacity: None,
                min_freq_khz: None,
                max_freq_khz: None,
                current_governor: None,
            });
        }
    }
    enrich_cores_from_sysfs(&mut cores);

    enrich_isa_runtime(&mut isa, &mut x86, &mut riscv);
    let clusters = build_clusters(&cores);

    CpuProfile {
        arch,
        vendor,
        brand,
        logical_cores: cores.len(),
        clusters,
        cores,
        isa,
        x86,
        riscv,
    }
}

/// The thread creating the worker pool can have a narrower CPU set than
/// the machine. Preserve the kernel's logical IDs even on sparse cpusets.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn allowed_core_ids() -> Option<Vec<usize>> {
    let mut mask = std::mem::MaybeUninit::<libc::cpu_set_t>::zeroed();
    // SAFETY: the kernel receives the full, writable, zeroed cpu_set_t.
    let set = unsafe {
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), mask.as_mut_ptr())
            != 0
        {
            return None;
        }
        mask.assume_init()
    };
    let ids: Vec<_> = (0..std::mem::size_of::<libc::cpu_set_t>() * 8)
        .filter(|&i| unsafe { libc::CPU_ISSET(i, &set) })
        .collect();
    (!ids.is_empty()).then_some(ids)
}

#[cfg(windows)]
fn allowed_core_ids() -> Option<Vec<usize>> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn GetProcessAffinityMask(
            process: *mut std::ffi::c_void,
            allowed: *mut usize,
            system: *mut usize,
        ) -> i32;
    }
    let (mut allowed, mut system) = (0usize, 0usize);
    // SAFETY: both output words live for the entire call.
    if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut allowed, &mut system) } == 0
        || allowed == 0
    {
        return None;
    }
    Some(
        (0..usize::BITS as usize)
            .filter(|&i| allowed & (1usize << i) != 0)
            .collect(),
    )
}

#[cfg(not(any(windows, target_os = "linux", target_os = "android")))]
fn allowed_core_ids() -> Option<Vec<usize>> {
    None
}

#[cfg(test)]
#[test]
fn live_clusters_use_allowed_cpu_ids() {
    let profile = probe_cpu();
    assert!(!profile.cores.is_empty());
    let mut used: Vec<_> = profile
        .clusters
        .iter()
        .flat_map(|c| c.core_ids.iter().copied())
        .collect();
    used.sort_unstable();
    let mut expected: Vec<_> = profile.cores.iter().map(|c| c.id).collect();
    expected.sort_unstable();
    assert_eq!(expected, used);
    if let Some(ids) = allowed_core_ids() {
        assert!(used.iter().all(|id| ids.contains(id)));
    }
}

/// Parse Linux/Android `/proc/cpuinfo` into per-core metadata and ARM ISA flags.
pub fn parse_proc_cpuinfo(text: &str) -> (Vec<CpuCoreInfo>, ArmIsaFeatures) {
    let (cores, isa, _, _, _) = parse_proc_cpuinfo_extended(text);
    (cores, isa)
}

fn parse_proc_cpuinfo_extended(
    text: &str,
) -> (
    Vec<CpuCoreInfo>,
    ArmIsaFeatures,
    RiscvIsaFeatures,
    Option<String>,
    Option<String>,
) {
    let mut cores = Vec::new();
    let mut isa = ArmIsaFeatures::default();
    let mut riscv = RiscvIsaFeatures::default();
    let mut linux_vendor: Option<String> = None;
    let mut linux_brand: Option<String> = None;

    let mut cur_id: Option<usize> = None;
    let mut cur_impl: Option<u32> = None;
    let mut cur_part: Option<u32> = None;
    let mut cur_model_name: Option<String> = None;
    let mut cur_mhz: Option<u64> = None;

    let flush = |cores: &mut Vec<CpuCoreInfo>,
                 id: Option<usize>,
                 implementer: Option<u32>,
                 part: Option<u32>,
                 model_name: Option<String>,
                 mhz: Option<u64>| {
        if let Some(core_id) = id {
            let arm_name = lookup_arm_microarch(implementer, part);
            let microarch = if arm_name != "unknown" {
                arm_name.to_string()
            } else {
                model_name.unwrap_or_else(|| "unknown".to_string())
            };
            cores.push(CpuCoreInfo {
                id: core_id,
                cluster_id: 0,
                implementer,
                part,
                microarch,
                capacity: None,
                min_freq_khz: None,
                max_freq_khz: mhz.map(|m| m.saturating_mul(1000)),
                current_governor: None,
            });
        }
    };

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            flush(
                &mut cores,
                cur_id.take(),
                cur_impl.take(),
                cur_part.take(),
                cur_model_name.take(),
                cur_mhz.take(),
            );
            continue;
        }
        let Some((key_raw, val_raw)) = trimmed.split_once(':') else {
            continue;
        };
        let key = key_raw.trim();
        let val = val_raw.trim();

        match key {
            "processor" => {
                if cur_id.is_some() {
                    flush(
                        &mut cores,
                        cur_id.take(),
                        cur_impl.take(),
                        cur_part.take(),
                        cur_model_name.take(),
                        cur_mhz.take(),
                    );
                }
                cur_id = val.parse::<usize>().ok();
            }
            "CPU implementer" => cur_impl = parse_hex_or_dec(val),
            "CPU part" => cur_part = parse_hex_or_dec(val),
            "vendor_id" if linux_vendor.is_none() => linux_vendor = Some(val.to_string()),
            "model name" => {
                if linux_brand.is_none() {
                    linux_brand = Some(val.to_string());
                }
                cur_model_name = Some(val.to_string());
            }
            "cpu MHz" => {
                cur_mhz = val.parse::<f64>().ok().map(|f| f.max(0.0) as u64);
            }
            "isa" => {
                let low = val.to_ascii_lowercase();
                if low.contains("_v") || low.ends_with('v') {
                    riscv.rvv = true;
                }
                if low.contains("_zba") {
                    riscv.zba = true;
                }
                if low.contains("_zbb") {
                    riscv.zbb = true;
                }
            }
            "Features" | "flags" if isa.raw_flags.is_empty() => {
                for flag in val.split_whitespace() {
                    isa.raw_flags.push(flag.to_string());
                    match flag {
                        "asimd" | "neon" => isa.neon = true,
                        "fphp" | "asimdhp" => isa.fp16 = true,
                        "asimddp" => isa.dotprod = true,
                        "i8mm" => isa.i8mm = true,
                        "bf16" => isa.bf16 = true,
                        "sve" => isa.sve = true,
                        "atomics" => isa.atomics = true,
                        "asimdrdm" => isa.rdm = true,
                        "aes" => isa.aes = true,
                        "sha2" => isa.sha2 = true,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    flush(
        &mut cores,
        cur_id,
        cur_impl,
        cur_part,
        cur_model_name,
        cur_mhz,
    );

    (cores, isa, riscv, linux_vendor, linux_brand)
}

fn enrich_cores_from_sysfs(cores: &mut [CpuCoreInfo]) {
    for core in cores.iter_mut() {
        let base = format!("/sys/devices/system/cpu/cpu{}", core.id);
        let base_path = Path::new(&base);
        if !base_path.exists() {
            continue;
        }
        if let Some(cluster_id) = read_sysfs_u64(&base_path.join("topology/cluster_id")) {
            core.cluster_id = cluster_id as usize;
        } else if let Some(pkg) = read_sysfs_u64(&base_path.join("topology/physical_package_id")) {
            core.cluster_id = pkg as usize;
        }
        core.capacity = read_sysfs_u64(&base_path.join("cpu_capacity"))
            .or_else(|| read_sysfs_u64(&base_path.join("topology/core_capacity")))
            .map(|v| (v as u32).min(ARM_CPU_CAPACITY_SCALE));
        core.min_freq_khz = read_sysfs_u64(&base_path.join("cpufreq/cpuinfo_min_freq"));
        core.max_freq_khz = read_sysfs_u64(&base_path.join("cpufreq/cpuinfo_max_freq"));
        core.current_governor = fs::read_to_string(base_path.join("cpufreq/scaling_governor"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
    }
}

fn enrich_isa_runtime(
    isa: &mut ArmIsaFeatures,
    x86: &mut X86IsaFeatures,
    riscv: &mut RiscvIsaFeatures,
) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            isa.neon = true;
        }
        if std::arch::is_aarch64_feature_detected!("fp16") {
            isa.fp16 = true;
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            isa.dotprod = true;
        }
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            isa.i8mm = true;
        }
        if std::arch::is_aarch64_feature_detected!("bf16") {
            isa.bf16 = true;
        }
        if std::arch::is_aarch64_feature_detected!("sve") {
            isa.sve = true;
        }
        if std::arch::is_aarch64_feature_detected!("rdm") {
            isa.rdm = true;
        }
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        x86.sse42 = std::arch::is_x86_feature_detected!("sse4.2");
        x86.avx2 = std::arch::is_x86_feature_detected!("avx2");
        x86.fma = std::arch::is_x86_feature_detected!("fma");
        x86.f16c = std::arch::is_x86_feature_detected!("f16c");
        x86.avx512f = std::arch::is_x86_feature_detected!("avx512f");
        x86.avx512vnni = std::arch::is_x86_feature_detected!("avx512vnni");
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = isa;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
    let _ = x86;
    let _ = riscv;
}

#[cfg(target_arch = "x86_64")]
fn probe_host_vendor_brand() -> (Option<String>, Option<String>) {
    use core::arch::x86_64::__cpuid;
    let r0 = __cpuid(0);
    let mut vendor_bytes = [0u8; 12];
    vendor_bytes[0..4].copy_from_slice(&r0.ebx.to_le_bytes());
    vendor_bytes[4..8].copy_from_slice(&r0.edx.to_le_bytes());
    vendor_bytes[8..12].copy_from_slice(&r0.ecx.to_le_bytes());
    let vendor = String::from_utf8(vendor_bytes.to_vec())
        .ok()
        .map(|s| s.trim_matches('\0').trim().to_string())
        .filter(|s| !s.is_empty());

    let ext = __cpuid(0x8000_0000);
    let brand = if ext.eax >= 0x8000_0004 {
        let mut raw = Vec::with_capacity(48);
        for leaf in [0x8000_0002u32, 0x8000_0003, 0x8000_0004] {
            let r = __cpuid(leaf);
            raw.extend_from_slice(&r.eax.to_le_bytes());
            raw.extend_from_slice(&r.ebx.to_le_bytes());
            raw.extend_from_slice(&r.ecx.to_le_bytes());
            raw.extend_from_slice(&r.edx.to_le_bytes());
        }
        String::from_utf8_lossy(&raw)
            .trim_matches('\0')
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .pipe_non_empty()
    } else {
        None
    };
    (vendor, brand)
}

#[cfg(not(target_arch = "x86_64"))]
fn probe_host_vendor_brand() -> (Option<String>, Option<String>) {
    (None, None)
}

#[cfg(target_arch = "x86_64")]
trait StringPipeExt {
    fn pipe_non_empty(self) -> Option<String>;
}

#[cfg(target_arch = "x86_64")]
impl StringPipeExt for String {
    fn pipe_non_empty(self) -> Option<String> {
        if self.is_empty() {
            None
        } else {
            Some(self)
        }
    }
}

/// Group CPU cores into clusters ordered by performance (highest capacity/frequency first).
pub fn build_clusters(cores: &[CpuCoreInfo]) -> Vec<CpuCluster> {
    let mut grouped: BTreeMap<(usize, String), Vec<&CpuCoreInfo>> = BTreeMap::new();
    for core in cores {
        grouped
            .entry((core.cluster_id, core.microarch.clone()))
            .or_default()
            .push(core);
    }

    let mut clusters: Vec<CpuCluster> = grouped
        .into_iter()
        .map(|((cluster_id, microarch), group)| {
            let core_ids = group.iter().map(|c| c.id).collect();
            let capacity_per_core = group.iter().filter_map(|c| c.capacity).max();
            let max_freq_khz = group.iter().filter_map(|c| c.max_freq_khz).max();
            CpuCluster {
                cluster_id,
                microarch,
                core_ids,
                capacity_per_core,
                max_freq_khz,
                role: ClusterRole::Uniform,
            }
        })
        .collect();

    // Sort highest-capability cluster first so index 0 is the primary decode cluster.
    clusters.sort_by(|a, b| {
        let score_a = a
            .capacity_per_core
            .map(|c| c as u64)
            .or(a.max_freq_khz)
            .unwrap_or(0);
        let score_b = b
            .capacity_per_core
            .map(|c| c as u64)
            .or(b.max_freq_khz)
            .unwrap_or(0);
        score_b
            .cmp(&score_a)
            .then_with(|| a.cluster_id.cmp(&b.cluster_id))
    });

    // Only mark big/mid/little when clusters actually differ in capability,
    // frequency, or microarchitecture. Virtualized/CCX topologies (e.g., WSL2)
    // expose per-core cluster IDs with identical capacity and no max freq.
    let heterogeneous = clusters.len() > 1
        && clusters.iter().any(|c| {
            c.capacity_per_core != clusters[0].capacity_per_core
                || c.max_freq_khz != clusters[0].max_freq_khz
                || c.microarch != clusters[0].microarch
        });

    if heterogeneous {
        match clusters.len() {
            0 | 1 => {}
            2 => {
                clusters[0].role = ClusterRole::Big;
                clusters[1].role = ClusterRole::Little;
            }
            n => {
                clusters[0].role = ClusterRole::Big;
                for mid in &mut clusters[1..(n - 1)] {
                    mid.role = ClusterRole::Mid;
                }
                clusters[n - 1].role = ClusterRole::Little;
            }
        }
    }

    clusters
}

fn read_sysfs_u64(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

fn parse_hex_or_dec(val: &str) -> Option<u32> {
    if let Some(hex) = val.strip_prefix("0x").or_else(|| val.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else {
        val.parse::<u32>().ok()
    }
}

/// Resolve ARM CPU implementer + part ID into a human-readable microarchitecture name.
///
/// Note: Newer Qualcomm SoCs (such as Snapdragon 695 / Kryo 660) use stock ARM cores
/// (`implementer=0x41` with `0xd05` Cortex-A55 and `0xd41` Cortex-A78), whereas older
/// semi-custom Kryo 2xx/3xx/4xx cores report Qualcomm's `implementer=0x51`.
pub fn lookup_arm_microarch(implementer: Option<u32>, part: Option<u32>) -> &'static str {
    match (implementer, part) {
        (Some(0x41), Some(0xd03)) => "ARM Cortex-A53",
        (Some(0x41), Some(0xd04)) => "ARM Cortex-A35",
        (Some(0x41), Some(0xd05)) => "ARM Cortex-A55",
        (Some(0x41), Some(0xd07)) => "ARM Cortex-A57",
        (Some(0x41), Some(0xd08)) => "ARM Cortex-A72",
        (Some(0x41), Some(0xd09)) => "ARM Cortex-A73",
        (Some(0x41), Some(0xd0a)) => "ARM Cortex-A75",
        (Some(0x41), Some(0xd0b)) => "ARM Cortex-A76",
        (Some(0x41), Some(0xd0c)) => "ARM Neoverse-N1",
        (Some(0x41), Some(0xd0d)) => "ARM Cortex-A77",
        (Some(0x41), Some(0xd40)) => "ARM Neoverse-V1",
        (Some(0x41), Some(0xd41)) => "ARM Cortex-A78",
        (Some(0x41), Some(0xd44)) => "ARM Cortex-X1",
        (Some(0x41), Some(0xd46)) => "ARM Cortex-A510",
        (Some(0x41), Some(0xd47)) => "ARM Cortex-A710",
        (Some(0x41), Some(0xd48)) => "ARM Cortex-X2",
        (Some(0x41), Some(0xd49)) => "ARM Neoverse-N2",
        (Some(0x41), Some(0xd4d)) => "ARM Cortex-A715",
        (Some(0x41), Some(0xd4e)) => "ARM Cortex-X3",
        (Some(0x41), Some(0xd80)) => "ARM Cortex-A520",
        (Some(0x41), Some(0xd81)) => "ARM Cortex-A720",
        (Some(0x41), Some(0xd82)) => "ARM Cortex-X4",
        (Some(0x51), Some(p)) => match p {
            0x800 | 0x801 => "Qualcomm Kryo 2xx",
            0x802 | 0x803 => "Qualcomm Kryo 3xx",
            0x804 | 0x805 => "Qualcomm Kryo 4xx",
            _ => "Qualcomm Kryo",
        },
        _ => "unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sm6375_cpuinfo_without_trailing_newline() {
        let sample = "\
processor\t: 0
Features\t: fp asimd aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp
CPU implementer\t: 0x41
CPU part\t: 0xd05

processor\t: 1
CPU implementer\t: 0x41
CPU part\t: 0xd05

processor\t: 6
CPU implementer\t: 0x41
CPU part\t: 0xd41

processor\t: 7
CPU implementer\t: 0x41
CPU part\t: 0xd41";
        let (mut cores, isa) = parse_proc_cpuinfo(sample);
        assert_eq!(cores.len(), 4);
        assert_eq!(cores[3].id, 7);
        assert_eq!(cores[3].microarch, "ARM Cortex-A78");
        assert!(isa.neon);
        assert!(isa.fp16);
        assert!(isa.dotprod);
        assert!(!isa.i8mm);

        for c in &mut cores {
            if c.id >= 6 {
                c.cluster_id = 1;
                c.capacity = Some(ARM_CPU_CAPACITY_SCALE);
                c.max_freq_khz = Some(2_208_000);
            } else {
                c.cluster_id = 0;
                c.capacity = Some(439);
                c.max_freq_khz = Some(1_804_800);
            }
        }

        let clusters = build_clusters(&cores);
        assert_eq!(clusters.len(), 2);
        assert_eq!(clusters[0].role, ClusterRole::Big);
        assert_eq!(clusters[0].microarch, "ARM Cortex-A78");
        assert_eq!(clusters[0].core_ids, vec![6, 7]);
        assert_eq!(clusters[1].role, ClusterRole::Little);
        assert_eq!(clusters[1].microarch, "ARM Cortex-A55");
        assert_eq!(clusters[1].core_ids, vec![0, 1]);
    }

    #[test]
    fn keeps_identical_multi_cluster_cores_uniform() {
        let cores: Vec<CpuCoreInfo> = (0..4)
            .map(|id| CpuCoreInfo {
                id,
                cluster_id: id / 2,
                implementer: None,
                part: None,
                microarch: "13th Gen Intel(R) Core(TM) i5-13450HX".to_string(),
                capacity: Some(ARM_CPU_CAPACITY_SCALE),
                min_freq_khz: None,
                max_freq_khz: None,
                current_governor: None,
            })
            .collect();
        let clusters = build_clusters(&cores);
        assert_eq!(clusters.len(), 2);
        assert!(clusters.iter().all(|c| c.role == ClusterRole::Uniform));
    }
}
