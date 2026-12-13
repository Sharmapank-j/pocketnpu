//! Physical RAM, zRAM/swap detection, and safe model-memory headroom calculation.

#[cfg(any(target_os = "linux", target_os = "android"))]
use std::fs;

use serde::Serialize;

/// Minimum physical RAM reserved for Android OS / LMKD safety (384 MiB).
const ANDROID_LMKD_RESERVE_KIB: u64 = 384 * 1024;

/// Active swap or zRAM backing device entry from `/proc/swaps`.
#[derive(Debug, Clone, Serialize)]
pub struct SwapDevice {
    pub path: String,
    pub kind: String,
    pub size_kib: u64,
    pub used_kib: u64,
    pub priority: i32,
    pub is_zram: bool,
}

/// Host or device physical memory and swap snapshot.
#[derive(Debug, Clone, Serialize)]
pub struct MemoryProfile {
    pub total_kib: u64,
    pub free_kib: u64,
    pub available_kib: u64,
    pub buffers_kib: u64,
    pub cached_kib: u64,
    pub mlocked_kib: u64,
    pub swap_total_kib: u64,
    pub swap_free_kib: u64,
    pub swaps: Vec<SwapDevice>,
    /// Conservative physical memory budget for resident weights + KV cache (excludes zRAM).
    pub safe_model_budget_kib: u64,
}

/// Probe physical memory and swap/zRAM state across Linux/Android, Windows, and macOS.
pub fn probe_memory() -> MemoryProfile {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let meminfo = fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let swaps_raw = fs::read_to_string("/proc/swaps").unwrap_or_default();

        let mut profile = parse_meminfo(&meminfo);
        profile.swaps = parse_proc_swaps(&swaps_raw);
        profile.safe_model_budget_kib = compute_safe_model_budget_kib(profile.available_kib);
        profile
    }
    #[cfg(windows)]
    {
        probe_memory_windows()
    }
    #[cfg(all(not(any(target_os = "linux", target_os = "android")), not(windows)))]
    {
        let _ = fs::metadata("/");
        probe_memory_unix_fallback()
    }
}

#[cfg(windows)]
fn probe_memory_windows() -> MemoryProfile {
    #[repr(C)]
    #[allow(non_snake_case, clippy::upper_case_acronyms)]
    struct MEMORYSTATUSEX {
        dwLength: u32,
        dwMemoryLoad: u32,
        ullTotalPhys: u64,
        ullAvailPhys: u64,
        ullTotalPageFile: u64,
        ullAvailPageFile: u64,
        ullTotalVirtual: u64,
        ullAvailVirtual: u64,
        ullAvailExtendedVirtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MEMORYSTATUSEX) -> i32;
    }

    let mut st = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        dwMemoryLoad: 0,
        ullTotalPhys: 0,
        ullAvailPhys: 0,
        ullTotalPageFile: 0,
        ullAvailPageFile: 0,
        ullTotalVirtual: 0,
        ullAvailVirtual: 0,
        ullAvailExtendedVirtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut st) } != 0;
    if !ok {
        return parse_meminfo("");
    }
    let total_kib = st.ullTotalPhys / 1024;
    let available_kib = st.ullAvailPhys / 1024;
    let swap_total_kib = st.ullTotalPageFile.saturating_sub(st.ullTotalPhys) / 1024;
    let swap_free_kib = st.ullAvailPageFile.saturating_sub(st.ullAvailPhys) / 1024;
    let swaps = if swap_total_kib > 0 {
        vec![SwapDevice {
            path: "pagefile.sys".to_string(),
            kind: "pagefile".to_string(),
            size_kib: swap_total_kib,
            used_kib: swap_total_kib.saturating_sub(swap_free_kib),
            priority: 0,
            is_zram: false,
        }]
    } else {
        Vec::new()
    };

    MemoryProfile {
        total_kib,
        free_kib: available_kib,
        available_kib,
        buffers_kib: 0,
        cached_kib: 0,
        mlocked_kib: 0,
        swap_total_kib,
        swap_free_kib,
        swaps,
        safe_model_budget_kib: compute_safe_model_budget_kib(available_kib),
    }
}

#[cfg(all(not(any(target_os = "linux", target_os = "android")), not(windows)))]
fn probe_memory_unix_fallback() -> MemoryProfile {
    #[cfg(target_os = "macos")]
    {
        use std::ffi::CStr;
        let mut total_bytes: u64 = 0;
        let mut size = std::mem::size_of::<u64>();
        let name = CStr::from_bytes_with_nul(b"hw.memsize\0").unwrap();
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&mut total_bytes as *mut u64).cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && total_bytes > 0 {
            let total_kib = total_bytes / 1024;
            let available_kib = (total_kib * 3) / 4;
            return MemoryProfile {
                total_kib,
                free_kib: available_kib,
                available_kib,
                buffers_kib: 0,
                cached_kib: 0,
                mlocked_kib: 0,
                swap_total_kib: 0,
                swap_free_kib: 0,
                swaps: Vec::new(),
                safe_model_budget_kib: compute_safe_model_budget_kib(available_kib),
            };
        }
    }
    parse_meminfo("")
}

/// Parse `/proc/meminfo` fields in KiB.
pub fn parse_meminfo(text: &str) -> MemoryProfile {
    let mut total_kib = 0;
    let mut free_kib = 0;
    let mut available_kib = 0;
    let mut buffers_kib = 0;
    let mut cached_kib = 0;
    let mut mlocked_kib = 0;
    let mut swap_total_kib = 0;
    let mut swap_free_kib = 0;

    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let value_kib = rest
            .split_whitespace()
            .next()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);

        match key.trim() {
            "MemTotal" => total_kib = value_kib,
            "MemFree" => free_kib = value_kib,
            "MemAvailable" => available_kib = value_kib,
            "Buffers" => buffers_kib = value_kib,
            "Cached" => cached_kib = value_kib,
            "Mlocked" => mlocked_kib = value_kib,
            "SwapTotal" => swap_total_kib = value_kib,
            "SwapFree" => swap_free_kib = value_kib,
            _ => {}
        }
    }

    // Fallback for pre-3.14 Linux kernels that omit MemAvailable.
    if available_kib == 0 {
        available_kib = free_kib
            .saturating_add(buffers_kib)
            .saturating_add(cached_kib);
    }

    MemoryProfile {
        total_kib,
        free_kib,
        available_kib,
        buffers_kib,
        cached_kib,
        mlocked_kib,
        swap_total_kib,
        swap_free_kib,
        swaps: Vec::new(),
        safe_model_budget_kib: compute_safe_model_budget_kib(available_kib),
    }
}

/// Parse `/proc/swaps` to distinguish compressed zRAM from disk swap.
pub fn parse_proc_swaps(text: &str) -> Vec<SwapDevice> {
    let mut devices = Vec::new();
    for line in text.lines().skip(1) {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 5 {
            continue;
        }
        let path = cols[0].to_string();
        let kind = cols[1].to_string();
        let size_kib = cols[2].parse::<u64>().unwrap_or(0);
        let used_kib = cols[3].parse::<u64>().unwrap_or(0);
        let priority = cols[4].parse::<i32>().unwrap_or(0);
        let is_zram = path.contains("zram");
        devices.push(SwapDevice {
            path,
            kind,
            size_kib,
            used_kib,
            priority,
            is_zram,
        });
    }
    devices
}

/// Reserve at least 384 MiB (or 20% of available RAM if larger) for OS/LMKD safety.
pub fn compute_safe_model_budget_kib(available_kib: u64) -> u64 {
    if available_kib == 0 {
        return 0;
    }
    let reserve_kib = ANDROID_LMKD_RESERVE_KIB.max(available_kib / 5);
    available_kib.saturating_sub(reserve_kib)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sm6375_meminfo_and_zram_swaps() {
        let meminfo = "\
MemTotal:        5567608 kB
MemFree:         1405080 kB
MemAvailable:    3285488 kB
Buffers:            3852 kB
Cached:          1884988 kB
Mlocked:           65536 kB
SwapTotal:       6291452 kB
SwapFree:        5068028 kB
";
        let swaps = "\
Filename\t\t\t\tType\t\tSize\tUsed\tPriority
/dev/block/zram0                        partition\t6291452\t1223424\t-2
";
        let mut p = parse_meminfo(meminfo);
        p.swaps = parse_proc_swaps(swaps);

        assert_eq!(p.total_kib, 5_567_608);
        assert_eq!(p.available_kib, 3_285_488);
        assert_eq!(p.buffers_kib, 3_852);
        assert_eq!(p.mlocked_kib, 65_536);
        assert_eq!(p.swaps.len(), 1);
        assert!(p.swaps[0].is_zram);
        assert_eq!(p.swaps[0].used_kib, 1_223_424);
        // 3,285,488 KiB (~3.13 GiB) minus 20% reserve (~657 MiB) = ~2.5 GiB safe budget
        assert!(p.safe_model_budget_kib > 2_400_000 && p.safe_model_budget_kib < 2_700_000);
    }

    #[test]
    fn enforces_384_mib_lmkd_floor_and_buffers_fallback() {
        let legacy_meminfo = "\
MemTotal:         786432 kB
MemFree:          200000 kB
Buffers:           50000 kB
Cached:           250000 kB
";
        let p = parse_meminfo(legacy_meminfo);
        assert_eq!(p.available_kib, 500_000);
        // 500,000 KiB available -> 384 MiB (393,216 KiB) floor leaves 106,784 KiB budget.
        assert_eq!(p.safe_model_budget_kib, 500_000 - ANDROID_LMKD_RESERVE_KIB);
    }
}
