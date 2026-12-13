//! Hardware intelligence subsystem for PocketNPU.
//!
//! Discovers CPU topology, ARM64 ISA extensions, memory/zRAM pressure, storage,
//! dual-tier thermal state, and real software accessibility of GPU/DSP runtimes.

pub mod accel;
pub mod cpu;
pub mod memory;
pub mod report;
pub mod storage;
pub mod thermal;

use std::fs;

use accel::AcceleratorProfile;
use cpu::CpuProfile;
use memory::MemoryProfile;
use serde::Serialize;
use storage::StorageTarget;
use thermal::ThermalProfile;

/// Operating system, kernel, device identity, and privilege context.
#[derive(Debug, Clone, Serialize)]
pub struct SystemIdentity {
    pub os: String,
    pub arch: String,
    pub kernel_release: Option<String>,
    pub device_model: Option<String>,
    pub soc_model: Option<String>,
    pub board_platform: Option<String>,
    pub android_release: Option<String>,
    pub android_sdk: Option<String>,
    pub selinux_mode: Option<String>,
    pub euid: Option<u32>,
}

/// Complete hardware capability snapshot collected at runtime.
#[derive(Debug, Clone, Serialize)]
pub struct HardwareProfile {
    pub system: SystemIdentity,
    pub cpu: CpuProfile,
    pub memory: MemoryProfile,
    pub storage: Vec<StorageTarget>,
    pub usb_otg_mounts: Vec<String>,
    pub thermal: ThermalProfile,
    pub accel: AcceleratorProfile,
}

impl HardwareProfile {
    /// Collect live hardware capabilities for the current system.
    pub fn collect() -> Self {
        Self::collect_with_storage_paths(&[])
    }

    /// Collect live hardware capabilities, additionally probing caller-supplied storage directories
    /// (useful inside an Android app sandbox where `/data/local/tmp` is restricted).
    pub fn collect_with_storage_paths(extra_storage_paths: &[&str]) -> Self {
        let system = collect_system_identity();
        let cpu = cpu::probe_cpu();
        let memory = memory::probe_memory();
        let storage = storage::probe_storage_with_extra_paths(extra_storage_paths);
        let usb_otg_mounts = storage
            .iter()
            .filter(|t| t.is_removable_hint)
            .map(|t| t.mount_point.clone())
            .collect();
        let thermal = thermal::probe_thermal();
        let accel = accel::probe_accelerators();

        Self {
            system,
            cpu,
            memory,
            storage,
            usb_otg_mounts,
            thermal,
            accel,
        }
    }
}

fn collect_system_identity() -> SystemIdentity {
    SystemIdentity {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        kernel_release: read_kernel_release(),
        device_model: get_android_prop("ro.product.model"),
        soc_model: get_android_prop("ro.soc.model"),
        board_platform: get_android_prop("ro.board.platform"),
        android_release: get_android_prop("ro.build.version.release"),
        android_sdk: get_android_prop("ro.build.version.sdk"),
        selinux_mode: read_selinux_mode(),
        euid: current_euid(),
    }
}

fn read_kernel_release() -> Option<String> {
    fs::read_to_string("/proc/sys/kernel/osrelease")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn read_selinux_mode() -> Option<String> {
    let raw = fs::read_to_string("/sys/fs/selinux/enforce").ok()?;
    match raw.trim() {
        "1" => Some("Enforcing".to_string()),
        "0" => Some("Permissive".to_string()),
        other if !other.is_empty() => Some(other.to_string()),
        _ => None,
    }
}

#[cfg(unix)]
fn current_euid() -> Option<u32> {
    Some(unsafe { libc::geteuid() } as u32)
}

#[cfg(not(unix))]
fn current_euid() -> Option<u32> {
    None
}

#[cfg(target_os = "android")]
fn get_android_prop(name: &str) -> Option<String> {
    use std::ffi::CString;
    use std::os::raw::{c_char, c_int};

    extern "C" {
        fn __system_property_get(name: *const c_char, value: *mut c_char) -> c_int;
    }

    let c_name = CString::new(name).ok()?;
    let mut buf = [0u8; 128];
    let len = unsafe { __system_property_get(c_name.as_ptr(), buf.as_mut_ptr().cast::<c_char>()) };
    if len <= 0 {
        return None;
    }
    let slice = &buf[..(len as usize).min(buf.len())];
    String::from_utf8(slice.to_vec())
        .ok()
        .map(|s| s.trim_end_matches('\0').to_string())
        .filter(|s| !s.is_empty())
}

#[cfg(not(target_os = "android"))]
fn get_android_prop(_name: &str) -> Option<String> {
    None
}
